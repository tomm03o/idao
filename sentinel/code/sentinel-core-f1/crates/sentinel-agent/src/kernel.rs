//! Loading, configuring and talking to the BPF side.

use crate::abi::*;
use crate::skel::*;
use anyhow::{anyhow, bail, Context, Result};
use libbpf_rs::skel::{OpenSkel, SkelBuilder};
use libbpf_rs::{Link, MapCore, MapFlags, OpenObject};
use sentinel_core::policy::CompiledAllow;
use sentinel_core::taint::T_REVOKED;
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

/// Which programs to load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadMode {
    /// every LSM hook + accounting: requires CONFIG_BPF_LSM with "bpf" in lsm=
    Full,
    /// only per-cgroup byte accounting (calibration recording on hosts
    /// where BPF LSM is not available)
    AccountingOnly,
}

const LSM_AND_TRACING: &[&str] = &[
    "snt_fork",
    "snt_bprm_check",
    "snt_exec",
    "snt_file_open",
    "snt_file_perm",
    "snt_mmap_file",
    "snt_mprotect",
    "snt_connect",
    "snt_sendmsg",
    "snt_recvmsg",
    "snt_unix_may_send",
    "snt_csk_clone",
    "snt_ptrace_access",
    "snt_ptrace_traceme",
    "snt_task_kill",
    "snt_bpf_map",
    "snt_bpf_prog",
    "snt_bpf_cmd",
    "snt_bpf_prog_load",
    "snt_kread",
    "snt_kload",
    "snt_uring_allowed",
    "snt_uring_sqpoll",
    "snt_inode_free",
    "snt_sock_recvmsg_exit",
];

/// fexit programs on pipe ->read_iter, one per kernel generation:
/// (program, target function). Only those whose target exists are loaded.
const PIPE_READ_HOOKS: &[(&str, &str)] = &[
    ("snt_pipe_read_exit", "pipe_read"),
    ("snt_anon_pipe_read_exit", "anon_pipe_read"),
    ("snt_fifo_pipe_read_exit", "fifo_pipe_read"),
];

/// Decide which pipe hooks to load from the set of kernel functions present
/// in BTF. Either the split pair (>= 6.15) or the legacy pipe_read must be
/// complete; a partial set would leave one pipe flavour unprotected.
fn select_pipe_hooks(has: impl Fn(&str) -> bool) -> Result<Vec<&'static str>> {
    let split = has("anon_pipe_read") && has("fifo_pipe_read");
    let legacy = has("pipe_read");
    let mut out = Vec::new();
    for (prog, func) in PIPE_READ_HOOKS {
        let wanted = match *func {
            "pipe_read" => legacy && !split,
            _ => split,
        };
        if wanted {
            out.push(*prog);
        }
    }
    if out.is_empty() {
        bail!(
            "kernel BTF has neither pipe_read nor anon_pipe_read+fifo_pipe_read: \
             pipe/FIFO taint propagation cannot be enforced on this kernel"
        );
    }
    Ok(out)
}

fn kernel_has_func(btf: &libbpf_rs::btf::Btf<'_>, name: &str) -> bool {
    btf.type_by_name::<libbpf_rs::btf::types::Func<'_>>(name).is_some()
}

pub struct Kernel {
    pub skel: SentinelSkel<'static>,
    links: Vec<Link>,
    pub mode: LoadMode,
    pipe_hooks: Vec<&'static str>,
}

fn pidfd_open(pid: u32) -> Result<OwnedFd> {
    // SAFETY: plain syscall; returns a new fd or -1.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid as libc::c_int, 0) } as i32;
    if fd < 0 {
        return Err(std::io::Error::last_os_error()).with_context(|| format!("pidfd_open({pid})"));
    }
    // SAFETY: fd is a fresh descriptor we own.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

impl Kernel {
    pub fn load(mode: LoadMode) -> Result<Self> {
        // The skeleton borrows the object storage for its whole life; the
        // agent loads exactly once, so leaking it is the honest lifetime.
        let storage: &'static mut MaybeUninit<OpenObject> = Box::leak(Box::new(MaybeUninit::uninit()));
        let builder = SentinelSkelBuilder::default();
        let mut open = builder.open(storage).context("opening BPF object")?;
        let pipe_hooks = match mode {
            LoadMode::Full => {
                let btf = libbpf_rs::btf::Btf::from_vmlinux().context("reading kernel BTF")?;
                select_pipe_hooks(|f| kernel_has_func(&btf, f))?
            }
            LoadMode::AccountingOnly => Vec::new(),
        };
        for mut p in open.open_object_mut().progs_mut() {
            let name = p.name().to_string_lossy().to_string();
            let is_pipe = PIPE_READ_HOOKS.iter().any(|(n, _)| *n == name);
            let off = match mode {
                LoadMode::AccountingOnly => is_pipe || LSM_AND_TRACING.contains(&name.as_str()),
                LoadMode::Full => is_pipe && !pipe_hooks.contains(&name.as_str()),
            };
            if off {
                p.set_autoload(false);
            }
        }
        let skel = open.load().map_err(|e| {
            anyhow!(
                "loading BPF programs failed: {e}. Full mode needs Linux >= 6.15 with \
                 CONFIG_BPF_LSM=y and 'bpf' in the lsm= boot parameter \
                 (check /sys/kernel/security/lsm)"
            )
        })?;
        Ok(Self { skel, links: Vec::new(), mode, pipe_hooks })
    }

    pub fn configure(&self, enforce: u32, agent_tgid: u32, enabled: bool) -> Result<()> {
        let cfg = SntCfg { enforce, agent_tgid, enabled: enabled as u32, _pad: 0 };
        self.skel
            .maps
            .snt_cfg
            .update(&0u32.to_ne_bytes(), as_bytes(&cfg), MapFlags::ANY)
            .context("writing snt_cfg")
    }

    pub fn attach(&mut self, cgroup_root: &std::path::Path) -> Result<()> {
        if self.mode == LoadMode::Full {
            macro_rules! attach_all {
                ($($name:ident),* $(,)?) => {$(
                    let link = self.skel.progs.$name.attach()
                        .with_context(|| format!("attaching {}", stringify!($name)))?;
                    self.links.push(link);
                )*};
            }
            attach_all!(
                snt_fork, snt_bprm_check, snt_exec, snt_file_open, snt_file_perm,
                snt_mmap_file, snt_mprotect, snt_connect, snt_sendmsg, snt_recvmsg,
                snt_unix_may_send, snt_csk_clone, snt_ptrace_access, snt_ptrace_traceme,
                snt_task_kill, snt_bpf_map, snt_bpf_prog, snt_bpf_cmd, snt_bpf_prog_load,
                snt_kread, snt_kload, snt_uring_allowed, snt_uring_sqpoll,
                snt_inode_free, snt_sock_recvmsg_exit,
            );
            debug_assert_eq!(self.links.len(), LSM_AND_TRACING.len());
            for name in self.pipe_hooks.clone() {
                let prog = match name {
                    "snt_pipe_read_exit" => &self.skel.progs.snt_pipe_read_exit,
                    "snt_anon_pipe_read_exit" => &self.skel.progs.snt_anon_pipe_read_exit,
                    "snt_fifo_pipe_read_exit" => &self.skel.progs.snt_fifo_pipe_read_exit,
                    other => bail!("unknown pipe hook {other}"),
                };
                self.links.push(prog.attach().with_context(|| format!("attaching {name}"))?);
            }
        }
        let cg = std::fs::File::open(cgroup_root)
            .with_context(|| format!("opening cgroup root {}", cgroup_root.display()))?;
        let fd = cg.as_raw_fd();
        self.links.push(self.skel.progs.snt_cg_egress.attach_cgroup(fd).context("attaching cgroup egress")?);
        self.links.push(self.skel.progs.snt_cg_ingress.attach_cgroup(fd).context("attaching cgroup ingress")?);
        Ok(())
    }

    pub fn links(&self) -> usize {
        self.links.len()
    }

    pub fn set_badge(&self, ino: u64, kdev: u32, flags: u32, id: u32) -> Result<()> {
        let k = SntBadgeKey { ino, dev: kdev, _pad: 0 };
        let v = SntBadge { flags, id };
        self.skel.maps.snt_badges.update(as_bytes(&k), as_bytes(&v), MapFlags::ANY).context("snt_badges update")
    }

    pub fn get_badge(&self, ino: u64, kdev: u32) -> Result<Option<SntBadge>> {
        let k = SntBadgeKey { ino, dev: kdev, _pad: 0 };
        Ok(self.skel.maps.snt_badges.lookup(as_bytes(&k), MapFlags::ANY)?.and_then(|v| from_bytes(&v)))
    }

    pub fn add_allow(&self, a: &CompiledAllow) -> Result<()> {
        let k = SntLpmKey { prefixlen: a.prefixlen, addr: a.addr };
        let mut v = SntAllow { nports: a.ports.len() as u16, ports: [0; SNT_MAX_PORTS] };
        v.ports[..a.ports.len()].copy_from_slice(&a.ports);
        self.skel.maps.snt_allow.update(as_bytes(&k), as_bytes(&v), MapFlags::ANY).context("snt_allow update")
    }

    /// Attach a taint label to the inode behind `fd` (inode storage keyed by fd).
    pub fn label_inode(&self, fd: i32, taint: u64) -> Result<()> {
        let v = SntInodeLabel { taint };
        self.skel.maps.snt_inode.update(&fd.to_ne_bytes(), as_bytes(&v), MapFlags::ANY).context("snt_inode update")
    }

    pub fn task_state(&self, pid: u32) -> Result<Option<SntTask>> {
        let pfd = pidfd_open(pid)?;
        let key = pfd.as_raw_fd().to_ne_bytes();
        Ok(self.skel.maps.snt_task.lookup(&key, MapFlags::ANY)?.and_then(|v| from_bytes(&v)))
    }

    /// OR T_REVOKED into the task's taint. The kernel then refuses its egress
    /// and execve (when E_REVOKE is enforced).
    pub fn revoke_task(&self, pid: u32) -> Result<()> {
        let pfd = pidfd_open(pid)?;
        let key = pfd.as_raw_fd().to_ne_bytes();
        let mut st: SntTask = self
            .skel
            .maps
            .snt_task
            .lookup(&key, MapFlags::ANY)?
            .and_then(|v| from_bytes(&v))
            .unwrap_or_default();
        st.taint |= T_REVOKED;
        self.skel.maps.snt_task.update(&key, as_bytes(&st), MapFlags::ANY).context("snt_task update")
    }

    pub fn exec_scope_set(&self, cgid: u64) -> Result<()> {
        self.skel.maps.snt_exec_scope.update(&cgid.to_ne_bytes(), &1u32.to_ne_bytes(), MapFlags::ANY).context("snt_exec_scope update")
    }

    pub fn exec_scope_del(&self, cgid: u64) -> Result<()> {
        self.skel.maps.snt_exec_scope.delete(&cgid.to_ne_bytes()).context("snt_exec_scope delete")
    }

    pub fn exec_allow_set(&self, k: &SntExecKey) -> Result<()> {
        self.skel.maps.snt_exec_allow.update(as_bytes(k), &1u32.to_ne_bytes(), MapFlags::ANY).context("snt_exec_allow update")
    }

    pub fn exec_allow_del(&self, k: &SntExecKey) -> Result<()> {
        self.skel.maps.snt_exec_allow.delete(as_bytes(k)).context("snt_exec_allow delete")
    }

    pub fn quarantine(&self, cgid: u64) -> Result<()> {
        self.skel.maps.snt_quar.update(&cgid.to_ne_bytes(), &1u32.to_ne_bytes(), MapFlags::ANY).context("snt_quar update")
    }

    /// Sum per-CPU counters per cgroup id.
    pub fn cg_stats(&self) -> Result<HashMap<u64, SntCgStats>> {
        let map = &self.skel.maps.snt_cg;
        let mut out = HashMap::new();
        for key in map.keys() {
            let Some(per_cpu) = map.lookup_percpu(&key, MapFlags::ANY)? else { continue };
            let cgid = u64::from_ne_bytes(key[..8].try_into().map_err(|_| anyhow!("bad key"))?);
            let mut sum = SntCgStats::default();
            for v in per_cpu {
                if let Some(s) = from_bytes::<SntCgStats>(&v) {
                    sum.tx_bytes += s.tx_bytes;
                    sum.tx_pkts += s.tx_pkts;
                    sum.rx_bytes += s.rx_bytes;
                    sum.rx_pkts += s.rx_pkts;
                    sum.dropped_pkts += s.dropped_pkts;
                }
            }
            out.insert(cgid, sum);
        }
        Ok(out)
    }

    pub fn global_stats(&self) -> Result<[u64; S_MAX as usize]> {
        let mut out = [0u64; S_MAX as usize];
        for (i, o) in out.iter_mut().enumerate() {
            if let Some(per_cpu) = self.skel.maps.snt_stats.lookup_percpu(&(i as u32).to_ne_bytes(), MapFlags::ANY)? {
                *o = per_cpu.iter().filter_map(|v| v.get(..8)).map(|b| u64::from_ne_bytes(b.try_into().unwrap())).sum();
            }
        }
        Ok(out)
    }
}

/// Validate that the running kernel can host Full mode before trying.
pub fn bpf_lsm_active() -> Result<bool> {
    let p = std::path::Path::new("/sys/kernel/security/lsm");
    if !p.exists() {
        bail!("{} not found: mount securityfs (mount -t securityfs none /sys/kernel/security)", p.display());
    }
    let s = std::fs::read_to_string(p)?;
    Ok(s.trim().split(',').any(|x| x == "bpf"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(names: &'static [&'static str]) -> impl Fn(&str) -> bool {
        move |f| names.contains(&f)
    }

    #[test]
    fn split_kernel_uses_both_split_hooks() {
        let v = select_pipe_hooks(set(&["anon_pipe_read", "fifo_pipe_read"])).unwrap();
        assert_eq!(v, ["snt_anon_pipe_read_exit", "snt_fifo_pipe_read_exit"]);
    }

    #[test]
    fn legacy_kernel_uses_pipe_read() {
        assert_eq!(select_pipe_hooks(set(&["pipe_read"])).unwrap(), ["snt_pipe_read_exit"]);
    }

    #[test]
    fn split_wins_when_both_generations_present() {
        let v = select_pipe_hooks(set(&["pipe_read", "anon_pipe_read", "fifo_pipe_read"])).unwrap();
        assert!(!v.contains(&"snt_pipe_read_exit"));
        assert_eq!(v.len(), 2);
    }

    #[test]
    fn partial_split_without_legacy_is_refused() {
        assert!(select_pipe_hooks(set(&["anon_pipe_read"])).is_err());
        assert!(select_pipe_hooks(set(&[])).is_err());
    }

    #[test]
    fn partial_split_falls_back_to_legacy() {
        assert_eq!(
            select_pipe_hooks(set(&["pipe_read", "anon_pipe_read"])).unwrap(),
            ["snt_pipe_read_exit"]
        );
    }

    #[test]
    fn running_kernel_btf_resolves() {
        // Only meaningful where vmlinux BTF exists (CI and the dev container do).
        if let Ok(btf) = libbpf_rs::btf::Btf::from_vmlinux() {
            assert!(kernel_has_func(&btf, "sock_recvmsg"));
            assert!(!kernel_has_func(&btf, "snt_definitely_not_a_kernel_function"));
            select_pipe_hooks(|f| kernel_has_func(&btf, f)).unwrap();
        }
    }
}
