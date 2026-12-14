//! Userspace mirror of `bpf/sentinel.h`. Layouts are checked at compile time
//! and the constants are checked against the header by a unit test.

#![allow(dead_code)]

use std::mem::{offset_of, size_of};

pub const EV_TAINT: u32 = 1;
pub const EV_EGRESS: u32 = 2;
pub const EV_FILELESS: u32 = 3;
pub const EV_ANON_EXEC: u32 = 4;
pub const EV_IOURING: u32 = 5;
pub const EV_SQPOLL: u32 = 6;
pub const EV_BPF_LOAD: u32 = 7;
pub const EV_KMOD: u32 = 8;
pub const EV_PTRACE: u32 = 9;
pub const EV_SELF_PROT: u32 = 10;
pub const EV_EXEC: u32 = 11;
pub const EV_REVOKED: u32 = 12;
pub const EV_EXEC_DENIED: u32 = 13;

pub const SNT_EXEC_MAX_DEPTH: u32 = 16;

pub const R_OPEN_SECRET: u32 = 1;
pub const R_READ_TAINTED: u32 = 2;
pub const R_UNIX_RECV: u32 = 3;
pub const R_PTRACE_MERGE: u32 = 4;
pub const R_FORK: u32 = 5;
pub const R_EXEC_CARRY: u32 = 6;
pub const R_SELF: u32 = 7;
pub const R_MMAP_TAINTED: u32 = 8;
pub const R_INODE_TAINTED: u32 = 9;
pub const R_SOCK_TAINTED: u32 = 10;

pub const V_ALLOW: i32 = 0;
pub const V_OBSERVE: i32 = 1;
pub const V_DENY: i32 = 2;

pub const H_PROBE_WRITE_USER: u32 = 1 << 0;
pub const H_OVERRIDE_RETURN: u32 = 1 << 1;
pub const H_SEND_SIGNAL: u32 = 1 << 2;
pub const H_SEND_SIGNAL_THREAD: u32 = 1 << 3;
pub const H_SCAN_TRUNCATED: u32 = 1 << 31;

pub const SP_SIGNAL: u32 = 1;
pub const SP_MAP_FD: u32 = 2;
pub const SP_PROG_FD: u32 = 3;
pub const SP_LINK_FD: u32 = 4;
pub const SP_PTRACE: u32 = 5;

pub const S_RB_DROPS: u32 = 0;
pub const S_EGRESS_DENIED: u32 = 1;
pub const S_EXEC_DENIED: u32 = 2;
pub const S_MAX: u32 = 3;

pub const SNT_MAX_PORTS: usize = 8;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SntTask {
    pub taint: u64,
    pub first_taint_ns: u64,
    pub badge_flags: u32,
    pub badge_id: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SntInodeLabel {
    pub taint: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct SntExecKey {
    pub scope: u64,
    pub ino: u64,
    pub dev: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SntBadgeKey {
    pub ino: u64,
    pub dev: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SntBadge {
    pub flags: u32,
    pub id: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SntLpmKey {
    pub prefixlen: u32,
    pub addr: [u8; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SntAllow {
    pub nports: u16,
    pub ports: [u16; SNT_MAX_PORTS],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SntCfg {
    pub enforce: u32,
    pub agent_tgid: u32,
    pub enabled: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SntCgStats {
    pub tx_bytes: u64,
    pub tx_pkts: u64,
    pub rx_bytes: u64,
    pub rx_pkts: u64,
    pub dropped_pkts: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SntEvent {
    pub ts_ns: u64,
    pub cgroup_id: u64,
    pub taint_before: u64,
    pub taint_after: u64,
    pub ino: u64,
    pub type_: u32,
    pub tgid: u32,
    pub pid: u32,
    pub uid: u32,
    pub dev: u32,
    pub aux: u32,
    pub verdict: i32,
    pub badge_id: u32,
    pub family: u16,
    pub dport: u16,
    pub daddr: [u8; 16],
    pub peer_tgid: u32,
    pub comm: [u8; 16],
    pub exe_ino: u64,
    pub exe_dev: u32,
    pub ppid: u32,
}

const _: () = {
    assert!(size_of::<SntTask>() == 24);
    assert!(size_of::<SntInodeLabel>() == 8);
    assert!(size_of::<SntBadgeKey>() == 16);
    assert!(size_of::<SntExecKey>() == 24);
    assert!(size_of::<SntBadge>() == 8);
    assert!(size_of::<SntLpmKey>() == 20);
    assert!(size_of::<SntAllow>() == 18);
    assert!(size_of::<SntCfg>() == 16);
    assert!(size_of::<SntCgStats>() == 40);
    assert!(size_of::<SntEvent>() == 128);
    assert!(offset_of!(SntEvent, exe_ino) == 112);
    assert!(offset_of!(SntEvent, ppid) == 124);
    assert!(offset_of!(SntEvent, type_) == 40);
    assert!(offset_of!(SntEvent, verdict) == 64);
    assert!(offset_of!(SntEvent, family) == 72);
    assert!(offset_of!(SntEvent, daddr) == 76);
    assert!(offset_of!(SntEvent, peer_tgid) == 92);
    assert!(offset_of!(SntEvent, comm) == 96);
};

/// View a POD struct as bytes (for map keys/values).
pub fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    // SAFETY: T is a repr(C) plain-old-data type from this module; reading
    // its bytes (including padding, which we always zero-initialize) is fine.
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }
}

/// Read a POD struct from a byte slice of at least size_of::<T>() bytes.
pub fn from_bytes<T: Copy>(b: &[u8]) -> Option<T> {
    if b.len() < size_of::<T>() {
        return None;
    }
    // SAFETY: length checked; read_unaligned has no alignment requirement and
    // every bit pattern is valid for the integer-only types in this module.
    Some(unsafe { std::ptr::read_unaligned(b.as_ptr().cast::<T>()) })
}

impl SntEvent {
    pub fn comm(&self) -> String {
        let end = self.comm.iter().position(|&c| c == 0).unwrap_or(self.comm.len());
        String::from_utf8_lossy(&self.comm[..end]).into_owned()
    }
}

/// Kernel dev_t encoding used by inode->i_sb->s_dev: (major << 20) | minor.
pub fn kernel_dev(st_dev: u64) -> u32 {
    let major = libc::major(st_dev as libc::dev_t) as u32;
    let minor = libc::minor(st_dev as libc::dev_t) as u32;
    (major << 20) | (minor & 0xfffff)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sentinel_core::taint as t;
    use std::collections::HashMap;

    /// Parse every `#define NAME (1ULL << n)` / `(1U << n)` / `enum` value of
    /// the shared header and compare with the Rust constants.
    #[test]
    fn header_matches_rust() {
        let h = include_str!("../bpf/sentinel.h");
        let mut defs: HashMap<String, u64> = HashMap::new();
        for line in h.lines() {
            let l = line.trim();
            let (name, rest) = if let Some(r) = l.strip_prefix("#define ") {
                match r.split_once(char::is_whitespace) {
                    Some((n, v)) => (n.to_string(), v.trim().to_string()),
                    None => continue,
                }
            } else if let Some((n, v)) = l.split_once('=') {
                let n = n.trim();
                if !n.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_') {
                    continue;
                }
                (n.to_string(), v.trim().trim_end_matches(',').to_string())
            } else {
                continue;
            };
            let v = rest.split("/*").next().unwrap().trim().trim_end_matches(',').trim();
            let v = v.trim_start_matches('(').trim_end_matches(')');
            let parsed = if let Some((a, b)) = v.split_once("<<") {
                let a = a.trim().trim_end_matches("ULL").trim_end_matches('U');
                let b = b.trim();
                match (a.parse::<u64>(), b.parse::<u32>()) {
                    (Ok(a), Ok(b)) => Some(a << b),
                    _ => None,
                }
            } else {
                v.parse::<u64>().ok()
            };
            if let Some(p) = parsed {
                defs.insert(name, p);
            }
        }
        let checks: &[(&str, u64)] = &[
            ("T_SECRET_READ", t::T_SECRET_READ),
            ("T_SECRET_DERIVED", t::T_SECRET_DERIVED),
            ("T_FILELESS_EXEC", t::T_FILELESS_EXEC),
            ("T_ANON_EXEC", t::T_ANON_EXEC),
            ("T_IOURING", t::T_IOURING),
            ("T_BPF_LOAD", t::T_BPF_LOAD),
            ("T_PTRACE", t::T_PTRACE),
            ("T_KMOD", t::T_KMOD),
            ("T_REVOKED", t::T_REVOKED),
            ("B_ALLOW_ANON_EXEC", t::B_ALLOW_ANON_EXEC as u64),
            ("B_ALLOW_IOURING", t::B_ALLOW_IOURING as u64),
            ("B_ALLOW_SQPOLL", t::B_ALLOW_SQPOLL as u64),
            ("B_SECRET_HOLDER", t::B_SECRET_HOLDER as u64),
            ("B_TAINT_SINK", t::B_TAINT_SINK as u64),
            ("B_ALLOW_BPF", t::B_ALLOW_BPF as u64),
            ("B_ALLOW_PTRACE", t::B_ALLOW_PTRACE as u64),
            ("B_ALLOW_FILELESS", t::B_ALLOW_FILELESS as u64),
            ("B_ALLOW_KMOD", t::B_ALLOW_KMOD as u64),
            ("B_ADMIN", t::B_ADMIN as u64),
            ("B_REVOKED", t::B_REVOKED as u64),
            ("E_EGRESS", t::E_EGRESS as u64),
            ("E_FILELESS", t::E_FILELESS as u64),
            ("E_ANON_EXEC", t::E_ANON_EXEC as u64),
            ("E_IOURING", t::E_IOURING as u64),
            ("E_SQPOLL", t::E_SQPOLL as u64),
            ("E_BPF", t::E_BPF as u64),
            ("E_BPF_LOCK", t::E_BPF_LOCK as u64),
            ("E_KMOD", t::E_KMOD as u64),
            ("E_PTRACE", t::E_PTRACE as u64),
            ("E_SELF_PROT", t::E_SELF_PROT as u64),
            ("E_REVOKE", t::E_REVOKE as u64),
            ("E_EXEC_ALLOW", t::E_EXEC_ALLOW as u64),
            ("EV_TAINT", EV_TAINT as u64),
            ("EV_EGRESS", EV_EGRESS as u64),
            ("EV_FILELESS", EV_FILELESS as u64),
            ("EV_ANON_EXEC", EV_ANON_EXEC as u64),
            ("EV_IOURING", EV_IOURING as u64),
            ("EV_SQPOLL", EV_SQPOLL as u64),
            ("EV_BPF_LOAD", EV_BPF_LOAD as u64),
            ("EV_KMOD", EV_KMOD as u64),
            ("EV_PTRACE", EV_PTRACE as u64),
            ("EV_SELF_PROT", EV_SELF_PROT as u64),
            ("EV_EXEC", EV_EXEC as u64),
            ("EV_REVOKED", EV_REVOKED as u64),
            ("EV_EXEC_DENIED", EV_EXEC_DENIED as u64),
            ("SNT_EXEC_MAX_DEPTH", SNT_EXEC_MAX_DEPTH as u64),
            ("R_OPEN_SECRET", R_OPEN_SECRET as u64),
            ("R_READ_TAINTED", R_READ_TAINTED as u64),
            ("R_UNIX_RECV", R_UNIX_RECV as u64),
            ("R_PTRACE_MERGE", R_PTRACE_MERGE as u64),
            ("R_SELF", R_SELF as u64),
            ("R_MMAP_TAINTED", R_MMAP_TAINTED as u64),
            ("R_INODE_TAINTED", R_INODE_TAINTED as u64),
            ("V_ALLOW", V_ALLOW as u64),
            ("V_OBSERVE", V_OBSERVE as u64),
            ("V_DENY", V_DENY as u64),
            ("H_PROBE_WRITE_USER", H_PROBE_WRITE_USER as u64),
            ("H_OVERRIDE_RETURN", H_OVERRIDE_RETURN as u64),
            ("H_SEND_SIGNAL", H_SEND_SIGNAL as u64),
            ("H_SEND_SIGNAL_THREAD", H_SEND_SIGNAL_THREAD as u64),
            ("H_SCAN_TRUNCATED", H_SCAN_TRUNCATED as u64),
            ("SP_SIGNAL", SP_SIGNAL as u64),
            ("SP_PTRACE", SP_PTRACE as u64),
            ("SNT_MAX_PORTS", SNT_MAX_PORTS as u64),
        ];
        for (name, v) in checks {
            assert_eq!(defs.get(*name), Some(v), "{name} differs between sentinel.h and Rust");
        }
    }
}
