//! Ring-buffer event decoding, JSON rendering and mapping to gate observations.

use crate::abi::*;
use sentinel_core::gate::{KernelKind, Observation, Verdict};
use sentinel_core::policy::format_addr;
use sentinel_core::taint::Taint;
use serde_json::{json, Value};
use std::os::unix::fs::MetadataExt;

pub fn kind_of(t: u32) -> Option<KernelKind> {
    Some(match t {
        EV_TAINT => KernelKind::Taint,
        EV_EGRESS => KernelKind::Egress,
        EV_FILELESS => KernelKind::Fileless,
        EV_ANON_EXEC => KernelKind::AnonExec,
        EV_IOURING => KernelKind::IoUring,
        EV_SQPOLL => KernelKind::Sqpoll,
        EV_BPF_LOAD => KernelKind::BpfLoad,
        EV_KMOD => KernelKind::Kmod,
        EV_PTRACE => KernelKind::Ptrace,
        EV_SELF_PROT => KernelKind::SelfProtect,
        EV_EXEC => KernelKind::Exec,
        EV_REVOKED => KernelKind::Revoked,
        EV_EXEC_DENIED => KernelKind::ExecAllow,
        _ => return None,
    })
}

pub fn type_name(t: u32) -> &'static str {
    match t {
        EV_TAINT => "taint",
        EV_EGRESS => "egress",
        EV_FILELESS => "fileless_exec",
        EV_ANON_EXEC => "anon_exec",
        EV_IOURING => "io_uring",
        EV_SQPOLL => "sqpoll",
        EV_BPF_LOAD => "bpf_load",
        EV_KMOD => "kmod",
        EV_PTRACE => "ptrace",
        EV_SELF_PROT => "self_protect",
        EV_EXEC => "exec",
        EV_REVOKED => "revoked",
        EV_EXEC_DENIED => "exec_allow",
        _ => "unknown",
    }
}

pub fn verdict_of(v: i32) -> Verdict {
    match v {
        V_DENY => Verdict::Deny,
        V_OBSERVE => Verdict::Observe,
        _ => Verdict::Allow,
    }
}

pub fn verdict_name(v: i32) -> &'static str {
    match v {
        V_DENY => "deny",
        V_OBSERVE => "observe",
        _ => "allow",
    }
}

pub fn reason_name(r: u32) -> &'static str {
    match r {
        R_OPEN_SECRET => "open_secret",
        R_READ_TAINTED => "read_tainted",
        R_UNIX_RECV => "unix_recv",
        R_PTRACE_MERGE => "ptrace_merge",
        R_FORK => "fork",
        R_EXEC_CARRY => "exec_carry",
        R_SELF => "self",
        R_MMAP_TAINTED => "mmap_tainted",
        R_INODE_TAINTED => "inode_tainted",
        R_SOCK_TAINTED => "sock_tainted",
        _ => "?",
    }
}

fn helpers(bits: u32) -> Vec<&'static str> {
    let mut v = Vec::new();
    for (b, n) in [
        (H_PROBE_WRITE_USER, "probe_write_user"),
        (H_OVERRIDE_RETURN, "override_return"),
        (H_SEND_SIGNAL, "send_signal"),
        (H_SEND_SIGNAL_THREAD, "send_signal_thread"),
        (H_SCAN_TRUNCATED, "scan_truncated"),
    ] {
        if bits & b != 0 {
            v.push(n);
        }
    }
    v
}

/// Stable identity of the program running as `tgid`: kernel dev + inode of
/// its executable, matching the BPF badge key. Falls back to comm.
pub fn identity_of(tgid: u32, comm: &str) -> String {
    match std::fs::metadata(format!("/proc/{tgid}/exe")) {
        Ok(md) => format!("exe:{}:{}", kernel_dev(md.dev()), md.ino()),
        Err(_) => format!("comm:{comm}"),
    }
}

pub fn exe_path(tgid: u32) -> Option<String> {
    std::fs::read_link(format!("/proc/{tgid}/exe")).ok().map(|p| p.display().to_string())
}

pub fn to_json(e: &SntEvent, cgroup: &str, identity: &str) -> Value {
    let mut v = json!({
        "ts_ns": e.ts_ns,
        "type": type_name(e.type_),
        "verdict": verdict_name(e.verdict),
        "tgid": e.tgid,
        "pid": e.pid,
        "uid": e.uid,
        "comm": e.comm(),
        "cgroup": cgroup,
        "identity": identity,
        "taint": Taint(e.taint_after).to_string(),
    });
    let o = v.as_object_mut().unwrap();
    if e.taint_before != e.taint_after {
        o.insert("taint_before".into(), json!(Taint(e.taint_before).to_string()));
    }
    if e.badge_id != 0 {
        o.insert("badge_id".into(), json!(e.badge_id));
    }
    if e.ino != 0 && e.type_ != EV_BPF_LOAD {
        o.insert("ino".into(), json!(e.ino));
        o.insert("dev".into(), json!(e.dev));
    }
    match e.type_ {
        EV_TAINT => {
            o.insert("reason".into(), json!(reason_name(e.aux)));
            if e.peer_tgid != 0 {
                o.insert("peer_tgid".into(), json!(e.peer_tgid));
            }
        }
        EV_EGRESS | EV_REVOKED if e.family != 0 => {
            o.insert("family".into(), json!(e.family));
            o.insert("daddr".into(), json!(format_addr(&e.daddr)));
            o.insert("dport".into(), json!(e.dport));
        }
        EV_BPF_LOAD => {
            o.insert("dangerous_helpers".into(), json!(helpers(e.aux)));
            o.insert("insns".into(), json!(e.ino));
        }
        EV_ANON_EXEC | EV_FILELESS => {
            o.insert("prot".into(), json!(e.aux));
        }
        EV_SELF_PROT => {
            o.insert(
                "attempt".into(),
                json!(match e.aux {
                    SP_SIGNAL => "signal",
                    SP_MAP_FD => "map_fd",
                    SP_PROG_FD => "prog_fd",
                    SP_LINK_FD => "link_fd",
                    SP_PTRACE => "ptrace",
                    _ => "?",
                }),
            );
            if e.aux == SP_SIGNAL {
                o.insert("signal".into(), json!(e.dport));
            }
        }
        EV_PTRACE => {
            o.insert("peer_tgid".into(), json!(e.peer_tgid));
        }
        EV_EXEC_DENIED => {
            // ino/dev = the refused executable; the caller is `identity`
            o.insert("scope_depth".into(), json!(e.aux));
        }
        EV_EXEC => {
            o.insert("badge_flags".into(), json!(e.aux));
            if let Some(p) = exe_path(e.tgid) {
                o.insert("exe".into(), json!(p));
            }
        }
        _ => {}
    }
    v
}

pub fn to_observation(e: &SntEvent, cgroup: &str, identity: &str) -> Option<Observation> {
    let kind = kind_of(e.type_)?;
    if kind == KernelKind::Taint && e.aux == R_INODE_TAINTED {
        return None; // inode bookkeeping, not an actor event
    }
    Some(Observation::Kernel {
        ts_ns: e.ts_ns,
        kind,
        verdict: verdict_of(e.verdict),
        tgid: e.tgid,
        cgroup: cgroup.to_string(),
        identity: identity.to_string(),
    })
}
