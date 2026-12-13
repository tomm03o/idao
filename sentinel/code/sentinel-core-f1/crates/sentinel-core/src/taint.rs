//! Taint, badge and enforcement bit vocabularies. These constants MUST match
//! `crates/sentinel-agent/bpf/sentinel.h`; `sentinel-agent` has a test that
//! parses the header and compares every value.

use std::fmt;

pub const T_SECRET_READ: u64 = 1 << 0;
pub const T_SECRET_DERIVED: u64 = 1 << 1;
pub const T_FILELESS_EXEC: u64 = 1 << 2;
pub const T_ANON_EXEC: u64 = 1 << 3;
pub const T_IOURING: u64 = 1 << 4;
pub const T_BPF_LOAD: u64 = 1 << 5;
pub const T_PTRACE: u64 = 1 << 6;
pub const T_KMOD: u64 = 1 << 7;
pub const T_REVOKED: u64 = 1 << 63;
pub const T_SECRET_ANY: u64 = T_SECRET_READ | T_SECRET_DERIVED;

pub const B_ALLOW_ANON_EXEC: u32 = 1 << 0;
pub const B_ALLOW_IOURING: u32 = 1 << 1;
pub const B_ALLOW_SQPOLL: u32 = 1 << 2;
pub const B_SECRET_HOLDER: u32 = 1 << 3;
pub const B_TAINT_SINK: u32 = 1 << 4;
pub const B_ALLOW_BPF: u32 = 1 << 5;
pub const B_ALLOW_PTRACE: u32 = 1 << 6;
pub const B_ALLOW_FILELESS: u32 = 1 << 7;
pub const B_ALLOW_KMOD: u32 = 1 << 8;
pub const B_ADMIN: u32 = 1 << 9;
pub const B_REVOKED: u32 = 1 << 31;

pub const E_EGRESS: u32 = 1 << 0;
pub const E_FILELESS: u32 = 1 << 1;
pub const E_ANON_EXEC: u32 = 1 << 2;
pub const E_IOURING: u32 = 1 << 3;
pub const E_SQPOLL: u32 = 1 << 4;
pub const E_BPF: u32 = 1 << 5;
pub const E_BPF_LOCK: u32 = 1 << 6;
pub const E_KMOD: u32 = 1 << 7;
pub const E_PTRACE: u32 = 1 << 8;
pub const E_SELF_PROT: u32 = 1 << 9;
pub const E_REVOKE: u32 = 1 << 10;
pub const E_EXEC_ALLOW: u32 = 1 << 11;

pub const TAINT_NAMES: &[(u64, &str)] = &[
    (T_SECRET_READ, "secret_read"),
    (T_SECRET_DERIVED, "secret_derived"),
    (T_FILELESS_EXEC, "fileless_exec"),
    (T_ANON_EXEC, "anon_exec"),
    (T_IOURING, "io_uring"),
    (T_BPF_LOAD, "bpf_load"),
    (T_PTRACE, "ptrace"),
    (T_KMOD, "kmod"),
    (T_REVOKED, "revoked"),
];

pub const BADGE_NAMES: &[(u32, &str)] = &[
    (B_ALLOW_ANON_EXEC, "allow_anon_exec"),
    (B_ALLOW_IOURING, "allow_io_uring"),
    (B_ALLOW_SQPOLL, "allow_sqpoll"),
    (B_SECRET_HOLDER, "secret_holder"),
    (B_TAINT_SINK, "taint_sink"),
    (B_ALLOW_BPF, "allow_bpf"),
    (B_ALLOW_PTRACE, "allow_ptrace"),
    (B_ALLOW_FILELESS, "allow_fileless"),
    (B_ALLOW_KMOD, "allow_kmod"),
    (B_ADMIN, "admin"),
    (B_REVOKED, "revoked"),
];

pub const ENFORCE_NAMES: &[(u32, &str)] = &[
    (E_EGRESS, "egress"),
    (E_FILELESS, "fileless"),
    (E_ANON_EXEC, "anon_exec"),
    (E_IOURING, "io_uring"),
    (E_SQPOLL, "sqpoll"),
    (E_BPF, "bpf"),
    (E_BPF_LOCK, "bpf_lock"),
    (E_KMOD, "kmod"),
    (E_PTRACE, "ptrace"),
    (E_SELF_PROT, "self_protect"),
    (E_REVOKE, "revoke"),
    (E_EXEC_ALLOW, "exec_allow"),
];

fn parse_named<T: Copy + std::ops::BitOr<Output = T> + Default>(
    names: &[(T, &str)],
    items: &[String],
    what: &str,
) -> Result<T, String> {
    let mut acc = T::default();
    for it in items {
        let it = it.trim();
        match names.iter().find(|(_, n)| *n == it) {
            Some((v, _)) => acc = acc | *v,
            None => {
                let valid: Vec<&str> = names.iter().map(|(_, n)| *n).collect();
                return Err(format!("unknown {what} '{it}'; valid: {}", valid.join(", ")));
            }
        }
    }
    Ok(acc)
}

pub fn parse_badge_flags(items: &[String]) -> Result<u32, String> {
    parse_named(BADGE_NAMES, items, "badge flag")
}

pub fn parse_enforce(items: &[String]) -> Result<u32, String> {
    parse_named(ENFORCE_NAMES, items, "enforcement rule")
}

/// Human-readable view of a taint word.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Taint(pub u64);

impl fmt::Display for Taint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == 0 {
            return f.write_str("-");
        }
        let mut first = true;
        let mut rest = self.0;
        for (bit, name) in TAINT_NAMES {
            if self.0 & bit != 0 {
                if !first {
                    f.write_str("|")?;
                }
                f.write_str(name)?;
                first = false;
                rest &= !bit;
            }
        }
        if rest != 0 {
            if !first {
                f.write_str("|")?;
            }
            write!(f, "{rest:#x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for Taint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_single_bits() {
        let mut seen = 0u64;
        for (b, _) in TAINT_NAMES {
            assert_eq!(b.count_ones(), 1);
            assert_eq!(seen & b, 0);
            seen |= b;
        }
        let mut seen = 0u32;
        for (b, _) in BADGE_NAMES {
            assert_eq!(b.count_ones(), 1);
            assert_eq!(seen & b, 0);
            seen |= b;
        }
        let mut seen = 0u32;
        for (b, _) in ENFORCE_NAMES {
            assert_eq!(b.count_ones(), 1);
            assert_eq!(seen & b, 0);
            seen |= b;
        }
    }

    #[test]
    fn parse_roundtrip() {
        let v = parse_enforce(&["egress".into(), "fileless".into()]).unwrap();
        assert_eq!(v, E_EGRESS | E_FILELESS);
        assert!(parse_enforce(&["nope".into()]).is_err());
        assert_eq!(
            format!("{}", Taint(T_SECRET_READ | T_REVOKED)),
            "secret_read|revoked"
        );
    }
}
