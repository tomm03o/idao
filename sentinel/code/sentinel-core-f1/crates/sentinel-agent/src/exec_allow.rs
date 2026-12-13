//! `[[exec_allow]]`: keep the kernel's exec allow-list maps in sync with the
//! policy as cgroups are recreated (service restarts) and executables are
//! replaced (package upgrades). Both change the ids the kernel matches on:
//! a cgroup id is the inode of its directory, an executable is (dev, ino).
//!
//! The diff is computed against what was last installed, so a sync costs a
//! few stat(2) calls and touches the maps only when something changed.

use crate::abi::{kernel_dev, SntExecKey};
use crate::kernel::Kernel;
use anyhow::Result;
use sentinel_core::policy::ExecAllowRule;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// What the kernel maps must contain for the current state of the filesystem.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Desired {
    pub scopes: BTreeMap<u64, String>,
    pub entries: HashSet<SntExecKey>,
    /// configured cgroups that do not exist right now (service stopped)
    pub missing_cgroups: BTreeSet<String>,
    /// configured executables that cannot be stat'ed
    pub missing_files: BTreeSet<PathBuf>,
}

/// Resolve the rules against a cgroup2 root. Pure apart from stat(2).
pub fn resolve(rules: &[ExecAllowRule], cgroup_root: &Path) -> Desired {
    let mut d = Desired::default();
    // stat each executable once even if several cgroups list it
    let mut files: BTreeMap<&Path, Option<(u32, u64)>> = BTreeMap::new();
    for r in rules {
        for a in &r.allow {
            files.entry(a.as_path()).or_insert_with(|| {
                // follow symlinks: the kernel matches the inode that is executed
                std::fs::metadata(a).ok().map(|m| (kernel_dev(m.dev()), m.ino()))
            });
        }
    }
    for r in rules {
        let rel = r.cgroup.trim_start_matches('/').trim_end_matches('/');
        let dir = cgroup_root.join(rel);
        let Ok(md) = std::fs::metadata(&dir) else {
            d.missing_cgroups.insert(r.cgroup.clone());
            continue;
        };
        let scope = md.ino();
        d.scopes.insert(scope, r.cgroup.clone());
        for a in &r.allow {
            match files.get(a.as_path()).copied().flatten() {
                Some((dev, ino)) => {
                    d.entries.insert(SntExecKey { scope, ino, dev, _pad: 0 });
                }
                None => {
                    d.missing_files.insert(a.clone());
                }
            }
        }
    }
    d
}

pub struct ExecAllow {
    rules: Vec<ExecAllowRule>,
    root: PathBuf,
    installed: Desired,
}

impl ExecAllow {
    pub fn new(rules: Vec<ExecAllowRule>, root: PathBuf) -> Self {
        Self { rules, root, installed: Desired::default() }
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Bring the kernel maps to the desired state. Entries are added before
    /// scopes and scopes removed before entries, so a cgroup is never governed
    /// by an incomplete allow-list. Returns a log record when anything changed.
    pub fn sync(&mut self, k: &Kernel) -> Result<Option<Value>> {
        let want = resolve(&self.rules, &self.root);
        if want == self.installed {
            return Ok(None);
        }
        let add_e: Vec<_> = want.entries.difference(&self.installed.entries).copied().collect();
        let del_e: Vec<_> = self.installed.entries.difference(&want.entries).copied().collect();
        let add_s: Vec<_> = want.scopes.keys().filter(|s| !self.installed.scopes.contains_key(s)).copied().collect();
        let del_s: Vec<_> = self.installed.scopes.keys().filter(|s| !want.scopes.contains_key(s)).copied().collect();
        for e in &add_e {
            k.exec_allow_set(e)?;
        }
        for s in &add_s {
            k.exec_scope_set(*s)?;
        }
        for s in &del_s {
            let _ = k.exec_scope_del(*s);
        }
        for e in &del_e {
            let _ = k.exec_allow_del(e);
        }
        let rec = json!({
            "type": "exec_allow_sync",
            "scopes": want.scopes.values().collect::<Vec<_>>(),
            "entries": want.entries.len(),
            "added_entries": add_e.len(), "removed_entries": del_e.len(),
            "added_scopes": add_s.len(), "removed_scopes": del_s.len(),
            "missing_cgroups": want.missing_cgroups,
            "missing_files": want.missing_files,
        });
        self.installed = want;
        Ok(Some(rec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(cg: &str, allow: &[&Path]) -> ExecAllowRule {
        ExecAllowRule { cgroup: cg.into(), allow: allow.iter().map(|p| p.to_path_buf()).collect() }
    }

    #[test]
    fn resolves_follows_restarts_and_upgrades() {
        let tmp = std::env::temp_dir().join(format!("snt-xa-{}", std::process::id()));
        let root = tmp.join("cg");
        std::fs::create_dir_all(root.join("svc.service/sub")).unwrap();
        let bin = tmp.join("daemon");
        std::fs::write(&bin, b"x").unwrap();
        let rules = vec![rule("/svc.service", &[&bin, Path::new("/nonexistent/bin")]), rule("/gone.service", &[&bin])];

        let d1 = resolve(&rules, &root);
        assert_eq!(d1.scopes.len(), 1);
        assert_eq!(d1.entries.len(), 1);
        assert!(d1.missing_cgroups.contains("/gone.service"));
        assert!(d1.missing_files.contains(Path::new("/nonexistent/bin")));
        let scope1 = *d1.scopes.keys().next().unwrap();
        assert_eq!(scope1, std::fs::metadata(root.join("svc.service")).unwrap().ino());

        // service restart: cgroup directory recreated -> new id
        std::fs::remove_dir_all(root.join("svc.service")).unwrap();
        std::fs::create_dir_all(root.join("svc.service")).unwrap();
        // package upgrade: binary replaced by rename -> new inode
        let newbin = tmp.join("daemon.new");
        std::fs::write(&newbin, b"y").unwrap();
        std::fs::rename(&newbin, &bin).unwrap();
        let d2 = resolve(&rules, &root);
        let e1 = d1.entries.iter().next().unwrap();
        let e2 = d2.entries.iter().next().unwrap();
        assert_ne!((e1.scope, e1.ino), (e2.scope, e2.ino), "ids must follow recreation");
        assert_ne!(d1, d2);
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
