//! cgroup v2 discovery and cgroup-id → path resolution. On cgroup v2 the id
//! returned by bpf_skb_cgroup_id()/bpf_get_current_cgroup_id() is the inode
//! number of the cgroup directory.

use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub fn detect_root(configured: &str) -> Result<PathBuf> {
    if !configured.is_empty() {
        return Ok(PathBuf::from(configured));
    }
    let mi = std::fs::read_to_string("/proc/self/mountinfo").context("reading mountinfo")?;
    for line in mi.lines() {
        // ... mount_point ... - fstype source opts
        let Some((pre, post)) = line.split_once(" - ") else { continue };
        if post.split_whitespace().next() == Some("cgroup2") {
            if let Some(mp) = pre.split_whitespace().nth(4) {
                return Ok(PathBuf::from(mp.replace("\\040", " ")));
            }
        }
    }
    Err(anyhow!("no cgroup2 mount found; mount it or set agent.cgroup_root"))
}

const MAX_CGROUPS: usize = 100_000;
const MAX_DEPTH: usize = 32;

pub struct CgroupMap {
    root: PathBuf,
    by_id: HashMap<u64, String>,
    last_refresh: Option<Instant>,
}

impl CgroupMap {
    pub fn new(root: PathBuf) -> Self {
        Self { root, by_id: HashMap::new(), last_refresh: None }
    }

    pub fn refresh(&mut self) {
        let mut m = HashMap::new();
        let mut stack = vec![(self.root.clone(), 0usize)];
        while let Some((dir, depth)) = stack.pop() {
            let Ok(md) = std::fs::metadata(&dir) else { continue };
            let rel = dir.strip_prefix(&self.root).map(|p| format!("/{}", p.display())).unwrap_or_else(|_| "/".into());
            let rel = if rel == "/" { "/".to_string() } else { rel };
            m.insert(md.ino(), rel);
            if m.len() >= MAX_CGROUPS || depth >= MAX_DEPTH {
                continue;
            }
            if let Ok(rd) = std::fs::read_dir(&dir) {
                for e in rd.flatten() {
                    if e.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        stack.push((e.path(), depth + 1));
                    }
                }
            }
        }
        self.by_id = m;
        self.last_refresh = Some(Instant::now());
    }

    /// Resolve an id; refreshes at most once per second on a miss.
    pub fn path(&mut self, id: u64) -> String {
        if let Some(p) = self.by_id.get(&id) {
            return p.clone();
        }
        if self.last_refresh.is_none_or(|t| t.elapsed() > Duration::from_secs(1)) {
            self.refresh();
            if let Some(p) = self.by_id.get(&id) {
                return p.clone();
            }
        }
        format!("#{id}")
    }

    pub fn id_of(&self, path: &str) -> Result<u64> {
        let full = if path == "/" { self.root.clone() } else { self.root.join(path.trim_start_matches('/')) };
        Ok(std::fs::metadata(&full).with_context(|| format!("cgroup {}", full.display()))?.ino())
    }
}
