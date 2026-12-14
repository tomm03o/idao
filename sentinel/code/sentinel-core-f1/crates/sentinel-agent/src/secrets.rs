//! SECRET labelling and pinning of tainted inodes.
//!
//! Inode storage lives as long as the in-memory inode. An inode that nobody
//! holds open can be evicted from the inode cache and would silently lose its
//! label. The agent therefore keeps one descriptor per labelled inode open for
//! its whole lifetime (secrets) or up to a bound (derived files).

use crate::kernel::Kernel;
use anyhow::{bail, Context, Result};
use sentinel_core::taint::T_SECRET_READ;
use std::collections::HashSet;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

pub struct Pins {
    files: Vec<File>,
    seen: HashSet<(u64, u64)>,
    max_derived: usize,
    derived: usize,
}

impl Pins {
    pub fn new(max_derived: usize) -> Self {
        Self { files: Vec::new(), seen: HashSet::new(), max_derived, derived: 0 }
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }
}

fn open_nofollow(p: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(p)
}

/// Label every regular file under `paths` as SECRET. Returns labelled count.
pub fn label_secrets(k: &Kernel, pins: &mut Pins, paths: &[PathBuf], max_files: usize) -> Result<usize> {
    let mut n = 0usize;
    let mut stack: Vec<PathBuf> = paths.to_vec();
    while let Some(p) = stack.pop() {
        let md = std::fs::symlink_metadata(&p).with_context(|| format!("secret path {}", p.display()))?;
        if md.file_type().is_symlink() {
            bail!("secret path {} is a symlink: list the target explicitly", p.display());
        }
        if md.is_dir() {
            for e in std::fs::read_dir(&p)?.flatten() {
                stack.push(e.path());
            }
            continue;
        }
        if !md.is_file() {
            continue;
        }
        if n >= max_files {
            bail!("more than secrets.max_files = {max_files} secret files");
        }
        let f = open_nofollow(&p).with_context(|| format!("opening secret {}", p.display()))?;
        let key = (md.dev(), md.ino());
        if pins.seen.insert(key) {
            k.label_inode(f.as_raw_fd(), T_SECRET_READ)
                .with_context(|| format!("labelling {}", p.display()))?;
            pins.files.push(f);
            n += 1;
        }
    }
    Ok(n)
}

/// Best-effort pin of an inode that just became tainted: look for it among
/// the writer's open descriptors and re-open it. Only regular files matter;
/// pipes vanish with their last reader/writer anyway.
pub fn pin_derived(pins: &mut Pins, tgid: u32, kdev: u32, ino: u64) -> Option<PathBuf> {
    if pins.derived >= pins.max_derived {
        return None;
    }
    let dir = format!("/proc/{tgid}/fd");
    for e in std::fs::read_dir(&dir).ok()?.flatten() {
        let Ok(md) = std::fs::metadata(e.path()) else { continue };
        if !md.is_file() || md.ino() != ino || crate::abi::kernel_dev(md.dev()) != kdev {
            continue;
        }
        if !pins.seen.insert((md.dev(), md.ino())) {
            return None;
        }
        let target = std::fs::read_link(e.path()).ok();
        if let Ok(f) = File::open(e.path()) {
            pins.files.push(f);
            pins.derived += 1;
        }
        return target;
    }
    None
}
