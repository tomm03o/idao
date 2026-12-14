//! Calibration recording: per-cgroup egress bytes per tick, written as JSON.
//! Only the accounting programs are loaded, so this also works on kernels
//! without BPF LSM. The output is unsigned raw material: `sentinel pool build`
//! turns it into a signed Golden Pool after the operator has attested that the
//! recording window was clean.

use crate::cgroups::{detect_root, CgroupMap};
use crate::kernel::{Kernel, LoadMode};
use crate::sig;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Serialize, Deserialize)]
pub struct Recording {
    pub host: String,
    pub started_unix: u64,
    pub tick_ms: u64,
    pub ticks: usize,
    /// cgroup path -> bytes per tick
    pub series: BTreeMap<String, Vec<f64>>,
}

pub fn hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname").map(|s| s.trim().to_string()).unwrap_or_default()
}

pub fn record(cgroup_root: &str, tick_ms: u64, duration: Duration, out: &Path) -> Result<Recording> {
    let root = detect_root(cgroup_root)?;
    let mut k = Kernel::load(LoadMode::AccountingOnly)?;
    k.configure(0, std::process::id(), true)?;
    k.attach(&root)?;
    let mut cg = CgroupMap::new(root);
    cg.refresh();
    sig::install();

    let started_unix = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let tick = Duration::from_millis(tick_ms);
    let end = Instant::now() + duration;
    let mut next = Instant::now() + tick;
    let mut last: HashMap<u64, u64> = k.cg_stats()?.into_iter().map(|(id, s)| (id, s.tx_bytes)).collect();
    let mut series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut ticks = 0usize;
    while Instant::now() < end && !sig::should_stop() {
        std::thread::sleep(next.saturating_duration_since(Instant::now()));
        next += tick;
        let stats = k.cg_stats()?;
        let mut this: HashMap<String, f64> = HashMap::new();
        for (id, s) in &stats {
            let prev = last.insert(*id, s.tx_bytes).unwrap_or(0);
            *this.entry(cg.path(*id)).or_default() += s.tx_bytes.saturating_sub(prev) as f64;
        }
        for (p, b) in this {
            // a cgroup first seen now gets zeros for the ticks it did not exist
            series.entry(p).or_insert_with(|| vec![0.0; ticks]).push(b);
        }
        ticks += 1;
        for v in series.values_mut() {
            v.resize(ticks, 0.0);
        }
    }
    let rec = Recording { host: hostname(), started_unix, tick_ms, ticks, series };
    std::fs::write(out, serde_json::to_string(&rec)?).with_context(|| format!("writing {}", out.display()))?;
    Ok(rec)
}
