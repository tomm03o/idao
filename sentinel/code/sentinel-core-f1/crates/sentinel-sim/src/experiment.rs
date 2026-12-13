//! Monte Carlo experiments on the PRODUCTION detector code: every run builds a
//! Golden Pool with `GoldenPool::build` and feeds `CgroupTracker::tick`, the
//! same functions the agent uses.
//!
//! What is checked (gate G2):
//! * Shiryaev–Roberts: ARL to false alarm >= gamma blocks, for all but a
//!   fraction ~delta of calibration draws (the calibration-conditional claim).
//! * PFA e-process: P(any false alarm) <= alpha + delta, unconditionally.
//!
//! Kirchhoff is deterministic and makes no statistical claim; its null alarm
//! rate is only reported.

use crate::process::{Attack, NullProcess};
use anyhow::{Context, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use sentinel_core::detector::tracker::{AlarmKind, CgroupTracker, DetectorParams, UniformSource};
use sentinel_core::pool::{GoldenPool, PoolBuildParams};
use serde::Serialize;
use std::collections::BTreeMap;

/// ChaCha-backed tie-breaker. Deterministic for reproducibility; the agent
/// uses the OS CSPRNG instead (see `OsUniform`).
pub struct SimUniform(pub ChaCha20Rng);

impl UniformSource for SimUniform {
    fn next_u01(&mut self) -> f64 {
        (self.0.gen::<u64>() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Setup {
    pub null: NullProcess,
    pub pool: PoolBuildParams,
    pub detector: DetectorParams,
    /// calibration blocks per pool (after the fit split)
    pub cal_blocks: usize,
    pub seed: u64,
    pub threads: usize,
}

pub struct Calibrated {
    pub tracker: CgroupTracker,
    /// largest calibration tick: the "naive max threshold" baseline
    pub max_tick: f64,
}

impl Setup {
    /// Total ticks so that the build leaves exactly `cal_blocks` calibration blocks.
    fn record_ticks(&self) -> usize {
        let f = self.pool.fit_fraction;
        let cal_of = |blocks: usize| blocks - ((blocks as f64) * f).round() as usize;
        let mut blocks = ((self.cal_blocks as f64) / (1.0 - f)).ceil() as usize;
        while cal_of(blocks) > self.cal_blocks {
            blocks -= 1;
        }
        while cal_of(blocks) < self.cal_blocks {
            blocks += 1;
        }
        blocks * self.pool.block
    }

    pub fn calibrate(&self, rng: &mut ChaCha20Rng) -> Result<Calibrated> {
        let n = self.record_ticks();
        let mut s = self.null.stream(rng);
        let ticks: Vec<f64> = (0..n).map(|_| s.next(rng)).collect();
        let max_tick = ticks.iter().copied().fold(0.0, f64::max);
        let mut series = BTreeMap::new();
        series.insert("/sim".to_string(), ticks);
        let (pool, skipped) = GoldenPool::build("sim", 0, 1, &series, &self.pool)?;
        anyhow::ensure!(skipped.is_empty(), "pool build skipped the cgroup: {skipped:?}");
        let mut t = pool.trackers(&self.detector)?;
        let tracker = t.remove("/sim").context("tracker missing")?;
        anyhow::ensure!(
            tracker.calibration().len() == self.cal_blocks,
            "expected {} calibration blocks, got {}",
            self.cal_blocks,
            tracker.calibration().len()
        );
        Ok(Calibrated { tracker, max_tick })
    }

    /// Run `jobs` independent jobs on `threads` OS threads; job i gets its own
    /// ChaCha stream derived from (seed, salt, i), so results do not depend on
    /// scheduling.
    fn par_map<T: Send>(
        &self,
        jobs: usize,
        salt: u64,
        f: impl Fn(usize, &mut ChaCha20Rng) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let threads = self.threads.max(1).min(jobs.max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut out: Vec<Option<Result<T>>> = (0..jobs).map(|_| None).collect();
        let slots = std::sync::Mutex::new(&mut out);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= jobs {
                        break;
                    }
                    let mut rng = ChaCha20Rng::seed_from_u64(self.seed);
                    rng.set_stream(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i as u64);
                    let r = f(i, &mut rng);
                    slots.lock().unwrap()[i] = Some(r);
                });
            }
        });
        out.into_iter().map(|r| r.expect("every job ran")).collect()
    }
}

/// Wilson score interval for a binomial proportion, z = 3 (~99.7%).
pub fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let n = n as f64;
    let p = k as f64 / n;
    let d = 1.0 + z * z / n;
    let c = (p + z * z / (2.0 * n)) / d;
    let h = z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt()) / d;
    ((c - h).max(0.0), (c + h).min(1.0))
}

#[derive(Debug, Serialize)]
pub struct CalibrationNull {
    /// mean of min(T_SR, horizon) over streams: a LOWER bound on the ARL
    pub arl_sr_lower: f64,
    pub arl_sr_se: f64,
    pub censored: usize,
    pub pfa_alarms: usize,
    pub kirchhoff_alarms: usize,
    pub naive_max_alarms: usize,
    /// ARL lower bound + 3 SE still below gamma
    pub sr_violation: bool,
}

#[derive(Debug, Serialize)]
pub struct NullReport {
    pub calibrations: usize,
    pub streams_per_calibration: usize,
    pub horizon_blocks: u64,
    pub gamma: f64,
    pub alpha: f64,
    pub delta: f64,
    pub sr_violations: usize,
    pub sr_violation_budget: f64,
    pub sr_arl_lower_median: f64,
    pub pfa_rate: f64,
    pub pfa_rate_ci: (f64, f64),
    pub pfa_bound: f64,
    pub kirchhoff_false_alarms_per_million_ticks: f64,
    pub naive_max_false_alarms_per_million_ticks: f64,
    pub pass_sr: bool,
    pub pass_pfa: bool,
    pub per_calibration: Vec<CalibrationNull>,
}

pub fn null_experiment(s: &Setup, calibrations: usize, streams: usize, horizon_blocks: u64) -> Result<NullReport> {
    let b = s.pool.block as u64;
    let gamma = s.detector.sr_gamma;
    let per = s.par_map(calibrations, 1, |_, rng| {
        let cal = s.calibrate(rng)?;
        let mut t_sr = Vec::with_capacity(streams);
        let (mut censored, mut pfa, mut kir, mut naive) = (0, 0, 0, 0);
        for _ in 0..streams {
            let mut tr = cal.tracker.clone();
            let mut u = SimUniform(ChaCha20Rng::from_rng(&mut *rng)?);
            let mut st = s.null.stream(rng);
            let mut first_sr = None;
            let (mut saw_pfa, mut saw_k, mut saw_naive) = (false, false, false);
            // PFA is "ever within the horizon", so every stream runs to the end
            for _ in 0..horizon_blocks * b {
                let x = st.next(rng);
                saw_naive |= x > cal.max_tick;
                for a in tr.tick(x, &mut u).alarms {
                    match a.kind {
                        AlarmKind::ShiryaevRoberts if first_sr.is_none() => first_sr = Some(a.blocks),
                        AlarmKind::Pfa => saw_pfa = true,
                        AlarmKind::Kirchhoff => saw_k = true,
                        _ => {}
                    }
                }
            }
            match first_sr {
                Some(t) => t_sr.push(t as f64),
                None => {
                    censored += 1;
                    t_sr.push(horizon_blocks as f64);
                }
            }
            pfa += saw_pfa as usize;
            kir += saw_k as usize;
            naive += saw_naive as usize;
        }
        let n = t_sr.len() as f64;
        let m = t_sr.iter().sum::<f64>() / n;
        let se = (t_sr.iter().map(|t| (t - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt() / n.sqrt();
        Ok(CalibrationNull {
            arl_sr_lower: m,
            arl_sr_se: se,
            censored,
            pfa_alarms: pfa,
            kirchhoff_alarms: kir,
            naive_max_alarms: naive,
            sr_violation: m + 3.0 * se < gamma,
        })
    })?;
    let total_streams = (calibrations * streams) as u64;
    let pfa_k: u64 = per.iter().map(|c| c.pfa_alarms as u64).sum();
    let ticks_total = total_streams as f64 * (horizon_blocks * b) as f64;
    let viol = per.iter().filter(|c| c.sr_violation).count();
    let delta = s.detector.delta;
    let budget = calibrations as f64 * delta + 3.0 * (calibrations as f64 * delta * (1.0 - delta)).sqrt();
    let mut arls: Vec<f64> = per.iter().map(|c| c.arl_sr_lower).collect();
    arls.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pfa_ci = wilson(pfa_k, total_streams, 3.0);
    let pfa_bound = s.detector.pfa_alpha + delta;
    Ok(NullReport {
        calibrations,
        streams_per_calibration: streams,
        horizon_blocks,
        gamma,
        alpha: s.detector.pfa_alpha,
        delta,
        sr_violations: viol,
        sr_violation_budget: budget,
        sr_arl_lower_median: arls[arls.len() / 2],
        pfa_rate: pfa_k as f64 / total_streams as f64,
        pfa_rate_ci: pfa_ci,
        pfa_bound,
        // a stream counts at most one alarm per detector, so these are lower
        // bounds on the per-tick rate, reported per 10^6 ticks
        kirchhoff_false_alarms_per_million_ticks: per.iter().map(|c| c.kirchhoff_alarms).sum::<usize>() as f64
            / ticks_total
            * 1e6,
        naive_max_false_alarms_per_million_ticks: per.iter().map(|c| c.naive_max_alarms).sum::<usize>() as f64
            / ticks_total
            * 1e6,
        pass_sr: (viol as f64) <= budget,
        pass_pfa: pfa_ci.0 <= pfa_bound,
        per_calibration: per,
    })
}

#[derive(Debug, Serialize)]
pub struct DelayStats {
    pub detected: usize,
    pub runs: usize,
    /// ticks from attack start to first alarm, over detected runs
    pub median_ticks: Option<f64>,
    pub p90_ticks: Option<f64>,
}

fn delay_stats(v: &[Option<u64>]) -> DelayStats {
    let mut d: Vec<f64> = v.iter().flatten().map(|&x| x as f64).collect();
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| (!d.is_empty()).then(|| d[((d.len() - 1) as f64 * p).round() as usize]);
    DelayStats { detected: d.len(), runs: v.len(), median_ticks: q(0.5), p90_ticks: q(0.9) }
}

/// First alarm tick of (SR, PFA, Kirchhoff, naive max) and whether a
/// detector fired during the clean warm-up.
type RunOutcome = (Option<u64>, Option<u64>, Option<u64>, Option<u64>, bool);

#[derive(Debug, Serialize)]
pub struct PowerReport {
    pub attack: Attack,
    pub label: String,
    pub extra_bytes_per_tick_at_median: f64,
    pub warmup_ticks: u64,
    pub max_ticks: u64,
    pub any: DelayStats,
    pub shiryaev_roberts: DelayStats,
    pub pfa: DelayStats,
    pub kirchhoff: DelayStats,
    pub naive_max: DelayStats,
    /// runs where some detector alarmed during the clean warm-up
    pub warmup_false_alarms: usize,
}

pub fn power_experiment(s: &Setup, attack: Attack, runs: usize, warmup_ticks: u64, max_ticks: u64) -> Result<PowerReport> {
    let med = s.null.median_bytes();
    let res = s.par_map(runs, 2 + attack.label().len() as u64, |_, rng| {
        let cal = s.calibrate(rng)?;
        let mut tr = cal.tracker.clone();
        let mut u = SimUniform(ChaCha20Rng::from_rng(&mut *rng)?);
        let mut st = s.null.stream(rng);
        let mut warm_fa = false;
        for _ in 0..warmup_ticks {
            let x = st.next(rng);
            warm_fa |= !tr.tick(x, &mut u).alarms.is_empty();
        }
        // align the attack with a block boundary is NOT done on purpose:
        // the attacker does not know the agent's block phase
        let (mut sr, mut pfa, mut kir, mut naive) = (None, None, None, None);
        for t in 0..max_ticks {
            let x = attack.apply(t, st.next(rng), med);
            if naive.is_none() && x > cal.max_tick {
                naive = Some(t);
            }
            for a in tr.tick(x, &mut u).alarms {
                let slot = match a.kind {
                    AlarmKind::ShiryaevRoberts => &mut sr,
                    AlarmKind::Pfa => &mut pfa,
                    AlarmKind::Kirchhoff => &mut kir,
                };
                slot.get_or_insert(t);
            }
            if sr.is_some() && pfa.is_some() && kir.is_some() && naive.is_some() {
                break;
            }
        }
        Ok::<RunOutcome, anyhow::Error>((sr, pfa, kir, naive, warm_fa))
    })?;
    let col = |f: fn(&RunOutcome) -> Option<u64>| {
        delay_stats(&res.iter().map(f).collect::<Vec<_>>())
    };
    let any: Vec<Option<u64>> = res.iter().map(|r| [r.0, r.1, r.2].into_iter().flatten().min()).collect();
    Ok(PowerReport {
        attack,
        label: attack.label(),
        extra_bytes_per_tick_at_median: attack.apply(0, med, med) - med,
        warmup_ticks,
        max_ticks,
        any: delay_stats(&any),
        shiryaev_roberts: col(|r| r.0),
        pfa: col(|r| r.1),
        kirchhoff: col(|r| r.2),
        naive_max: col(|r| r.3),
        warmup_false_alarms: res.iter().filter(|r| r.4).count(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process::Tail;

    fn setup(gamma: f64, alpha: f64) -> Setup {
        Setup {
            null: NullProcess { mu: 7.6, sigma: 0.5, phi: 0.3, tail: Tail::Gaussian },
            pool: PoolBuildParams { block: 10, ..PoolBuildParams::default() },
            detector: DetectorParams { sr_gamma: gamma, pfa_alpha: alpha, ..DetectorParams::default() },
            cal_blocks: 300,
            seed: 42,
            threads: 4,
        }
    }

    #[test]
    fn record_ticks_gives_exact_calibration_size() {
        for cal in [100, 137, 300, 1000] {
            let mut s = setup(100.0, 0.05);
            s.cal_blocks = cal;
            let mut rng = ChaCha20Rng::seed_from_u64(1);
            assert_eq!(s.calibrate(&mut rng).unwrap().tracker.calibration().len(), cal);
        }
    }

    #[test]
    fn wilson_brackets_the_estimate() {
        let (lo, hi) = wilson(5, 100, 3.0);
        assert!(lo < 0.05 && 0.05 < hi);
        assert_eq!(wilson(0, 0, 3.0), (0.0, 1.0));
    }

    #[test]
    fn results_do_not_depend_on_thread_count() {
        let mut a = setup(50.0, 0.05);
        let mut b = setup(50.0, 0.05);
        a.threads = 1;
        b.threads = 4;
        let ra = null_experiment(&a, 4, 5, 100).unwrap();
        let rb = null_experiment(&b, 4, 5, 100).unwrap();
        assert_eq!(ra.pfa_rate, rb.pfa_rate);
        assert_eq!(ra.sr_arl_lower_median, rb.sr_arl_lower_median);
    }

    /// Small-scale version of gate G2 (the full one is `sentinel-sim gate`).
    #[test]
    fn small_null_respects_guarantees() {
        let s = setup(100.0, 0.05);
        let r = null_experiment(&s, 16, 40, 600).unwrap();
        assert!(r.pass_sr, "SR violations {} > budget {}", r.sr_violations, r.sr_violation_budget);
        assert!(r.pass_pfa, "PFA rate {:?} vs bound {}", r.pfa_rate_ci, r.pfa_bound);
    }

    #[test]
    fn bulk_burst_is_caught_fast() {
        let s = setup(1000.0, 1e-3);
        let r = power_experiment(&s, Attack::Burst { k: 200.0, ticks: 20 }, 16, 200, 400).unwrap();
        assert_eq!(r.any.detected, r.any.runs);
        assert!(r.any.median_ticks.unwrap() <= 20.0);
    }
}
