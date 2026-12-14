//! sentinel-sim: Monte Carlo validation of the statistical layer.
//!
//!   sentinel-sim null  ...   false-alarm guarantees on one null process
//!   sentinel-sim power ...   detection delay for one attack
//!   sentinel-sim gate        the full G2 battery; exit status 1 if any
//!                            guarantee fails (writes a JSON report)

mod experiment;
mod process;

use anyhow::Result;
use clap::{Args, Parser, Subcommand, ValueEnum};
use experiment::{null_experiment, power_experiment, Setup};
use process::{Attack, NullProcess, Tail};
use sentinel_core::detector::tracker::DetectorParams;
use sentinel_core::pool::PoolBuildParams;
use serde_json::json;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "sentinel-sim", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum TailArg {
    Gaussian,
    T3,
    T5,
}

#[derive(Args, Clone)]
struct Common {
    /// mean of ln(bytes per tick)
    #[arg(long, default_value_t = 7.6)]
    mu: f64,
    /// stationary sd of ln(bytes per tick)
    #[arg(long, default_value_t = 0.5)]
    sigma: f64,
    /// lag-1 autocorrelation of ln(bytes per tick)
    #[arg(long, default_value_t = 0.5)]
    phi: f64,
    #[arg(long, value_enum, default_value_t = TailArg::Gaussian)]
    tail: TailArg,
    #[arg(long, default_value_t = 20)]
    block: usize,
    #[arg(long, default_value_t = 500)]
    cal_blocks: usize,
    #[arg(long, default_value_t = 10_000.0)]
    gamma: f64,
    #[arg(long, default_value_t = 1e-3)]
    alpha: f64,
    #[arg(long, default_value_t = 0.01)]
    delta: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// worker threads (default: all cores)
    #[arg(long)]
    threads: Option<usize>,
}

impl Common {
    fn setup(&self) -> Result<Setup> {
        let tail = match self.tail {
            TailArg::Gaussian => Tail::Gaussian,
            TailArg::T3 => Tail::StudentT { nu: 3.0 },
            TailArg::T5 => Tail::StudentT { nu: 5.0 },
        };
        let null = NullProcess { mu: self.mu, sigma: self.sigma, phi: self.phi, tail };
        null.validate()?;
        Ok(Setup {
            null,
            pool: PoolBuildParams { block: self.block, delta: self.delta, ..PoolBuildParams::default() },
            detector: DetectorParams {
                sr_gamma: self.gamma,
                pfa_alpha: self.alpha,
                delta: self.delta,
                ..DetectorParams::default()
            },
            cal_blocks: self.cal_blocks,
            seed: self.seed,
            threads: self.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get())),
        })
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// False-alarm behaviour under the null
    Null {
        #[command(flatten)]
        c: Common,
        #[arg(long, default_value_t = 20)]
        calibrations: usize,
        #[arg(long, default_value_t = 50)]
        streams: usize,
        /// stream length in blocks (SR censoring point); default 4*gamma
        #[arg(long)]
        horizon: Option<u64>,
    },
    /// Detection delay for one attack
    Power {
        #[command(flatten)]
        c: Common,
        #[arg(long, value_parser = parse_attack)]
        attack: Attack,
        #[arg(long, default_value_t = 200)]
        runs: usize,
        #[arg(long, default_value_t = 2_000)]
        warmup: u64,
        #[arg(long, default_value_t = 100_000)]
        max_ticks: u64,
    },
    /// Full G2 battery
    Gate {
        #[arg(long, default_value = "g2-report.json")]
        out: PathBuf,
        /// smaller battery (minutes instead of tens of minutes)
        #[arg(long)]
        quick: bool,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        threads: Option<usize>,
    },
}

/// burst:K:TICKS | step:FACTOR | drip:K
fn parse_attack(s: &str) -> Result<Attack, String> {
    let p: Vec<&str> = s.split(':').collect();
    let f = |i: usize| p.get(i).ok_or(format!("missing field in {s}"))?.parse::<f64>().map_err(|e| e.to_string());
    match p[0] {
        "burst" => Ok(Attack::Burst { k: f(1)?, ticks: f(2)? as u64 }),
        "step" => Ok(Attack::Step { factor: f(1)? }),
        "drip" => Ok(Attack::Drip { k: f(1)? }),
        _ => Err(format!("unknown attack {s}: use burst:K:TICKS, step:FACTOR or drip:K")),
    }
}

fn base_common(seed: u64, threads: Option<usize>) -> Common {
    Common {
        mu: 7.6,
        sigma: 0.5,
        phi: 0.5,
        tail: TailArg::Gaussian,
        block: 20,
        cal_blocks: 5_000,
        gamma: 10_000.0,
        alpha: 1e-3,
        delta: 0.01,
        seed,
        threads,
    }
}

fn gate(out: &PathBuf, quick: bool, seed: u64, threads: Option<usize>) -> Result<bool> {
    let base = base_common(seed, threads);
    // Null scenarios: the guarantees must hold for every one of them.
    // gamma/alpha are reduced so that violations are statistically visible
    // with a feasible number of streams; the proof does not depend on them.
    // A large calibration (small DKW epsilon) is used on purpose: with a
    // small one the corrected p-values are so conservative that the null
    // detectors essentially never fire, and a "pass" would be vacuous.
    let (gamma, alpha, cals, streams) = if quick { (200.0, 0.05, 40, 40) } else { (1_000.0, 0.02, 100, 60) };
    let null_cal_blocks = 20_000;
    let nulls: Vec<(&str, Common)> = vec![
        ("iid gaussian", Common { phi: 0.0, ..base.clone() }),
        ("ar1 phi=0.5", base.clone()),
        ("ar1 phi=0.8", Common { phi: 0.8, ..base.clone() }),
        ("heavy tail t3, phi=0.5", Common { tail: TailArg::T3, ..base.clone() }),
        ("low traffic mu=2 (many zero ticks)", Common { mu: 2.0, sigma: 1.0, ..base.clone() }),
    ];
    let mut ok = true;
    let mut null_reports = Vec::new();
    for (name, c) in nulls {
        let c = Common { gamma, alpha, cal_blocks: null_cal_blocks, seed: seed ^ name.len() as u64, ..c };
        let s = c.setup()?;
        let r = null_experiment(&s, cals, streams, 4 * gamma as u64)?;
        let alarms: usize = r.per_calibration.iter().map(|x| r.streams_per_calibration - x.censored).sum();
        // vacuity check: the SR detector must actually fire sometimes under the null
        let non_vacuous = alarms > 0;
        eprintln!(
            "null {name:<36} SR alarms {alarms}  SR viol {}/{} (budget {:.2})  PFA {:.4} ci [{:.4},{:.4}] bound {:.4}  -> {}",
            r.sr_violations,
            r.calibrations,
            r.sr_violation_budget,
            r.pfa_rate,
            r.pfa_rate_ci.0,
            r.pfa_rate_ci.1,
            r.pfa_bound,
            if r.pass_sr && r.pass_pfa && non_vacuous { "PASS" } else { "FAIL" }
        );
        ok &= r.pass_sr && r.pass_pfa && non_vacuous;
        null_reports.push(json!({"scenario": name, "sr_null_alarms": alarms, "non_vacuous": non_vacuous, "report": r}));
    }
    // Power at production thresholds.
    let runs = if quick { 40 } else { 200 };
    let attacks = [
        Attack::Burst { k: 100.0, ticks: 20 },
        Attack::Burst { k: 10.0, ticks: 20 },
        Attack::Step { factor: 2.0 },
        Attack::Step { factor: 1.3 },
        Attack::Drip { k: 0.5 },
        Attack::Drip { k: 0.1 },
    ];
    let s = base.setup()?;
    let mut power = Vec::new();
    for a in attacks {
        let r = power_experiment(&s, a, runs, 2_000, 200_000)?;
        eprintln!(
            "power {:<36} detected {}/{}  median {:?} ticks  (SR {:?}, PFA {:?}, Kirchhoff {:?}, naive max {:?})",
            r.label,
            r.any.detected,
            r.any.runs,
            r.any.median_ticks,
            r.shiryaev_roberts.median_ticks,
            r.pfa.median_ticks,
            r.kirchhoff.median_ticks,
            r.naive_max.median_ticks
        );
        power.push(r);
    }
    // Cost of a small calibration: same slow attacks, different pool sizes.
    let mut sweep = Vec::new();
    for n in [500usize, 2_000, 5_000, 20_000] {
        let s = Common { cal_blocks: n, ..base.clone() }.setup()?;
        for a in [Attack::Step { factor: 1.3 }, Attack::Drip { k: 0.1 }] {
            let r = power_experiment(&s, a, runs, 2_000, 200_000)?;
            eprintln!(
                "calibration {n:>6} blocks  {:<28} detected {}/{}  median {:?} ticks",
                r.label, r.any.detected, r.any.runs, r.any.median_ticks
            );
            sweep.push(json!({"cal_blocks": n, "report": r}));
        }
    }
    let report = json!({
        "gate": "G2",
        "pass": ok,
        "quick": quick,
        "seed": seed,
        "null_thresholds": {"gamma": gamma, "alpha": alpha},
        "null": null_reports,
        "power_thresholds": {"gamma": base.gamma, "alpha": base.alpha, "delta": base.delta},
        "power_process": s.null,
        "power": power,
        "calibration_size_sweep": sweep,
    });
    std::fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(ok)
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Null { c, calibrations, streams, horizon } => {
            let s = c.setup()?;
            let h = horizon.unwrap_or(4 * c.gamma as u64);
            let r = null_experiment(&s, calibrations, streams, h)?;
            println!("{}", serde_json::to_string_pretty(&json!({"setup": s, "report": r}))?);
            if !(r.pass_sr && r.pass_pfa) {
                std::process::exit(1);
            }
        }
        Cmd::Power { c, attack, runs, warmup, max_ticks } => {
            let s = c.setup()?;
            let r = power_experiment(&s, attack, runs, warmup, max_ticks)?;
            println!("{}", serde_json::to_string_pretty(&json!({"setup": s, "report": r}))?);
        }
        Cmd::Gate { out, quick, seed, threads } => {
            let ok = gate(&out, quick, seed, threads)?;
            eprintln!("G2 {} -> {}", if ok { "PASS" } else { "FAIL" }, out.display());
            if !ok {
                std::process::exit(1);
            }
        }
    }
    Ok(())
}
