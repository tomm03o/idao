//! `sentinel` — Sentinel Core host agent and tooling.

mod abi;
mod cgroups;
mod control;
mod cred_broker;
mod events;
mod exec_allow;
mod kernel;
mod record;
mod run;
mod score;
mod secrets;
mod sig;
mod telemetry;

#[allow(clippy::all, dead_code, non_camel_case_types, non_snake_case, unused_imports)]
mod skel {
    include!(concat!(env!("OUT_DIR"), "/sentinel.skel.rs"));
}

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use sentinel_core::keys::{PublicKey, SecretKey};
use sentinel_core::policy::{format_addr, Policy};
use sentinel_core::pool::{GoldenPool, PoolBuildParams, SignedPool};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Parser)]
#[command(name = "sentinel", version, about = "Sentinel Core: BPF-LSM host defense with provenance taint and anytime-valid detection")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Load the BPF programs and run the agent (root, BPF LSM required)
    Run {
        #[arg(long, default_value = "/etc/sentinel/policy.toml")]
        policy: PathBuf,
    },
    /// Validate a policy file and print what it compiles to
    Check {
        #[arg(long, default_value = "/etc/sentinel/policy.toml")]
        policy: PathBuf,
    },
    /// Record per-cgroup egress for a Golden Pool (accounting programs only)
    Record {
        #[arg(long, default_value_t = 250)]
        tick_ms: u64,
        #[arg(long)]
        duration_secs: u64,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "")]
        cgroup_root: String,
    },
    /// Generate a hybrid Ed25519 + ML-DSA-65 signing key
    Keygen {
        #[arg(long)]
        secret: PathBuf,
        #[arg(long)]
        public: PathBuf,
    },
    /// Golden Pool operations
    Pool {
        #[command(subcommand)]
        cmd: PoolCmd,
    },
    /// Query the running agent
    Status,
    /// Show the kernel taint of a process
    Taint { pid: u32 },
    /// Stop the running agent (requires the shutdown token)
    Stop {
        #[arg(long)]
        token: String,
    },
    /// Host-bound credentials (DPoP proofs from a TPM or Sentinel-guarded key)
    Cred {
        #[command(subcommand)]
        cmd: CredCmd,
    },
    /// Entity-level calibration of the per-entity e-process thresholds
    Entity {
        #[command(subcommand)]
        cmd: EntityCmd,
    },
    /// Forward score lines from stdin to the per-entity e-process
    /// (one JSON object per line: {"entity":..,"p":..,"tgid":..} or {"entity":..,"end":true})
    Score,
    /// Lift a cgroup quarantine (requires the shutdown token)
    Release {
        #[arg(long)]
        cgroup: String,
        #[arg(long)]
        token: String,
    },
}

#[derive(Subcommand)]
enum CredCmd {
    /// Print the broker key's public JWK and RFC 7638 thumbprint (cnf.jkt)
    Pubkey {
        #[arg(long, default_value = "/etc/sentinel/policy.toml")]
        policy: PathBuf,
    },
    /// Sign one proof directly with the configured backend (no agent needed):
    /// checks that the TPM or key works before turning the broker on
    Selftest {
        #[arg(long, default_value = "/etc/sentinel/policy.toml")]
        policy: PathBuf,
        #[arg(long, default_value = "https://selftest.invalid/")]
        htu: String,
    },
    /// Ask the running agent for a DPoP proof (prints the proof JWT)
    Proof {
        #[arg(long)]
        htm: String,
        #[arg(long)]
        htu: String,
        /// access token the proof travels with (sets the ath claim)
        #[arg(long)]
        access_token: Option<String>,
        #[arg(long)]
        nonce: Option<String>,
        /// keep the connection open this long before sending the request
        /// (exercises the broker's check-at-request-time in tests)
        #[arg(long, default_value_t = 0)]
        hold_ms: u64,
    },
    /// Verify a DPoP proof as a resource server would (exit 0 = valid)
    Verify {
        #[arg(long)]
        jwt: String,
        #[arg(long)]
        htm: String,
        #[arg(long)]
        url: String,
        /// thumbprint the access token is bound to (cnf.jkt)
        #[arg(long)]
        jkt: String,
        #[arg(long)]
        access_token: Option<String>,
        #[arg(long, default_value_t = 60)]
        max_age: u64,
    },
}

#[derive(Subcommand)]
enum EntityCmd {
    /// Build and sign entity-level thresholds from benign sessions of a window
    /// the operator attests clean. Input: the agent's own log (`entity_end`
    /// records) and/or score streams replayed offline (same NDJSON as
    /// `sentinel score`). Only ended entities count.
    Calibrate {
        #[arg(long, default_value = "/etc/sentinel/policy.toml")]
        policy: PathBuf,
        /// agent log(s) (JSON lines) with entity_end records
        #[arg(long)]
        log: Vec<PathBuf>,
        /// score stream(s) to replay through the e-process
        #[arg(long)]
        scores: Vec<PathBuf>,
        #[arg(long)]
        secret: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// operator's note stored in the signed payload (host, window)
        #[arg(long, default_value = "")]
        note: String,
    },
    /// Verify a signed entity calibration and print its thresholds
    Verify {
        #[arg(long)]
        calibration: PathBuf,
        #[arg(long)]
        pubkey: PathBuf,
    },
}

#[derive(Subcommand)]
enum PoolCmd {
    /// Build and sign a pool from a recording
    Build {
        #[arg(long)]
        recording: PathBuf,
        #[arg(long)]
        secret: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 20)]
        block: usize,
        #[arg(long, default_value_t = 0.3)]
        fit_fraction: f64,
        #[arg(long, default_value_t = 0.01)]
        delta: f64,
        #[arg(long, default_value_t = 0.99)]
        kirchhoff_q: f64,
        #[arg(long, default_value_t = 0.999)]
        kirchhoff_eta: f64,
        #[arg(long, default_value_t = 1.5)]
        kirchhoff_margin: f64,
        #[arg(long, default_value_t = 65536.0)]
        kirchhoff_floor_bytes: f64,
    },
    /// Verify a pool signature and print a summary
    Verify {
        #[arg(long)]
        pool: PathBuf,
        #[arg(long)]
        pubkey: PathBuf,
    },
}

/// See `sentinel-sim gate`, calibration_size_sweep.
const RECOMMENDED_CAL_BLOCKS: usize = 2_000;

fn getrandom_jti(b: &mut [u8; 16]) -> Result<()> {
    // SAFETY: getrandom(2) into a valid 16-byte buffer.
    let n = unsafe { libc::getrandom(b.as_mut_ptr() as *mut libc::c_void, 16, 0) };
    if n != 16 {
        bail!("getrandom: {}", std::io::Error::last_os_error());
    }
    Ok(())
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("sentinel: {e:#}");
        std::process::exit(1);
    }
}

fn print(v: &serde_json::Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap());
}

fn ctl(req: serde_json::Value) -> Result<()> {
    let r = control::client(Path::new(run::CONTROL_SOCKET), req)?;
    print(&r);
    if r.get("ok").and_then(|v| v.as_bool()) == Some(false) {
        bail!("agent refused the request");
    }
    Ok(())
}

fn real_main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Run { policy } => {
            let p = Policy::load(&policy)?;
            run::run(&p, &policy)
        }
        Cmd::Check { policy } => {
            let p = Policy::load(&policy)?;
            let allow: Vec<_> = p
                .compiled_allow()?
                .iter()
                .map(|a| json!({"addr": format_addr(&a.addr), "prefixlen": a.prefixlen, "ports": a.ports}))
                .collect();
            print(&json!({
                "ok": true,
                "enforce_mask": format!("{:#x}", p.enforce_mask()?),
                "badges": p.badges.len(),
                "allow": allow,
                "secrets": p.secrets.paths,
                "detector": if p.detector.pool.is_empty() { "disabled" } else { "enabled" },
            }));
            Ok(())
        }
        Cmd::Record { tick_ms, duration_secs, out, cgroup_root } => {
            let r = record::record(&cgroup_root, tick_ms, Duration::from_secs(duration_secs), &out)?;
            print(&json!({"ok": true, "out": out, "ticks": r.ticks, "cgroups": r.series.len()}));
            Ok(())
        }
        Cmd::Keygen { secret, public } => {
            let sk = SecretKey::generate()?;
            sk.save(&secret)?;
            let pk = sk.public();
            pk.save(&public)?;
            print(&json!({"ok": true, "key_id": pk.key_id()?, "secret": secret, "public": public}));
            Ok(())
        }
        Cmd::Pool { cmd } => match cmd {
            PoolCmd::Build {
                recording,
                secret,
                out,
                block,
                fit_fraction,
                delta,
                kirchhoff_q,
                kirchhoff_eta,
                kirchhoff_margin,
                kirchhoff_floor_bytes,
            } => {
                let rec: record::Recording = serde_json::from_str(
                    &std::fs::read_to_string(&recording).with_context(|| format!("reading {}", recording.display()))?,
                )?;
                let params = PoolBuildParams {
                    block,
                    fit_fraction,
                    delta,
                    kirchhoff_q,
                    kirchhoff_eta,
                    kirchhoff_margin,
                    kirchhoff_floor_bytes,
                };
                let (pool, skipped) = GoldenPool::build(&rec.host, rec.started_unix, rec.tick_ms, &rec.series, &params)?;
                if pool.cgroups.is_empty() {
                    bail!("no cgroup had enough data; skipped: {}", serde_json::to_string(&skipped)?);
                }
                // Measured by `sentinel-sim gate` (calibration_size_sweep): below
                // ~2000 calibration blocks the DKW correction makes the e-detectors
                // so conservative that slow exfiltration is detected several times
                // later. The pool is still valid; the operator should know.
                let warnings: Vec<String> = pool
                    .cgroups
                    .iter()
                    .filter(|c| c.cal_scores.len() < RECOMMENDED_CAL_BLOCKS)
                    .map(|c| format!(
                        "{}: {} calibration blocks (< {RECOMMENDED_CAL_BLOCKS}): false-alarm guarantee holds but \
                         slow-exfiltration detection is markedly slower; record longer",
                        c.cgroup, c.cal_scores.len()))
                    .collect();
                let sk = SecretKey::load(&secret)?;
                let signed = pool.sign(&sk)?;
                signed.save(&out)?;
                print(&json!({
                    "ok": true, "out": out, "key_id": signed.signature.key_id,
                    "cgroups": pool.cgroups.iter().map(|c| json!({
                        "cgroup": c.cgroup, "calibration_blocks": c.cal_scores.len(),
                        "kirchhoff_w_bytes_per_tick": c.kirchhoff.w, "kirchhoff_e_max": c.kirchhoff.e_max,
                        "phi": c.model.phi})).collect::<Vec<_>>(),
                    "skipped": skipped,
                    "warnings": warnings,
                }));
                Ok(())
            }
            PoolCmd::Verify { pool, pubkey } => {
                let pk = PublicKey::load(&pubkey)?;
                let p = SignedPool::load(&pool)?.verify(&pk)?;
                print(&json!({"ok": true, "host": p.host, "tick_ms": p.tick_ms, "cgroups": p.cgroups.iter().map(|c| &c.cgroup).collect::<Vec<_>>()}));
                Ok(())
            }
        },
        Cmd::Status => ctl(json!({"cmd": "status"})),
        Cmd::Cred { cmd } => match cmd {
            CredCmd::Pubkey { policy } => {
                let p = sentinel_core::policy::Policy::load(&policy)?;
                if !p.cred.enabled {
                    bail!("[cred] is not enabled in {}", policy.display());
                }
                let s = cred_broker::open_signer(&p.cred)?;
                let mut v = cred_broker::public_info(s.as_ref())?;
                v["backend"] = json!(p.cred.backend);
                print(&v);
                Ok(())
            }
            CredCmd::Selftest { policy, htu } => {
                let p = sentinel_core::policy::Policy::load(&policy)?;
                let s = cred_broker::open_signer(&p.cred)?;
                let req = sentinel_core::cred::ProofRequest { htm: "GET".into(), htu: htu.clone(), ath: None, nonce: None };
                let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
                let mut jti = [0u8; 16];
                getrandom_jti(&mut jti)?;
                let proof = sentinel_core::cred::make_proof(s.as_ref(), &req, now, &jti)?;
                let info = cred_broker::public_info(s.as_ref())?;
                let mut rc = sentinel_core::cred::ReplayCache::new(4);
                let chk = sentinel_core::cred::ProofCheck {
                    htm: "GET",
                    url: &htu,
                    now,
                    max_age: 60,
                    skew: 5,
                    expected_jkt: info["jkt"].as_str(),
                    access_token: None,
                    nonce: None,
                };
                sentinel_core::cred::verify_proof(&proof, &chk, &mut rc)?;
                print(&json!({"ok": true, "backend": p.cred.backend, "jkt": info["jkt"], "jwk": info["jwk"], "dpop": proof}));
                Ok(())
            }
            CredCmd::Verify { jwt, htm, url, jkt, access_token, max_age } => {
                let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
                let chk = sentinel_core::cred::ProofCheck {
                    htm: &htm,
                    url: &url,
                    now,
                    max_age,
                    skew: 5,
                    expected_jkt: Some(&jkt),
                    access_token: access_token.as_deref(),
                    nonce: None,
                };
                let v = sentinel_core::cred::verify_proof(&jwt, &chk, &mut sentinel_core::cred::ReplayCache::new(4))?;
                print(&json!({"ok": true, "jkt": v.jkt, "jti": v.jti, "iat": v.iat}));
                Ok(())
            }
            CredCmd::Proof { htm, htu, access_token, nonce, hold_ms } => {
                let req = sentinel_core::cred::ProofRequest {
                    htm,
                    htu,
                    ath: access_token.as_deref().map(sentinel_core::cred::ath),
                    nonce,
                };
                req.validate()?;
                let v = cred_broker::request_proof(&req, std::time::Duration::from_millis(hold_ms))?;
                println!("{}", v["dpop"].as_str().unwrap_or_default());
                Ok(())
            }
        },
        Cmd::Entity { cmd } => match cmd {
            EntityCmd::Calibrate { policy, log, scores, secret, out, note } => {
                use sentinel_core::detector::entity::{EntityCalibration, EntityMonitor, EntityParams};
                use std::io::BufRead;
                let policy = Policy::load(&policy)?;
                let params = policy.entity.params.clone();
                if log.is_empty() && scores.is_empty() {
                    bail!("give at least one --log or --scores");
                }
                let mut sups = Vec::new();
                let (mut from_log, mut from_replay, mut unended) = (0usize, 0usize, 0usize);
                for path in &log {
                    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
                    for (i, line) in std::io::BufReader::new(f).lines().enumerate() {
                        let line = line?;
                        let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
                        if v["type"] != "entity_end" {
                            continue;
                        }
                        let x = v["sup_log_e"]
                            .as_f64()
                            .with_context(|| format!("{}:{}: entity_end without sup_log_e", path.display(), i + 1))?;
                        sups.push(x);
                        from_log += 1;
                    }
                }
                for path in &scores {
                    // unbounded table: a replay must not evict
                    let mut m = EntityMonitor::new(EntityParams { max_entities: usize::MAX, ..params.clone() });
                    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
                    for (i, line) in std::io::BufReader::new(f).lines().enumerate() {
                        let line = line?;
                        if line.trim().is_empty() {
                            continue;
                        }
                        match score::parse_line(&line) {
                            score::Input::Score { entity, p, .. } => {
                                m.observe(&entity, p);
                            }
                            score::Input::End { entity } => {
                                if let Some(e) = m.end(&entity) {
                                    sups.push(e.sup_log_e);
                                    from_replay += 1;
                                }
                            }
                            score::Input::Bad(msg) => bail!("{}:{}: {msg}", path.display(), i + 1),
                        }
                    }
                    unended += m.len();
                }
                let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
                let cal = EntityCalibration::from_sups(&params, &sups, created, note)?;
                let sk = SecretKey::load(&secret)?;
                cal.sign(&sk)?.save(&out)?;
                if !cal.alarm_calibrated {
                    eprintln!(
                        "warning: {} benign entities cannot certify alpha = {} (needs {}): the alarm level stays on the \
                         Ville threshold and the gate will not revoke on it",
                        cal.n, params.alpha, cal.n_needed_for_alarm
                    );
                }
                print(&json!({"ok": true, "out": out, "n": cal.n, "from_log": from_log, "from_replay": from_replay,
                              "unended_ignored": unended,
                              "ln_divert": cal.log_divert, "divert_calibrated": cal.divert_calibrated,
                              "ln_alarm": cal.log_alarm, "alarm_calibrated": cal.alarm_calibrated,
                              "q_divert": cal.q_divert, "q_alarm": cal.q_alarm}));
                Ok(())
            }
            EntityCmd::Verify { calibration, pubkey } => {
                use sentinel_core::detector::entity::SignedEntityCalibration;
                let pk = PublicKey::load(&pubkey)?;
                let cal = SignedEntityCalibration::load(&calibration)?.verify(&pk)?;
                print(&json!({"ok": true, "n": cal.n, "ln_divert": cal.log_divert, "divert_calibrated": cal.divert_calibrated,
                              "ln_alarm": cal.log_alarm, "alarm_calibrated": cal.alarm_calibrated,
                              "n_needed_for_alarm": cal.n_needed_for_alarm, "params": cal.params,
                              "created_unix": cal.created_unix, "note": cal.note}));
                Ok(())
            }
        },
        Cmd::Score => {
            use std::io::{BufRead, Write};
            let mut s = std::os::unix::net::UnixStream::connect(score::SCORE_SOCKET)
                .with_context(|| format!("connecting {} (is [entity] enabled?)", score::SCORE_SOCKET))?;
            let mut n = 0u64;
            for line in std::io::stdin().lock().lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                if let score::Input::Bad(m) = score::parse_line(&line) {
                    bail!("line {}: {m}", n + 1);
                }
                s.write_all(line.trim().as_bytes())?;
                s.write_all(b"\n")?;
                n += 1;
            }
            s.flush()?;
            print(&json!({"ok": true, "lines": n}));
            Ok(())
        }
        Cmd::Taint { pid } => ctl(json!({"cmd": "taint", "pid": pid})),
        Cmd::Stop { token } => ctl(json!({"cmd": "stop", "token": token})),
        Cmd::Release { cgroup, token } => ctl(json!({"cmd": "release", "cgroup": cgroup, "token": token})),
    }
}
