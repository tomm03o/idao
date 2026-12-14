//! The agent main loop.

use crate::abi::{kernel_dev, SntEvent, EV_TAINT, R_INODE_TAINTED};
use crate::cgroups::{detect_root, CgroupMap};
use crate::control::{Control, Request};
use crate::events;
use crate::cred_broker::{self, Broker, CRED_SOCKET};
use crate::exec_allow::ExecAllow;
use crate::score::{self, Input, ScoreSocket, SCORE_SOCKET};
use crate::kernel::{bpf_lsm_active, Kernel, LoadMode};
use crate::secrets::{label_secrets, pin_derived, Pins};
use crate::sig;
use anyhow::{bail, Context, Result};
use libbpf_rs::RingBufferBuilder;
use crate::telemetry::Telemetry;
use sentinel_core::detector::entity::{EntityMonitor, SignedEntityCalibration};
use sentinel_core::detector::tracker::{CgroupTracker, OsUniform};
use sentinel_core::gate::{Action, FusionGate, GateState, Observation, Severity};
use sentinel_core::keys::PublicKey;
use sentinel_core::policy::Policy;
use sentinel_core::pool::SignedPool;
use sentinel_core::taint::{parse_badge_flags, B_REVOKED};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

pub const CONTROL_SOCKET: &str = "/run/sentinel/ctl";

struct Log {
    out: Box<dyn Write>,
}

impl Log {
    fn open(spec: &str) -> Result<Self> {
        let out: Box<dyn Write> = if spec == "-" {
            Box::new(std::io::stdout())
        } else {
            if let Some(d) = Path::new(spec).parent() {
                std::fs::create_dir_all(d)?;
            }
            Box::new(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(spec)
                    .with_context(|| format!("opening event log {spec}"))?,
            )
        };
        Ok(Self { out })
    }

    fn write(&mut self, v: &Value) {
        let _ = writeln!(self.out, "{v}");
        let _ = self.out.flush();
    }
}

fn now_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: valid pointer to a timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

struct Agent {
    k: Kernel,
    cg: CgroupMap,
    gate: FusionGate,
    trackers: BTreeMap<String, CgroupTracker>,
    last_tx: HashMap<u64, u64>,
    pins: Pins,
    log: Log,
    state_path: std::path::PathBuf,
    rng: OsUniform,
    telemetry: Option<Telemetry>,
    exec_allow: ExecAllow,
    entity: Option<EntityLayer>,
    cred: Option<Broker>,
}

/// Per-entity e-process fed through the score socket.
struct EntityLayer {
    mon: EntityMonitor,
    sock: ScoreSocket,
    /// session root to act on, as last reported by the scorer
    tgid: HashMap<String, u32>,
    divert_hook: String,
    hooks: Vec<std::process::Child>,
}

impl Agent {
    fn apply(&mut self, actions: Vec<Action>) {
        for a in actions {
            let rec = match &a {
                Action::Alert { severity, message } => {
                    json!({"type": "alert", "severity": format!("{severity:?}").to_lowercase(), "message": message})
                }
                Action::QuarantineCgroup { cgroup, reason } => {
                    let r = self.cg.id_of(cgroup).and_then(|id| self.k.quarantine(id).map(|_| id));
                    json!({"type": "action", "action": "quarantine_cgroup", "cgroup": cgroup,
                           "reason": reason, "ok": r.is_ok(), "error": r.err().map(|e| e.to_string())})
                }
                Action::RevokeTask { tgid, identity } => {
                    let r1 = self.k.revoke_task(*tgid);
                    let r2 = revoke_identity(&self.k, identity);
                    json!({"type": "action", "action": "revoke", "tgid": tgid, "identity": identity,
                           "task_ok": r1.is_ok(), "identity_ok": r2.is_ok(),
                           "error": r1.err().or(r2.err()).map(|e| e.to_string())})
                }
                Action::KillTask { tgid } => {
                    // SAFETY: plain kill(2)
                    let rc = unsafe { libc::kill(*tgid as i32, libc::SIGKILL) };
                    json!({"type": "action", "action": "kill", "tgid": tgid, "ok": rc == 0})
                }
                Action::RevokeSession { tgid, entity } => {
                    // the root first, so anything it forks from now on inherits
                    // T_REVOKED; then every descendant that already exists
                    let mut revoked = Vec::new();
                    let mut failed = Vec::new();
                    for pid in std::iter::once(*tgid).chain(score::descendants(*tgid)) {
                        match self.k.revoke_task(pid) {
                            Ok(()) => revoked.push(pid),
                            Err(_) => failed.push(pid),
                        }
                    }
                    json!({"type": "action", "action": "revoke_session", "entity": entity, "tgid": tgid,
                           "revoked": revoked, "failed": failed, "ok": !revoked.is_empty()})
                }
                Action::Divert { tgid, entity, log_e } => {
                    let hook = self.entity.as_ref().map(|l| l.divert_hook.clone()).unwrap_or_default();
                    if hook.is_empty() {
                        json!({"type": "action", "action": "divert", "entity": entity, "tgid": tgid,
                               "log_e": log_e, "hook": null})
                    } else {
                        let r = std::process::Command::new(&hook)
                            .arg(tgid.to_string())
                            .arg(entity)
                            .arg(format!("{log_e:.4}"))
                            .stdin(std::process::Stdio::null())
                            .spawn();
                        let ok = r.is_ok();
                        let err = r.as_ref().err().map(|e| e.to_string());
                        if let (Ok(child), Some(l)) = (r, self.entity.as_mut()) {
                            l.hooks.push(child);
                        }
                        json!({"type": "action", "action": "divert", "entity": entity, "tgid": tgid,
                               "log_e": log_e, "hook": hook, "ok": ok, "error": err})
                    }
                }
            };
            self.log.write(&rec);
        }
        if self.gate.take_dirty() {
            if let Err(e) = self.gate.state().save(&self.state_path) {
                self.log.write(&json!({"type": "error", "message": format!("saving gate state: {e:#}")}));
            }
        }
    }

    fn handle_event(&mut self, e: &SntEvent) {
        let cgroup = self.cg.path(e.cgroup_id);
        let identity = if e.exe_ino != 0 {
            format!("exe:{}:{}", e.exe_dev, e.exe_ino)
        } else {
            events::identity_of(e.tgid, &e.comm())
        };
        if let Some(t) = self.telemetry.as_mut() {
            if let Err(err) = t.write(e, &cgroup) {
                self.log.write(&json!({"type": "error", "message": format!("telemetry: {err:#}")}));
                self.telemetry = None;
            }
        }
        let mut rec = events::to_json(e, &cgroup, &identity);
        if e.type_ == EV_TAINT && e.aux == R_INODE_TAINTED {
            if let Some(p) = pin_derived(&mut self.pins, e.tgid, e.dev, e.ino) {
                rec.as_object_mut().unwrap().insert("path".into(), json!(p.display().to_string()));
            }
        }
        self.log.write(&rec);
        if let Some(obs) = events::to_observation(e, &cgroup, &identity) {
            let acts = self.gate.observe(&obs);
            self.apply(acts);
        }
    }

    /// Drain the score socket into the entity e-process.
    fn poll_scores(&mut self) {
        let Some(l) = self.entity.as_mut() else { return };
        let inputs = l.sock.poll();
        if inputs.is_empty() {
            return;
        }
        let ts = now_ns();
        let mut obs = Vec::new();
        let mut errors = Vec::new();
        let mut ends = Vec::new();
        for inp in inputs {
            match inp {
                Input::Score { entity, p, tgid } => {
                    if let Some(t) = tgid {
                        l.tgid.insert(entity.clone(), t);
                    }
                    for report in l.mon.observe(&entity, p) {
                        let tgid = l.tgid.get(&entity).copied().unwrap_or(0);
                        let cgroup = score::cgroup_of(tgid).unwrap_or_else(|| "?".into());
                        let identity = if tgid != 0 { events::identity_of(tgid, "?") } else { "entity:".to_string() + &entity };
                        obs.push(Observation::Entity { ts_ns: ts, cgroup, tgid, identity, report });
                    }
                }
                Input::End { entity } => {
                    if let Some(end) = l.mon.end(&entity) {
                        // the calibration sample for `sentinel entity calibrate`
                        ends.push(end);
                    }
                    l.tgid.remove(&entity);
                }
                Input::Bad(m) => errors.push(m),
            }
        }
        if l.tgid.len() > l.mon.params().max_entities.saturating_mul(2) {
            // the monitor evicted entities the scorer never ended: forget their roots
            let keep: std::collections::HashSet<String> =
                l.tgid.keys().filter(|e| l.mon.log_e(e).is_some()).cloned().collect();
            l.tgid.retain(|e, _| keep.contains(e));
        }
        for m in errors.into_iter().take(10) {
            self.log.write(&json!({"type": "error", "message": m, "source": "score_socket"}));
        }
        for e in ends {
            self.log.write(&json!({"type": "entity_end", "entity": e.entity, "sup_log_e": e.sup_log_e,
                                   "actions": e.actions, "rare_actions": e.rare_actions}));
        }
        for o in obs {
            if let Observation::Entity { report, tgid, cgroup, .. } = &o {
                self.log.write(&json!({"type": "entity", "entity": report.entity, "level": format!("{:?}", report.level).to_lowercase(),
                                       "log_e": report.log_e, "actions": report.actions, "rare_actions": report.rare_actions,
                                       "calibrated": report.calibrated,
                                       "tgid": tgid, "cgroup": cgroup}));
            }
            let acts = self.gate.observe(&o);
            self.apply(acts);
        }
    }

    fn tick(&mut self) -> Result<()> {
        if let Some(t) = self.telemetry.as_mut() {
            t.flush()?;
        }
        if !self.exec_allow.is_empty() {
            match self.exec_allow.sync(&self.k) {
                Ok(Some(rec)) => self.log.write(&rec),
                Ok(None) => {}
                Err(e) => self.log.write(&json!({"type": "error", "message": format!("exec_allow sync: {e:#}")})),
            }
        }
        if let Some(l) = self.entity.as_mut() {
            l.hooks.retain_mut(|c| matches!(c.try_wait(), Ok(None)));
        }
        if let Some(b) = self.cred.as_mut() {
            b.refresh();
        }
        let stats = self.k.cg_stats()?;
        let ts = now_ns();
        let mut per_path: HashMap<String, f64> = HashMap::new();
        for (id, s) in &stats {
            let prev = self.last_tx.insert(*id, s.tx_bytes).unwrap_or(s.tx_bytes);
            let d = s.tx_bytes.saturating_sub(prev) as f64;
            *per_path.entry(self.cg.path(*id)).or_default() += d;
        }
        let paths: Vec<String> = self.trackers.keys().cloned().collect();
        for p in paths {
            let bytes = per_path.get(&p).copied().unwrap_or(0.0);
            let rep = self.trackers.get_mut(&p).unwrap().tick(bytes, &mut self.rng);
            for alarm in rep.alarms {
                self.log.write(&json!({"type": "stat_alarm", "cgroup": p, "alarm": alarm}));
                let acts = self.gate.observe(&Observation::Stat { ts_ns: ts, cgroup: p.clone(), alarm });
                self.apply(acts);
            }
        }
        Ok(())
    }
}

fn revoke_identity(k: &Kernel, identity: &str) -> Result<()> {
    let Some(rest) = identity.strip_prefix("exe:") else { return Ok(()) };
    let (dev, ino) = rest.split_once(':').context("malformed identity")?;
    let (dev, ino): (u32, u64) = (dev.parse()?, ino.parse()?);
    let cur = k.get_badge(ino, dev)?.unwrap_or_default();
    k.set_badge(ino, dev, cur.flags | B_REVOKED, cur.id)
}

pub fn run(policy: &Policy, policy_path: &Path) -> Result<()> {
    if !bpf_lsm_active()? {
        bail!("BPF LSM is not active on this kernel (/sys/kernel/security/lsm lacks 'bpf'); add lsm=...,bpf to the kernel command line");
    }
    let enforce = policy.enforce_mask()?;
    let agent_tgid = std::process::id();
    let root = detect_root(&policy.agent.cgroup_root)?;
    std::fs::create_dir_all(&policy.agent.state_dir)
        .with_context(|| format!("creating {}", policy.agent.state_dir.display()))?;
    let state_path = policy.agent.state_dir.join("gate-state.json");

    let mut log = Log::open(&policy.agent.event_log)?;

    // Statistical layer (optional): only from a verified pool.
    let trackers = if policy.detector.pool.is_empty() {
        BTreeMap::new()
    } else {
        let pk = PublicKey::load(Path::new(&policy.detector.pubkey))?;
        let pool = SignedPool::load(Path::new(&policy.detector.pool))?.verify(&pk)?;
        if pool.tick_ms != policy.agent.tick_ms {
            bail!("pool was recorded with tick_ms={} but agent.tick_ms={}", pool.tick_ms, policy.agent.tick_ms);
        }
        pool.trackers(&policy.detector.params)?
    };

    let mut k = Kernel::load(LoadMode::Full)?;
    // Configure maps BEFORE attaching so the very first hook invocation
    // already sees the agent exemption and the policy.
    k.configure(enforce, agent_tgid, false)?;

    let mut badge_report = Vec::new();
    for (i, b) in policy.badges.iter().enumerate() {
        let flags = parse_badge_flags(&b.flags).map_err(anyhow::Error::msg)?;
        let md = std::fs::metadata(&b.path).with_context(|| format!("badge {}", b.path.display()))?;
        k.set_badge(md.ino(), kernel_dev(md.dev()), flags, i as u32 + 1)?;
        badge_report.push(json!({"id": i + 1, "path": b.path, "flags": b.flags}));
    }
    for a in policy.compiled_allow()? {
        k.add_allow(&a)?;
    }
    let mut pins = Pins::new(policy.agent.pin_tainted_inodes);
    let nsecrets = label_secrets(&k, &mut pins, &policy.secrets.paths, policy.secrets.max_files)?;

    let state = GateState::load_or_default(&state_path)?;
    for id in state.identities.iter().filter(|(_, s)| s.is_revoked()).map(|(i, _)| i) {
        revoke_identity(&k, id)?;
    }
    let mut cg = CgroupMap::new(root.clone());
    cg.refresh();
    for c in state.quarantined.keys() {
        if let Ok(id) = cg.id_of(c) {
            k.quarantine(id)?;
        }
    }

    let mut exec_allow = ExecAllow::new(policy.exec_allow.clone(), root.clone());
    let exec_allow_rec = if exec_allow.is_empty() { None } else { exec_allow.sync(&k)? };

    k.attach(&root)?;
    k.configure(enforce, agent_tgid, true)?;

    let ctl = Control::bind(Path::new(CONTROL_SOCKET), &policy.agent.shutdown_token_sha256)?;
    sig::install();

    let cred = if policy.cred.enabled {
        let signer = cred_broker::open_signer(&policy.cred)?;
        let b = Broker::new(&policy.cred, signer, Path::new(CRED_SOCKET))?;
        log.write(&json!({"type": "cred_broker", "backend": policy.cred.backend, "jkt": b.jkt,
                          "clients": policy.cred.clients.iter().map(|c| c.exe.display().to_string()).collect::<Vec<_>>()}));
        Some(b)
    } else {
        None
    };
    let entity = if policy.entity.enabled {
        let mut mon = EntityMonitor::new(policy.entity.params.clone());
        if !policy.entity.calibration.is_empty() {
            let pk_path = if policy.entity.calibration_pubkey.is_empty() {
                &policy.detector.pubkey
            } else {
                &policy.entity.calibration_pubkey
            };
            let pk = PublicKey::load(Path::new(pk_path))?;
            let cal = SignedEntityCalibration::load(Path::new(&policy.entity.calibration))?.verify(&pk)?;
            mon.apply_calibration(&cal)?;
        }
        let ((ld, dc), (la, ac)) = mon.thresholds();
        log.write(&json!({"type": "entity_thresholds", "ln_divert": ld, "divert_calibrated": dc,
                          "ln_alarm": la, "alarm_calibrated": ac,
                          "revoke_requires_calibration": policy.gate.entity_revoke_requires_calibration}));
        Some(EntityLayer {
            mon,
            sock: ScoreSocket::bind(Path::new(SCORE_SOCKET))?,
            tgid: HashMap::new(),
            divert_hook: policy.entity.divert_hook.clone(),
            hooks: Vec::new(),
        })
    } else {
        None
    };

    log.write(&json!({
        "type": "started", "pid": agent_tgid, "policy": policy_path, "links": k.links(),
        "enforce": policy.enforce.rules, "badges": badge_report, "secrets_labelled": nsecrets,
        "allow_rules": policy.allow.len(), "cgroup_root": root, "trackers": trackers.keys().collect::<Vec<_>>(),
        "revoked_identities": state.identities.values().filter(|s| s.is_revoked()).count(),
        "quarantined": state.quarantined.keys().collect::<Vec<_>>(),
        "entity_layer": policy.entity.enabled,
    }));
    if let Some(rec) = exec_allow_rec {
        log.write(&rec);
    }


    let gate = FusionGate::new(policy.gate.clone(), state);
    let rng = OsUniform;
    let queue: Rc<RefCell<Vec<SntEvent>>> = Rc::new(RefCell::new(Vec::new()));
    let q2 = queue.clone();
    // an owned handle (dup'ed fd) so the ring buffer does not borrow `k`
    let events_map = libbpf_rs::MapHandle::try_from(&k.skel.maps.snt_events)?;
    let mut rbb = RingBufferBuilder::new();
    rbb.add(&events_map, move |data: &[u8]| {
        if let Some(e) = crate::abi::from_bytes::<SntEvent>(data) {
            q2.borrow_mut().push(e);
        }
        0
    })?;
    let rb = rbb.build()?;

    let telemetry = if policy.telemetry.path.is_empty() {
        None
    } else {
        let host = if policy.telemetry.host.is_empty() { crate::record::hostname() } else { policy.telemetry.host.clone() };
        Some(Telemetry::open(Path::new(&policy.telemetry.path), &host)?)
    };
    let mut agent = Agent { k, cg, gate, trackers, last_tx: HashMap::new(), pins, log, state_path, rng, telemetry, exec_allow, entity, cred };
    let tick = Duration::from_millis(policy.agent.tick_ms);
    let mut next_tick = Instant::now() + tick;
    let mut last_drops = 0u64;

    loop {
        let wait = next_tick.saturating_duration_since(Instant::now()).min(Duration::from_millis(50));
        match rb.poll(wait) {
            Ok(()) => {}
            Err(e) if e.kind() == libbpf_rs::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
        let batch: Vec<SntEvent> = std::mem::take(&mut *queue.borrow_mut());
        for e in &batch {
            agent.handle_event(e);
        }
        agent.poll_scores();
        if let Some(b) = agent.cred.as_mut() {
            for rec in b.poll(&agent.k) {
                agent.log.write(&rec);
            }
        }
        if Instant::now() >= next_tick {
            next_tick += tick;
            agent.tick()?;
            let st = agent.k.global_stats()?;
            if st[0] > last_drops {
                agent.log.write(&json!({"type": "alert", "severity": "high",
                    "message": format!("ring buffer dropped {} events", st[0] - last_drops)}));
                last_drops = st[0];
            }
        }
        if let Some((s, req)) = ctl.poll() {
            match req {
                Ok(Request::Status) => {
                    let st = agent.k.global_stats().unwrap_or_default();
                    Control::reply(s, json!({
                        "ok": true, "pid": agent_tgid,
                        "ringbuf_drops": st[0], "egress_denied": st[1], "exec_denied": st[2],
                        "pinned_inodes": agent.pins.len(),
                        "gate": agent.gate.state(),
                    }));
                }
                Ok(Request::Taint(pid)) => {
                    let r = agent.k.task_state(pid);
                    Control::reply(s, match r {
                        Ok(Some(t)) => json!({"ok": true, "pid": pid, "taint": sentinel_core::taint::Taint(t.taint).to_string(),
                                               "taint_raw": t.taint, "badge_id": t.badge_id, "badge_flags": t.badge_flags}),
                        Ok(None) => json!({"ok": true, "pid": pid, "taint": "-", "taint_raw": 0}),
                        Err(e) => json!({"ok": false, "error": e.to_string()}),
                    });
                }
                Ok(Request::Release(c)) => {
                    let lifted = agent.gate.release(&c);
                    if let Some(t) = agent.trackers.get_mut(&c) {
                        t.reset();
                    }
                    let r = agent.cg.id_of(&c).and_then(|id| {
                        agent.k.skel.maps.snt_quar.delete(&id.to_ne_bytes()).map_err(Into::into)
                    });
                    agent.apply(vec![Action::Alert { severity: Severity::High, message: format!("quarantine of {c} released by administrator") }]);
                    Control::reply(s, json!({"ok": r.is_ok(), "was_quarantined": lifted}));
                }
                Ok(Request::Stop) => {
                    Control::reply(s, json!({"ok": true, "stopping": true}));
                    agent.log.write(&json!({"type": "stopped", "by": "control"}));
                    break;
                }
                Err(msg) => Control::reply(s, json!({"ok": false, "error": msg})),
            }
        }
        if sig::should_stop() {
            agent.log.write(&json!({"type": "stopped", "by": "signal"}));
            break;
        }
    }
    // disable before links drop so in-flight hooks see a consistent state
    agent.k.configure(enforce, agent_tgid, false)?;
    Ok(())
}

use libbpf_rs::MapCore as _;
