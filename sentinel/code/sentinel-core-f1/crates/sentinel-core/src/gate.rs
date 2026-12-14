//! Fusion gate: turns kernel verdicts and statistical alarms into actions.
//!
//! Two layers with different authority:
//!
//! * Deterministic kernel rules (taint-based DLP, fileless execution, BPF
//!   helper inspection, …) already enforced in-kernel. The gate only does the
//!   cross-session bookkeeping: every DENY is a strike against the identity
//!   that caused it, and after `k_max` strikes the identity is revoked for
//!   good (absorbing state, persisted across restarts). This is what stops an
//!   adaptive prober that learns from the ALLOW/CUT oracle: it gets at most
//!   `k_max − 1` blocked probes before losing the identity.
//! * Statistical alarms (SR / PFA e-detectors, egress budget). Alone, an e-detector
//!   alarm is evidence, not proof, so by default it raises an alert; it
//!   triggers a CUT when it coincides (within `fusion_window_ns`) with kernel
//!   evidence in the same cgroup — taint acquisition, a fileless exec, an
//!   anonymous executable mapping. The egress budget is deterministic and cuts
//!   on its own when `cut_on_kirchhoff` is set.
//! * Per-entity e-process crossings (`detector::entity`). DIVERT hands the
//!   entity to the diversion hook and keeps observing; ALARM (anytime-valid at
//!   level α per entity) revokes the *session* — the reporting process and its
//!   descendants — not the binary, so a hijacked sshd or php-fpm keeps serving
//!   everybody else. An alarm also counts as kernel-grade evidence for the
//!   cgroup's statistical fusion.
//! * Exec allow-list denials are enforced in-kernel and are evidence, but by
//!   default not strikes: striking would let an attacker revoke the service's
//!   own binary (and take the service down) by provoking three denials.

use crate::detector::entity::{EntityLevel, EntityReport};
use crate::detector::tracker::{Alarm, AlarmKind};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Verdict {
    Allow,
    Observe,
    Deny,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelKind {
    Taint,
    Egress,
    Fileless,
    AnonExec,
    IoUring,
    Sqpoll,
    BpfLoad,
    Kmod,
    Ptrace,
    SelfProtect,
    Exec,
    Revoked,
    /// execve outside the cgroup's allow-list
    ExecAllow,
}

impl KernelKind {
    /// Does this kind of event count as evidence of compromise for fusion?
    fn is_evidence(self) -> bool {
        !matches!(self, KernelKind::Exec | KernelKind::IoUring)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Observation {
    Kernel {
        ts_ns: u64,
        kind: KernelKind,
        verdict: Verdict,
        tgid: u32,
        cgroup: String,
        /// stable identity of the acting program, e.g. "exe:<dev>:<ino>" or "badge:<id>"
        identity: String,
    },
    Stat {
        ts_ns: u64,
        cgroup: String,
        alarm: Alarm,
    },
    /// a per-entity e-process crossed a level
    Entity {
        ts_ns: u64,
        cgroup: String,
        tgid: u32,
        identity: String,
        report: EntityReport,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Severity {
    Info,
    Medium,
    High,
    Critical,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Action {
    Alert { severity: Severity, message: String },
    QuarantineCgroup { cgroup: String, reason: String },
    RevokeTask { tgid: u32, identity: String },
    KillTask { tgid: u32 },
    /// hand the entity to the diversion hook (tarpit / twin clone)
    Divert { tgid: u32, entity: String, log_e: f64 },
    /// T_REVOKED on the session root and its current descendants only
    RevokeSession { tgid: u32, entity: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RevState {
    Clear,
    Suspect { strikes: u32 },
    Revoked { strikes: u32, reason: String },
}

impl RevState {
    pub fn strikes(&self) -> u32 {
        match self {
            RevState::Clear => 0,
            RevState::Suspect { strikes } | RevState::Revoked { strikes, .. } => *strikes,
        }
    }

    pub fn is_revoked(&self) -> bool {
        matches!(self, RevState::Revoked { .. })
    }

    /// The only transition function. Monotone: strikes never decrease and
    /// Revoked is absorbing.
    pub fn strike(&self, k_max: u32, reason: &str) -> RevState {
        match self {
            RevState::Revoked { strikes, reason } => {
                RevState::Revoked { strikes: strikes.saturating_add(1), reason: reason.clone() }
            }
            other => {
                let s = other.strikes().saturating_add(1);
                if s >= k_max {
                    RevState::Revoked { strikes: s, reason: reason.to_string() }
                } else {
                    RevState::Suspect { strikes: s }
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GateConfig {
    pub k_max: u32,
    pub fusion_window_ns: u64,
    pub cut_on_kirchhoff: bool,
    pub cut_on_statistical_alone: bool,
    pub kill_on_revoke: bool,
    /// count kernel Observe verdicts as strikes (normally only Deny does)
    pub strike_on_observe: bool,
    /// count exec allow-list denials as strikes against the calling binary
    pub strike_on_exec_allow: bool,
    /// an entity ALARM revokes the session (process tree) that produced it
    pub entity_alarm_revokes_session: bool,
    /// an entity ALARM also strikes the identity of the session's binary
    pub entity_alarm_strikes_identity: bool,
    /// act on an entity ALARM (revoke / strike) only if its threshold comes
    /// from a verified entity-level calibration. Experiment X3: on real traces
    /// the Ville threshold alone alarmed on 0.70 % of benign sessions (61 % of
    /// hosts), 70× its nominal rate.
    pub entity_revoke_requires_calibration: bool,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            k_max: 3,
            fusion_window_ns: 300 * 1_000_000_000,
            cut_on_kirchhoff: true,
            cut_on_statistical_alone: false,
            kill_on_revoke: false,
            strike_on_observe: false,
            strike_on_exec_allow: false,
            entity_alarm_revokes_session: true,
            entity_alarm_strikes_identity: false,
            entity_revoke_requires_calibration: true,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GateState {
    pub identities: BTreeMap<String, RevState>,
    pub quarantined: BTreeMap<String, String>,
}

impl GateState {
    pub fn load_or_default(path: &Path) -> Result<Self> {
        match fs::read_to_string(path) {
            Ok(s) => serde_json::from_str(&s).with_context(|| format!("parsing {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// Atomic replace (write + fsync + rename).
    pub fn save(&self, path: &Path) -> Result<()> {
        use std::io::Write;
        let tmp = path.with_extension("tmp");
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(serde_json::to_string_pretty(self)?.as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }
}

pub struct FusionGate {
    cfg: GateConfig,
    state: GateState,
    /// last kernel-evidence timestamp per cgroup
    evidence: BTreeMap<String, u64>,
    dirty: bool,
}

impl FusionGate {
    pub fn new(cfg: GateConfig, state: GateState) -> Self {
        assert!(cfg.k_max >= 1);
        Self { cfg, state, evidence: BTreeMap::new(), dirty: false }
    }

    pub fn state(&self) -> &GateState {
        &self.state
    }

    /// True once since the last call if persistent state changed.
    pub fn take_dirty(&mut self) -> bool {
        std::mem::take(&mut self.dirty)
    }

    /// Administrator override (authenticated by the caller): lift a
    /// quarantine. Identity revocations are never lifted by the gate; an
    /// administrator must re-badge a new binary instead.
    pub fn release(&mut self, cgroup: &str) -> bool {
        let r = self.state.quarantined.remove(cgroup).is_some();
        self.evidence.remove(cgroup);
        self.dirty |= r;
        r
    }

    pub fn identity_state(&self, id: &str) -> RevState {
        self.state.identities.get(id).cloned().unwrap_or(RevState::Clear)
    }

    fn strike(&mut self, id: &str, reason: &str) -> (RevState, bool) {
        let before = self.identity_state(id);
        let after = before.strike(self.cfg.k_max, reason);
        let newly = !before.is_revoked() && after.is_revoked();
        self.state.identities.insert(id.to_string(), after.clone());
        self.dirty = true;
        (after, newly)
    }

    fn quarantine(&mut self, cgroup: &str, reason: String, out: &mut Vec<Action>) {
        if self.state.quarantined.contains_key(cgroup) {
            return;
        }
        self.state.quarantined.insert(cgroup.to_string(), reason.clone());
        self.dirty = true;
        out.push(Action::QuarantineCgroup { cgroup: cgroup.to_string(), reason });
    }

    fn revoke_task(&self, tgid: u32, identity: &str, out: &mut Vec<Action>) {
        if tgid == 0 {
            return;
        }
        out.push(Action::RevokeTask { tgid, identity: identity.to_string() });
        if self.cfg.kill_on_revoke {
            out.push(Action::KillTask { tgid });
        }
    }

    pub fn observe(&mut self, obs: &Observation) -> Vec<Action> {
        let mut out = Vec::new();
        match obs {
            Observation::Kernel { ts_ns, kind, verdict, tgid, cgroup, identity } => {
                if kind.is_evidence() && *verdict != Verdict::Allow
                    || *kind == KernelKind::Taint
                {
                    self.evidence.insert(cgroup.clone(), *ts_ns);
                }

                // An already-revoked identity is cut on sight, whatever it does.
                if self.identity_state(identity).is_revoked() && *kind != KernelKind::Revoked {
                    self.revoke_task(*tgid, identity, &mut out);
                    return out;
                }

                let strikes = (*verdict == Verdict::Deny
                    || (*verdict == Verdict::Observe && self.cfg.strike_on_observe))
                    && (*kind != KernelKind::ExecAllow || self.cfg.strike_on_exec_allow);
                if strikes && *kind != KernelKind::Revoked {
                    let reason = format!("{kind:?} {verdict:?} in {cgroup}");
                    let (st, newly) = self.strike(identity, &reason);
                    out.push(Action::Alert {
                        severity: Severity::High,
                        message: format!(
                            "{identity}: {reason} (strike {}/{})",
                            st.strikes(),
                            self.cfg.k_max
                        ),
                    });
                    if newly {
                        out.push(Action::Alert {
                            severity: Severity::Critical,
                            message: format!("{identity} revoked after {} strikes", st.strikes()),
                        });
                        self.revoke_task(*tgid, identity, &mut out);
                    }
                } else if *verdict == Verdict::Observe {
                    out.push(Action::Alert {
                        severity: Severity::Medium,
                        message: format!("{identity}: {kind:?} would be denied in {cgroup} (observe mode)"),
                    });
                } else if *verdict == Verdict::Deny {
                    out.push(Action::Alert {
                        severity: Severity::High,
                        message: format!("{identity}: {kind:?} denied in {cgroup} (no strike)"),
                    });
                }
            }
            Observation::Entity { ts_ns, cgroup, tgid, identity, report } => {
                let desc = format!(
                    "entity {} in {cgroup}: ln e = {:.2} after {} actions ({} rare)",
                    report.entity, report.log_e, report.actions, report.rare_actions
                );
                match report.level {
                    EntityLevel::Divert => {
                        out.push(Action::Alert { severity: Severity::Medium, message: format!("divert: {desc}") });
                        out.push(Action::Divert { tgid: *tgid, entity: report.entity.clone(), log_e: report.log_e });
                    }
                    EntityLevel::Alarm if !report.calibrated && self.cfg.entity_revoke_requires_calibration => {
                        out.push(Action::Alert {
                            severity: Severity::High,
                            message: format!("uncalibrated alarm (no revocation without entity calibration): {desc}"),
                        });
                    }
                    EntityLevel::Alarm => {
                        self.evidence.insert(cgroup.clone(), *ts_ns);
                        out.push(Action::Alert { severity: Severity::Critical, message: format!("alarm: {desc}") });
                        if self.cfg.entity_alarm_strikes_identity {
                            let (st, newly) = self.strike(identity, &desc);
                            if newly {
                                out.push(Action::Alert {
                                    severity: Severity::Critical,
                                    message: format!("{identity} revoked after {} strikes", st.strikes()),
                                });
                                self.revoke_task(*tgid, identity, &mut out);
                            }
                        }
                        if self.cfg.entity_alarm_revokes_session && *tgid != 0 {
                            out.push(Action::RevokeSession { tgid: *tgid, entity: report.entity.clone() });
                        }
                    }
                }
            }
            Observation::Stat { ts_ns, cgroup, alarm } => {
                let recent = self
                    .evidence
                    .get(cgroup)
                    .is_some_and(|t| ts_ns.saturating_sub(*t) <= self.cfg.fusion_window_ns);
                let desc = format!(
                    "{:?} alarm in {cgroup}: value {:.3} threshold {:.3} p {:.4} after {} blocks",
                    alarm.kind, alarm.value, alarm.threshold, alarm.p_value, alarm.blocks
                );
                let cut = match alarm.kind {
                    AlarmKind::Kirchhoff => self.cfg.cut_on_kirchhoff,
                    AlarmKind::ShiryaevRoberts | AlarmKind::Pfa => {
                        recent || self.cfg.cut_on_statistical_alone
                    }
                };
                if cut {
                    let why = if recent && alarm.kind != AlarmKind::Kirchhoff {
                        format!("{desc} + kernel evidence within window")
                    } else {
                        desc.clone()
                    };
                    let id = format!("cgroup:{cgroup}");
                    self.strike(&id, &why);
                    out.push(Action::Alert { severity: Severity::Critical, message: why.clone() });
                    self.quarantine(cgroup, why, &mut out);
                } else {
                    out.push(Action::Alert { severity: Severity::Medium, message: desc });
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn kev(ts: u64, verdict: Verdict, id: &str, tgid: u32) -> Observation {
        Observation::Kernel {
            ts_ns: ts,
            kind: KernelKind::Egress,
            verdict,
            tgid,
            cgroup: "/app".into(),
            identity: id.into(),
        }
    }

    fn alarm(kind: AlarmKind) -> Alarm {
        Alarm { kind, value: 1e5, threshold: 1e4, p_value: 0.03, blocks: 10 }
    }

    #[test]
    fn third_deny_revokes_and_stays_revoked() {
        let mut g = FusionGate::new(GateConfig::default(), GateState::default());
        assert!(!g.observe(&kev(1, Verdict::Deny, "exe:1:2", 10)).iter().any(|a| matches!(a, Action::RevokeTask { .. })));
        assert!(!g.observe(&kev(2, Verdict::Deny, "exe:1:2", 10)).iter().any(|a| matches!(a, Action::RevokeTask { .. })));
        let a3 = g.observe(&kev(3, Verdict::Deny, "exe:1:2", 11));
        assert!(a3.contains(&Action::RevokeTask { tgid: 11, identity: "exe:1:2".into() }));
        // any later activity of the identity, even allowed, is cut
        let a4 = g.observe(&kev(4, Verdict::Allow, "exe:1:2", 12));
        assert_eq!(a4, vec![Action::RevokeTask { tgid: 12, identity: "exe:1:2".into() }]);
        // other identities are unaffected
        assert!(g.observe(&kev(5, Verdict::Allow, "exe:9:9", 13)).is_empty());
    }

    #[test]
    fn statistical_alarm_needs_kernel_evidence() {
        let mut g = FusionGate::new(GateConfig::default(), GateState::default());
        let st = Observation::Stat { ts_ns: 1_000, cgroup: "/app".into(), alarm: alarm(AlarmKind::ShiryaevRoberts) };
        let a = g.observe(&st);
        assert!(!a.iter().any(|x| matches!(x, Action::QuarantineCgroup { .. })));
        g.observe(&Observation::Kernel {
            ts_ns: 2_000,
            kind: KernelKind::Taint,
            verdict: Verdict::Allow,
            tgid: 5,
            cgroup: "/app".into(),
            identity: "exe:1:1".into(),
        });
        let st2 = Observation::Stat { ts_ns: 3_000, cgroup: "/app".into(), alarm: alarm(AlarmKind::Pfa) };
        assert!(g.observe(&st2).iter().any(|x| matches!(x, Action::QuarantineCgroup { .. })));
        // only once
        assert!(!g.observe(&st2).iter().any(|x| matches!(x, Action::QuarantineCgroup { .. })));
    }

    #[test]
    fn kirchhoff_cuts_alone_and_state_persists() {
        let mut g = FusionGate::new(GateConfig::default(), GateState::default());
        let st = Observation::Stat { ts_ns: 1, cgroup: "/vault".into(), alarm: alarm(AlarmKind::Kirchhoff) };
        assert!(g.observe(&st).iter().any(|x| matches!(x, Action::QuarantineCgroup { .. })));
        assert!(g.take_dirty());
        let dir = std::env::temp_dir().join(format!("snt-gate-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("state.json");
        g.state().save(&p).unwrap();
        let s2 = GateState::load_or_default(&p).unwrap();
        assert_eq!(&s2, g.state());
        fs::remove_dir_all(&dir).unwrap();
    }

    fn ent_cal(level: EntityLevel, calibrated: bool) -> Observation {
        Observation::Entity {
            ts_ns: 10,
            cgroup: "/user.slice/s1".into(),
            tgid: 77,
            identity: "exe:8:300".into(),
            report: EntityReport {
                entity: "sess:77".into(),
                level,
                log_e: 9.3,
                actions: 40,
                rare_actions: 14,
                calibrated,
            },
        }
    }

    fn ent(level: EntityLevel) -> Observation {
        ent_cal(level, true)
    }

    #[test]
    fn uncalibrated_entity_alarm_does_not_revoke() {
        let cfg = GateConfig { k_max: 1, entity_alarm_strikes_identity: true, ..GateConfig::default() };
        let mut g = FusionGate::new(cfg, GateState::default());
        let a = g.observe(&ent_cal(EntityLevel::Divert, false));
        assert!(a.iter().any(|x| matches!(x, Action::Divert { .. })), "divert is cheap and still acts");
        let a = g.observe(&ent_cal(EntityLevel::Alarm, false));
        assert!(!a.iter().any(|x| matches!(x, Action::RevokeSession { .. } | Action::RevokeTask { .. })));
        assert!(a.iter().any(|x| matches!(x, Action::Alert { severity: Severity::High, .. })));
        assert_eq!(g.identity_state("exe:8:300"), RevState::Clear);
        // the operator can opt out explicitly
        let cfg = GateConfig { entity_revoke_requires_calibration: false, ..GateConfig::default() };
        let mut g = FusionGate::new(cfg, GateState::default());
        assert!(g.observe(&ent_cal(EntityLevel::Alarm, false)).iter().any(|x| matches!(x, Action::RevokeSession { .. })));
    }

    #[test]
    fn entity_divert_then_alarm_revokes_session_not_binary() {
        let mut g = FusionGate::new(GateConfig::default(), GateState::default());
        let a = g.observe(&ent(EntityLevel::Divert));
        assert!(a.iter().any(|x| matches!(x, Action::Divert { tgid: 77, .. })));
        assert!(!a.iter().any(|x| matches!(x, Action::RevokeSession { .. })));
        let a = g.observe(&ent(EntityLevel::Alarm));
        assert!(a.contains(&Action::RevokeSession { tgid: 77, entity: "sess:77".into() }));
        assert!(!a.iter().any(|x| matches!(x, Action::RevokeTask { .. })));
        assert_eq!(g.identity_state("exe:8:300"), RevState::Clear);
        // the alarm is evidence for statistical fusion in that cgroup
        let st = Observation::Stat { ts_ns: 20, cgroup: "/user.slice/s1".into(), alarm: alarm(AlarmKind::Pfa) };
        assert!(g.observe(&st).iter().any(|x| matches!(x, Action::QuarantineCgroup { .. })));
    }

    #[test]
    fn entity_alarm_can_strike_identity_when_configured() {
        let cfg = GateConfig { k_max: 1, entity_alarm_strikes_identity: true, ..GateConfig::default() };
        let mut g = FusionGate::new(cfg, GateState::default());
        let a = g.observe(&ent(EntityLevel::Alarm));
        assert!(a.iter().any(|x| matches!(x, Action::RevokeTask { tgid: 77, .. })));
        assert!(g.identity_state("exe:8:300").is_revoked());
    }

    #[test]
    fn exec_allow_denials_do_not_strike_by_default() {
        let mut g = FusionGate::new(GateConfig { k_max: 1, ..GateConfig::default() }, GateState::default());
        let o = Observation::Kernel {
            ts_ns: 1,
            kind: KernelKind::ExecAllow,
            verdict: Verdict::Deny,
            tgid: 5,
            cgroup: "/system.slice/web.service".into(),
            identity: "exe:8:42".into(),
        };
        for _ in 0..5 {
            assert!(!g.observe(&o).iter().any(|x| matches!(x, Action::RevokeTask { .. })));
        }
        assert_eq!(g.identity_state("exe:8:42"), RevState::Clear);
        let mut g2 = FusionGate::new(
            GateConfig { k_max: 1, strike_on_exec_allow: true, ..GateConfig::default() },
            GateState::default(),
        );
        assert!(g2.observe(&o).iter().any(|x| matches!(x, Action::RevokeTask { .. })));
    }

    fn arb_obs() -> impl Strategy<Value = Observation> {
        (0u64..1_000_000, 0u8..3, 0u8..4, 1u32..50, any::<bool>()).prop_map(|(ts, v, id, tgid, stat)| {
            if stat {
                Observation::Stat {
                    ts_ns: ts,
                    cgroup: format!("/cg{}", id % 2),
                    alarm: alarm(if v == 0 { AlarmKind::Kirchhoff } else { AlarmKind::ShiryaevRoberts }),
                }
            } else {
                Observation::Kernel {
                    ts_ns: ts,
                    kind: KernelKind::Egress,
                    verdict: [Verdict::Allow, Verdict::Observe, Verdict::Deny][v as usize],
                    tgid,
                    cgroup: format!("/cg{}", id % 2),
                    identity: format!("exe:{id}"),
                }
            }
        })
    }

    proptest! {
        /// Invariants: strikes never decrease, Revoked is absorbing, a
        /// RevokeTask for an identity is only ever emitted once it has
        /// reached k_max strikes, and quarantine is never undone.
        #[test]
        fn monotone_revocation(k_max in 1u32..5, obs in proptest::collection::vec(arb_obs(), 0..200)) {
            let cfg = GateConfig { k_max, ..GateConfig::default() };
            let mut g = FusionGate::new(cfg, GateState::default());
            let mut prev = GateState::default();
            for o in &obs {
                let acts = g.observe(o);
                let cur = g.state().clone();
                for (id, st) in &prev.identities {
                    let now = &cur.identities[id];
                    prop_assert!(now.strikes() >= st.strikes());
                    if st.is_revoked() { prop_assert!(now.is_revoked()); }
                }
                for q in prev.quarantined.keys() {
                    prop_assert!(cur.quarantined.contains_key(q));
                }
                for a in &acts {
                    if let Action::RevokeTask { identity, .. } = a {
                        prop_assert!(cur.identities[identity].strikes() >= k_max);
                        prop_assert!(cur.identities[identity].is_revoked());
                    }
                }
                prev = cur;
            }
        }
    }
}
