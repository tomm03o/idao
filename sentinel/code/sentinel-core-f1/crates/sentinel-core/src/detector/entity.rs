//! Per-entity sparse-evidence e-process: the defence against a patient attacker.
//!
//! An *entity* is whatever the external scorer attributes actions to: a login
//! session, a process lineage, a credential. For every action of an entity the
//! scorer supplies a p-value p_t (conformal, per event type) that is
//! super-uniform under the null "this entity is benign", conditionally on the
//! entity's past: P(p_t ≤ u | F_{t−1}) ≤ u.
//!
//! For a rarity level θ and a betting fraction λ ∈ (0, 1) the factor
//!
//! ```text
//!   f_t(θ, λ) = 1 + λ · ( 1{p_t ≤ θ} / θ − 1 )
//! ```
//!
//! is non-negative and has conditional mean ≤ 1 under the null, so
//! M_t(θ, λ) = Π_{s ≤ t} f_s(θ, λ) is a test supermartingale. A uniform mixture
//! of test supermartingales is again one, hence for
//!
//! ```text
//!   M_t = mean over (θ, λ) in the grid of M_t(θ, λ)
//! ```
//!
//! Ville's inequality gives P(∃ t : M_t ≥ 1/α) ≤ α over an unbounded horizon.
//! No window, no calibrated threshold: waiting does not help the attacker,
//! because the entity's statistic only moves when the entity acts.
//!
//! Why this shape and not the power calibrators of `edetector`: the indicator
//! bet ignores how *common* a common action is, so perfect-mimicry padding
//! (p ~ U(0,1)) costs the statistic only O(λ²/θ) per action in expectation, and
//! the λ-mixture adapts to the padding ratio after the fact. The measured law
//! (research doc, experiments E2/E2b): an attacker with K necessary actions of
//! rarity ≤ θ must insert ≈ 1/θ perfect-mimicry actions *inside the same
//! entity* per necessary action to keep detection near the false-alarm rate.
//!
//! Multiplicity: the guarantee is per entity. With N entities per day the
//! expected number of false alarms per day is ≤ N · α (union bound), so set
//! `alpha` = tolerated false alarms per day / expected entities per day.
//!
//! Memory is bounded: when `max_entities` is reached, the entities with the
//! least evidence are evicted first, so spraying fresh entities cannot push
//! an entity that is accumulating evidence out of the table.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EntityParams {
    /// rarity levels θ of the indicator bets
    pub thetas: Vec<f64>,
    /// betting fractions λ (each in (0, 1))
    pub lambdas: Vec<f64>,
    /// per-entity false-alarm probability of the ALARM level (Ville)
    pub alpha: f64,
    /// per-entity false-alarm probability of the DIVERT level (≥ alpha)
    pub divert_alpha: f64,
    /// bound on tracked entities (each costs |thetas|·|lambdas| f64)
    pub max_entities: usize,
}

impl Default for EntityParams {
    fn default() -> Self {
        Self {
            thetas: vec![1e-2, 1e-3, 1e-4],
            lambdas: (1..=12).map(|k| 0.5f64.powi(k)).collect(),
            alpha: 1e-4,
            divert_alpha: 1e-2,
            max_entities: 100_000,
        }
    }
}

impl EntityParams {
    pub fn validate(&self) -> Result<(), String> {
        if self.thetas.is_empty() || self.thetas.iter().any(|t| !(*t > 0.0 && *t < 1.0)) {
            return Err("entity.thetas must be non-empty, each in (0,1)".into());
        }
        if self.lambdas.is_empty() || self.lambdas.iter().any(|l| !(*l > 0.0 && *l < 1.0)) {
            return Err("entity.lambdas must be non-empty, each in (0,1)".into());
        }
        if !(self.alpha > 0.0 && self.alpha < 1.0) {
            return Err("entity.alpha must be in (0,1)".into());
        }
        if !(self.divert_alpha >= self.alpha && self.divert_alpha < 1.0) {
            return Err("entity.divert_alpha must be in [alpha, 1)".into());
        }
        if self.max_entities < 16 {
            return Err("entity.max_entities must be >= 16".into());
        }
        Ok(())
    }

    fn components(&self) -> usize {
        self.thetas.len() * self.lambdas.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntityLevel {
    /// M crossed 1/divert_alpha: divert / slow the entity, keep observing
    Divert,
    /// M crossed 1/alpha: anytime-valid alarm
    Alarm,
}

/// Emitted once per entity and level, on the first crossing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityReport {
    pub entity: String,
    pub level: EntityLevel,
    /// ln M_t of the mixture at the crossing
    pub log_e: f64,
    /// actions observed for this entity so far
    pub actions: u64,
    /// actions with p ≤ max θ so far
    pub rare_actions: u64,
}

#[derive(Debug, Clone)]
struct EntityState {
    log_m: Vec<f64>,
    actions: u64,
    rare: u64,
    last_seen: u64,
    divert_sent: bool,
    alarm_sent: bool,
}

/// Natural log of the uniform mixture of exp(xs).
fn log_mean_exp(xs: &[f64]) -> f64 {
    let mx = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if mx == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let s: f64 = xs.iter().map(|x| (x - mx).exp()).sum();
    mx + (s / xs.len() as f64).ln()
}

pub struct EntityMonitor {
    p: EntityParams,
    /// per component: (ln(1 + λ(1/θ − 1)), ln(1 − λ)) for a hit / a miss
    steps: Vec<(f64, f64)>,
    theta_of: Vec<f64>,
    log_divert: f64,
    log_alarm: f64,
    max_theta: f64,
    entities: HashMap<String, EntityState>,
    clock: u64,
    evicted: u64,
}

impl EntityMonitor {
    pub fn new(p: EntityParams) -> Self {
        p.validate().expect("invalid entity parameters");
        let mut steps = Vec::with_capacity(p.components());
        let mut theta_of = Vec::with_capacity(p.components());
        for &t in &p.thetas {
            for &l in &p.lambdas {
                steps.push(((l * (1.0 / t - 1.0)).ln_1p(), (-l).ln_1p()));
                theta_of.push(t);
            }
        }
        let max_theta = p.thetas.iter().cloned().fold(0.0, f64::max);
        Self {
            log_divert: (1.0 / p.divert_alpha).ln(),
            log_alarm: (1.0 / p.alpha).ln(),
            steps,
            theta_of,
            max_theta,
            p,
            entities: HashMap::new(),
            clock: 0,
            evicted: 0,
        }
    }

    pub fn params(&self) -> &EntityParams {
        &self.p
    }

    pub fn len(&self) -> usize {
        self.entities.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    pub fn evicted(&self) -> u64 {
        self.evicted
    }

    /// Current ln M of an entity (None if not tracked).
    pub fn log_e(&self, entity: &str) -> Option<f64> {
        self.entities.get(entity).map(|s| log_mean_exp(&s.log_m))
    }

    /// The scorer says the entity is over (session closed, process exited).
    pub fn end(&mut self, entity: &str) -> bool {
        self.entities.remove(entity).is_some()
    }

    /// Feed one p-value. Returns the crossings that happened at this step
    /// (at most one Divert and one Alarm per entity over its lifetime).
    pub fn observe(&mut self, entity: &str, p: f64) -> Vec<EntityReport> {
        assert!((0.0..=1.0).contains(&p), "p-value {p} outside [0,1]");
        self.clock += 1;
        if !self.entities.contains_key(entity) && self.entities.len() >= self.p.max_entities {
            self.evict();
        }
        let ncomp = self.steps.len();
        let st = self.entities.entry(entity.to_string()).or_insert_with(|| EntityState {
            log_m: vec![0.0; ncomp],
            actions: 0,
            rare: 0,
            last_seen: 0,
            divert_sent: false,
            alarm_sent: false,
        });
        st.actions += 1;
        st.last_seen = self.clock;
        if p <= self.max_theta {
            st.rare += 1;
        }
        for ((lm, (hit, miss)), &t) in st.log_m.iter_mut().zip(&self.steps).zip(&self.theta_of) {
            *lm += if p <= t { *hit } else { *miss };
        }
        let le = log_mean_exp(&st.log_m);
        let mut out = Vec::new();
        if !st.divert_sent && le >= self.log_divert {
            st.divert_sent = true;
            out.push(EntityReport {
                entity: entity.to_string(),
                level: EntityLevel::Divert,
                log_e: le,
                actions: st.actions,
                rare_actions: st.rare,
            });
        }
        if !st.alarm_sent && le >= self.log_alarm {
            st.alarm_sent = true;
            out.push(EntityReport {
                entity: entity.to_string(),
                level: EntityLevel::Alarm,
                log_e: le,
                actions: st.actions,
                rare_actions: st.rare,
            });
        }
        out
    }

    /// Drop the 1/16 of entities with the least evidence (ties: least recent).
    /// Entities that already raised an alarm have been acted upon and go
    /// first among equals.
    fn evict(&mut self) {
        let n = (self.entities.len() / 16).max(1);
        let mut keyed: Vec<(f64, bool, u64, String)> = self
            .entities
            .iter()
            .map(|(k, s)| (log_mean_exp(&s.log_m), !s.alarm_sent, s.last_seen, k.clone()))
            .collect();
        keyed.sort_by(|a, b| {
            let ea = if a.1 { a.0 } else { f64::NEG_INFINITY };
            let eb = if b.1 { b.0 } else { f64::NEG_INFINITY };
            ea.total_cmp(&eb).then(a.2.cmp(&b.2))
        });
        for (_, _, _, k) in keyed.into_iter().take(n) {
            self.entities.remove(&k);
            self.evicted += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    fn mon(alpha: f64) -> EntityMonitor {
        EntityMonitor::new(EntityParams { alpha, divert_alpha: alpha.max(1e-2), ..Default::default() })
    }

    /// Ville: P(ever alarm) ≤ α for a benign entity, over a long horizon.
    #[test]
    fn null_false_alarm_rate_is_controlled() {
        let mut rng = ChaCha20Rng::seed_from_u64(7);
        let alpha = 0.05;
        let (n_ent, horizon) = (2000, 3000);
        let mut alarms = 0;
        for e in 0..n_ent {
            let mut m = mon(alpha);
            let id = format!("e{e}");
            for _ in 0..horizon {
                let p: f64 = rng.gen::<f64>();
                if m.observe(&id, p).iter().any(|r| r.level == EntityLevel::Alarm) {
                    alarms += 1;
                    break;
                }
            }
        }
        let rate = alarms as f64 / n_ent as f64;
        // binomial sd at 0.05 over 2000 is 0.005: 0.065 is a 3-sigma bound
        assert!(rate <= alpha + 0.015, "false alarm rate {rate} > {alpha}");
    }

    /// The sparse attack of experiment E2 (14 rare actions, no padding) is
    /// caught at α = 1e-4 per entity; spread over a long benign history of
    /// OTHER entities it is still caught, because entities are independent.
    #[test]
    fn sparse_attack_detected_regardless_of_other_entities() {
        let mut rng = ChaCha20Rng::seed_from_u64(11);
        let mut m = mon(1e-4);
        let mut alarm_at = None;
        for k in 0..14 {
            for b in 0..2000 {
                m.observe(&format!("benign{}", b % 50), rng.gen::<f64>());
            }
            let p = 10f64.powf(rng.gen_range(-4.0..-2.0));
            if m.observe("attacker", p).iter().any(|r| r.level == EntityLevel::Alarm) {
                alarm_at = Some(k + 1);
                break;
            }
        }
        assert!(alarm_at.is_some(), "14 rare actions not detected");
    }

    /// Padding law: with rare actions at p ≤ 1e-3, padding of 0.3/θ per
    /// action is still detected with high probability, 3/θ is not.
    #[test]
    fn padding_law_holds() {
        let mut rng = ChaCha20Rng::seed_from_u64(3);
        let run = |m_pad: usize, rng: &mut ChaCha20Rng| -> f64 {
            let trials = 60;
            let mut det = 0;
            for t in 0..trials {
                let mut m = EntityMonitor::new(EntityParams {
                    thetas: vec![1e-3],
                    alpha: 1e-2,
                    divert_alpha: 1e-2,
                    ..Default::default()
                });
                let id = format!("a{t}");
                let mut hit = false;
                'outer: for _ in 0..14 {
                    for _ in 0..m_pad {
                        if m.observe(&id, rng.gen::<f64>()).iter().any(|r| r.level == EntityLevel::Alarm) {
                            hit = true;
                            break 'outer;
                        }
                    }
                    let p = 10f64.powf(rng.gen_range(-4.0..-3.0));
                    if m.observe(&id, p).iter().any(|r| r.level == EntityLevel::Alarm) {
                        hit = true;
                        break;
                    }
                }
                det += hit as usize;
            }
            det as f64 / trials as f64
        };
        let low = run(300, &mut rng);
        let high = run(3000, &mut rng);
        assert!(low >= 0.9, "detection with 0.3/θ padding = {low}");
        assert!(high <= 0.2, "detection with 3/θ padding = {high}");
    }

    #[test]
    fn levels_fire_once_and_in_order() {
        let mut m = mon(1e-4);
        let mut seen = Vec::new();
        for _ in 0..20 {
            for r in m.observe("x", 1e-5) {
                seen.push(r.level);
            }
        }
        assert_eq!(seen, vec![EntityLevel::Divert, EntityLevel::Alarm]);
    }

    #[test]
    fn eviction_spares_entities_with_evidence() {
        let mut m = EntityMonitor::new(EntityParams { max_entities: 64, alpha: 1e-9, divert_alpha: 1e-9, ..Default::default() });
        // the attacker's entity has some evidence but no alarm yet
        m.observe("attacker", 1e-3);
        m.observe("attacker", 1e-3);
        let before = m.log_e("attacker").unwrap();
        assert!(before > 0.0);
        // spray 10k fresh entities with neutral p-values
        for i in 0..10_000 {
            m.observe(&format!("spray{i}"), 0.5);
        }
        assert!(m.len() <= 64);
        assert!(m.evicted() > 0);
        assert_eq!(m.log_e("attacker"), Some(before), "evidence-bearing entity was evicted");
    }

    #[test]
    fn end_forgets_entity() {
        let mut m = mon(1e-4);
        m.observe("s", 0.3);
        assert!(m.end("s"));
        assert!(m.log_e("s").is_none());
    }

    #[test]
    fn params_validation() {
        assert!(EntityParams::default().validate().is_ok());
        assert!(EntityParams { alpha: 0.0, ..Default::default() }.validate().is_err());
        assert!(EntityParams { lambdas: vec![1.0], ..Default::default() }.validate().is_err());
        assert!(EntityParams { divert_alpha: 1e-6, alpha: 1e-4, ..Default::default() }.validate().is_err());
    }
}
