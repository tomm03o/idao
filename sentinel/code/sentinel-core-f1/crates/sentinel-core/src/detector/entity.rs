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
//! **Measured limit of the guarantee (experiment X3, real sgym traces).** The
//! conditional super-uniformity above is what Ville needs, and a real scorer
//! gives only *marginal* validity: its p-values were super-uniform one by one
//! (P(p ≤ 1e-3) = 0.16 %), but surprising actions of a benign session come in
//! clusters, and 0.70 % of benign sessions crossed 1/α = 1e4 instead of
//! ≤ 0.01 %. So the 1/α threshold alone must not revoke anything. The fix is a
//! second, entity-level conformal step: record sup_t ln M_t of benign entities
//! of this host, and set each threshold to the conformal upper quantile of
//! those sups, never below the Ville threshold ([`EntityCalibration`]). That
//! needs only exchangeability of whole benign sessions, which is far weaker,
//! and restored 0.02 % at α = 1e-4 on held-out hosts. A level whose
//! calibration is missing or too small reports `calibrated = false`, and the
//! gate does not revoke on it.
//!
//! Memory is bounded: when `max_entities` is reached, the entities with the
//! least evidence are evicted first, so spraying fresh entities cannot push
//! an entity that is accumulating evidence out of the table.

use crate::keys::{HybridSignature, PublicKey, SecretKey};
use anyhow::{bail, Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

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
    /// the threshold of this level comes from a verified entity-level
    /// calibration (false = Ville threshold only, not valid on its own for
    /// real scorers: see the module doc)
    pub calibrated: bool,
}

/// What is left of an entity when the scorer ends it: the calibration sample.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityEnd {
    pub entity: String,
    /// sup over the entity's life of ln M_t (0 at start, so ≥ 0)
    pub sup_log_e: f64,
    pub actions: u64,
    pub rare_actions: u64,
}

#[derive(Debug, Clone)]
struct EntityState {
    sup: f64,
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
    divert_calibrated: bool,
    alarm_calibrated: bool,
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
            divert_calibrated: false,
            alarm_calibrated: false,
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

    /// Install entity-level thresholds. The calibration must have been built
    /// with exactly these parameters (same grid, same levels).
    pub fn apply_calibration(&mut self, c: &EntityCalibration) -> Result<()> {
        if c.params != self.p {
            bail!("entity calibration was built with different [entity] parameters");
        }
        self.log_divert = c.log_divert;
        self.divert_calibrated = c.divert_calibrated;
        self.log_alarm = c.log_alarm;
        self.alarm_calibrated = c.alarm_calibrated;
        Ok(())
    }

    /// (ln threshold, calibrated) of the divert and alarm levels.
    pub fn thresholds(&self) -> ((f64, bool), (f64, bool)) {
        ((self.log_divert, self.divert_calibrated), (self.log_alarm, self.alarm_calibrated))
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
    /// Returns its calibration sample.
    pub fn end(&mut self, entity: &str) -> Option<EntityEnd> {
        self.entities.remove(entity).map(|s| EntityEnd {
            entity: entity.to_string(),
            sup_log_e: s.sup,
            actions: s.actions,
            rare_actions: s.rare,
        })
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
            sup: 0.0,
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
        st.sup = st.sup.max(le);
        let mut out = Vec::new();
        // strict: the conformal bound is P(sup_new > q) ≤ a; Ville's bound for
        // ≥ implies it for > as well
        if !st.divert_sent && le > self.log_divert {
            st.divert_sent = true;
            out.push(EntityReport {
                entity: entity.to_string(),
                level: EntityLevel::Divert,
                log_e: le,
                actions: st.actions,
                rare_actions: st.rare,
                calibrated: self.divert_calibrated,
            });
        }
        if !st.alarm_sent && le > self.log_alarm {
            st.alarm_sent = true;
            out.push(EntityReport {
                entity: entity.to_string(),
                level: EntityLevel::Alarm,
                log_e: le,
                actions: st.actions,
                rare_actions: st.rare,
                calibrated: self.alarm_calibrated,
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

pub const ENTITY_CAL_DOMAIN: &[u8] = b"sentinel/entity-calibration/v1";
pub const ENTITY_CAL_VERSION: u32 = 1;

/// Entity-level conformal thresholds, built from the sup ln M of benign
/// entities recorded on this host during a window the operator attests clean.
///
/// For a level with false-alarm target a and n exchangeable benign sups,
/// k = ⌈(n + 1)(1 − a)⌉ and q = the k-th smallest sup. A new benign entity
/// then has P(sup > q) ≤ a (marginally over the calibration draw). The
/// threshold used is max(ln(1/a), q): never below Ville. If k > n the sample
/// is too small to certify a, and the level stays on the Ville threshold with
/// `calibrated = false` (the gate then does not revoke on it).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EntityCalibration {
    pub version: u32,
    pub params: EntityParams,
    /// number of benign entities in the sample
    pub n: usize,
    pub log_divert: f64,
    pub divert_calibrated: bool,
    pub log_alarm: f64,
    pub alarm_calibrated: bool,
    /// raw conformal quantiles (None = sample too small for that level)
    pub q_divert: Option<f64>,
    pub q_alarm: Option<f64>,
    /// smallest n that certifies the alarm level: ⌈1/alpha⌉ − 1
    pub n_needed_for_alarm: usize,
    pub created_unix: u64,
    /// free text from the operator (host, window)
    pub note: String,
}

/// k-th smallest of the sorted sample with k = ⌈(n+1)(1−a)⌉, None if k > n.
pub fn conformal_upper(sorted: &[f64], a: f64) -> Option<f64> {
    let n = sorted.len();
    let k = ((n as f64 + 1.0) * (1.0 - a)).ceil() as usize;
    if k == 0 {
        return sorted.first().copied();
    }
    if k > n {
        return None;
    }
    Some(sorted[k - 1])
}

impl EntityCalibration {
    pub fn from_sups(params: &EntityParams, sups: &[f64], created_unix: u64, note: String) -> Result<Self> {
        params.validate().map_err(|e| anyhow::anyhow!(e))?;
        if sups.is_empty() {
            bail!("no benign entities in the calibration sample");
        }
        if let Some(x) = sups.iter().find(|x| !x.is_finite() || **x < 0.0) {
            bail!("invalid sup ln e {x} in the calibration sample");
        }
        let mut v = sups.to_vec();
        v.sort_by(f64::total_cmp);
        let ville_d = (1.0 / params.divert_alpha).ln();
        let ville_a = (1.0 / params.alpha).ln();
        let q_divert = conformal_upper(&v, params.divert_alpha);
        let q_alarm = conformal_upper(&v, params.alpha);
        Ok(Self {
            version: ENTITY_CAL_VERSION,
            params: params.clone(),
            n: v.len(),
            log_divert: q_divert.map_or(ville_d, |q| q.max(ville_d)),
            divert_calibrated: q_divert.is_some(),
            log_alarm: q_alarm.map_or(ville_a, |q| q.max(ville_a)),
            alarm_calibrated: q_alarm.is_some(),
            q_divert,
            q_alarm,
            n_needed_for_alarm: ((1.0 / params.alpha).ceil() as usize).saturating_sub(1),
            created_unix,
            note,
        })
    }

    pub fn sign(&self, sk: &SecretKey) -> Result<SignedEntityCalibration> {
        let payload = serde_json::to_vec(self)?;
        let signature = sk.sign(ENTITY_CAL_DOMAIN, &payload)?;
        Ok(SignedEntityCalibration {
            payload: base64::engine::general_purpose::STANDARD.encode(&payload),
            signature,
        })
    }
}

/// On-disk form: the exact signed bytes (base64) plus the hybrid signature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignedEntityCalibration {
    pub payload: String,
    pub signature: HybridSignature,
}

impl SignedEntityCalibration {
    pub fn verify(&self, pk: &PublicKey) -> Result<EntityCalibration> {
        let payload = base64::engine::general_purpose::STANDARD
            .decode(&self.payload)
            .context("entity calibration payload is not base64")?;
        pk.verify(ENTITY_CAL_DOMAIN, &payload, &self.signature)
            .context("entity calibration signature verification failed")?;
        let c: EntityCalibration = serde_json::from_slice(&payload)?;
        if c.version != ENTITY_CAL_VERSION {
            bail!("unsupported entity calibration version {}", c.version);
        }
        let ville_d = (1.0 / c.params.divert_alpha).ln();
        let ville_a = (1.0 / c.params.alpha).ln();
        if !(c.log_divert >= ville_d && c.log_alarm >= ville_a) || !c.log_divert.is_finite() || !c.log_alarm.is_finite() {
            bail!("entity calibration has thresholds below the Ville thresholds");
        }
        Ok(c)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_string(self)? + "\n").with_context(|| format!("writing {}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Ok(serde_json::from_str(&s)?)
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
        m.observe("s", 1e-3);
        m.observe("s", 0.9);
        let end = m.end("s").unwrap();
        assert_eq!(end.actions, 2);
        assert!(end.sup_log_e > 0.0, "sup keeps the peak, not the last value");
        assert!(m.log_e("s").is_none());
        assert!(m.end("s").is_none());
    }

    /// The X3 failure mode in miniature: benign sessions whose surprising
    /// actions come in bursts (marginally valid p, conditionally not). The
    /// Ville threshold over-alarms; the entity-level calibration restores the
    /// target on fresh sessions from the same process.
    #[test]
    fn calibration_restores_false_alarm_rate_under_bursty_null() {
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let params = EntityParams { alpha: 1e-3, divert_alpha: 1e-2, ..Default::default() };
        // marginally uniform p (mixture of U(0,1) and bursts that are rare in
        // aggregate), with a per-session regime: 5 % of sessions are "novel"
        // and emit bursts of small p — like developer sessions on a devbox
        let session = |rng: &mut ChaCha20Rng| -> Vec<f64> {
            let novel = rng.gen::<f64>() < 0.05;
            (0..200)
                .map(|_| if novel && rng.gen::<f64>() < 0.08 { rng.gen::<f64>() * 2e-3 } else { rng.gen::<f64>() })
                .collect()
        };
        let sup_of = |ps: &[f64]| -> f64 {
            let mut m = EntityMonitor::new(params.clone());
            for &p in ps {
                m.observe("e", p);
            }
            m.end("e").unwrap().sup_log_e
        };
        let cal: Vec<f64> = (0..5000).map(|_| sup_of(&session(&mut rng))).collect();
        let c = EntityCalibration::from_sups(&params, &cal, 0, String::new()).unwrap();
        assert!(c.divert_calibrated && c.alarm_calibrated);
        let test: Vec<f64> = (0..20000).map(|_| sup_of(&session(&mut rng))).collect();
        let ville = test.iter().filter(|s| **s > (1.0 / params.alpha).ln()).count() as f64 / test.len() as f64;
        let calib = test.iter().filter(|s| **s > c.log_alarm).count() as f64 / test.len() as f64;
        assert!(ville > 5.0 * params.alpha, "the bursty null should break Ville here ({ville})");
        // binomial sd at 1e-3 over 2e4 ≈ 2.2e-4; allow the calibration-draw slack
        assert!(calib <= params.alpha + 1e-3, "calibrated rate {calib}");
    }

    #[test]
    fn calibration_too_small_stays_uncalibrated_and_signed_roundtrip() {
        let params = EntityParams::default(); // alpha 1e-4 needs 9999 sessions
        let sups: Vec<f64> = (0..500).map(|i| i as f64 / 100.0).collect();
        let c = EntityCalibration::from_sups(&params, &sups, 1, "t".into()).unwrap();
        assert!(c.divert_calibrated);
        assert!(!c.alarm_calibrated);
        assert_eq!(c.n_needed_for_alarm, 9999);
        assert_eq!(c.log_alarm, (1e4f64).ln());
        assert!(c.log_divert >= (100f64).ln());
        let sk = SecretKey::generate().unwrap();
        let signed = c.sign(&sk).unwrap();
        assert_eq!(signed.verify(&sk.public()).unwrap(), c);
        let other = SecretKey::generate().unwrap();
        assert!(signed.verify(&other.public()).is_err());
        let mut m = EntityMonitor::new(params.clone());
        m.apply_calibration(&c).unwrap();
        let mut seen = Vec::new();
        for _ in 0..40 {
            seen.extend(m.observe("x", 1e-5));
        }
        assert_eq!(seen.len(), 2);
        assert!(seen[0].calibrated && !seen[1].calibrated);
        let mut wrong = EntityMonitor::new(EntityParams { alpha: 1e-3, ..Default::default() });
        assert!(wrong.apply_calibration(&c).is_err());
        assert!(EntityCalibration::from_sups(&params, &[], 0, String::new()).is_err());
        assert!(EntityCalibration::from_sups(&params, &[f64::NAN], 0, String::new()).is_err());
    }

    #[test]
    fn conformal_upper_index() {
        let v: Vec<f64> = (1..=99).map(|i| i as f64).collect();
        assert_eq!(conformal_upper(&v, 0.1), Some(90.0)); // k = ceil(100*0.9) = 90
        assert_eq!(conformal_upper(&v, 0.01), Some(99.0)); // k = 99
        assert_eq!(conformal_upper(&v, 0.005), None); // k = 100 > 99
    }

    #[test]
    fn params_validation() {
        assert!(EntityParams::default().validate().is_ok());
        assert!(EntityParams { alpha: 0.0, ..Default::default() }.validate().is_err());
        assert!(EntityParams { lambdas: vec![1.0], ..Default::default() }.validate().is_err());
        assert!(EntityParams { divert_alpha: 1e-6, alpha: 1e-4, ..Default::default() }.validate().is_err());
    }
}
