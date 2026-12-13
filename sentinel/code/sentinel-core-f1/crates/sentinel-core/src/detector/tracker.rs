//! Per-cgroup detection pipeline: bytes/tick → block score → conformal
//! p-value → e-detectors, plus the deterministic egress budget.

use super::conformal::Calibration;
use super::dual::{DualModel, DualScorer};
use super::edetector::{PfaDetector, ShiryaevRoberts, DEFAULT_KAPPAS};
use super::kirchhoff::{Kirchhoff, KirchhoffParams};
use serde::{Deserialize, Serialize};

/// Source of tie-breaking randomness for conformal p-values. In production it
/// MUST be unpredictable to the adversary (OS CSPRNG): a predictable U turns
/// the randomized p-value into an oracle an attacker can steer around.
pub trait UniformSource {
    /// Uniform on [0, 1).
    fn next_u01(&mut self) -> f64;
}

/// Kernel CSPRNG via getrandom(2).
#[derive(Debug, Default, Clone, Copy)]
pub struct OsUniform;

impl UniformSource for OsUniform {
    fn next_u01(&mut self) -> f64 {
        let mut b = [0u8; 8];
        getrandom::getrandom(&mut b).expect("getrandom failed");
        // 53 random bits -> [0,1)
        (u64::from_le_bytes(b) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DetectorParams {
    /// SR threshold γ: E[run length to false alarm] ≥ γ blocks
    pub sr_gamma: f64,
    /// PFA target α: P(ever a false alarm) ≤ α (+ δ of the calibration)
    pub pfa_alpha: f64,
    /// DKW failure probability δ of the calibration-conditional correction
    pub delta: f64,
    pub kappas: Vec<f64>,
}

impl Default for DetectorParams {
    fn default() -> Self {
        Self { sr_gamma: 10_000.0, pfa_alpha: 1e-3, delta: 0.01, kappas: DEFAULT_KAPPAS.to_vec() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlarmKind {
    /// Shiryaev–Roberts crossed γ (ARL-controlled)
    ShiryaevRoberts,
    /// max-over-starts e-process crossed 1/α (PFA-controlled)
    Pfa,
    /// deterministic egress budget exceeded
    Kirchhoff,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Alarm {
    pub kind: AlarmKind,
    /// statistic value at the alarm (SR: R, PFA: log-statistic, Kirchhoff: bytes of excess)
    pub value: f64,
    pub threshold: f64,
    /// last block p-value (NaN for Kirchhoff on a non-block tick)
    pub p_value: f64,
    pub blocks: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TickReport {
    pub block_score: Option<f64>,
    pub p_value: Option<f64>,
    pub sr: f64,
    pub pfa_log: f64,
    pub kirchhoff_excess: f64,
    pub alarms: Vec<Alarm>,
}

#[derive(Debug, Clone)]
pub struct CgroupTracker {
    scorer: DualScorer,
    cal: Calibration,
    sr: ShiryaevRoberts,
    pfa: PfaDetector,
    kirch: Kirchhoff,
    blocks: u64,
    last_p: f64,
}

impl CgroupTracker {
    pub fn new(
        model: DualModel,
        cal: Calibration,
        kirch: KirchhoffParams,
        params: &DetectorParams,
    ) -> Self {
        Self {
            scorer: DualScorer::new(model),
            cal,
            sr: ShiryaevRoberts::new(&params.kappas, params.sr_gamma),
            pfa: PfaDetector::new(&params.kappas, params.pfa_alpha),
            kirch: Kirchhoff::new(kirch),
            blocks: 0,
            last_p: f64::NAN,
        }
    }

    /// Feed the egress bytes of one tick.
    pub fn tick<U: UniformSource>(&mut self, bytes: f64, rng: &mut U) -> TickReport {
        let mut rep = TickReport::default();
        let bytes = bytes.max(0.0);

        if self.kirch.update(bytes) {
            rep.alarms.push(Alarm {
                kind: AlarmKind::Kirchhoff,
                value: self.kirch.excess(),
                threshold: self.kirch.params().e_max,
                p_value: f64::NAN,
                blocks: self.blocks,
            });
            self.kirch.reset();
        }
        rep.kirchhoff_excess = self.kirch.excess();

        if let Some(s) = self.scorer.push((1.0 + bytes).ln()) {
            self.blocks += 1;
            let p = self.cal.p_value(s, rng.next_u01());
            self.last_p = p;
            rep.block_score = Some(s);
            rep.p_value = Some(p);
            if self.sr.update(p) {
                rep.alarms.push(Alarm {
                    kind: AlarmKind::ShiryaevRoberts,
                    value: self.sr.statistic(),
                    threshold: self.sr.threshold(),
                    p_value: p,
                    blocks: self.blocks,
                });
                self.sr.reset();
            }
            if self.pfa.update(p) {
                rep.alarms.push(Alarm {
                    kind: AlarmKind::Pfa,
                    value: self.pfa.log_statistic(),
                    threshold: self.pfa.log_threshold(),
                    p_value: p,
                    blocks: self.blocks,
                });
                self.pfa.reset();
            }
        }
        rep.sr = self.sr.statistic();
        rep.pfa_log = self.pfa.log_statistic();
        rep
    }

    /// Forget all accumulated evidence (Kirchhoff excess, SR and PFA
    /// statistics, the partial block). Used when an administrator lifts a
    /// quarantine: the decision was reviewed, so the evidence that led to it
    /// must not immediately re-trigger it. The calibration is untouched.
    pub fn reset(&mut self) {
        self.kirch.reset();
        self.sr.reset();
        self.pfa.reset();
        self.scorer = DualScorer::new(self.scorer.model().clone());
    }

    pub fn blocks(&self) -> u64 {
        self.blocks
    }

    pub fn calibration(&self) -> &Calibration {
        &self.cal
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::kirchhoff::KirchhoffParams;

    struct Lcg(u64);
    impl UniformSource for Lcg {
        fn next_u01(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn os_uniform_in_range() {
        let mut r = OsUniform;
        for _ in 0..1000 {
            let u = r.next_u01();
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn exfil_burst_alarms() {
        // deterministic pseudo-traffic around 2 KB/tick
        let mut g = Lcg(9);
        let base: Vec<f64> = (0..40_000).map(|_| 2000.0 * (0.5 + g.next_u01())).collect();
        let block = 20;
        let fit_n = 10_000;
        let model = DualModel::fit(&base[..fit_n], block).unwrap();
        let cal = Calibration::new(model.block_scores(&base[fit_n..]), 0.01).unwrap();
        let kp = KirchhoffParams::fit(&base, 0.99, 0.99, 1.2, 4096.0);
        let mut t = CgroupTracker::new(model, cal, kp, &DetectorParams::default());
        let mut rng = Lcg(77);
        for _ in 0..2000 {
            let r = t.tick(2000.0 * (0.5 + g.next_u01()), &mut rng);
            assert!(r.alarms.is_empty(), "false alarm on calibration-like traffic");
        }
        let mut got = None;
        for i in 0..2000 {
            let r = t.tick(2000.0 * (0.5 + g.next_u01()) + 50_000.0, &mut rng);
            if let Some(a) = r.alarms.first() {
                got = Some((i, a.kind));
                break;
            }
        }
        let (i, kind) = got.expect("no alarm under 50 KB/tick extra egress");
        assert_eq!(kind, AlarmKind::Kirchhoff);
        assert!(i < 5);
    }
}
