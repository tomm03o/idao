//! Anytime-valid change detectors driven by e-values.
//!
//! Input: a stream of p-values p_1, p_2, … that are super-uniform and
//! independent under the null (see `conformal`). Each p-value is turned into
//! an e-value with the power calibrators f_κ(p) = κ p^(κ-1), κ ∈ (0,1), which
//! are decreasing and integrate to 1 on [0,1], hence E[f_κ(p)] ≤ 1 for any
//! super-uniform p.
//!
//! Two stopping rules are provided, with different guarantees:
//!
//! * `ShiryaevRoberts`: R_m^κ = (R_{m-1}^κ + 1) · f_κ(p_m), R = mean over κ.
//!   Under the null R_m − m is a supermartingale, so by optional stopping the
//!   alarm time τ = inf{m : R_m ≥ γ} satisfies E[τ] ≥ γ (average run length)
//!   and P(τ ≤ M) ≤ M/γ for every horizon M.
//!
//! * `PfaDetector`: controls the probability of EVER raising a false alarm,
//!   P(τ < ∞) ≤ α. For each start k the product Π_{j=k..m} e_j is a test
//!   martingale; with weights w_k = 6/(π² k²) (Σ w_k = 1) and a union bound
//!   over k, alarming when max_k w_k Π_{j=k..m} e_j ≥ 1/α has false-alarm
//!   probability ≤ Σ_k w_k α = α by Ville's inequality. Note this is the MAX
//!   over k, not the weighted sum the v4 draft uses (the sum is not a
//!   supermartingale: E[M_m | F_{m-1}] ≤ M_{m-1} + w_m). In log space the max
//!   is maintained in O(1): log Π_{k..m} = S_m − S_{k−1} with S the running
//!   sum of log e, so max_k(log w_k − S_{k−1}) is a running maximum.
//!
//! Neither rule needs the null distribution: validity comes only from the
//! super-uniformity of the p-values.

use std::f64::consts::PI;

/// Default calibrator exponents (the mixture used in the design document).
pub const DEFAULT_KAPPAS: [f64; 3] = [0.2, 0.5, 0.8];

#[inline]
pub fn calibrate(kappa: f64, p: f64) -> f64 {
    debug_assert!(kappa > 0.0 && kappa < 1.0);
    let p = p.max(f64::MIN_POSITIVE);
    kappa * p.powf(kappa - 1.0)
}

#[inline]
pub fn mixture_e(kappas: &[f64], p: f64) -> f64 {
    kappas.iter().map(|&k| calibrate(k, p)).sum::<f64>() / kappas.len() as f64
}

fn check_kappas(kappas: &[f64]) {
    assert!(!kappas.is_empty(), "at least one calibrator exponent");
    for &k in kappas {
        assert!(k > 0.0 && k < 1.0, "calibrator exponent {k} outside (0,1)");
    }
}

#[derive(Debug, Clone)]
pub struct ShiryaevRoberts {
    kappas: Vec<f64>,
    r: Vec<f64>,
    gamma: f64,
    steps: u64,
}

impl ShiryaevRoberts {
    pub fn new(kappas: &[f64], gamma: f64) -> Self {
        check_kappas(kappas);
        assert!(gamma >= 1.0, "threshold must be >= 1");
        Self { kappas: kappas.to_vec(), r: vec![0.0; kappas.len()], gamma, steps: 0 }
    }

    /// Feed one p-value. Returns true when the statistic crosses the threshold.
    pub fn update(&mut self, p: f64) -> bool {
        self.steps += 1;
        for (r, &k) in self.r.iter_mut().zip(&self.kappas) {
            *r = (*r + 1.0) * calibrate(k, p);
            if !r.is_finite() {
                *r = f64::MAX;
            }
        }
        self.statistic() >= self.gamma
    }

    pub fn statistic(&self) -> f64 {
        self.r.iter().sum::<f64>() / self.r.len() as f64
    }

    pub fn threshold(&self) -> f64 {
        self.gamma
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Restart after an alarm has been handled.
    pub fn reset(&mut self) {
        self.r.iter_mut().for_each(|r| *r = 0.0);
        self.steps = 0;
    }
}

/// CUSUM-type e-detector: C_m = max(1, C_{m-1}) · e_m (no formal ARL claim
/// is made for the mixture; kept as a fast-reacting companion statistic).
#[derive(Debug, Clone)]
pub struct ECusum {
    kappas: Vec<f64>,
    c: f64,
}

impl ECusum {
    pub fn new(kappas: &[f64]) -> Self {
        check_kappas(kappas);
        Self { kappas: kappas.to_vec(), c: 0.0 }
    }

    pub fn update(&mut self, p: f64) -> f64 {
        self.c = self.c.max(1.0) * mixture_e(&self.kappas, p);
        if !self.c.is_finite() {
            self.c = f64::MAX;
        }
        self.c
    }

    pub fn statistic(&self) -> f64 {
        self.c
    }

    pub fn reset(&mut self) {
        self.c = 0.0;
    }
}

#[derive(Debug, Clone)]
pub struct PfaDetector {
    kappas: Vec<f64>,
    log_alpha_inv: f64,
    s: f64,         // S_m = Σ_{j≤m} log e_j
    best: f64,      // max_{k≤m} (log w_k − S_{k−1})
    m: u64,
}

impl PfaDetector {
    pub fn new(kappas: &[f64], alpha: f64) -> Self {
        check_kappas(kappas);
        assert!(alpha > 0.0 && alpha < 1.0, "alpha must be in (0,1)");
        Self {
            kappas: kappas.to_vec(),
            log_alpha_inv: (1.0 / alpha).ln(),
            s: 0.0,
            best: f64::NEG_INFINITY,
            m: 0,
        }
    }

    #[inline]
    fn log_w(k: u64) -> f64 {
        (6.0 / (PI * PI)).ln() - 2.0 * (k as f64).ln()
    }

    pub fn update(&mut self, p: f64) -> bool {
        self.m += 1;
        // the new start k = m uses S_{m-1}, i.e. self.s before this update
        self.best = self.best.max(Self::log_w(self.m) - self.s);
        self.s += mixture_e(&self.kappas, p).ln();
        self.log_statistic() >= self.log_alpha_inv
    }

    /// log max_k w_k Π_{j=k..m} e_j
    pub fn log_statistic(&self) -> f64 {
        self.s + self.best
    }

    /// Alarm threshold on the log statistic: ln(1/alpha).
    pub fn log_threshold(&self) -> f64 {
        self.log_alpha_inv
    }

    pub fn steps(&self) -> u64 {
        self.m
    }

    pub fn reset(&mut self) {
        self.s = 0.0;
        self.best = f64::NEG_INFINITY;
        self.m = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn calibrators_integrate_to_one() {
        // ∫_a^1 κ p^(κ-1) dp = 1 − a^κ → 1 as a → 0. Check the numeric
        // integral on [a, 1] against the closed form (Simpson, log grid).
        for &k in &DEFAULT_KAPPAS {
            let a: f64 = 1e-6;
            let n = 200_000;
            let (la, lb) = (a.ln(), 0.0f64);
            let h = (lb - la) / n as f64;
            // substitute p = e^t: ∫ f(e^t) e^t dt
            let g = |t: f64| calibrate(k, t.exp()) * t.exp();
            let mut acc = g(la) + g(lb);
            for i in 1..n {
                let t = la + i as f64 * h;
                acc += if i % 2 == 1 { 4.0 } else { 2.0 } * g(t);
            }
            let integral = acc * h / 3.0;
            let exact = 1.0 - a.powf(k);
            assert!((integral - exact).abs() < 1e-9, "kappa={k} {integral} vs {exact}");
        }
    }

    #[test]
    fn pfa_max_matches_bruteforce() {
        let mut rng = ChaCha20Rng::seed_from_u64(1);
        let mut d = PfaDetector::new(&DEFAULT_KAPPAS, 0.01);
        let mut es = Vec::new();
        for _ in 0..300 {
            let p: f64 = rng.gen::<f64>().max(1e-9);
            d.update(p);
            es.push(mixture_e(&DEFAULT_KAPPAS, p).ln());
            let m = es.len();
            let mut best = f64::NEG_INFINITY;
            for k in 1..=m {
                let lp: f64 = es[k - 1..].iter().sum();
                best = best.max(PfaDetector::log_w(k as u64) + lp);
            }
            assert!((best - d.log_statistic()).abs() < 1e-9);
        }
    }

    /// Under uniform p-values the SR alarm rate up to horizon M obeys M/γ.
    #[test]
    fn sr_false_alarm_bound_holds() {
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let (gamma, horizon, reps) = (200.0, 50, 4000);
        let mut alarms = 0;
        for _ in 0..reps {
            let mut sr = ShiryaevRoberts::new(&DEFAULT_KAPPAS, gamma);
            if (0..horizon).any(|_| sr.update(rng.gen())) {
                alarms += 1;
            }
        }
        let rate = alarms as f64 / reps as f64;
        assert!(rate <= horizon as f64 / gamma, "rate {rate}");
    }

    #[test]
    fn pfa_bound_holds() {
        let mut rng = ChaCha20Rng::seed_from_u64(3);
        let (alpha, horizon, reps) = (0.05, 500, 3000);
        let mut alarms = 0;
        for _ in 0..reps {
            let mut d = PfaDetector::new(&DEFAULT_KAPPAS, alpha);
            if (0..horizon).any(|_| d.update(rng.gen())) {
                alarms += 1;
            }
        }
        let rate = alarms as f64 / reps as f64;
        let se = (alpha * (1.0 - alpha) / reps as f64).sqrt();
        assert!(rate <= alpha + 3.0 * se, "rate {rate}");
    }

    #[test]
    fn detects_small_p_values_quickly() {
        let mut sr = ShiryaevRoberts::new(&DEFAULT_KAPPAS, 1000.0);
        let n = (1..100).find(|_| sr.update(0.01)).unwrap();
        assert!(n < 10, "took {n}");
    }
}
