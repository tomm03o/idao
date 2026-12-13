//! Calibration-conditional conformal p-values.
//!
//! The v4 draft computes the classic randomized conformal p-value against a
//! FIXED reference set and then multiplies e-values across many test points.
//! That is not valid as written: with a fixed calibration set the test
//! p-values are only *marginally* super-uniform; conditionally on the
//! calibration set they are not, so the product is not a test martingale and
//! Ville's inequality does not apply.
//!
//! Fix (one-sided DKW / Massart bound). Let G(s) = P(S > s) be the true null
//! survival function and Ĝ_n(s) = #{i : S_i > s} / n its empirical version on
//! the n calibration scores. Massart's one-sided DKW inequality gives
//!
//! ```text
//! P( sup_s [G(s) - Ĝ_n(s)] > ε ) ≤ exp(-2 n ε²).
//! ```
//!
//! Choosing ε = sqrt(ln(1/δ) / (2n)), with probability ≥ 1-δ over the draw of
//! the calibration set we have Ĝ_n(s) ≥ G(s) - ε for every s. The randomized
//! conformal p-value p = (#{S_i > s} + U·(#{S_i = s} + 1)) / (n+1) satisfies
//! p ≥ n/(n+1) · Ĝ_n(s), hence on that event
//!
//! ```text
//! p_adj := min(1, (n+1)/n · p + ε) ≥ G(s).
//! ```
//!
//! For a fresh null score S, G(S) is super-uniform (probability integral
//! transform of the survival function), so P(p_adj ≤ t | calibration) ≤ t for
//! all t: p_adj is a valid p-value CONDITIONALLY on the calibration set, and
//! i.i.d. null test blocks give independent valid p-values. The price is a
//! floor p_adj ≥ ε, i.e. a cap on per-block evidence; with n = 2 500 and
//! δ = 0.01, ε ≈ 0.030.

use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum CalibrationError {
    #[error("calibration needs at least {min} scores, got {got}")]
    TooFew { min: usize, got: usize },
    #[error("calibration score #{0} is not finite")]
    NonFinite(usize),
    #[error("delta must be in (0, 1), got {0}")]
    BadDelta(f64),
}

/// Minimum calibration size accepted. Below this the DKW margin exceeds 0.15
/// (δ = 0.01) and per-block evidence is capped so low that detection becomes
/// meaningless.
pub const MIN_CALIBRATION: usize = 100;

#[derive(Debug, Clone)]
pub struct Calibration {
    sorted: Vec<f64>,
    eps: f64,
    delta: f64,
}

impl Calibration {
    pub fn new(mut scores: Vec<f64>, delta: f64) -> Result<Self, CalibrationError> {
        if !(delta > 0.0 && delta < 1.0) {
            return Err(CalibrationError::BadDelta(delta));
        }
        if scores.len() < MIN_CALIBRATION {
            return Err(CalibrationError::TooFew { min: MIN_CALIBRATION, got: scores.len() });
        }
        if let Some(i) = scores.iter().position(|s| !s.is_finite()) {
            return Err(CalibrationError::NonFinite(i));
        }
        scores.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let n = scores.len() as f64;
        let eps = ((1.0 / delta).ln() / (2.0 * n)).sqrt();
        Ok(Self { sorted: scores, eps, delta })
    }

    pub fn len(&self) -> usize {
        self.sorted.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sorted.is_empty()
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn delta(&self) -> f64 {
        self.delta
    }

    pub fn scores(&self) -> &[f64] {
        &self.sorted
    }

    /// Unadjusted randomized conformal p-value (marginally valid only).
    /// `u` must be uniform on [0, 1) and drawn independently of everything
    /// the adversary can observe.
    pub fn p_marginal(&self, s: f64, u: f64) -> f64 {
        debug_assert!((0.0..1.0).contains(&u));
        let n = self.sorted.len();
        // first index with score > s  ->  #{S_i <= s}
        let le = self.sorted.partition_point(|&x| x <= s);
        // first index with score >= s ->  #{S_i < s}
        let lt = self.sorted.partition_point(|&x| x < s);
        let gt = n - le;
        let eq = le - lt;
        (gt as f64 + u * (eq as f64 + 1.0)) / (n as f64 + 1.0)
    }

    /// Calibration-conditionally valid p-value (see module docs).
    pub fn p_value(&self, s: f64, u: f64) -> f64 {
        let n = self.sorted.len() as f64;
        let p = self.p_marginal(s, u);
        ((n + 1.0) / n * p + self.eps).min(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn rejects_bad_input() {
        assert!(matches!(Calibration::new(vec![0.0; 10], 0.01), Err(CalibrationError::TooFew { .. })));
        let mut v = vec![0.0; 200];
        v[3] = f64::NAN;
        assert_eq!(Calibration::new(v, 0.01).unwrap_err(), CalibrationError::NonFinite(3));
        assert!(Calibration::new(vec![0.0; 200], 1.0).is_err());
    }

    #[test]
    fn ties_are_randomized() {
        let c = Calibration::new(vec![1.0; 200], 0.01).unwrap();
        // all scores equal: p_marginal = u * 201 / 201 = u
        for &u in &[0.0, 0.25, 0.5, 0.999] {
            assert!((c.p_marginal(1.0, u) - u).abs() < 1e-12);
        }
        assert!((c.p_marginal(2.0, 0.5) - 0.5 / 201.0).abs() < 1e-12);
        assert!((c.p_marginal(0.0, 0.0) - 200.0 / 201.0).abs() < 1e-12);
    }

    /// Conditional validity: for a FIXED calibration draw, the empirical CDF
    /// of p_value on fresh null data stays below the diagonal.
    #[test]
    fn conditional_super_uniformity() {
        let mut rng = ChaCha20Rng::seed_from_u64(7);
        for trial in 0..20 {
            let cal: Vec<f64> = (0..300).map(|_| rng.gen::<f64>().powi(3)).collect();
            let c = Calibration::new(cal, 0.01).unwrap();
            let m = 20_000;
            let ps: Vec<f64> = (0..m)
                .map(|_| c.p_value(rng.gen::<f64>().powi(3), rng.gen()))
                .collect();
            for &t in &[0.01, 0.05, 0.1, 0.2, 0.5] {
                let frac = ps.iter().filter(|&&p| p <= t).count() as f64 / m as f64;
                // allow Monte Carlo slack of 4 standard errors
                let se = (t * (1.0 - t) / m as f64).sqrt();
                assert!(frac <= t + 4.0 * se, "trial {trial} t={t} frac={frac}");
            }
        }
    }
}
