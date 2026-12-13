//! Dual-channel block score.
//!
//! Per tick the agent observes x_t = ln(1 + bytes_out_t) for a cgroup. Raw
//! traffic is autocorrelated (bursty), which breaks any detector that assumes
//! independent observations. We therefore score non-overlapping blocks of B
//! ticks with two complementary components:
//!
//! * whitened:  u_t = (x̃_t − φ x̃_{t−1}) / sqrt(1 − φ²), x̃ = (x − μ)/σ.
//!   AR(1) pre-whitening removes short-range correlation and reacts to fast
//!   changes, but attenuates slow level shifts by sqrt((1−φ)/(1+φ)).
//! * raw level: the block mean of x̃, which keeps full sensitivity to slow
//!   drift (the "boiling frog").
//!
//! S = ½·mean_B(u)/sd(mean_B(u)) + ½·mean_B(x̃)/sd(mean_B(x̃)).
//!
//! All parameters (μ, σ, φ, the two block-mean scales) are estimated on a FIT
//! split that is disjoint from the CALIBRATION split whose scores feed the
//! conformal p-values (split conformal): otherwise reference and test scores
//! would not be exchangeable. Larger S means "more egress than normal"; the
//! detector is one-sided on purpose (exfiltration adds bytes).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Floors that keep the model defined on idle cgroups (constant zero traffic).
pub const SIGMA_FLOOR: f64 = 1e-3;
pub const SD_FLOOR: f64 = 1e-6;
pub const PHI_CLAMP: f64 = 0.95;

#[derive(Debug, Error, PartialEq)]
pub enum FitError {
    #[error("block size must be >= 2")]
    BlockTooSmall,
    #[error("need at least {need} ticks to fit, got {got}")]
    TooShort { need: usize, got: usize },
    #[error("tick #{0} is not finite")]
    NonFinite(usize),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DualModel {
    pub block: usize,
    pub mu: f64,
    pub sigma: f64,
    pub phi: f64,
    pub sd_mean_u: f64,
    pub sd_mean_x: f64,
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn sd(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return 0.0;
    }
    let m = mean(v);
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

impl DualModel {
    /// Minimum number of blocks needed to estimate the block-mean scales.
    pub const MIN_FIT_BLOCKS: usize = 8;

    pub fn fit(ticks: &[f64], block: usize) -> Result<Self, FitError> {
        if block < 2 {
            return Err(FitError::BlockTooSmall);
        }
        let need = block * Self::MIN_FIT_BLOCKS;
        if ticks.len() < need {
            return Err(FitError::TooShort { need, got: ticks.len() });
        }
        if let Some(i) = ticks.iter().position(|x| !x.is_finite()) {
            return Err(FitError::NonFinite(i));
        }
        let mu = mean(ticks);
        let sigma = sd(ticks).max(SIGMA_FLOOR);
        let z: Vec<f64> = ticks.iter().map(|x| (x - mu) / sigma).collect();
        let num: f64 = z.windows(2).map(|w| w[0] * w[1]).sum();
        let den: f64 = z.iter().map(|v| v * v).sum();
        let phi = if den > 0.0 { (num / den).clamp(-PHI_CLAMP, PHI_CLAMP) } else { 0.0 };

        let mut m = DualModel { block, mu, sigma, phi, sd_mean_u: 1.0, sd_mean_x: 1.0 };
        let (mu_blocks, mx_blocks) = m.block_components(ticks);
        m.sd_mean_u = sd(&mu_blocks).max(SD_FLOOR);
        m.sd_mean_x = sd(&mx_blocks).max(SD_FLOOR);
        Ok(m)
    }

    #[inline]
    fn standardize(&self, x: f64) -> f64 {
        (x - self.mu) / self.sigma
    }

    #[inline]
    fn whiten(&self, z: f64, z_prev: f64) -> f64 {
        (z - self.phi * z_prev) / (1.0 - self.phi * self.phi).sqrt()
    }

    /// Block means of (u, x̃) over complete non-overlapping blocks.
    fn block_components(&self, ticks: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut sc = DualScorer::new(self.clone());
        let mut us = Vec::new();
        let mut xs = Vec::new();
        for &x in ticks {
            if let Some((mu, mx)) = sc.push_components(x) {
                us.push(mu);
                xs.push(mx);
            }
        }
        (us, xs)
    }

    #[inline]
    pub fn score_of(&self, mean_u: f64, mean_x: f64) -> f64 {
        0.5 * mean_u / self.sd_mean_u + 0.5 * mean_x / self.sd_mean_x
    }

    /// Scores of all complete blocks of `ticks`, processed as one stream.
    pub fn block_scores(&self, ticks: &[f64]) -> Vec<f64> {
        let mut sc = DualScorer::new(self.clone());
        ticks.iter().filter_map(|&x| sc.push(x)).collect()
    }
}

/// Streaming block scorer.
#[derive(Debug, Clone)]
pub struct DualScorer {
    model: DualModel,
    prev_z: Option<f64>,
    sum_u: f64,
    sum_x: f64,
    n: usize,
}

impl DualScorer {
    pub fn new(model: DualModel) -> Self {
        Self { model, prev_z: None, sum_u: 0.0, sum_x: 0.0, n: 0 }
    }

    pub fn model(&self) -> &DualModel {
        &self.model
    }

    fn push_components(&mut self, x: f64) -> Option<(f64, f64)> {
        let z = self.model.standardize(x);
        // first ever tick: no predecessor, use the stationary mean (0)
        let u = self.model.whiten(z, self.prev_z.unwrap_or(0.0));
        self.prev_z = Some(z);
        self.sum_u += u;
        self.sum_x += z;
        self.n += 1;
        if self.n == self.model.block {
            let b = self.model.block as f64;
            let out = (self.sum_u / b, self.sum_x / b);
            self.sum_u = 0.0;
            self.sum_x = 0.0;
            self.n = 0;
            Some(out)
        } else {
            None
        }
    }

    /// Push one tick value; returns the block score when a block completes.
    pub fn push(&mut self, x: f64) -> Option<f64> {
        self.push_components(x).map(|(u, m)| self.model.score_of(u, m))
    }

    pub fn ticks_in_block(&self) -> usize {
        self.n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;
    use rand_distr::{Distribution, Normal};

    fn ar1(n: usize, phi: f64, seed: u64) -> Vec<f64> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let nd = Normal::new(0.0, (1.0 - phi * phi).sqrt()).unwrap();
        let mut x = 0.0;
        (0..n)
            .map(|_| {
                x = phi * x + nd.sample(&mut rng);
                x + 10.0
            })
            .collect()
    }

    #[test]
    fn fit_recovers_ar1() {
        let xs = ar1(200_000, 0.8, 1);
        let m = DualModel::fit(&xs, 40).unwrap();
        assert!((m.phi - 0.8).abs() < 0.01, "phi {}", m.phi);
        assert!((m.mu - 10.0).abs() < 0.05);
        assert!((m.sigma - 1.0).abs() < 0.02);
    }

    #[test]
    fn whitened_component_is_decorrelated() {
        let xs = ar1(100_000, 0.8, 2);
        let m = DualModel::fit(&xs, 40).unwrap();
        let z: Vec<f64> = xs.iter().map(|x| m.standardize(*x)).collect();
        let u: Vec<f64> = z.windows(2).map(|w| m.whiten(w[1], w[0])).collect();
        let mu = mean(&u);
        let c: f64 = u.windows(2).map(|w| (w[0] - mu) * (w[1] - mu)).sum::<f64>()
            / u.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>();
        assert!(c.abs() < 0.02, "lag-1 corr {c}");
    }

    #[test]
    fn idle_cgroup_is_defined() {
        let xs = vec![0.0; 400];
        let m = DualModel::fit(&xs, 20).unwrap();
        let s = m.block_scores(&xs);
        assert!(s.iter().all(|v| v.is_finite() && v.abs() < 1e-9));
        // any traffic is now a huge positive score
        let mut sc = DualScorer::new(m);
        let mut last = None;
        for _ in 0..20 {
            last = sc.push((1.0f64 + 4096.0).ln());
        }
        assert!(last.unwrap() > 1e3);
    }

    #[test]
    fn drift_raises_score() {
        let xs = ar1(40_000, 0.8, 3);
        let m = DualModel::fit(&xs, 40).unwrap();
        let base: Vec<f64> = m.block_scores(&ar1(4000, 0.8, 4));
        let shifted: Vec<f64> =
            m.block_scores(&ar1(4000, 0.8, 4).iter().map(|x| x + 0.5).collect::<Vec<_>>());
        assert!(mean(&shifted) > mean(&base) + 1.0);
    }
}
