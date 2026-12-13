//! Synthetic per-cgroup egress processes: the null (normal traffic) and the
//! attacks layered on top of it.

use rand::Rng;
use rand_distr::{Distribution, StandardNormal, StudentT};
use serde::{Deserialize, Serialize};

/// Innovation distribution of the log-traffic process.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Tail {
    Gaussian,
    /// Student-t with `nu` > 2 degrees of freedom, rescaled to unit variance
    StudentT { nu: f64 },
}

/// x_t = mu + z_t, z_t = phi z_{t-1} + sigma sqrt(1-phi^2) e_t (stationary sd = sigma);
/// bytes_t = floor(exp(x_t) - 1), clamped at 0.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NullProcess {
    pub mu: f64,
    pub sigma: f64,
    pub phi: f64,
    pub tail: Tail,
}

impl NullProcess {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.sigma > 0.0 && self.sigma.is_finite(), "sigma must be > 0");
        anyhow::ensure!(self.phi > -1.0 && self.phi < 1.0, "phi must be in (-1, 1)");
        if let Tail::StudentT { nu } = self.tail {
            anyhow::ensure!(nu > 2.0, "Student-t needs nu > 2 for finite variance");
        }
        Ok(())
    }

    /// Median bytes per tick, the natural unit for attack sizes.
    pub fn median_bytes(&self) -> f64 {
        (self.mu.exp() - 1.0).max(1.0)
    }

    pub fn stream<R: Rng>(&self, rng: &mut R) -> NullStream {
        let z = self.sigma * self.innovation(rng);
        NullStream { p: *self, z }
    }

    fn innovation<R: Rng>(&self, rng: &mut R) -> f64 {
        match self.tail {
            Tail::Gaussian => StandardNormal.sample(rng),
            Tail::StudentT { nu } => {
                let t: f64 = StudentT::new(nu).expect("validated nu").sample(rng);
                t * ((nu - 2.0) / nu).sqrt()
            }
        }
    }
}

/// One stationary realisation (state = current z).
#[derive(Debug, Clone)]
pub struct NullStream {
    p: NullProcess,
    z: f64,
}

impl NullStream {
    pub fn next<R: Rng>(&mut self, rng: &mut R) -> f64 {
        let e = self.p.innovation(rng);
        self.z = self.p.phi * self.z + self.p.sigma * (1.0 - self.p.phi * self.p.phi).sqrt() * e;
        ((self.p.mu + self.z).exp() - 1.0).max(0.0).floor()
    }
}

/// Extra bytes an attacker adds on top of the normal traffic, as a function of
/// ticks since the attack started. Sizes are multiples of the median tick.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Attack {
    /// `k` × median extra bytes for `ticks` ticks (bulk exfiltration)
    Burst { k: f64, ticks: u64 },
    /// traffic multiplied by `factor` from now on (compromised service talking more)
    Step { factor: f64 },
    /// constant `k` × median extra bytes every tick (slow drip, "boiling frog")
    Drip { k: f64 },
}

impl Attack {
    /// Bytes of tick `t` (0-based since attack start) given the normal bytes.
    pub fn apply(&self, t: u64, normal: f64, median: f64) -> f64 {
        match *self {
            Attack::Burst { k, ticks } if t < ticks => normal + (k * median).floor(),
            Attack::Burst { .. } => normal,
            Attack::Step { factor } => (normal * factor).floor(),
            Attack::Drip { k } => normal + (k * median).floor(),
        }
    }

    pub fn label(&self) -> String {
        match *self {
            Attack::Burst { k, ticks } => format!("burst {k}x median for {ticks} ticks"),
            Attack::Step { factor } => format!("step x{factor}"),
            Attack::Drip { k } => format!("drip +{k}x median per tick"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn log_moments(p: NullProcess, n: usize) -> (f64, f64, f64) {
        let mut rng = ChaCha20Rng::seed_from_u64(7);
        let mut s = p.stream(&mut rng);
        // large mu so the floor/clamp is negligible
        let x: Vec<f64> = (0..n).map(|_| (1.0 + s.next(&mut rng)).ln()).collect();
        let m = x.iter().sum::<f64>() / n as f64;
        let v = x.iter().map(|a| (a - m).powi(2)).sum::<f64>() / n as f64;
        let c = x.windows(2).map(|w| (w[0] - m) * (w[1] - m)).sum::<f64>() / (n - 1) as f64;
        (m, v.sqrt(), c / v)
    }

    #[test]
    fn stationary_moments_match_parameters() {
        for tail in [Tail::Gaussian, Tail::StudentT { nu: 4.0 }] {
            let p = NullProcess { mu: 12.0, sigma: 0.5, phi: 0.6, tail };
            let (m, sd, rho) = log_moments(p, 400_000);
            assert!((m - 12.0).abs() < 0.01, "{tail:?} mean {m}");
            assert!((sd - 0.5).abs() < 0.02, "{tail:?} sd {sd}");
            assert!((rho - 0.6).abs() < 0.02, "{tail:?} lag-1 {rho}");
        }
    }

    #[test]
    fn attacks_add_what_they_say() {
        let b = Attack::Burst { k: 10.0, ticks: 3 };
        assert_eq!(b.apply(0, 5.0, 100.0), 1005.0);
        assert_eq!(b.apply(3, 5.0, 100.0), 5.0);
        assert_eq!(Attack::Step { factor: 2.0 }.apply(9, 7.0, 100.0), 14.0);
        assert_eq!(Attack::Drip { k: 0.1 }.apply(1_000, 7.0, 100.0), 17.0);
    }
}
