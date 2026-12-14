//! Stratified egress budget ("Kirchhoff" balance), per cgroup.
//!
//! E(t) = max(0, η·E(t−1) + (B_out(t) − W))
//!
//! W is the per-tick allowance and E_max the tolerated accumulated excess.
//! Unlike the v3 draft, W is not a neural prediction: it is an upper quantile
//! of the cgroup's own signed Golden Pool, and E_max is the largest excess the
//! same recursion reached on that pool, times a safety margin. By
//! construction the calibration traffic never trips the budget; anything that
//! does has moved more bytes than any attested normal period did.
//!
//! This rule is deterministic and makes no statistical claim. Its value is
//! stratification: a 3.2 KB key leaving a vault cgroup whose normal egress is
//! ~500 B/s is a large excess there, while the same bytes are invisible in a
//! host-wide 100 MB/s total.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KirchhoffParams {
    /// allowance in bytes per tick
    pub w: f64,
    /// memory factor in (0, 1]
    pub eta: f64,
    /// accumulated excess (bytes) that triggers
    pub e_max: f64,
}

/// Quantile with linear interpolation on a sorted copy.
pub fn quantile(v: &[f64], q: f64) -> f64 {
    assert!(!v.is_empty());
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q.clamp(0.0, 1.0) * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}

impl KirchhoffParams {
    /// Fit on raw per-tick byte counts.
    ///
    /// * `q`: quantile used as allowance (e.g. 0.99)
    /// * `eta`: memory (e.g. 0.999 for slow exfiltration over ~1000 ticks)
    /// * `margin`: multiplier on the worst excess seen in calibration (>= 1)
    /// * `floor_bytes`: minimum E_max, so idle cgroups still get a budget
    pub fn fit(bytes: &[f64], q: f64, eta: f64, margin: f64, floor_bytes: f64) -> Self {
        assert!(eta > 0.0 && eta <= 1.0);
        assert!(margin >= 1.0);
        let w = quantile(bytes, q);
        let mut e: f64 = 0.0;
        let mut worst: f64 = 0.0;
        for &b in bytes {
            e = (eta * e + (b - w)).max(0.0);
            worst = worst.max(e);
        }
        Self { w, eta, e_max: (worst * margin).max(floor_bytes) }
    }
}

#[derive(Debug, Clone)]
pub struct Kirchhoff {
    p: KirchhoffParams,
    e: f64,
}

impl Kirchhoff {
    pub fn new(p: KirchhoffParams) -> Self {
        Self { p, e: 0.0 }
    }

    /// Feed bytes of one tick; true when the budget is exceeded.
    pub fn update(&mut self, bytes: f64) -> bool {
        self.e = (self.p.eta * self.e + (bytes - self.p.w)).max(0.0);
        self.e > self.p.e_max
    }

    pub fn excess(&self) -> f64 {
        self.e
    }

    pub fn params(&self) -> &KirchhoffParams {
        &self.p
    }

    pub fn reset(&mut self) {
        self.e = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_never_trips() {
        let bytes: Vec<f64> = (0..10_000).map(|i| 500.0 + ((i * 7919) % 300) as f64).collect();
        let p = KirchhoffParams::fit(&bytes, 0.99, 0.999, 1.5, 4096.0);
        let mut k = Kirchhoff::new(p);
        assert!(bytes.iter().all(|&b| !k.update(b)));
    }

    #[test]
    fn vault_key_exfil_trips() {
        // vault cgroup: ~500 B/s with ±30 % noise
        let bytes: Vec<f64> = (0..20_000).map(|i| 500.0 + 150.0 * (((i * 2654435761u64 as usize) % 1000) as f64 / 500.0 - 1.0)).collect();
        let p = KirchhoffParams::fit(&bytes, 0.99, 0.99, 1.2, 1024.0);
        let mut k = Kirchhoff::new(p.clone());
        for &b in &bytes[..1000] {
            k.update(b);
        }
        // a 3.2 KB RSA-4096 key on top of normal traffic within one tick
        assert!(k.update(500.0 + 3200.0), "params {p:?} excess {}", k.excess());
    }

    #[test]
    fn quantile_interpolates() {
        assert_eq!(quantile(&[0.0, 10.0], 0.5), 5.0);
        assert_eq!(quantile(&[3.0, 1.0, 2.0], 1.0), 3.0);
    }
}
