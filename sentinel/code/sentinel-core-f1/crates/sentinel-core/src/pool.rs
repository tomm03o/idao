//! The Golden Pool: an attested, signed reference of normal per-cgroup egress.
//!
//! The detectors are anchored to this pool and NEVER adapt online. That is what
//! defeats slow-drift poisoning ("boiling frog"): there is no online update an
//! attacker can steer. The unavoidable cost is that legitimate, permanent
//! changes in workload raise alarms until an administrator records and signs a
//! new pool (zero-trust update workflow). That trade-off is deliberate.

use crate::detector::conformal::{Calibration, MIN_CALIBRATION};
use crate::detector::dual::DualModel;
use crate::detector::kirchhoff::KirchhoffParams;
use crate::detector::tracker::{CgroupTracker, DetectorParams};
use crate::keys::{HybridSignature, PublicKey, SecretKey};
use anyhow::{bail, Context, Result};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const POOL_DOMAIN: &[u8] = b"sentinel/golden-pool/v1";
pub const POOL_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoolBuildParams {
    pub block: usize,
    /// fraction of blocks used to fit the score model (rest = calibration)
    pub fit_fraction: f64,
    pub delta: f64,
    pub kirchhoff_q: f64,
    pub kirchhoff_eta: f64,
    pub kirchhoff_margin: f64,
    pub kirchhoff_floor_bytes: f64,
}

impl Default for PoolBuildParams {
    fn default() -> Self {
        Self {
            block: 20,
            fit_fraction: 0.3,
            delta: 0.01,
            kirchhoff_q: 0.99,
            kirchhoff_eta: 0.999,
            kirchhoff_margin: 1.5,
            kirchhoff_floor_bytes: 65_536.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CgroupPool {
    /// cgroup v2 path relative to the hierarchy root, e.g. "/system.slice/nginx.service"
    pub cgroup: String,
    pub ticks: usize,
    pub model: DualModel,
    pub cal_scores: Vec<f64>,
    pub kirchhoff: KirchhoffParams,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldenPool {
    pub version: u32,
    pub host: String,
    pub created_unix: u64,
    pub tick_ms: u64,
    pub params: PoolBuildParams,
    pub cgroups: Vec<CgroupPool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Skipped {
    pub cgroup: String,
    pub reason: String,
}

impl GoldenPool {
    /// Build from raw per-tick egress byte series, one per cgroup.
    pub fn build(
        host: &str,
        created_unix: u64,
        tick_ms: u64,
        series: &BTreeMap<String, Vec<f64>>,
        params: &PoolBuildParams,
    ) -> Result<(Self, Vec<Skipped>)> {
        if !(params.fit_fraction > 0.0 && params.fit_fraction < 1.0) {
            bail!("fit_fraction must be in (0,1)");
        }
        let mut out = Vec::new();
        let mut skipped = Vec::new();
        for (cg, bytes) in series {
            let b = params.block;
            let blocks = bytes.len() / b;
            let fit_blocks = ((blocks as f64) * params.fit_fraction).round() as usize;
            let cal_blocks = blocks.saturating_sub(fit_blocks);
            if fit_blocks < DualModel::MIN_FIT_BLOCKS || cal_blocks < MIN_CALIBRATION {
                skipped.push(Skipped {
                    cgroup: cg.clone(),
                    reason: format!(
                        "{} ticks = {blocks} blocks of {b}: need >= {} fit and >= {MIN_CALIBRATION} calibration blocks",
                        bytes.len(),
                        DualModel::MIN_FIT_BLOCKS
                    ),
                });
                continue;
            }
            let x: Vec<f64> = bytes.iter().map(|v| (1.0 + v.max(0.0)).ln()).collect();
            let split = fit_blocks * b;
            let model = DualModel::fit(&x[..split], b)
                .with_context(|| format!("fitting score model for {cg}"))?;
            let cal_scores = model.block_scores(&x[split..blocks * b]);
            // validate now so a bad pool fails at build time, not at load time
            Calibration::new(cal_scores.clone(), params.delta)
                .with_context(|| format!("calibration for {cg}"))?;
            let kirchhoff = KirchhoffParams::fit(
                bytes,
                params.kirchhoff_q,
                params.kirchhoff_eta,
                params.kirchhoff_margin,
                params.kirchhoff_floor_bytes,
            );
            out.push(CgroupPool { cgroup: cg.clone(), ticks: bytes.len(), model, cal_scores, kirchhoff });
        }
        Ok((
            Self {
                version: POOL_VERSION,
                host: host.to_string(),
                created_unix,
                tick_ms,
                params: params.clone(),
                cgroups: out,
            },
            skipped,
        ))
    }

    pub fn sign(&self, sk: &SecretKey) -> Result<SignedPool> {
        let payload = serde_json::to_vec(self)?;
        let signature = sk.sign(POOL_DOMAIN, &payload)?;
        Ok(SignedPool {
            payload: base64::engine::general_purpose::STANDARD.encode(&payload),
            signature,
        })
    }

    pub fn trackers(&self, params: &DetectorParams) -> Result<BTreeMap<String, CgroupTracker>> {
        let mut m = BTreeMap::new();
        for c in &self.cgroups {
            let cal = Calibration::new(c.cal_scores.clone(), params.delta)
                .with_context(|| format!("calibration for {}", c.cgroup))?;
            m.insert(
                c.cgroup.clone(),
                CgroupTracker::new(c.model.clone(), cal, c.kirchhoff.clone(), params),
            );
        }
        Ok(m)
    }
}

/// On-disk form. The payload is kept as the exact signed bytes (base64), so
/// verification never depends on re-serialization being canonical.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignedPool {
    pub payload: String,
    pub signature: HybridSignature,
}

impl SignedPool {
    pub fn verify(&self, pk: &PublicKey) -> Result<GoldenPool> {
        let payload = base64::engine::general_purpose::STANDARD
            .decode(&self.payload)
            .context("pool payload is not base64")?;
        pk.verify(POOL_DOMAIN, &payload, &self.signature)
            .context("golden pool signature verification failed")?;
        let pool: GoldenPool = serde_json::from_slice(&payload)?;
        if pool.version != POOL_VERSION {
            bail!("unsupported pool version {}", pool.version);
        }
        Ok(pool)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        fs::write(path, serde_json::to_string(self)? + "\n")
            .with_context(|| format!("writing {}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let s = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Ok(serde_json::from_str(&s)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(n: usize, base: f64) -> Vec<f64> {
        let mut s = 0x9e3779b97f4a7c15u64;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                base * (0.5 + (s >> 11) as f64 / (1u64 << 53) as f64)
            })
            .collect()
    }

    #[test]
    fn build_sign_verify_tamper() {
        let mut m = BTreeMap::new();
        m.insert("/vault".to_string(), series(6000, 500.0));
        m.insert("/tiny".to_string(), series(50, 10.0));
        let (pool, skipped) = GoldenPool::build("h", 1, 250, &m, &PoolBuildParams::default()).unwrap();
        assert_eq!(pool.cgroups.len(), 1);
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].cgroup, "/tiny");

        let sk = SecretKey::generate().unwrap();
        let signed = pool.sign(&sk).unwrap();
        let back = signed.verify(&sk.public()).unwrap();
        assert_eq!(back, pool);

        let mut bad = signed.clone();
        let mut raw = base64::engine::general_purpose::STANDARD.decode(&bad.payload).unwrap();
        let i = raw.len() / 2;
        raw[i] ^= 1;
        bad.payload = base64::engine::general_purpose::STANDARD.encode(raw);
        assert!(bad.verify(&sk.public()).is_err());

        let other = SecretKey::generate().unwrap();
        assert!(signed.verify(&other.public()).is_err());

        let tr = back.trackers(&DetectorParams::default()).unwrap();
        assert!(tr.contains_key("/vault"));
    }
}
