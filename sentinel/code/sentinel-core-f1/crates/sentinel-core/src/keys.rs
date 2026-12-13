//! Hybrid signatures: Ed25519 AND ML-DSA-65 (FIPS 204). A signature is
//! accepted only if BOTH verify, so forging one requires breaking both a
//! classical and a post-quantum scheme.
//!
//! Key material is derived from two independent 32-byte seeds drawn from the
//! OS CSPRNG. The secret key file stores only the seeds (64 bytes, hex) and is
//! created with mode 0600. ML-DSA is used in its deterministic variant with a
//! domain-separation context string, so signing needs no runtime randomness.
//!
//! Caveat recorded for the audit trail: the RustCrypto `ml-dsa` crate is not
//! formally verified and its constant-time behaviour is not guaranteed at the
//! binary level. Signing happens offline (pool creation), verification on
//! public data, which keeps the side-channel exposure of the secret small.

use anyhow::{anyhow, bail, Context, Result};
use ed25519_dalek::Signer as _;
use ml_dsa::{EncodedSignature, EncodedVerifyingKey, MlDsa65};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;
use std::path::Path;

type MlSigningKey = ml_dsa::SigningKey<MlDsa65>;
type MlVerifyingKey = ml_dsa::VerifyingKey<MlDsa65>;
type MlSignature = ml_dsa::Signature<MlDsa65>;

pub struct SecretKey {
    ed_seed: [u8; 32],
    ml_seed: [u8; 32],
}

impl Drop for SecretKey {
    fn drop(&mut self) {
        // best-effort zeroization of the seeds held by this struct
        for b in self.ed_seed.iter_mut().chain(self.ml_seed.iter_mut()) {
            unsafe { std::ptr::write_volatile(b, 0) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicKey {
    /// hex, 32 bytes
    pub ed25519: String,
    /// hex, 1952 bytes
    pub mldsa65: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridSignature {
    /// hex of the first 16 bytes of SHA-256(ed25519 || mldsa65 public keys)
    pub key_id: String,
    pub ed25519: String,
    pub mldsa65: String,
}

impl SecretKey {
    pub fn generate() -> Result<Self> {
        let mut ed_seed = [0u8; 32];
        let mut ml_seed = [0u8; 32];
        getrandom::getrandom(&mut ed_seed).map_err(|e| anyhow!("getrandom: {e}"))?;
        getrandom::getrandom(&mut ml_seed).map_err(|e| anyhow!("getrandom: {e}"))?;
        Ok(Self { ed_seed, ml_seed })
    }

    fn ed(&self) -> ed25519_dalek::SigningKey {
        ed25519_dalek::SigningKey::from_bytes(&self.ed_seed)
    }

    fn ml(&self) -> MlSigningKey {
        let seed = ml_dsa::Seed::from(self.ml_seed);
        MlSigningKey::from_seed(&seed)
    }

    pub fn public(&self) -> PublicKey {
        let ed = self.ed().verifying_key();
        let ml = self.ml().expanded_key().verifying_key();
        PublicKey { ed25519: hex::encode(ed.to_bytes()), mldsa65: hex::encode(ml.encode()) }
    }

    pub fn sign(&self, domain: &[u8], msg: &[u8]) -> Result<HybridSignature> {
        let pk = self.public();
        let framed = frame(domain, msg);
        let ed_sig = self.ed().sign(&framed);
        let ml_sig = self
            .ml()
            .expanded_key()
            .sign_deterministic(msg, domain)
            .map_err(|e| anyhow!("ML-DSA signing failed: {e}"))?;
        Ok(HybridSignature {
            key_id: pk.key_id()?,
            ed25519: hex::encode(ed_sig.to_bytes()),
            mldsa65: hex::encode(ml_sig.encode()),
        })
    }

    /// Write the secret seeds with mode 0600; refuses to overwrite.
    pub fn save(&self, path: &Path) -> Result<()> {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .with_context(|| format!("creating secret key {}", path.display()))?;
        let mut s = String::with_capacity(130);
        s.push_str(&hex::encode(self.ed_seed));
        s.push_str(&hex::encode(self.ml_seed));
        s.push('\n');
        f.write_all(s.as_bytes())?;
        f.sync_all()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let md = fs::metadata(path).with_context(|| format!("reading {}", path.display()))?;
        if md.mode() & 0o077 != 0 {
            bail!("secret key {} is accessible by group/other (mode {:o})", path.display(), md.mode() & 0o777);
        }
        let s = fs::read_to_string(path)?;
        let raw = hex::decode(s.trim()).context("secret key is not hex")?;
        if raw.len() != 64 {
            bail!("secret key must be 64 bytes, got {}", raw.len());
        }
        let mut ed_seed = [0u8; 32];
        let mut ml_seed = [0u8; 32];
        ed_seed.copy_from_slice(&raw[..32]);
        ml_seed.copy_from_slice(&raw[32..]);
        Ok(Self { ed_seed, ml_seed })
    }
}

fn frame(domain: &[u8], msg: &[u8]) -> Vec<u8> {
    // length-prefixed domain separation for Ed25519 (ML-DSA has a native ctx)
    let mut v = Vec::with_capacity(8 + domain.len() + msg.len());
    v.extend_from_slice(&(domain.len() as u64).to_be_bytes());
    v.extend_from_slice(domain);
    v.extend_from_slice(msg);
    v
}

impl PublicKey {
    pub fn key_id(&self) -> Result<String> {
        let ed = hex::decode(&self.ed25519)?;
        let ml = hex::decode(&self.mldsa65)?;
        let mut h = Sha256::new();
        h.update(&ed);
        h.update(&ml);
        Ok(hex::encode(&h.finalize()[..16]))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        fs::write(path, serde_json::to_string_pretty(self)? + "\n")
            .with_context(|| format!("writing {}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let s = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Ok(serde_json::from_str(&s)?)
    }

    /// Verify both signatures. Any failure is an error; there is no partial accept.
    pub fn verify(&self, domain: &[u8], msg: &[u8], sig: &HybridSignature) -> Result<()> {
        if sig.key_id != self.key_id()? {
            bail!("signature key id {} does not match trusted key {}", sig.key_id, self.key_id()?);
        }
        let ed_pk: [u8; 32] = hex::decode(&self.ed25519)?
            .try_into()
            .map_err(|_| anyhow!("bad ed25519 public key length"))?;
        let ed_pk = ed25519_dalek::VerifyingKey::from_bytes(&ed_pk)?;
        let ed_sig: [u8; 64] = hex::decode(&sig.ed25519)?
            .try_into()
            .map_err(|_| anyhow!("bad ed25519 signature length"))?;
        ed_pk
            .verify_strict(&frame(domain, msg), &ed25519_dalek::Signature::from_bytes(&ed_sig))
            .map_err(|_| anyhow!("Ed25519 signature invalid"))?;

        let ml_pk_raw = hex::decode(&self.mldsa65)?;
        let ml_pk_enc = EncodedVerifyingKey::<MlDsa65>::try_from(ml_pk_raw.as_slice())
            .map_err(|_| anyhow!("bad ML-DSA-65 public key length"))?;
        let ml_pk = MlVerifyingKey::decode(&ml_pk_enc);
        let ml_sig_raw = hex::decode(&sig.mldsa65)?;
        let ml_sig_enc = EncodedSignature::<MlDsa65>::try_from(ml_sig_raw.as_slice())
            .map_err(|_| anyhow!("bad ML-DSA-65 signature length"))?;
        let ml_sig = MlSignature::decode(&ml_sig_enc).ok_or_else(|| anyhow!("malformed ML-DSA-65 signature"))?;
        if !ml_pk.verify_with_context(msg, domain, &ml_sig) {
            bail!("ML-DSA-65 signature invalid");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_verify_and_tamper() {
        let sk = SecretKey::generate().unwrap();
        let pk = sk.public();
        let sig = sk.sign(b"test-domain", b"hello").unwrap();
        pk.verify(b"test-domain", b"hello", &sig).unwrap();
        assert!(pk.verify(b"test-domain", b"hellp", &sig).is_err());
        assert!(pk.verify(b"other-domain", b"hello", &sig).is_err());

        // each half is load-bearing
        let mut s2 = sig.clone();
        let other = SecretKey::generate().unwrap().sign(b"test-domain", b"hello").unwrap();
        s2.ed25519 = other.ed25519.clone();
        assert!(pk.verify(b"test-domain", b"hello", &s2).is_err());
        let mut s3 = sig.clone();
        s3.mldsa65 = other.mldsa65;
        assert!(pk.verify(b"test-domain", b"hello", &s3).is_err());
    }

    #[test]
    fn key_file_roundtrip_and_permissions() {
        let dir = std::env::temp_dir().join(format!("snt-keys-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("k.sec");
        let _ = fs::remove_file(&p);
        let sk = SecretKey::generate().unwrap();
        sk.save(&p).unwrap();
        assert!(sk.save(&p).is_err(), "must not overwrite");
        let sk2 = SecretKey::load(&p).unwrap();
        assert_eq!(sk.public(), sk2.public());
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(SecretKey::load(&p).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}
