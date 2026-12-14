//! Host-bound credentials: DPoP proofs (RFC 9449) signed by a key that never
//! leaves the host.
//!
//! The idea (research doc, strategy "remove the payoff"): a credential that an
//! attacker can copy off the host must be worthless off the host. With DPoP an
//! authorization server binds the access token it issues to the thumbprint of
//! a public key (`cnf.jkt`). Every request must then carry a fresh proof — a
//! JWT signed by the matching private key over the HTTP method, the URL, the
//! time, a unique id and the hash of the access token. A stolen access token,
//! or a stolen proof, is useless without the key; and the key lives in the TPM
//! (non-exportable) or, without a TPM, inside the Sentinel agent behind a
//! kernel secret label. The attacker who wants to use the credential must ask
//! the broker *on this host*, i.e. stay on the defender's terrain.
//!
//! This module is pure: proof construction over an abstract signer, proof
//! verification for the resource/authorization server side, the RFC 7638 key
//! thumbprint, and a replay cache.

use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use base64::Engine;
use p256::ecdsa::signature::Verifier;
use p256::ecdsa::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// An ES256 signing key whose private half the caller may not be able to see.
pub trait Es256Signer {
    /// Uncompressed public point (x, y), 32 bytes each, big-endian.
    fn public_xy(&self) -> Result<([u8; 32], [u8; 32])>;
    /// ECDSA P-256 over SHA-256 of `msg`: r || s, 32 bytes each.
    fn sign_es256(&self, msg: &[u8]) -> Result<[u8; 64]>;
}

/// Software key (fallback when the host has no TPM). Keep the file under a
/// Sentinel `[secrets]` label so any process other than the agent that reads
/// it is tainted and cannot reach the network.
pub struct SoftSigner {
    key: p256::ecdsa::SigningKey,
}

impl SoftSigner {
    pub fn generate() -> Self {
        let mut b = [0u8; 32];
        loop {
            getrandom::getrandom(&mut b).expect("getrandom failed");
            if let Ok(key) = p256::ecdsa::SigningKey::from_slice(&b) {
                return Self { key };
            }
        }
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        Ok(Self { key: p256::ecdsa::SigningKey::from_slice(b).map_err(|_| anyhow!("not a P-256 scalar"))? })
    }

    pub fn to_bytes(&self) -> [u8; 32] {
        self.key.to_bytes().into()
    }
}

impl Es256Signer for SoftSigner {
    fn public_xy(&self) -> Result<([u8; 32], [u8; 32])> {
        xy_of(self.key.verifying_key())
    }

    fn sign_es256(&self, msg: &[u8]) -> Result<[u8; 64]> {
        use p256::ecdsa::signature::Signer;
        let sig: Signature = self.key.sign(msg);
        Ok(sig.to_bytes().into())
    }
}

fn xy_of(vk: &VerifyingKey) -> Result<([u8; 32], [u8; 32])> {
    let pt = vk.to_encoded_point(false);
    let x: [u8; 32] = pt.x().context("point at infinity")?.as_slice().try_into()?;
    let y: [u8; 32] = pt.y().context("compressed point")?.as_slice().try_into()?;
    Ok((x, y))
}

/// Public JWK of a P-256 key.
pub fn jwk(x: &[u8; 32], y: &[u8; 32]) -> Value {
    json!({"kty": "EC", "crv": "P-256", "x": B64.encode(x), "y": B64.encode(y)})
}

/// RFC 7638 thumbprint: SHA-256 of the required members in lexicographic
/// order without whitespace, base64url. This is the `cnf.jkt` an
/// authorization server binds tokens to.
pub fn jkt(x: &[u8; 32], y: &[u8; 32]) -> String {
    let canon = format!(r#"{{"crv":"P-256","kty":"EC","x":"{}","y":"{}"}}"#, B64.encode(x), B64.encode(y));
    B64.encode(Sha256::digest(canon.as_bytes()))
}

/// base64url(SHA-256(access token)), the `ath` claim.
pub fn ath(access_token: &str) -> String {
    B64.encode(Sha256::digest(access_token.as_bytes()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofRequest {
    pub htm: String,
    pub htu: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ath: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nonce: Option<String>,
}

const METHODS: &[&str] = &["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"];

impl ProofRequest {
    pub fn validate(&self) -> Result<()> {
        if !METHODS.contains(&self.htm.as_str()) {
            bail!("htm {:?} is not an HTTP method", self.htm);
        }
        if !self.htu.starts_with("https://") {
            bail!("htu must be an https URL");
        }
        if self.htu.contains('?') || self.htu.contains('#') {
            bail!("htu must not carry a query or fragment (RFC 9449 §4.2)");
        }
        if self.htu.len() > 2048 || self.htu.chars().any(|c| c.is_control() || c == ' ') {
            bail!("htu malformed");
        }
        if let Some(a) = &self.ath {
            if B64.decode(a).map(|b| b.len()) != Ok(32) {
                bail!("ath must be base64url of a SHA-256 digest");
            }
        }
        if let Some(n) = &self.nonce {
            if n.is_empty() || n.len() > 512 {
                bail!("nonce malformed");
            }
        }
        Ok(())
    }
}

/// Build a DPoP proof JWT. `jti` must be unique per proof (16 random bytes).
pub fn make_proof(signer: &dyn Es256Signer, req: &ProofRequest, iat: u64, jti: &[u8; 16]) -> Result<String> {
    req.validate()?;
    let (x, y) = signer.public_xy()?;
    let header = json!({"typ": "dpop+jwt", "alg": "ES256", "jwk": jwk(&x, &y)});
    let mut claims = json!({"jti": B64.encode(jti), "htm": req.htm, "htu": req.htu, "iat": iat});
    if let Some(a) = &req.ath {
        claims["ath"] = json!(a);
    }
    if let Some(n) = &req.nonce {
        claims["nonce"] = json!(n);
    }
    let signing_input = format!(
        "{}.{}",
        B64.encode(serde_json::to_vec(&header)?),
        B64.encode(serde_json::to_vec(&claims)?)
    );
    let sig = signer.sign_es256(signing_input.as_bytes())?;
    Ok(format!("{signing_input}.{}", B64.encode(sig)))
}

/// What the verifier expects of a proof.
#[derive(Debug, Clone)]
pub struct ProofCheck<'a> {
    pub htm: &'a str,
    /// the request URL; query and fragment are ignored as RFC 9449 requires
    pub url: &'a str,
    pub now: u64,
    /// maximum age of a proof, seconds
    pub max_age: u64,
    /// tolerated clock skew into the future, seconds
    pub skew: u64,
    /// thumbprint the access token is bound to (cnf.jkt); None = any key
    pub expected_jkt: Option<&'a str>,
    /// access token presented with the proof (checked against `ath`)
    pub access_token: Option<&'a str>,
    /// nonce the server issued, if it uses nonces
    pub nonce: Option<&'a str>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verified {
    pub jkt: String,
    pub jti: String,
    pub iat: u64,
}

/// Seen `jti` values within the acceptance window.
#[derive(Debug, Default)]
pub struct ReplayCache {
    seen: HashMap<String, u64>,
    max: usize,
}

impl ReplayCache {
    pub fn new(max: usize) -> Self {
        Self { seen: HashMap::new(), max }
    }

    fn insert(&mut self, jti: &str, iat: u64, now: u64, window: u64) -> Result<()> {
        if self.seen.len() >= self.max {
            self.seen.retain(|_, t| t.saturating_add(window) >= now);
            if self.seen.len() >= self.max {
                bail!("replay cache full: refusing proofs until it drains");
            }
        }
        if self.seen.insert(jti.to_string(), iat).is_some() {
            bail!("replayed proof (jti seen before)");
        }
        Ok(())
    }
}

fn strip_query(url: &str) -> &str {
    let end = url.find(['?', '#']).unwrap_or(url.len());
    &url[..end]
}

/// Verify a DPoP proof for one request (resource-server side).
pub fn verify_proof(jwt: &str, chk: &ProofCheck<'_>, replay: &mut ReplayCache) -> Result<Verified> {
    let mut parts = jwt.split('.');
    let (h, c, s) = match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(h), Some(c), Some(s), None) => (h, c, s),
        _ => bail!("not a compact JWS"),
    };
    let header: Value = serde_json::from_slice(&B64.decode(h).context("header b64")?).context("header json")?;
    if header.get("typ").and_then(Value::as_str) != Some("dpop+jwt") {
        bail!("typ is not dpop+jwt");
    }
    if header.get("alg").and_then(Value::as_str) != Some("ES256") {
        bail!("alg is not ES256");
    }
    let k = header.get("jwk").context("no jwk")?;
    if k.get("kty").and_then(Value::as_str) != Some("EC") || k.get("crv").and_then(Value::as_str) != Some("P-256") {
        bail!("jwk is not an EC P-256 key");
    }
    if k.get("d").is_some() {
        bail!("jwk carries a private key");
    }
    let coord = |n: &str| -> Result<[u8; 32]> {
        let v = B64.decode(k.get(n).and_then(Value::as_str).context("jwk coordinate")?)?;
        v.as_slice().try_into().map_err(|_| anyhow!("jwk coordinate length"))
    };
    let (x, y) = (coord("x")?, coord("y")?);
    let mut sec1 = [0u8; 65];
    sec1[0] = 4;
    sec1[1..33].copy_from_slice(&x);
    sec1[33..].copy_from_slice(&y);
    let vk = VerifyingKey::from_sec1_bytes(&sec1).map_err(|_| anyhow!("jwk is not on the curve"))?;
    let sig_bytes = B64.decode(s).context("signature b64")?;
    let sig = Signature::from_slice(&sig_bytes).map_err(|_| anyhow!("signature is not r||s"))?;
    vk.verify(format!("{h}.{c}").as_bytes(), &sig).map_err(|_| anyhow!("bad signature"))?;

    let thumb = jkt(&x, &y);
    if let Some(want) = chk.expected_jkt {
        if want != thumb {
            bail!("proof key does not match the token binding (cnf.jkt)");
        }
    }
    let claims: Value = serde_json::from_slice(&B64.decode(c).context("claims b64")?).context("claims json")?;
    let s = |n: &str| claims.get(n).and_then(Value::as_str);
    if s("htm") != Some(chk.htm) {
        bail!("htm mismatch");
    }
    if s("htu") != Some(strip_query(chk.url)) {
        bail!("htu mismatch");
    }
    let iat = claims.get("iat").and_then(Value::as_u64).context("iat missing")?;
    if iat > chk.now.saturating_add(chk.skew) {
        bail!("proof issued in the future");
    }
    if chk.now.saturating_sub(iat) > chk.max_age {
        bail!("proof too old");
    }
    match (chk.access_token, s("ath")) {
        (Some(t), Some(a)) if ath(t) == a => {}
        (Some(_), _) => bail!("ath does not match the access token"),
        (None, _) => {}
    }
    if let Some(n) = chk.nonce {
        if s("nonce") != Some(n) {
            bail!("nonce mismatch");
        }
    }
    let jti = s("jti").context("jti missing")?.to_string();
    if jti.is_empty() || jti.len() > 256 {
        bail!("jti malformed");
    }
    replay.insert(&jti, iat, chk.now, chk.max_age + chk.skew)?;
    Ok(Verified { jkt: thumb, jti, iat })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(htu: &str) -> ProofRequest {
        ProofRequest { htm: "POST".into(), htu: htu.into(), ath: Some(ath("tok-123")), nonce: None }
    }

    fn chk<'a>(jkt: &'a str, now: u64) -> ProofCheck<'a> {
        ProofCheck {
            htm: "POST",
            url: "https://api.example.com/v1/items?x=1",
            now,
            max_age: 60,
            skew: 5,
            expected_jkt: Some(jkt),
            access_token: Some("tok-123"),
            nonce: None,
        }
    }

    #[test]
    fn roundtrip_and_binding() {
        let k = SoftSigner::generate();
        let (x, y) = k.public_xy().unwrap();
        let t = jkt(&x, &y);
        let p = make_proof(&k, &req("https://api.example.com/v1/items"), 1000, &[7; 16]).unwrap();
        let mut rc = ReplayCache::new(100);
        let v = verify_proof(&p, &chk(&t, 1010), &mut rc).unwrap();
        assert_eq!(v.jkt, t);
        // replay of the same proof is refused
        assert!(verify_proof(&p, &chk(&t, 1011), &mut rc).unwrap_err().to_string().contains("replayed"));
    }

    #[test]
    fn stolen_token_is_useless_with_another_key() {
        let host = SoftSigner::generate();
        let (x, y) = host.public_xy().unwrap();
        let bound = jkt(&x, &y);
        let thief = SoftSigner::generate();
        let p = make_proof(&thief, &req("https://api.example.com/v1/items"), 1000, &[1; 16]).unwrap();
        let e = verify_proof(&p, &chk(&bound, 1000), &mut ReplayCache::new(10)).unwrap_err();
        assert!(e.to_string().contains("cnf.jkt"), "{e}");
    }

    #[test]
    fn proof_is_bound_to_request_time_and_token() {
        let k = SoftSigner::generate();
        let (x, y) = k.public_xy().unwrap();
        let t = jkt(&x, &y);
        let p = make_proof(&k, &req("https://api.example.com/v1/items"), 1000, &[2; 16]).unwrap();
        let mut rc = ReplayCache::new(10);
        let mut c = chk(&t, 1000);
        c.htm = "GET";
        assert!(verify_proof(&p, &c, &mut rc).is_err());
        let mut c = chk(&t, 1000);
        c.url = "https://evil.example.net/v1/items";
        assert!(verify_proof(&p, &c, &mut rc).is_err());
        assert!(verify_proof(&p, &chk(&t, 1061), &mut rc).unwrap_err().to_string().contains("too old"));
        assert!(verify_proof(&p, &chk(&t, 990), &mut rc).unwrap_err().to_string().contains("future"));
        let mut c = chk(&t, 1000);
        c.access_token = Some("another-token");
        assert!(verify_proof(&p, &c, &mut rc).unwrap_err().to_string().contains("ath"));
    }

    #[test]
    fn tampering_breaks_signature() {
        let k = SoftSigner::generate();
        let (x, y) = k.public_xy().unwrap();
        let t = jkt(&x, &y);
        let p = make_proof(&k, &req("https://api.example.com/v1/items"), 1000, &[3; 16]).unwrap();
        let mut parts: Vec<String> = p.split('.').map(String::from).collect();
        let mut claims: Value = serde_json::from_slice(&B64.decode(&parts[1]).unwrap()).unwrap();
        claims["htu"] = json!("https://attacker.example/v1/items");
        parts[1] = B64.encode(serde_json::to_vec(&claims).unwrap());
        let forged = parts.join(".");
        let mut c = chk(&t, 1000);
        c.url = "https://attacker.example/v1/items";
        assert!(verify_proof(&forged, &c, &mut ReplayCache::new(10)).unwrap_err().to_string().contains("signature"));
    }

    #[test]
    fn thumbprint_is_sha256_of_canonical_jwk() {
        // interop with an independent implementation is checked in
        // tests/cred/interop.py (jwcrypto); this pins the canonical form.
        let x = [1u8; 32];
        let y = [2u8; 32];
        let s = format!(r#"{{"crv":"P-256","kty":"EC","x":"{}","y":"{}"}}"#, B64.encode(x), B64.encode(y));
        assert_eq!(jkt(&x, &y), B64.encode(Sha256::digest(s.as_bytes())));
        assert_eq!(B64.decode(jkt(&x, &y)).unwrap().len(), 32);
    }

    #[test]
    fn request_validation() {
        assert!(req("https://a.example/x").validate().is_ok());
        assert!(req("http://a.example/x").validate().is_err());
        assert!(req("https://a.example/x?q=1").validate().is_err());
        assert!(ProofRequest { htm: "TRACE".into(), ..req("https://a.example/x") }.validate().is_err());
        assert!(ProofRequest { ath: Some("short".into()), ..req("https://a.example/x") }.validate().is_err());
    }

    #[test]
    fn soft_key_persists() {
        let k = SoftSigner::generate();
        let k2 = SoftSigner::from_bytes(&k.to_bytes()).unwrap();
        assert_eq!(k.public_xy().unwrap(), k2.public_xy().unwrap());
    }
}
