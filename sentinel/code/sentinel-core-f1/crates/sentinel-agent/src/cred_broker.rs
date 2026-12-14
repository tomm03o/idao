//! Host-bound credential broker (`[cred]`).
//!
//! Local programs listed in `[[cred.client]]` ask for DPoP proofs over the
//! socket /run/sentinel-cred/cred (mode 0666: authorization is per caller,
//! below). The signing key never leaves the TPM (tpm backend) or the agent's
//! own memory behind a kernel secret label (soft backend).
//!
//! A request is honoured only if, at the time of the request:
//!   * the caller's executable (dev, ino of /proc/<pid>/exe) is a configured
//!     client, and its uid matches when one is configured;
//!   * the caller is still the process that connected (pidfd check), so a
//!     pid recycled between connect and check cannot borrow a client's rights;
//!   * the caller is not revoked in the kernel (T_REVOKED): a session the
//!     entity e-process revoked can no longer use the host's credentials;
//!   * htm / htu are allowed for that client and the client is under its rate.
//!
//! The socket is served without ever blocking the agent loop: connections
//! are non-blocking, bounded in number and in age.

use crate::abi::kernel_dev;
use crate::kernel::Kernel;
use anyhow::{bail, Context, Result};
use sentinel_core::cred::{jkt, jwk, make_proof, Es256Signer, ProofRequest, SoftSigner};
use sentinel_core::policy::{CredClient, CredSection};
use sentinel_core::taint::T_REVOKED;
use serde_json::{json, Value};
use std::io::{ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const CRED_SOCKET: &str = "/run/sentinel-cred/cred";
const MAX_CONNS: usize = 64;
const MAX_REQ: usize = 4096;
const CONN_DEADLINE: Duration = Duration::from_secs(5);

// ---------------------------------------------------------------------------
// Signing backends
// ---------------------------------------------------------------------------

/// Software key file: 32-byte P-256 scalar, created 0600 on first use.
pub fn load_or_create_soft(path: &Path) -> Result<SoftSigner> {
    match std::fs::read(path) {
        Ok(b) => SoftSigner::from_bytes(&b).with_context(|| format!("{} is not a P-256 key", path.display())),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            if let Some(d) = path.parent() {
                std::fs::create_dir_all(d)?;
            }
            let k = SoftSigner::generate();
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode_0600()
                .open(path)
                .with_context(|| format!("creating {}", path.display()))?;
            f.write_all(&k.to_bytes())?;
            f.sync_all()?;
            Ok(k)
        }
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

trait Mode0600 {
    fn mode_0600(&mut self) -> &mut Self;
}

impl Mode0600 for std::fs::OpenOptions {
    fn mode_0600(&mut self) -> &mut Self {
        use std::os::unix::fs::OpenOptionsExt;
        self.mode(0o600)
    }
}

#[cfg(feature = "tpm")]
pub mod tpm {
    //! TPM 2.0 backend. The key is a *primary* key of the owner hierarchy
    //! created from a fixed template: the TPM derives it deterministically
    //! from its owner seed, so the same public key comes back after every
    //! reboot without storing any key blob, and the private half can never
    //! be exported (fixedTPM, fixedParent, sensitiveDataOrigin).
    use super::*;
    use std::cell::RefCell;
    use std::str::FromStr;
    use tss_esapi::constants::tss::{TPM2_RH_NULL, TPM2_ST_HASHCHECK};
    use tss_esapi::handles::KeyHandle;
    use tss_esapi::interface_types::algorithm::HashingAlgorithm;
    use tss_esapi::interface_types::ecc::EccCurve;
    use tss_esapi::interface_types::resource_handles::Hierarchy;
    use tss_esapi::structures::{Digest, EccScheme, HashScheme, Public, Signature, SignatureScheme};
    use tss_esapi::tss2_esys::TPMT_TK_HASHCHECK;
    use tss_esapi::tcti_ldr::TctiNameConf;
    use tss_esapi::utils::create_unrestricted_signing_ecc_public;
    use tss_esapi::Context as Tss;

    pub struct TpmSigner {
        ctx: RefCell<Tss>,
        key: KeyHandle,
        x: [u8; 32],
        y: [u8; 32],
    }

    fn pad32(b: &[u8]) -> Result<[u8; 32]> {
        if b.len() > 32 {
            bail!("TPM returned a {}-byte P-256 value", b.len());
        }
        let mut o = [0u8; 32];
        o[32 - b.len()..].copy_from_slice(b);
        Ok(o)
    }

    impl TpmSigner {
        pub fn open(tcti: &str) -> Result<Self> {
            let conf = TctiNameConf::from_str(tcti).with_context(|| format!("TCTI {tcti}"))?;
            let mut ctx = Tss::new(conf).with_context(|| format!("opening TPM via {tcti}"))?;
            let template = create_unrestricted_signing_ecc_public(
                EccScheme::EcDsa(HashScheme::new(HashingAlgorithm::Sha256)),
                EccCurve::NistP256,
            )?;
            let res = ctx
                .execute_with_nullauth_session(|c| c.create_primary(Hierarchy::Owner, template, None, None, None, None))
                .context("TPM2_CreatePrimary (ECC P-256 signing key)")?;
            let (x, y) = match &res.out_public {
                Public::Ecc { unique, .. } => (pad32(unique.x().value())?, pad32(unique.y().value())?),
                _ => bail!("TPM returned a non-ECC public area"),
            };
            Ok(Self { ctx: RefCell::new(ctx), key: res.key_handle, x, y })
        }
    }

    impl Es256Signer for TpmSigner {
        fn public_xy(&self) -> Result<([u8; 32], [u8; 32])> {
            Ok((self.x, self.y))
        }

        fn sign_es256(&self, msg: &[u8]) -> Result<[u8; 64]> {
            use sha2::{Digest as _, Sha256};
            let d = Digest::try_from(Sha256::digest(msg).to_vec())?;
            let validation = TPMT_TK_HASHCHECK { tag: TPM2_ST_HASHCHECK, hierarchy: TPM2_RH_NULL, digest: Default::default() };
            let key = self.key;
            let sig = self
                .ctx
                .borrow_mut()
                .execute_with_nullauth_session(|c| c.sign(key, d, SignatureScheme::Null, validation.try_into()?))
                .context("TPM2_Sign")?;
            match sig {
                Signature::EcDsa(s) => {
                    let mut o = [0u8; 64];
                    o[..32].copy_from_slice(&pad32(s.signature_r().value())?);
                    o[32..].copy_from_slice(&pad32(s.signature_s().value())?);
                    Ok(o)
                }
                _ => bail!("TPM returned a non-ECDSA signature"),
            }
        }
    }

    impl Drop for TpmSigner {
        fn drop(&mut self) {
            let _ = self.ctx.borrow_mut().flush_context(self.key.into());
        }
    }
}

pub fn open_signer(c: &CredSection) -> Result<Box<dyn Es256Signer>> {
    match c.backend.as_str() {
        #[cfg(feature = "tpm")]
        "tpm" => Ok(Box::new(tpm::TpmSigner::open(&c.tcti)?)),
        #[cfg(not(feature = "tpm"))]
        "tpm" => bail!("this build has no TPM support (rebuild with --features tpm)"),
        "soft" => Ok(Box::new(load_or_create_soft(&c.key_path)?)),
        b => bail!("unknown cred backend {b}"),
    }
}

/// JWK + thumbprint of the broker's key, for registering with the
/// authorization server.
pub fn public_info(s: &dyn Es256Signer) -> Result<Value> {
    let (x, y) = s.public_xy()?;
    Ok(json!({"jwk": jwk(&x, &y), "jkt": jkt(&x, &y)}))
}

// ---------------------------------------------------------------------------
// Caller identification
// ---------------------------------------------------------------------------

const SO_PEERPIDFD: libc::c_int = 77;

/// (pid, uid, pidfd) of the peer. The pidfd pins the process that connected.
fn peer(s: &UnixStream) -> Option<(u32, u32, OwnedFd)> {
    let mut cred = libc::ucred { pid: 0, uid: u32::MAX, gid: 0 };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: valid fd and out-pointer of the advertised length.
    let rc = unsafe {
        libc::getsockopt(s.as_raw_fd(), libc::SOL_SOCKET, libc::SO_PEERCRED, &mut cred as *mut _ as *mut libc::c_void, &mut len)
    };
    if rc != 0 || cred.pid <= 0 {
        return None;
    }
    let mut pfd: libc::c_int = -1;
    let mut l2 = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: as above; SO_PEERPIDFD returns a new pidfd we then own.
    let rc = unsafe { libc::getsockopt(s.as_raw_fd(), libc::SOL_SOCKET, SO_PEERPIDFD, &mut pfd as *mut _ as *mut libc::c_void, &mut l2) };
    let pidfd = if rc == 0 && pfd >= 0 {
        // SAFETY: fresh descriptor owned from here on.
        unsafe { OwnedFd::from_raw_fd(pfd) }
    } else {
        // kernels < 6.5: pidfd_open right away (small reuse window remains)
        // SAFETY: plain syscall.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, cred.pid, 0) } as libc::c_int;
        if fd < 0 {
            return None;
        }
        // SAFETY: fresh descriptor.
        unsafe { OwnedFd::from_raw_fd(fd) }
    };
    Some((cred.pid as u32, cred.uid, pidfd))
}

/// The pid a pidfd refers to now (-1 / None once the process has exited).
fn pidfd_pid(fd: &OwnedFd) -> Option<u32> {
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", fd.as_raw_fd())).ok()?;
    let p = info.lines().find_map(|l| l.strip_prefix("Pid:"))?.trim().parse::<i64>().ok()?;
    (p > 0).then_some(p as u32)
}

// ---------------------------------------------------------------------------
// Broker
// ---------------------------------------------------------------------------

struct Client {
    rule: CredClient,
    ident: Option<(u32, u64)>,
    bucket: f64,
    last: Instant,
}

struct Conn {
    s: UnixStream,
    buf: Vec<u8>,
    since: Instant,
    pid: u32,
    uid: u32,
    pidfd: OwnedFd,
}

pub struct Broker {
    listener: UnixListener,
    path: PathBuf,
    signer: Box<dyn Es256Signer>,
    clients: Vec<Client>,
    per_minute: f64,
    conns: Vec<Conn>,
    pub jkt: String,
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn ident_of(p: &Path) -> Option<(u32, u64)> {
    std::fs::metadata(p).ok().map(|m| (kernel_dev(m.dev()), m.ino()))
}

impl Broker {
    pub fn new(c: &CredSection, signer: Box<dyn Es256Signer>, path: &Path) -> Result<Self> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
            std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o755))?;
        }
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path).with_context(|| format!("binding {}", path.display()))?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o666))?;
        listener.set_nonblocking(true)?;
        let (x, y) = signer.public_xy()?;
        let per_minute = c.max_per_minute as f64;
        let clients = c
            .clients
            .iter()
            .map(|r| Client { ident: ident_of(&r.exe), rule: r.clone(), bucket: per_minute, last: Instant::now() })
            .collect();
        Ok(Self { listener, path: path.to_path_buf(), signer, clients, per_minute, conns: Vec::new(), jkt: jkt(&x, &y) })
    }

    /// Re-resolve client executables (package upgrades change the inode).
    pub fn refresh(&mut self) {
        for c in &mut self.clients {
            c.ident = ident_of(&c.rule.exe);
        }
    }

    /// Serve whatever is ready; returns log records. Never blocks.
    pub fn poll(&mut self, k: &Kernel) -> Vec<Value> {
        let mut logs = Vec::new();
        while self.conns.len() < MAX_CONNS {
            match self.listener.accept() {
                Ok((s, _)) => {
                    let Some((pid, uid, pidfd)) = peer(&s) else { continue };
                    if s.set_nonblocking(true).is_err() {
                        continue;
                    }
                    self.conns.push(Conn { s, buf: Vec::new(), since: Instant::now(), pid, uid, pidfd });
                }
                Err(_) => break,
            }
        }
        let mut done = Vec::new();
        let mut chunk = [0u8; 4096];
        for (i, c) in self.conns.iter_mut().enumerate() {
            if c.since.elapsed() > CONN_DEADLINE {
                done.push((i, None));
                continue;
            }
            match c.s.read(&mut chunk) {
                Ok(0) => done.push((i, None)),
                Ok(n) => {
                    c.buf.extend_from_slice(&chunk[..n]);
                    if let Some(j) = c.buf.iter().position(|b| *b == b'\n') {
                        let line = String::from_utf8_lossy(&c.buf[..j]).to_string();
                        done.push((i, Some(line)));
                    } else if c.buf.len() > MAX_REQ {
                        done.push((i, None));
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::Interrupted => {}
                Err(_) => done.push((i, None)),
            }
        }
        for (i, line) in done.into_iter().rev() {
            let mut c = self.conns.swap_remove(i);
            let Some(line) = line else { continue };
            let (reply, log) = self.handle(k, &c, &line);
            let _ = c.s.set_nonblocking(false);
            let _ = c.s.set_write_timeout(Some(Duration::from_millis(100)));
            let _ = c.s.write_all((reply.to_string() + "\n").as_bytes());
            logs.push(log);
        }
        logs
    }

    fn handle(&mut self, k: &Kernel, c: &Conn, line: &str) -> (Value, Value) {
        let exe = std::fs::read_link(format!("/proc/{}/exe", c.pid)).map(|p| p.display().to_string()).unwrap_or_default();
        let ident = std::fs::metadata(format!("/proc/{}/exe", c.pid)).ok().map(|m| (kernel_dev(m.dev()), m.ino()));
        let refuse = |why: String| {
            (
                json!({"ok": false, "error": why}),
                json!({"type": "cred_refused", "pid": c.pid, "uid": c.uid, "exe": exe, "reason": why}),
            )
        };
        // the identity read above must belong to the process that connected
        if pidfd_pid(&c.pidfd) != Some(c.pid) {
            return refuse("caller exited or pid was reused".into());
        }
        let Some(ident) = ident else { return refuse("cannot identify caller".into()) };
        let Some(ci) = self.clients.iter().position(|cl| cl.ident == Some(ident) && cl.rule.uid.is_none_or(|u| u == c.uid)) else {
            return refuse("caller is not a configured cred client".into());
        };
        match k.task_state(c.pid) {
            Ok(Some(t)) if t.taint & T_REVOKED != 0 => return refuse("caller is revoked".into()),
            Ok(_) => {}
            Err(e) => return refuse(format!("cannot read caller state: {e}")),
        }
        let req: ProofRequest = match serde_json::from_str(line) {
            Ok(r) => r,
            Err(e) => return refuse(format!("bad request: {e}")),
        };
        if let Err(e) = req.validate() {
            return refuse(e.to_string());
        }
        let cl = &mut self.clients[ci];
        if !cl.rule.htu_prefixes.iter().any(|p| req.htu.starts_with(p.as_str())) {
            return refuse(format!("htu {} not allowed for this client", req.htu));
        }
        if !cl.rule.methods.is_empty() && !cl.rule.methods.contains(&req.htm) {
            return refuse(format!("method {} not allowed for this client", req.htm));
        }
        let el = cl.last.elapsed().as_secs_f64();
        cl.last = Instant::now();
        cl.bucket = (cl.bucket + el * self.per_minute / 60.0).min(self.per_minute);
        if cl.bucket < 1.0 {
            return refuse("rate limit".into());
        }
        cl.bucket -= 1.0;
        let mut jti = [0u8; 16];
        if getrandom_fill(&mut jti).is_err() {
            return refuse("no randomness".into());
        }
        match make_proof(self.signer.as_ref(), &req, now_unix(), &jti) {
            Ok(p) => (
                json!({"ok": true, "dpop": p, "jkt": self.jkt}),
                json!({"type": "cred_proof", "pid": c.pid, "uid": c.uid, "exe": exe, "htm": req.htm, "htu": req.htu}),
            ),
            Err(e) => refuse(format!("signing failed: {e:#}")),
        }
    }
}

fn getrandom_fill(b: &mut [u8]) -> std::io::Result<()> {
    // SAFETY: getrandom(2) into a valid buffer.
    let n = unsafe { libc::getrandom(b.as_mut_ptr() as *mut libc::c_void, b.len(), 0) };
    if n as usize == b.len() {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

impl Drop for Broker {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Client side: ask the broker for one proof.
pub fn request_proof(req: &ProofRequest, hold: Duration) -> Result<Value> {
    let mut s = UnixStream::connect(CRED_SOCKET).with_context(|| format!("connecting {CRED_SOCKET} (is [cred] enabled?)"))?;
    std::thread::sleep(hold);
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    s.write_all((serde_json::to_string(req)? + "\n").as_bytes())?;
    let mut out = String::new();
    s.read_to_string(&mut out)?;
    let v: Value = serde_json::from_str(out.trim()).context("broker reply")?;
    if v.get("ok").and_then(Value::as_bool) != Some(true) {
        bail!("broker refused: {}", v.get("error").and_then(Value::as_str).unwrap_or("?"));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sentinel_core::cred::{verify_proof, ProofCheck, ReplayCache};

    #[test]
    fn soft_key_file_created_0600_and_reloaded() {
        let d = std::env::temp_dir().join(format!("snt-cred-{}", std::process::id()));
        let p = d.join("k");
        let a = load_or_create_soft(&p).unwrap();
        assert_eq!(std::fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o600);
        let b = load_or_create_soft(&p).unwrap();
        assert_eq!(a.public_xy().unwrap(), b.public_xy().unwrap());
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Runs against a real TPM or swtpm when SNT_TEST_TCTI is set, e.g.
    /// SNT_TEST_TCTI=swtpm:host=127.0.0.1,port=2321
    #[cfg(feature = "tpm")]
    #[test]
    fn tpm_signer_roundtrip_and_determinism() {
        let Ok(tcti) = std::env::var("SNT_TEST_TCTI") else {
            eprintln!("SNT_TEST_TCTI unset: TPM test skipped");
            return;
        };
        let s = tpm::TpmSigner::open(&tcti).unwrap();
        let (x, y) = s.public_xy().unwrap();
        let req = ProofRequest { htm: "GET".into(), htu: "https://api.example.com/v1/me".into(), ath: None, nonce: None };
        let now = now_unix();
        let mut rc = ReplayCache::new(100);
        for i in 0..20u8 {
            let p = make_proof(&s, &req, now, &[i; 16]).unwrap();
            let chk = ProofCheck {
                htm: "GET",
                url: "https://api.example.com/v1/me",
                now,
                max_age: 60,
                skew: 5,
                expected_jkt: Some(&jkt(&x, &y)),
                access_token: None,
                nonce: None,
            };
            verify_proof(&p, &chk, &mut rc).unwrap();
        }
        drop(s);
        // the primary key is re-derived from the owner seed: same public key
        let s2 = tpm::TpmSigner::open(&tcti).unwrap();
        assert_eq!(s2.public_xy().unwrap(), (x, y));
    }
}
