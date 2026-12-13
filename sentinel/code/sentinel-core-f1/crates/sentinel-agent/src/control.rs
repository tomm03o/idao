//! Local control socket (root-only). One JSON request per connection:
//!   {"cmd":"status"}
//!   {"cmd":"stop","token":"..."}           (needs agent.shutdown_token_sha256)
//!   {"cmd":"taint","pid":1234}
//!   {"cmd":"release","cgroup":"/x","token":"..."}   lift a quarantine

use anyhow::{Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub struct Control {
    listener: UnixListener,
    path: PathBuf,
    token_hash: Option<[u8; 32]>,
}

pub enum Request {
    Status,
    Stop,
    Taint(u32),
    Release(String),
}

impl Control {
    pub fn bind(path: &Path, token_sha256_hex: &str) -> Result<Self> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
            std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700))?;
        }
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path).with_context(|| format!("binding {}", path.display()))?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        listener.set_nonblocking(true)?;
        let token_hash = if token_sha256_hex.is_empty() {
            None
        } else {
            let v = hex::decode(token_sha256_hex)?;
            Some(v.try_into().map_err(|_| anyhow::anyhow!("token hash must be 32 bytes"))?)
        };
        Ok(Self { listener, path: path.to_path_buf(), token_hash })
    }

    fn token_ok(&self, req: &Value) -> bool {
        let Some(h) = self.token_hash else { return false };
        let Some(t) = req.get("token").and_then(|t| t.as_str()) else { return false };
        let got: [u8; 32] = Sha256::digest(t.as_bytes()).into();
        // constant-time compare
        got.iter().zip(h.iter()).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0
    }

    /// Accept at most one pending connection and parse its request.
    pub fn poll(&self) -> Option<(UnixStream, Result<Request, String>)> {
        let (mut s, _) = self.listener.accept().ok()?;
        let _ = s.set_nonblocking(false);
        let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
        let mut line = String::new();
        if BufReader::new(&mut s).read_line(&mut line).is_err() {
            return None;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => return Some((s, Err(format!("bad json: {e}")))),
        };
        let r = match req.get("cmd").and_then(|c| c.as_str()) {
            Some("status") => Ok(Request::Status),
            Some("stop") if self.token_ok(&req) => Ok(Request::Stop),
            Some("stop") => Err("stop refused: invalid or unconfigured token".into()),
            Some("taint") => match req.get("pid").and_then(|p| p.as_u64()) {
                Some(p) => Ok(Request::Taint(p as u32)),
                None => Err("taint needs pid".into()),
            },
            Some("release") if self.token_ok(&req) => match req.get("cgroup").and_then(|c| c.as_str()) {
                Some(c) => Ok(Request::Release(c.to_string())),
                None => Err("release needs cgroup".into()),
            },
            Some("release") => Err("release refused: invalid or unconfigured token".into()),
            _ => Err("unknown cmd".into()),
        };
        Some((s, r))
    }

    pub fn reply(mut s: UnixStream, v: Value) {
        let _ = s.write_all((v.to_string() + "\n").as_bytes());
    }
}

impl Drop for Control {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub fn client(path: &Path, req: Value) -> Result<Value> {
    let mut s = UnixStream::connect(path).with_context(|| format!("connecting {}", path.display()))?;
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    s.write_all((req.to_string() + "\n").as_bytes())?;
    let mut line = String::new();
    BufReader::new(&mut s).read_line(&mut line)?;
    Ok(serde_json::from_str(&line).unwrap_or_else(|_| json!({"raw": line})))
}
