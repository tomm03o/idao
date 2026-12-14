//! Score ingestion socket for the per-entity e-process (`[entity]`).
//!
//! The external scorer (the detection model) streams newline-delimited JSON
//! over the root-only unix socket /run/sentinel/score:
//!
//! ```text
//!   {"entity":"sess:4242","p":0.0007,"tgid":4242}
//!   {"entity":"sess:4242","end":true}
//! ```
//!
//! `p` is the action's p-value, super-uniform under "this entity is benign"
//! given its past. `tgid` is the process to act on (session root) and is
//! optional after the first line of an entity. A connection may stay open and
//! carry any number of lines; the agent never blocks on it. Peers must be
//! uid 0 (SO_PEERCRED), on top of the 0600 socket inside the 0700 directory.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::io::{ErrorKind, Read};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};

pub const SCORE_SOCKET: &str = "/run/sentinel/score";
const MAX_CONNS: usize = 32;
const MAX_LINE: usize = 4096;
/// bound on lines processed per poll so a flooding scorer cannot starve the
/// kernel event loop
const MAX_LINES_PER_POLL: usize = 20_000;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreLine {
    pub entity: String,
    #[serde(default)]
    pub p: Option<f64>,
    #[serde(default)]
    pub tgid: Option<u32>,
    #[serde(default)]
    pub end: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    Score { entity: String, p: f64, tgid: Option<u32> },
    End { entity: String },
    Bad(String),
}

pub fn parse_line(line: &str) -> Input {
    let l: ScoreLine = match serde_json::from_str(line) {
        Ok(l) => l,
        Err(e) => return Input::Bad(format!("bad score line: {e}")),
    };
    if l.entity.is_empty() || l.entity.len() > 256 {
        return Input::Bad("entity must be 1..=256 bytes".into());
    }
    if l.end {
        return Input::End { entity: l.entity };
    }
    match l.p {
        Some(p) if (0.0..=1.0).contains(&p) => Input::Score { entity: l.entity, p, tgid: l.tgid },
        Some(p) => Input::Bad(format!("p-value {p} outside [0,1]")),
        None => Input::Bad("score line needs p (or end)".into()),
    }
}

struct Conn {
    s: UnixStream,
    buf: Vec<u8>,
}

pub struct ScoreSocket {
    listener: UnixListener,
    path: PathBuf,
    conns: Vec<Conn>,
}

fn peer_uid(s: &UnixStream) -> Option<u32> {
    use std::os::fd::AsRawFd;
    let mut cred = libc::ucred { pid: 0, uid: u32::MAX, gid: 0 };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: valid fd, out-pointer to a ucred of the advertised length.
    let rc = unsafe {
        libc::getsockopt(
            s.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            &mut cred as *mut _ as *mut libc::c_void,
            &mut len,
        )
    };
    (rc == 0).then_some(cred.uid)
}

impl ScoreSocket {
    pub fn bind(path: &Path) -> Result<Self> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
            std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700))?;
        }
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path).with_context(|| format!("binding {}", path.display()))?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        listener.set_nonblocking(true)?;
        Ok(Self { listener, path: path.to_path_buf(), conns: Vec::new() })
    }

    /// Accept pending connections and return every complete line available
    /// now. Never blocks.
    pub fn poll(&mut self) -> Vec<Input> {
        while self.conns.len() < MAX_CONNS {
            match self.listener.accept() {
                Ok((s, _)) => {
                    if peer_uid(&s) != Some(0) || s.set_nonblocking(true).is_err() {
                        continue; // dropped: closes the connection
                    }
                    self.conns.push(Conn { s, buf: Vec::new() });
                }
                Err(_) => break,
            }
        }
        let mut out = Vec::new();
        let mut chunk = [0u8; 16384];
        self.conns.retain_mut(|c| {
            loop {
                if out.len() >= MAX_LINES_PER_POLL {
                    return true;
                }
                match c.s.read(&mut chunk) {
                    Ok(0) => return false,
                    Ok(n) => {
                        c.buf.extend_from_slice(&chunk[..n]);
                        while let Some(i) = c.buf.iter().position(|b| *b == b'\n') {
                            let line: Vec<u8> = c.buf.drain(..=i).collect();
                            let line = String::from_utf8_lossy(&line[..line.len() - 1]).trim().to_string();
                            if !line.is_empty() {
                                out.push(parse_line(&line));
                            }
                        }
                        if c.buf.len() > MAX_LINE {
                            out.push(Input::Bad("score line too long; connection dropped".into()));
                            return false;
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => return true,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => return false,
                }
            }
        });
        out
    }
}

impl Drop for ScoreSocket {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// All current descendants of `root` (not including it), from /proc.
pub fn descendants(root: u32) -> Vec<u32> {
    let mut children: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    if let Ok(rd) = std::fs::read_dir("/proc") {
        for e in rd.flatten() {
            let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
            let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else { continue };
            // comm may contain spaces and parentheses: ppid follows the LAST ')'
            let Some(rest) = stat.rfind(')').map(|i| &stat[i + 1..]) else { continue };
            let Some(ppid) = rest.split_whitespace().nth(1).and_then(|s| s.parse::<u32>().ok()) else { continue };
            children.entry(ppid).or_default().push(pid);
        }
    }
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(p) = stack.pop() {
        if let Some(cs) = children.get(&p) {
            for &c in cs {
                if c != root && !out.contains(&c) {
                    out.push(c);
                    stack.push(c);
                }
            }
        }
    }
    out
}

/// cgroup v2 path of a process, relative to the cgroup root ("0::/x/y").
pub fn cgroup_of(tgid: u32) -> Option<String> {
    let s = std::fs::read_to_string(format!("/proc/{tgid}/cgroup")).ok()?;
    s.lines().find_map(|l| l.strip_prefix("0::")).map(|p| p.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parsing() {
        assert_eq!(
            parse_line(r#"{"entity":"s1","p":0.01,"tgid":5}"#),
            Input::Score { entity: "s1".into(), p: 0.01, tgid: Some(5) }
        );
        assert_eq!(parse_line(r#"{"entity":"s1","end":true}"#), Input::End { entity: "s1".into() });
        assert!(matches!(parse_line(r#"{"entity":"s1","p":1.5}"#), Input::Bad(_)));
        assert!(matches!(parse_line(r#"{"entity":"s1"}"#), Input::Bad(_)));
        assert!(matches!(parse_line(r#"{"entity":"","p":0.1}"#), Input::Bad(_)));
        assert!(matches!(parse_line(r#"{"entity":"s","p":0.1,"x":1}"#), Input::Bad(_)));
        assert!(matches!(parse_line("nope"), Input::Bad(_)));
    }

    #[test]
    fn stream_split_across_reads() {
        if unsafe { libc::geteuid() } != 0 {
            return; // peer check requires uid 0
        }
        let p = std::env::temp_dir().join(format!("snt-score-{}/score", std::process::id()));
        let mut sock = ScoreSocket::bind(&p).unwrap();
        let mut c = UnixStream::connect(&p).unwrap();
        c.write_all(b"{\"entity\":\"a\",\"p\":0.5}\n{\"entity\":\"a\",").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let first = sock.poll();
        assert_eq!(first, vec![Input::Score { entity: "a".into(), p: 0.5, tgid: None }]);
        c.write_all(b"\"p\":0.001}\n").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(sock.poll(), vec![Input::Score { entity: "a".into(), p: 0.001, tgid: None }]);
        drop(c);
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(sock.poll().is_empty());
        assert!(sock.conns.is_empty());
        std::fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }

    #[test]
    fn descendants_of_self_include_child() {
        let mut child = std::process::Command::new("sleep").arg("2").spawn().unwrap();
        let d = descendants(std::process::id());
        assert!(d.contains(&child.id()));
        child.kill().unwrap();
        let _ = child.wait();
    }
}
