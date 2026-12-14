//! Canonical event export: every kernel event as one `sentinel.event.v1`
//! JSON line, the record format shared with the TPU training pipeline
//! (schema: sentinel_tpu/schema/sentinel_event_v1.schema.json, vendored in
//! tests/fixtures for validation).
//!
//! Anti-leakage rules of the schema, enforced here by construction:
//! * Sentinel's own judgements go ONLY to `verdict`, `taint` and
//!   `source_meta`, which the training pipeline never feeds to the model.
//!   That includes the verdict, the taint bits, the taint *reason* (it says
//!   which inodes Sentinel labelled secret) and badges.
//! * `return_value` is left out: for these events it would only be −EPERM
//!   on a deny, i.e. the verdict again, inside a model input field.
//! * Model-input fields carry only what an unprivileged observer of the
//!   syscall could see: who (pid, ppid, uid, comm, executable identity, cgroup),
//!   what (event name), and on what (destination address/port, mapping
//!   protection, target pid).

use crate::abi::*;
use crate::events::{reason_name, type_name};
use anyhow::{Context, Result};
use sentinel_core::policy::format_addr;
use serde_json::{json, Map, Value};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

pub const SCHEMA_ID: &str = "sentinel.event.v1";
pub const SOURCE: &str = "sentinel_agent";

const AF_UNIX: u16 = 1;
const AF_INET: u16 = 2;
const AF_INET6: u16 = 10;

fn family_name(f: u16) -> Option<&'static str> {
    match f {
        AF_UNIX => Some("AF_UNIX"),
        AF_INET => Some("AF_INET"),
        AF_INET6 => Some("AF_INET6"),
        _ => None,
    }
}

/// PROT_* as the source would print it (mapping events only).
fn prot_flags(p: u32) -> String {
    let mut v = Vec::new();
    for (bit, name) in [(1u32, "PROT_READ"), (2, "PROT_WRITE"), (4, "PROT_EXEC")] {
        if p & bit != 0 {
            v.push(name);
        }
    }
    if v.is_empty() {
        "PROT_NONE".into()
    } else {
        v.join("|")
    }
}

/// Verdict in the schema's vocabulary: observe-mode match = hold, deny = cut.
fn verdict_v1(v: i32) -> &'static str {
    match v {
        V_DENY => "cut",
        V_OBSERVE => "hold",
        _ => "allow",
    }
}

/// Build one `sentinel.event.v1` object. Absent values are omitted rather than
/// written as null (the schema accepts both; omission keeps lines short).
pub fn to_v1(e: &SntEvent, host: &str, cgroup: &str) -> Value {
    let mut o = Map::new();
    o.insert("schema".into(), json!(SCHEMA_ID));
    o.insert("source".into(), json!(SOURCE));
    o.insert("host".into(), json!(host));
    o.insert("ts_ns".into(), json!(e.ts_ns));
    o.insert("cgroup".into(), json!(cgroup));
    o.insert("pid".into(), json!(e.tgid));
    o.insert("tid".into(), json!(e.pid));
    if e.ppid != 0 {
        o.insert("ppid".into(), json!(e.ppid));
    }
    o.insert("uid".into(), json!(e.uid));
    let comm = e.comm();
    if !comm.is_empty() {
        o.insert("comm".into(), json!(comm));
    }
    if e.exe_ino != 0 {
        o.insert("exe_identity".into(), json!(format!("exe:{}:{}", e.exe_dev, e.exe_ino)));
    }
    o.insert("event_name".into(), json!(type_name(e.type_)));

    let mut args = Map::new();
    if let Some(f) = family_name(e.family) {
        args.insert("addr_family".into(), json!(f));
        if e.family != AF_UNIX {
            args.insert("addr".into(), json!(format_addr(&e.daddr)));
            args.insert("port".into(), json!(e.dport));
        }
    }
    if matches!(e.type_, EV_ANON_EXEC | EV_FILELESS) {
        args.insert("flags".into(), json!(prot_flags(e.aux)));
    }
    if e.peer_tgid != 0 && e.type_ != EV_TAINT {
        args.insert("target_pid".into(), json!(e.peer_tgid));
    }
    if !args.is_empty() {
        o.insert("args".into(), Value::Object(args));
    }

    // ---- never model input below this line ----
    o.insert("verdict".into(), json!(verdict_v1(e.verdict)));
    o.insert("taint".into(), json!(e.taint_after));
    let mut meta = Map::new();
    meta.insert("type_code".into(), json!(e.type_));
    meta.insert("aux".into(), json!(e.aux));
    if e.type_ == EV_TAINT {
        meta.insert("reason".into(), json!(reason_name(e.aux)));
        meta.insert("taint_before".into(), json!(e.taint_before));
        if e.peer_tgid != 0 {
            meta.insert("peer_tgid".into(), json!(e.peer_tgid));
        }
    }
    if e.ino != 0 {
        meta.insert("ino".into(), json!(e.ino));
        meta.insert("dev".into(), json!(e.dev));
    }
    if e.badge_id != 0 {
        meta.insert("badge_id".into(), json!(e.badge_id));
    }
    o.insert("source_meta".into(), Value::Object(meta));
    Value::Object(o)
}

/// Append-only JSONL sink. Buffered; flushed every agent tick and on drop.
pub struct Telemetry {
    out: BufWriter<File>,
    host: String,
    pub written: u64,
}

impl Telemetry {
    pub fn open(path: &Path, host: &str) -> Result<Self> {
        let f = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(path)
            .with_context(|| format!("opening telemetry file {}", path.display()))?;
        Ok(Self { out: BufWriter::new(f), host: host.to_string(), written: 0 })
    }

    pub fn write(&mut self, e: &SntEvent, cgroup: &str) -> Result<()> {
        serde_json::to_writer(&mut self.out, &to_v1(e, &self.host, cgroup))?;
        self.out.write_all(b"\n")?;
        self.written += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.out.flush().context("flushing telemetry")
    }
}

impl Drop for Telemetry {
    fn drop(&mut self) {
        let _ = self.out.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(type_: u32) -> SntEvent {
        let mut e: SntEvent = from_bytes(&[0u8; std::mem::size_of::<SntEvent>()]).unwrap();
        e.type_ = type_;
        e.ts_ns = 123_456_789;
        e.tgid = 42;
        e.pid = 43;
        e.ppid = 1;
        e.uid = 1000;
        e.comm[..4].copy_from_slice(b"curl");
        e.exe_ino = 777;
        e.exe_dev = 8 << 20 | 1;
        e
    }

    const MODEL_INPUT: [&str; 12] = [
        "ts_ns", "cgroup", "pid", "tid", "ppid", "uid", "mnt_ns", "comm", "exe_identity", "event_name",
        "return_value", "args",
    ];
    const ALLOWED: [&str; 20] = [
        "schema", "source", "host", "ts_ns", "seq_key", "cgroup", "pid", "tid", "ppid", "uid", "mnt_ns", "comm",
        "exe_identity", "event_name", "return_value", "args", "verdict", "taint", "labels", "source_meta",
    ];

    #[test]
    fn egress_event_maps_to_v1() {
        let mut e = ev(EV_EGRESS);
        e.family = AF_INET;
        e.dport = 443;
        e.daddr[10] = 0xff;
        e.daddr[11] = 0xff;
        e.daddr[12..].copy_from_slice(&[192, 0, 2, 7]);
        e.verdict = V_DENY;
        e.taint_after = 1;
        let v = to_v1(&e, "h1", "/svc");
        assert_eq!(v["schema"], SCHEMA_ID);
        assert_eq!(v["event_name"], "egress");
        assert_eq!(v["pid"], 42);
        assert_eq!(v["tid"], 43);
        assert_eq!(v["ppid"], 1);
        assert_eq!(v["exe_identity"], format!("exe:{}:777", 8 << 20 | 1));
        assert_eq!(v["args"]["addr_family"], "AF_INET");
        assert_eq!(v["args"]["addr"], "192.0.2.7");
        assert_eq!(v["args"]["port"], 443);
        assert_eq!(v["verdict"], "cut");
        assert!(v.get("return_value").is_none());
    }

    #[test]
    fn only_schema_fields_and_no_judgement_in_model_input() {
        for t in [EV_TAINT, EV_EGRESS, EV_FILELESS, EV_ANON_EXEC, EV_PTRACE, EV_SELF_PROT, EV_BPF_LOAD, EV_REVOKED] {
            let mut e = ev(t);
            e.aux = R_OPEN_SECRET;
            e.peer_tgid = 9;
            e.ino = 5;
            e.dev = 6;
            e.badge_id = 3;
            e.taint_after = 0b11;
            e.verdict = V_OBSERVE;
            let v = to_v1(&e, "h", "/");
            let o = v.as_object().unwrap();
            for k in o.keys() {
                assert!(ALLOWED.contains(&k.as_str()), "field {k} not in schema");
            }
            // judgements live only outside the model-input fields
            let input: String = MODEL_INPUT
                .iter()
                .filter_map(|k| o.get(*k))
                .map(|x| x.to_string())
                .collect();
            assert!(!input.contains("open_secret"), "taint reason leaked into model input for type {t}");
            assert!(!input.contains("hold") && !input.contains("cut"), "verdict leaked for type {t}");
            if t == EV_TAINT {
                assert!(v["args"].get("target_pid").is_none(), "taint peer must stay in source_meta");
                assert_eq!(v["source_meta"]["reason"], "open_secret");
            }
        }
    }

    #[test]
    fn mapping_events_carry_prot_flags() {
        let mut e = ev(EV_ANON_EXEC);
        e.aux = 4 | 2 | 1;
        assert_eq!(to_v1(&e, "h", "/")["args"]["flags"], "PROT_READ|PROT_WRITE|PROT_EXEC");
        e.aux = 0;
        assert_eq!(to_v1(&e, "h", "/")["args"]["flags"], "PROT_NONE");
    }

    #[test]
    fn writer_appends_lines() {
        let dir = std::env::temp_dir().join(format!("snt-tel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.jsonl");
        let _ = std::fs::remove_file(&p);
        {
            let mut t = Telemetry::open(&p, "h").unwrap();
            t.write(&ev(EV_EGRESS), "/a").unwrap();
            t.write(&ev(EV_TAINT), "/b").unwrap();
        }
        let s = std::fs::read_to_string(&p).unwrap();
        let lines: Vec<Value> = s.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1]["cgroup"], "/b");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
