//! Policy file schema (TOML) and validation.

use crate::detector::entity::EntityParams;
use crate::detector::tracker::DetectorParams;
use crate::gate::GateConfig;
use crate::taint;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv6Addr};
use std::path::PathBuf;

pub const MAX_PORTS_PER_RULE: usize = 8;
/// capacity of the kernel maps behind `[[exec_allow]]`
pub const MAX_EXEC_SCOPES: usize = 256;
pub const MAX_EXEC_ALLOW: usize = 4096;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    #[serde(default)]
    pub agent: AgentSection,
    #[serde(default)]
    pub enforce: EnforceSection,
    #[serde(default)]
    pub secrets: SecretsSection,
    #[serde(default, rename = "badge")]
    pub badges: Vec<BadgeRule>,
    #[serde(default, rename = "allow")]
    pub allow: Vec<AllowRule>,
    #[serde(default)]
    pub detector: DetectorSection,
    #[serde(default)]
    pub gate: GateConfig,
    #[serde(default)]
    pub telemetry: TelemetrySection,
    #[serde(default, rename = "exec_allow")]
    pub exec_allow: Vec<ExecAllowRule>,
    #[serde(default)]
    pub entity: EntitySection,
    #[serde(default)]
    pub cred: CredSection,
}

/// `[cred]`: the host-bound credential broker. Local programs ask the agent
/// for DPoP proofs (RFC 9449) over the socket /run/sentinel-cred/cred; the
/// signing key is a TPM primary key (non-exportable) or, without a TPM, a
/// software key that must sit under a `[secrets]` label.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CredSection {
    pub enabled: bool,
    /// "tpm" or "soft"
    pub backend: String,
    /// TSS2 TCTI for the tpm backend, e.g. "device:/dev/tpmrm0"
    pub tcti: String,
    /// software key file for the soft backend
    pub key_path: PathBuf,
    /// proofs per minute per client program
    pub max_per_minute: u32,
    #[serde(rename = "client")]
    pub clients: Vec<CredClient>,
}

impl Default for CredSection {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: "tpm".into(),
            tcti: "device:/dev/tpmrm0".into(),
            key_path: PathBuf::from("/var/lib/sentinel/cred-p256.key"),
            max_per_minute: 600,
            clients: Vec::new(),
        }
    }
}

/// `[[cred.client]]`: a program allowed to obtain proofs, and for which URLs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CredClient {
    /// the client's executable (matched by dev + inode of /proc/<pid>/exe)
    pub exe: PathBuf,
    /// required uid of the caller; absent = any uid
    #[serde(default)]
    pub uid: Option<u32>,
    /// proofs are issued only for htu values starting with one of these
    pub htu_prefixes: Vec<String>,
    /// allowed HTTP methods; empty = all
    #[serde(default)]
    pub methods: Vec<String>,
}

/// `[[exec_allow]]`: processes in `cgroup` (or any cgroup below it; the
/// deepest configured cgroup wins) may only execve the listed files. A script
/// needs both the script and its interpreter listed, because the kernel checks
/// every stage of the binfmt chain. The agent re-resolves cgroup ids and file
/// inodes every tick, so service restarts and package upgrades are followed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecAllowRule {
    /// cgroup path relative to the cgroup2 root, e.g. "/system.slice/nginx.service"
    pub cgroup: String,
    /// absolute paths of the executables allowed in that cgroup
    pub allow: Vec<PathBuf>,
}

/// `[entity]`: per-entity e-process fed by an external scorer over the
/// root-only socket /run/sentinel/score.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(try_from = "toml::Table")]
pub struct EntitySection {
    pub enabled: bool,
    /// executable run on DIVERT as `<hook> <tgid> <entity> <ln e>`; empty = log only
    pub divert_hook: String,
    /// signed entity-level calibration (`sentinel entity calibrate`); empty =
    /// Ville thresholds only, and the gate will not revoke on an alarm
    pub calibration: String,
    /// public key that signed the calibration; empty = detector.pubkey
    pub calibration_pubkey: String,
    #[serde(flatten)]
    pub params: EntityParams,
}

impl TryFrom<toml::Table> for EntitySection {
    type Error = String;

    fn try_from(mut t: toml::Table) -> std::result::Result<Self, String> {
        let enabled = match t.remove("enabled") {
            None => false,
            Some(toml::Value::Boolean(b)) => b,
            Some(v) => return Err(format!("entity.enabled must be a boolean, got {}", v.type_str())),
        };
        let divert_hook = match t.remove("divert_hook") {
            None => String::new(),
            Some(toml::Value::String(s)) => s,
            Some(v) => return Err(format!("entity.divert_hook must be a string, got {}", v.type_str())),
        };
        let mut string = |k: &str| match t.remove(k) {
            None => Ok(String::new()),
            Some(toml::Value::String(s)) => Ok(s),
            Some(v) => Err(format!("entity.{k} must be a string, got {}", v.type_str())),
        };
        let calibration = string("calibration")?;
        let calibration_pubkey = string("calibration_pubkey")?;
        let params = EntityParams::deserialize(toml::Value::Table(t)).map_err(|e| format!("entity: {e}"))?;
        Ok(Self { enabled, divert_hook, calibration, calibration_pubkey, params })
    }
}

/// `[telemetry]`: every kernel event also written as one `sentinel.event.v1`
/// JSON line (the canonical record shared with the TPU training pipeline).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct TelemetrySection {
    /// output file (appended); empty = telemetry off
    pub path: String,
    /// host identifier written in every record (used only for train/test
    /// splits); empty = /proc/sys/kernel/hostname
    pub host: String,
}

/// Every field falls back to `AgentSection::default()` when omitted.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AgentSection {
    pub tick_ms: u64,
    pub state_dir: PathBuf,
    /// JSON-lines event log; "-" = stdout
    pub event_log: String,
    /// cgroup v2 mount point; empty = auto-detect from /proc/self/mountinfo
    pub cgroup_root: String,
    /// hex SHA-256 of the token `sentinel stop` must present (empty = SIGTERM from badge "admin" only)
    pub shutdown_token_sha256: String,
    /// keep O_PATH fds on inodes that become tainted so their label cannot be
    /// lost to inode cache eviction (bounded)
    pub pin_tainted_inodes: usize,
}

impl Default for AgentSection {
    fn default() -> Self {
        Self {
            tick_ms: 250,
            state_dir: PathBuf::from("/var/lib/sentinel"),
            event_log: "-".into(),
            cgroup_root: String::new(),
            shutdown_token_sha256: String::new(),
            pin_tainted_inodes: 4096,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnforceSection {
    /// rules that are enforced; every other rule runs in observe mode
    pub rules: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecretsSection {
    /// files are labelled; directories are walked recursively
    pub paths: Vec<PathBuf>,
    /// hard cap on labelled inodes (each costs one open fd in the agent)
    #[serde(default = "default_max_secrets")]
    pub max_files: usize,
}

fn default_max_secrets() -> usize {
    10_000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BadgeRule {
    pub path: PathBuf,
    pub flags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AllowRule {
    /// "10.0.0.0/8", "192.0.2.7", "2001:db8::/32"
    pub cidr: String,
    /// empty = any port
    #[serde(default)]
    pub ports: Vec<u16>,
}

/// `[detector]`: pool location plus the detector parameters inline.
///
/// Deserialized through a table rather than `#[serde(flatten)]`, because
/// serde ignores unknown keys under `flatten` even with
/// `deny_unknown_fields`: a typo such as `sr_gama` would silently fall back
/// to the default threshold.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(try_from = "toml::Table")]
pub struct DetectorSection {
    /// signed golden pool; empty = statistical layer disabled
    pub pool: String,
    pub pubkey: String,
    #[serde(flatten)]
    pub params: DetectorParams,
}

impl TryFrom<toml::Table> for DetectorSection {
    type Error = String;

    fn try_from(mut t: toml::Table) -> std::result::Result<Self, String> {
        let mut take = |k: &str| -> std::result::Result<String, String> {
            match t.remove(k) {
                None => Ok(String::new()),
                Some(toml::Value::String(s)) => Ok(s),
                Some(v) => Err(format!("detector.{k} must be a string, got {}", v.type_str())),
            }
        };
        let pool = take("pool")?;
        let pubkey = take("pubkey")?;
        let params = DetectorParams::deserialize(toml::Value::Table(t)).map_err(|e| format!("detector: {e}"))?;
        Ok(Self { pool, pubkey, params })
    }
}

/// Allow rule in kernel form: IPv6 (IPv4 mapped as ::ffff:a.b.c.d) + prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledAllow {
    pub addr: [u8; 16],
    pub prefixlen: u32,
    pub ports: Vec<u16>,
}

pub fn parse_cidr(s: &str) -> Result<([u8; 16], u32)> {
    let (ip, len) = match s.split_once('/') {
        Some((ip, l)) => (ip, Some(l.parse::<u32>().with_context(|| format!("bad prefix in {s}"))?)),
        None => (s, None),
    };
    let ip: IpAddr = ip.parse().with_context(|| format!("bad address in {s}"))?;
    match ip {
        IpAddr::V4(v4) => {
            let l = len.unwrap_or(32);
            if l > 32 {
                bail!("IPv4 prefix {l} > 32 in {s}");
            }
            let mut a = [0u8; 16];
            a[10] = 0xff;
            a[11] = 0xff;
            a[12..].copy_from_slice(&v4.octets());
            Ok((mask(a, 96 + l), 96 + l))
        }
        IpAddr::V6(v6) => {
            let l = len.unwrap_or(128);
            if l > 128 {
                bail!("IPv6 prefix {l} > 128 in {s}");
            }
            Ok((mask(v6.octets(), l), l))
        }
    }
}

fn mask(mut a: [u8; 16], bits: u32) -> [u8; 16] {
    for (i, b) in a.iter_mut().enumerate() {
        let lo = (i as u32) * 8;
        if lo >= bits {
            *b = 0;
        } else if bits - lo < 8 {
            *b &= 0xffu8 << (8 - (bits - lo));
        }
    }
    a
}

pub fn format_addr(a: &[u8; 16]) -> String {
    let v6 = Ipv6Addr::from(*a);
    match v6.to_ipv4_mapped() {
        Some(v4) => v4.to_string(),
        None => v6.to_string(),
    }
}

impl Policy {
    pub fn from_toml(s: &str) -> Result<Self> {
        let p: Policy = toml::from_str(s).context("parsing policy")?;
        p.validate()?;
        Ok(p)
    }

    pub fn load(path: &std::path::Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_toml(&s).with_context(|| format!("in {}", path.display()))
    }

    pub fn validate(&self) -> Result<()> {
        if self.agent.tick_ms < 10 || self.agent.tick_ms > 60_000 {
            bail!("agent.tick_ms must be in [10, 60000]");
        }
        self.enforce_mask()?;
        for b in &self.badges {
            taint::parse_badge_flags(&b.flags).map_err(|e| anyhow!("badge {}: {e}", b.path.display()))?;
            if !b.path.is_absolute() {
                bail!("badge path {} must be absolute", b.path.display());
            }
        }
        self.compiled_allow()?;
        if !self.agent.shutdown_token_sha256.is_empty() {
            let h = hex::decode(&self.agent.shutdown_token_sha256).context("shutdown_token_sha256 is not hex")?;
            if h.len() != 32 {
                bail!("shutdown_token_sha256 must be 32 bytes");
            }
        }
        if self.detector.pool.is_empty() != self.detector.pubkey.is_empty() {
            bail!("detector.pool and detector.pubkey must be set together");
        }
        let d = &self.detector.params;
        if d.sr_gamma < 1.0 || !(d.pfa_alpha > 0.0 && d.pfa_alpha < 1.0) || !(d.delta > 0.0 && d.delta < 1.0) {
            bail!("detector: need sr_gamma >= 1, pfa_alpha and delta in (0,1)");
        }
        if d.kappas.is_empty() || d.kappas.iter().any(|k| !(*k > 0.0 && *k < 1.0)) {
            bail!("detector.kappas must be non-empty, each in (0,1)");
        }
        if self.gate.k_max == 0 {
            bail!("gate.k_max must be >= 1");
        }
        self.entity.params.validate().map_err(|e| anyhow!(e))?;
        if !self.entity.calibration.is_empty()
            && self.entity.calibration_pubkey.is_empty()
            && self.detector.pubkey.is_empty()
        {
            bail!("entity.calibration needs entity.calibration_pubkey or detector.pubkey");
        }
        if !self.entity.divert_hook.is_empty() && !std::path::Path::new(&self.entity.divert_hook).is_absolute() {
            bail!("entity.divert_hook must be an absolute path");
        }
        self.validate_exec_allow()?;
        self.validate_cred()?;
        Ok(())
    }

    fn validate_cred(&self) -> Result<()> {
        let c = &self.cred;
        if !c.enabled {
            return Ok(());
        }
        match c.backend.as_str() {
            "tpm" => {
                if c.tcti.is_empty() {
                    bail!("cred.tcti must be set for the tpm backend");
                }
            }
            "soft" => {
                if !c.key_path.is_absolute() {
                    bail!("cred.key_path must be absolute");
                }
                // without a TPM the key is only as safe as its kernel label
                if !self.secrets.paths.iter().any(|s| c.key_path.starts_with(s)) {
                    bail!(
                        "cred.key_path {} is not under any [secrets] path: a software key must be \
                         labelled so that a reader other than the agent is tainted",
                        c.key_path.display()
                    );
                }
            }
            b => bail!("cred.backend {b:?} must be \"tpm\" or \"soft\""),
        }
        if c.max_per_minute == 0 {
            bail!("cred.max_per_minute must be >= 1");
        }
        if c.clients.is_empty() {
            bail!("cred is enabled but no [[cred.client]] may use it");
        }
        for cl in &c.clients {
            if !cl.exe.is_absolute() {
                bail!("cred.client exe {} must be absolute", cl.exe.display());
            }
            if cl.htu_prefixes.is_empty() {
                bail!("cred.client {}: htu_prefixes must list at least one https URL prefix", cl.exe.display());
            }
            for h in &cl.htu_prefixes {
                // a prefix must end at a path boundary, or https://api.example.com
                // would also match https://api.example.com.attacker.net
                let rest = h.strip_prefix("https://").ok_or_else(|| anyhow!("cred.client htu prefix {h} must be https"))?;
                if !rest.contains('/') {
                    bail!("cred.client htu prefix {h} must include a path (at least a trailing '/')");
                }
            }
            for m in &cl.methods {
                if !["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"].contains(&m.as_str()) {
                    bail!("cred.client method {m} is not an HTTP method");
                }
            }
        }
        Ok(())
    }

    fn validate_exec_allow(&self) -> Result<()> {
        if self.exec_allow.len() > MAX_EXEC_SCOPES {
            bail!("at most {MAX_EXEC_SCOPES} [[exec_allow]] cgroups");
        }
        let mut total = 0;
        let mut seen = std::collections::BTreeSet::new();
        for r in &self.exec_allow {
            if !r.cgroup.starts_with('/') || r.cgroup.contains("/../") || r.cgroup.ends_with("/..") {
                bail!("exec_allow cgroup {:?} must be an absolute path below the cgroup root", r.cgroup);
            }
            if r.cgroup == "/" {
                bail!("exec_allow on the root cgroup would govern every process on the host; name a service cgroup");
            }
            if !seen.insert(r.cgroup.trim_end_matches('/').to_string()) {
                bail!("exec_allow cgroup {} listed twice (merge the allow lists)", r.cgroup);
            }
            if r.allow.is_empty() {
                bail!("exec_allow {}: empty allow list (the service could never exec; remove the rule instead)", r.cgroup);
            }
            for a in &r.allow {
                if !a.is_absolute() {
                    bail!("exec_allow {}: {} must be absolute", r.cgroup, a.display());
                }
            }
            total += r.allow.len();
        }
        if total > MAX_EXEC_ALLOW {
            bail!("at most {MAX_EXEC_ALLOW} exec_allow entries in total");
        }
        Ok(())
    }

    pub fn enforce_mask(&self) -> Result<u32> {
        taint::parse_enforce(&self.enforce.rules).map_err(|e| anyhow!("enforce.rules: {e}"))
    }

    pub fn compiled_allow(&self) -> Result<Vec<CompiledAllow>> {
        let mut v = Vec::new();
        for r in &self.allow {
            let (addr, prefixlen) = parse_cidr(&r.cidr)?;
            if r.ports.len() > MAX_PORTS_PER_RULE {
                bail!("allow {}: at most {MAX_PORTS_PER_RULE} ports per rule", r.cidr);
            }
            if r.ports.contains(&0) {
                bail!("allow {}: port 0 is not a port", r.cidr);
            }
            if v.iter().any(|c: &CompiledAllow| c.addr == addr && c.prefixlen == prefixlen) {
                bail!("allow {}: duplicate prefix (merge the port lists)", r.cidr);
            }
            v.push(CompiledAllow { addr, prefixlen, ports: r.ports.clone() });
        }
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cidr_parsing() {
        let (a, l) = parse_cidr("10.1.2.3/8").unwrap();
        assert_eq!(l, 104);
        assert_eq!(&a[10..], &[0xff, 0xff, 10, 0, 0, 0]);
        let (a, l) = parse_cidr("192.0.2.7").unwrap();
        assert_eq!(l, 128);
        assert_eq!(format_addr(&a), "192.0.2.7");
        let (a, l) = parse_cidr("2001:db8:ffff::1/33").unwrap();
        assert_eq!(l, 33);
        assert_eq!(format_addr(&a), "2001:db8:8000::");
        assert!(parse_cidr("10.0.0.0/33").is_err());
        assert!(parse_cidr("nope").is_err());
    }

    #[test]
    fn agent_fields_default_individually() {
        let p = Policy::from_toml("[agent]\ntick_ms = 50\n").unwrap();
        assert_eq!(p.agent.tick_ms, 50);
        assert_eq!(p.agent.pin_tainted_inodes, AgentSection::default().pin_tainted_inodes);
        assert!(Policy::from_toml("[agent]\nbogus = 1\n").is_err());
    }

    #[test]
    fn detector_and_gate_partial_sections() {
        let p = Policy::from_toml(
            "[detector]\npool = \"/p\"\npubkey = \"/k\"\nsr_gamma = 500.0\n\
             [gate]\nk_max = 5\n",
        )
        .unwrap();
        assert_eq!(p.detector.pool, "/p");
        assert_eq!(p.detector.params.sr_gamma, 500.0);
        assert_eq!(p.detector.params.pfa_alpha, DetectorParams::default().pfa_alpha);
        assert_eq!(p.gate.k_max, 5);
        assert_eq!(p.gate.fusion_window_ns, GateConfig::default().fusion_window_ns);
        // a typo must not be silently ignored, even through the flattened params
        assert!(Policy::from_toml("[detector]\nsr_gama = 1.0\n").is_err());
        assert!(Policy::from_toml("[gate]\nk_maxx = 1\n").is_err());
    }

    #[test]
    fn full_policy() {
        let p = Policy::from_toml(
            r#"
[agent]
tick_ms = 250
state_dir = "/var/lib/sentinel"
event_log = "-"
cgroup_root = ""
shutdown_token_sha256 = ""
pin_tainted_inodes = 100

[enforce]
rules = ["egress", "fileless", "bpf", "kmod", "self_protect", "revoke"]

[secrets]
paths = ["/etc/shadow"]

[[badge]]
path = "/usr/sbin/nginx"
flags = ["secret_holder"]

[[allow]]
cidr = "10.0.0.0/8"
ports = [443, 8443]

[detector]
pool = "/etc/sentinel/pool.json"
pubkey = "/etc/sentinel/pool.pub"
sr_gamma = 10000.0
pfa_alpha = 0.001
delta = 0.01
kappas = [0.2, 0.5, 0.8]

[gate]
k_max = 3
fusion_window_ns = 300000000000
cut_on_kirchhoff = true
cut_on_statistical_alone = false
kill_on_revoke = false
strike_on_observe = false
strike_on_exec_allow = false
entity_alarm_revokes_session = true
entity_alarm_strikes_identity = false

[[exec_allow]]
cgroup = "/system.slice/nginx.service"
allow = ["/usr/sbin/nginx"]

[entity]
enabled = true
divert_hook = "/usr/lib/sentinel/divert"
alpha = 0.0001
divert_alpha = 0.01
thetas = [0.01, 0.001]
"#,
        )
        .unwrap();
        assert_eq!(p.compiled_allow().unwrap()[0].ports, vec![443, 8443]);
        assert_eq!(p.enforce_mask().unwrap() & taint::E_EGRESS, taint::E_EGRESS);
        assert!(Policy::from_toml("[enforce]\nrules=[\"bogus\"]").is_err());
        assert!(Policy::from_toml("[agent]\nunknown=1").is_err());
        assert!(p.entity.enabled);
        assert_eq!(p.entity.params.thetas, vec![0.01, 0.001]);
        assert_eq!(p.exec_allow[0].allow[0], PathBuf::from("/usr/sbin/nginx"));
    }

    #[test]
    fn cred_validation() {
        let base = "[[cred.client]]\nexe = \"/usr/bin/app\"\nhtu_prefixes = [\"https://api.example.com/\"]\n";
        assert!(Policy::from_toml(&format!("[cred]\nenabled = true\n{base}")).is_ok());
        // soft key outside [secrets] is refused, inside is accepted
        assert!(Policy::from_toml(&format!("[cred]\nenabled = true\nbackend = \"soft\"\nkey_path = \"/etc/k\"\n{base}")).is_err());
        assert!(Policy::from_toml(&format!(
            "[secrets]\npaths = [\"/var/lib/sentinel\"]\n[cred]\nenabled = true\nbackend = \"soft\"\n{base}"
        ))
        .is_ok());
        // host-only prefix would match attacker.example.com.evil
        assert!(Policy::from_toml(
            "[cred]\nenabled = true\n[[cred.client]]\nexe = \"/a\"\nhtu_prefixes = [\"https://api.example.com\"]\n"
        )
        .is_err());
        assert!(Policy::from_toml("[cred]\nenabled = true\n").is_err());
        assert!(Policy::from_toml(&format!("[cred]\nenabled = true\nbackend = \"hsm\"\n{base}")).is_err());
    }

    #[test]
    fn entity_and_exec_allow_validation() {
        assert!(!Policy::from_toml("").unwrap().entity.enabled);
        assert!(Policy::from_toml("[entity]\nalpah = 0.1\n").is_err());
        assert!(Policy::from_toml("[entity]\nalpha = 0.5\ndivert_alpha = 0.1\n").is_err());
        assert!(Policy::from_toml("[entity]\ndivert_hook = \"rel/hook\"\n").is_err());
        assert!(Policy::from_toml("[entity]\ncalibration = \"/c.json\"\n").is_err());
        let p = Policy::from_toml("[entity]\ncalibration = \"/c.json\"\ncalibration_pubkey = \"/k\"\n").unwrap();
        assert_eq!(p.entity.calibration, "/c.json");
        assert!(Policy::from_toml("[entity]\ncalibration = 3\n").is_err());
        assert!(Policy::from_toml("[[exec_allow]]\ncgroup = \"/\"\nallow = [\"/bin/true\"]\n").is_err());
        assert!(Policy::from_toml("[[exec_allow]]\ncgroup = \"x.service\"\nallow = [\"/bin/true\"]\n").is_err());
        assert!(Policy::from_toml("[[exec_allow]]\ncgroup = \"/a\"\nallow = []\n").is_err());
        assert!(Policy::from_toml("[[exec_allow]]\ncgroup = \"/a\"\nallow = [\"bin/true\"]\n").is_err());
        assert!(Policy::from_toml(
            "[[exec_allow]]\ncgroup = \"/a\"\nallow = [\"/bin/true\"]\n[[exec_allow]]\ncgroup = \"/a/\"\nallow = [\"/bin/false\"]\n"
        )
        .is_err());
        assert!(Policy::from_toml("[[exec_allow]]\ncgroup = \"/a\"\nallow = [\"/bin/true\"]\n").is_ok());
    }
}
