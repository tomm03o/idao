# Sentinel Core (F1)

Sentinel Core is the first layer of the Sentinel-MoE system. It runs on a single Linux host and does three things:

1. **Sensor and enforcement in the kernel (eBPF LSM).** It tracks a monotonic *taint* per process. It blocks the network egress of anything that has read a secret, directly or through copies, pipes, FIFOs, unix sockets, fork, threads or exec (provenance DLP). It also blocks fileless execution, anonymous W→X memory, dangerous BPF programs, SQPOLL io_uring, module loading, ptrace on tainted processes, and attacks on the agent itself.
2. **Per-cgroup statistical layer.** Egress bytes per tick feed a split-conformal block score, then calibration-conditional p-values (DKW correction), then e-detectors (Shiryaev–Roberts, PFA) plus a deterministic egress budget ("Kirchhoff"). Everything is anchored to a **signed Golden Pool** (Ed25519 + ML-DSA-65) that never adapts online.
3. **Fusion gate.** Kernel evidence and statistical alarms are combined into strikes per identity (K_max = 3) and an absorbing revocation that persists across restarts, plus cgroup quarantine in the kernel.

F1 adds three defences against an adaptive attacker (an LLM agent that has a shell on the host):

4. **Exec allow-list per service (`[[exec_allow]]`).** For each listed cgroup subtree the kernel refuses to execute any binary whose (dev, ino) is not in the list, at every binfmt stage (so `#!/bin/sh` scripts need the interpreter listed). The deepest listed ancestor cgroup wins. This removes the "living off the land" toolbox from services that never need it.
5. **Per-entity e-process (`[entity]`).** An external scorer (the detection model) sends one p-value per action of an entity (session, user, service) on `/run/sentinel/score`. Sentinel keeps a mixture e-process per entity, M_t = mean over (θ, λ) of Π(1 + λ(1{p ≤ θ}/θ − 1)). By Ville's inequality P(sup M ≥ 1/α) ≤ α under the null, for any stopping time, so evidence accumulates across long sessions instead of being lost in windows. At 1/divert_alpha the entity is diverted (hook). Limit measured in the research: perfect-mimicry padding defeats it at about 1/θ benign actions per malicious one. It raises cost, it is not a wall.
   **Revocation needs an entity-level calibration.** Ville's bound assumes p-values that are valid *conditionally on the session's past*. Real scorers are only valid one action at a time. On real gym traces (experiment X3) the 1/α threshold alarmed on 0.70 % of benign sessions instead of 0.01 %, mostly developer SSH sessions. So by default an alarm revokes the session only if its threshold comes from a signed calibration: `sentinel entity calibrate` takes the sup ln M of benign sessions from a clean window (agent log `entity_end` records or an offline replay of the scorer's stream) and sets each threshold to the conformal upper quantile, never below Ville. α = 1e-4 needs ≥ 9999 benign sessions; with fewer, the alarm stays advisory. On held-out hosts this restored 0.02 % at α = 1e-4. It does not survive a host that changes (new services): recalibrate after changes.
6. **Host-bound credentials (`[cred]`).** A broker signs DPoP proofs (RFC 9449, ES256) with a key that never leaves the host: a TPM primary key (non-exportable, re-derived deterministically, no key file) or, as fallback, a soft key that is itself a labelled secret, so anything reading it loses network egress. Only configured client binaries (checked by (dev, ino) of the peer's executable via SO_PEERCRED/pidfd, plus uid) can ask, only for their URL prefixes and methods, at a bounded rate, and never once their session has been revoked. A stolen bearer token without a fresh proof from this host is useless to the server.

The neural models (MoE), the Twin-Fork gym, TPU training, Dual-VM and the formal proofs are the next phases. They are described in the v5 document, with verification gates, and they are **not** in this archive.

## Verified results (this archive)

| Check | Where | Result |
|---|---|---|
| Unit and property tests (statistics, entity e-process and its calibration, gate, policy, keys, ABI, loader, telemetry, DPoP, TPM signer on swtpm) | `SNT_TEST_TCTI=swtpm:host=127.0.0.1,port=2321 cargo test --release` | 77/77 |
| Real attacks against the real kernel (Linux 7.0, BPF LSM) | `tests/e2e/suite.sh` | 40/40, `docs/results/e2e-suite-kernel7.0.log` |
| F1 defences: exec allow-list, entity e-process, no revocation when uncalibrated, signed entity calibration, then session revocation | `tests/e2e/defense.sh` | 52/52, `docs/results/e2e-defense-kernel7.0.log` |
| Host-bound credentials, TPM 2.0 (swtpm in the VM) | `SNT_VM_TPM=<swtpm sock> tests/e2e/run.sh <vmlinuz> tests/e2e/cred.sh` | 18/18, `docs/results/e2e-cred-tpm-kernel7.0.log` |
| Host-bound credentials, soft key | `tests/e2e/cred.sh` | 18/18, `docs/results/e2e-cred-soft-kernel7.0.log` |
| DPoP proofs verified by an independent implementation (jwcrypto), both backends | `sentinel cred selftest \| python3 -I tests/cred/interop.py` | OK |
| Statistical pipeline end to end: record → signed pool → quarantine → restart → release | `tests/e2e/detect.sh` | 17/17, `docs/results/e2e-detect-kernel7.0.log` |
| Gate G2, Monte Carlo of the false-alarm guarantees on the production code | `sentinel-sim gate` | PASS, `docs/results/g2-report.json` |
| Telemetry `sentinel.event.v1` produced in the kernel, validated with the JSON schema and with `stpu.schema.read_jsonl` of the TPU pipeline | `tests/telemetry/validate.py` | 77/77, `docs/results/telemetry-sample-kernel7.0.jsonl` |
| Clippy, all targets | `cargo clippy --all-targets` | 0 warnings |

## Requirements

- Linux ≥ 6.15 with `CONFIG_BPF_LSM=y` and `bpf` in `lsm=` (check with `cat /sys/kernel/security/lsm`), plus BTF (`/sys/kernel/btf/vmlinux`). Tested on 7.0. The 6.18 BTF is used for compilation, and CO-RE adapts to the running kernel.
- Rust ≥ 1.87, clang/LLVM (BPF target), libelf, zlib.
- For the e2e tests: qemu-system-x86_64, busybox-static, cpio, and a kernel with BPF LSM (`tests/e2e/run.sh <vmlinuz>`).

## Usage

```sh
cargo build --release
B=target/release/sentinel

# 1. calibration: record normal traffic (only the accounting programs are loaded)
sudo $B record --tick-ms 1000 --duration-secs 86400 --out rec.json
# 2. key and signed pool (the operator attests that the window was clean)
$B keygen --secret pool.sk --public pool.pk
$B pool build --recording rec.json --secret pool.sk --out pool.json
$B pool verify --pool pool.json --pubkey pool.pk
# 3. policy and agent
$B check --policy /etc/sentinel/policy.toml
sudo $B run --policy /etc/sentinel/policy.toml
# 4. administration
$B status
$B taint <pid>
$B release --cgroup /system.slice/x.service --token ...
$B stop --token ...
# 5. F1
echo '{"entity":"sess-42","p":0.003,"tgid":1234}' | sudo $B score   # one p-value per action
echo '{"entity":"sess-42","end":true}' | sudo $B score               # session over: calibration sample
$B entity calibrate --log /var/log/sentinel/events.jsonl --secret pool.sk --out entity-cal.json  # clean window
$B entity verify --calibration entity-cal.json --pubkey pool.pk
$B cred pubkey --policy /etc/sentinel/policy.toml                     # jkt to register on the server
$B cred proof --htm GET --htu https://api.example/v1/x --access-token "$TOK"
```

Example policies for F1 are in `tests/e2e/defense.sh` and `tests/e2e/cred.sh`.

An example policy is in `tests/e2e/suite.sh` (full enforcement) and `tests/e2e/detect.sh` (with the statistical layer). Every field of every section has a default, and an unknown key is an error, so a typo is never silently ignored.

**Telemetry for training.** With `[telemetry] path = "..."` every kernel event is also written as a JSON line in the canonical format `sentinel.event.v1` (schema in `tests/fixtures/`, shared with the TPU pipeline). Sentinel's own judgements (verdict, taint, taint reason, badges) go only to `verdict`, `taint` and `source_meta`, which the training pipeline never feeds to the model. `return_value` is omitted because it would repeat the verdict. Limitation: these are *enforcement* events (dozens per hour on a normal host), not a full syscall stream. For a model's pre-training they are not enough on their own: complete telemetry is a later step.

**Credentials, server side.** The resource server must verify the DPoP proof (signature, `htm`, `htu`, `iat` window, `jti` replay, `ath` = hash of the access token) and bind the token to the key thumbprint (`cnf.jkt`). `sentinel cred verify` and `sentinel_core::cred::verify_proof` implement that check. `sentinel cred pubkey` prints the thumbprint to register. Without server-side enforcement host binding protects nothing.

**Calibration length.** G2 measured it: with fewer than about 2000 calibration blocks the guarantee still holds, but slow exfiltration is detected up to 7× later (`calibration_size_sweep` in the G2 report). `pool build` warns about it.

## Layout

```
crates/sentinel-core    pure Rust: taint, detectors, pool, keys, gate, policy (no unsafe)
crates/sentinel-agent   eBPF (bpf/sentinel.bpf.c), loader, run loop, CLI
crates/sentinel-sim     Monte Carlo of gate G2
tests/attacks           snt-attack: real attack primitives
tests/e2e, tests/vm     test suites and throw-away VM
docs/                   ARCHITECTURE, ASSESSMENT, measured results
```
