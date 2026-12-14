# Sentinel Core: architecture

## Data flow

```
 kernel (eBPF, CO-RE)                          user space (Rust, sentinel-agent)
 ───────────────────────────────────────       ─────────────────────────────────────────────
 LSM / tp_btf / fexit hooks                     ringbuf  ──► events.rs ──► FusionGate.observe
   taint per task (task storage)                                       │        ▲
   labels per inode (inode storage, FIFO map)                          ▼        │
   socket marks (sk storage)                    actions: revoke task / identity, │
   badges per (dev, ino), allow LPM trie        quarantine cgroup, alert         │
   verdict: allow / observe / deny  ──────►                                      │
 cgroup_skb egress/ingress                      per tick: cg_stats deltas ─► CgroupTracker
   per-cgroup byte counters (LRU percpu)          (DualScorer ► conformal p ► SR / PFA,
   quarantine drop                                 Kirchhoff budget) ─► Stat observation
```

## Kernel layer (`crates/sentinel-agent/bpf/sentinel.bpf.c`)

**Taint is monotonic.** Bits can be added and never removed. Revocation (`T_REVOKED`) is a taint bit, so it survives fork and exec like every other one.

| Path of data | Hook | Effect |
|---|---|---|
| open/read of a labelled inode | `file_open` (read mode only), `file_permission` MAY_READ, `mmap_file` | task += label |
| write by a tainted task | `file_permission` MAY_WRITE, shared writable `mmap` | inode += SECRET_DERIVED |
| pipes / FIFOs | `file_permission` + `fexit` on `anon_pipe_read`/`fifo_pipe_read` (≥ 6.15) or `pipe_read` (older), chosen at load from BTF | reader += label *after* data arrived (closes the blocking-read race) |
| unix sockets | `socket_sendmsg` marks the peer sock, `socket_recvmsg` + `fexit/sock_recvmsg` | receiver += label |
| fork / thread / exec | `sched_process_fork`, `bprm_check_security`, `sched_process_exec` | inherited; badge replaced on exec |
| egress | `socket_connect`, `socket_sendmsg` (incl. unconnected UDP) | deny if tainted and destination not in the allow LPM trie |

Other enforcement covers fileless exec (`nlink == 0`), anonymous W→X (`mmap_file`, `file_mprotect`), BPF loading with write/override helpers (instruction scan with `bpf_loop`), access to Sentinel's own maps and programs, module loading, io_uring SQPOLL, ptrace on tainted processes, and signals to the agent.

Each rule can be set to `enforce` (deny) or only to observe (`V_OBSERVE` is logged, nothing is blocked), through the `[enforce].rules` list.

**ABI.** `bpf/sentinel.h` is mirrored by `src/abi.rs`, with compile-time size and offset assertions. A test parses the header and compares every constant.

## Statistical layer (`crates/sentinel-core/src/detector`)

1. **Score.** Ticks give x = ln(1 + bytes). These are grouped into blocks of B ticks, and each block gets the score S = ½·whitened-AR(1) mean + ½·raw-level mean, both standardised. Parameters are fitted on the *fit* split of the pool.
2. **p-value.** The p-value is split-conformal against the *calibration* split, randomised with an OS CSPRNG. It is then corrected to p' = min(1, (n+1)/n·p + ε) with ε = √(ln(1/δ)/2n) (DKW). With probability ≥ 1 − δ over the calibration draw, p' is super-uniform for every future block. That is the conditional validity the v4 draft lacked.
3. **e-values.** Power calibrators κ·p^(κ−1) are averaged over κ ∈ {0.2, 0.5, 0.8}.
4. **Detectors.**
   - Shiryaev–Roberts R_t = (1 + R_{t−1})·e_t, alarm at R ≥ γ, which gives ARL ≥ γ.
   - PFA e-process max_k w_k Π_{j≥k} e_j with w_k = 6/(π²k²), computed in O(1). Alarm at ≥ 1/α, which gives P(ever) ≤ α.
5. **Kirchhoff budget.** E_t = max(0, η·E_{t−1} + bytes − W). W is the q-quantile of the pool, and E_max is the worst calibration excess × margin. It is deterministic and catches bulk exfiltration within one tick.

**Golden Pool.** The pool is JSON signed with Ed25519 and ML-DSA-65 (both signatures required, with domain separation). It never adapts online, so a slow-drift poisoning attack has nothing to steer. A permanent workload change requires recording and signing a new pool.

## Fusion gate (`crates/sentinel-core/src/gate.rs`)

- A kernel deny is one strike for the acting identity `exe:<dev>:<ino>`, read in-kernel from `mm->exe_file`.
- At K_max strikes the identity is revoked. The kernel then denies egress and exec for every process of that binary, now and after restarts.
- A Kirchhoff alarm quarantines the cgroup. An SR/PFA alarm quarantines it only if there was kernel evidence in the same cgroup within the fusion window, unless `cut_on_statistical_alone` is set.
- State is persisted atomically. `release` (token-authenticated) lifts a quarantine and resets that cgroup's detectors.
- Proptest checks that no observation sequence un-revokes an identity.

## F1: defences against an adaptive attacker

**Exec allow-list.** Maps `snt_exec_scope` (cgroup id → scope) and `snt_exec_allow` ((scope, ino, dev)). In `bprm_check_security`, which runs once per binfmt stage, the program walks the ancestors of the current cgroup (levels 1..16, `bpf_get_current_ancestor_cgroup_id`, deepest scope wins) and denies with `-EACCES` and `EV_EXEC_DENIED` if the file is not listed. The agent is exempt. User space (`exec_allow.rs`) resolves paths to cgroup ids and (dev, ino) on every tick and diffs the maps, so package upgrades (new inode) and new cgroups are followed. A deny is a High alert but not a strike by default (`strike_on_exec_allow = false`), because a misconfigured list must not revoke a service binary.

**Per-entity e-process** (`detector/entity.rs`). Grid θ ∈ {1e-2, 1e-3, 1e-4}, λ = 2^-k, k = 1..12, uniform mixture, kept in log space. Each factor 1 + λ(1{p ≤ θ}/θ − 1) has expectation 1 under p super-uniform, so the mixture is a test supermartingale. At most `max_entities` are kept, and the entity with the least evidence is evicted first, so an attacker who sprays new entity names evicts only clean ones. Score input is a unix socket (0600, uid 0 peers only, `SO_PEERCRED`) that reads NDJSON without blocking. `RevokeSession` revokes the root tgid and every descendant found in `/proc`. `Divert` runs the configured hook with `tgid entity ln_e` (for example, to move the session into a decoy microVM).

*Entity-level calibration* (`EntityCalibration`, domain `sentinel/entity-calibration/v1`, same hybrid signature as the pool). Each ended entity yields its sup ln M (`entity_end`). For level a and n benign sups, k = ⌈(n+1)(1−a)⌉ and q = the k-th smallest, so a new exchangeable benign session has P(sup > q) ≤ a. Threshold = max(ln 1/a, q). Crossings are strict (>). If k > n the level stays on Ville with `calibrated = false`, and with `gate.entity_revoke_requires_calibration = true` (default) an uncalibrated alarm is only a High alert. The assumption moves from "p-values valid given the past" (false on real data) to "whole benign sessions of this host are exchangeable" (holds in-distribution; fails when the host changes: X3 drift run, 0.6 % instead of 0.01 %).

**Credential broker** (`cred_broker.rs`, `sentinel-core/src/cred.rs`). Socket `/run/sentinel-cred/cred` (0666, any uid can connect, authorization is per peer). Peer identity comes from `SO_PEERPIDFD` (Linux ≥ 6.5) or `pidfd_open(SO_PEERCRED.pid)` followed by a check that the pidfd still names that pid, which closes the pid-reuse race. The executable is checked by (dev, ino) of `/proc/<pid>/exe`. Each request is refused if the peer task carries `T_REVOKED`. Signing: TPM2 `CreatePrimary` under the owner hierarchy with a fixed ECC P-256 template (same key every boot, never on disk) and `TPM2_Sign`; or a soft P-256 key in a file that must be under a `[secrets]` path. Proofs follow RFC 9449; the thumbprint follows RFC 7638. A token bucket per client limits signing (`max_per_minute`).

## Control plane

The control socket is `/run/sentinel/ctl` (mode 0600). `stop` and `release` need a token whose SHA-256 is in the policy, and the comparison is constant-time. The agent process carries the `admin` badge. SIGKILL from other root processes is denied by `task_kill`.
