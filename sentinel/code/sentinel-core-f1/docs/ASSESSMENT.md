# Assessment: what the source papers got right, what was fixed, what is still open

## The v3 and v4 drafts

| Claim in the drafts | Verdict | What Sentinel Core does instead |
|---|---|---|
| Dual e-SR detector on conformal p-values (v4) | **Invalid as written.** p-values against a fixed calibration set are only marginally valid: conditionally on the calibration they can be anti-conservative, so the e-values are not e-values and the ARL claim fails. The weighted sum used for PFA is not a supermartingale. | Calibration-conditional DKW correction. Mixture of power calibrators. Proper Shiryaev–Roberts. PFA as max-over-starts with summable weights. Validated by Monte Carlo on the production code (`docs/results/g2-report.json`). |
| Lean theorems | True by definition (tautologies): they say nothing about the code. | Proptest on the real gate now. Aeneas→Lean refinement proofs of the real Rust gate are planned (gate G7). |
| "Kirchhoff" law with a neural W | The neural prediction makes the budget steerable. | W and E_max come from the signed pool. Deterministic, no statistical claim. |
| H(s) integrity function | Not defined in a verifiable way. | Planned: TPM measured boot + IMA + IPE, consumed as gate observations. |
| CVE-2026-99999 / 99312 and several statistics (v4 PDF) | Most likely fabricated: the PDF carries generator artefacts ("[span_NN]"). | Nothing in the design depends on them. |
| Anonymity layer inside the detector | Goals in tension (detection correlates, anonymity prevents correlation). | Separate module with its own threat model (phase F5). |

## Measured results of F0

- Kernel enforcement: 39/39 real attack primitives behave as specified on Linux 7.0. That includes the FIFO relay race found and fixed during this work.
- Statistical pipeline: 17/17 end to end in the kernel. A bulk exfiltration by a process that never touched a secret (invisible to DLP) is quarantined by the egress budget. The quarantine survives an agent restart and is lifted only with the admin token.
- G2 (Monte Carlo, 5 null processes including AR(1) φ = 0.8, Student-t(3) tails and near-idle cgroups):
  - The SR ARL lower bound is ≥ γ in 500/500 calibrations.
  - PFA has zero false alarms. The bound is α + δ.
  - The test is non-vacuous: hundreds of SR null alarms occur.
- Power at production thresholds (γ = 10⁴ blocks, 5000 calibration blocks):
  - A traffic step ×1.3 is found in a median of 379 ticks.
  - A drip of +10% of the median is found in a median of 2,699 ticks, against 51,315 ticks for a naive "above the calibration maximum" threshold.
- Calibration size matters: with 500 calibration blocks the same drip takes a median of 17,959 ticks and is missed in 16% of runs. Record at least about 2000 blocks.

## Known limitations of F0 (stated, not hidden)

1. **Kernel compromise.** An attacker who executes code in the kernel (a kernel exploit, not module loading, which is blocked) can disable everything. Countermeasures are Dual-VM, measured boot and out-of-band monitoring (phases F4–F5).
2. **Shared memory established before the taint.** If a process maps shared memory (SysV shm, a shared anonymous mapping inherited across fork, or a shared memfd mapping) *before* it reads a secret, a cooperating untainted process can read the data through that mapping without any hook firing. Taint propagates at mmap time and on read/write syscalls, not on memory accesses. Possible mitigations, to be evaluated:
   - taint every process attached to a shared mapping when any of them becomes tainted (over-approximation);
   - deny SECRET_READ to processes holding shared writable mappings, unless badged.
3. **Allow-listed destinations.** Exfiltration to an allowed destination is allowed by design. The statistical layer still sees the volume.
4. **Covert and timing channels** between processes are out of scope.
5. **Identity is the executable inode.** A copy of a revoked binary is a new identity. Writing that copy needs no secret, so revocation slows an attacker down but does not stop one with write access. Signed badges plus IPE (execute only from signed volumes) close this.
6. **The statistical guarantees assume exchangeability** between the recording window and production. A legitimate permanent change in workload raises alarms until a new pool is signed. This is deliberate: the alternative (online adaptation) is what slow-drift poisoning exploits.
7. **Conservativeness.** PFA never fired under the null in any G2 scenario, so it is very conservative. Tighter calibration-conditional corrections (Simes-type bounds, which are tighter near p = 0 than DKW) would buy power without losing validity. This is the first improvement to make in the statistical layer.
8. **Testing environment.** The e2e tests run under QEMU TCG with an Ubuntu 7.0 kernel. They have not yet been run on bare metal, on kernels 6.15–6.17, or under production load (overhead not measured yet; that belongs to gate G6).
