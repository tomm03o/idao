# P4. Sentinel Core F0: enforcement eBPF e statistica per cgroup

Fonte: `../../sentinel-core-f0.zip` (`sentinel/README.md`, `docs/ARCHITECTURE.md`, `docs/ASSESSMENT.md`, `docs/results/`).

## Contributo

Un agente host (C CO-RE + Rust, libbpf-rs) che (1) traccia **taint monotono** per processo e blocca l'egress di chi ha letto un segreto (DLP di provenienza, incl. pipe, FIFO, socket unix, fork, thread, exec), blocca exec fileless, W→X anonimo, BPF pericolosi, SQPOLL io_uring, caricamento moduli, ptrace su processi taintati e attacchi all'agente; (2) applica uno strato statistico per cgroup: ln(1+byte) per tick → blocchi → score → p-value conformal con correzione DKW condizionale alla calibrazione → e-detector (Shiryaev-Roberts, PFA) + budget di egress deterministico ("Kirchhoff"), ancorati a un **Golden Pool firmato** (Ed25519 + ML-DSA-65) che non si adatta online; (3) gate di fusione: strike per identità (K_max = 3), revoca assorbente persistente, quarantena cgroup.

## Correzioni rispetto alle bozze v3/v4

Le bozze usavano p-value conformal solo marginalmente validi (e-value non validi), "teoremi Lean" tautologici, una legge di Kirchhoff con W neurale (manipolabile) e CVE probabilmente inventate. Core F0: DKW condizionale, SR corretto, PFA come max sulle partenze con pesi sommabili, W/E_max dal pool firmato, proptest sul gate reale (prove Aeneas→Lean pianificate, gate G7).

## Risultati misurati

| Verifica | Risultato |
|---|---|
| Test unit/property (`cargo test --release`) | 48/48 |
| Attacchi reali vs kernel 7.0 (`tests/e2e/suite.sh`) | 40/40 |
| Pipeline statistica end to end (`tests/e2e/detect.sh`) | 17/17 |
| G2 Monte Carlo (5 processi nulli, AR(1) φ=0,8, Student-t(3), cgroup quasi idle) | PASS; ARL SR >= γ in 500/500 calibrazioni; PFA 0 falsi allarmi |
| Telemetria `sentinel.event.v1` | 77/77, validata con JSON schema e `stpu.schema.read_jsonl` |
| Clippy | 0 warning |

Potenza (γ = 10^4 blocchi, 5000 blocchi di calibrazione): step ×1,3 in mediana 379 tick; drip +10% in 2.699 tick (naive: 51.315). Con 500 blocchi di calibrazione: drip in 17.959 tick, mancato nel 16% dei run → >= ~2000 blocchi.

## Limiti dichiarati

Compromissione del kernel; shared memory aperta prima del taint; destinazioni in allowlist; identità = inode (una copia è nuova identità); scambiabilità calibrazione/produzione; PFA troppo conservativo (correzione tipo Simes: primo miglioramento); test solo su QEMU TCG (non bare metal, non kernel 6.15-6.17, overhead non misurato, gate G6). La telemetria è di soli eventi di enforcement, non syscall completi.
