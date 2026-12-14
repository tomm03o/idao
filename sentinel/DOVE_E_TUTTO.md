# Dove è tutto (inventario)

Aggiornato 13 dicembre 2026. Quattro posti: questo repo, la cartella condivisa del progetto, il PC di tommaso, Kaggle. Il container cloud è effimero: nulla che serva deve vivere solo lì.

## 1. Questo repo (`tomm03o/idao`, cartella `sentinel/`)

| Cosa | Percorso |
|---|---|
| Docs: README, STATO, ASSEMBLAGGIO | `sentinel/docs/` |
| Paper P1-P5 | `sentinel/docs/papers/` |
| Architettura v3 (bozza) | `sentinel/docs/architettura-v3.md` |
| Codice Core F1 (Rust + eBPF), sorgenti estratti | `sentinel/code/sentinel-core-f1/` |
| Codice palestre RL (sgym), sorgenti estratti | `sentinel/code/sgym/` |
| Archivi (core f0, f1; sgym v1 e v2) | `sentinel/archives/*.zip` |
| Paper P1-P6, report forensi grezzi | `sentinel/docs/papers/`, `sentinel/forensics-v2/` |
| Ricerca difesa vs attaccante LLM (E1/E2/E2b) | `sentinel/defense_research/` |
| Roadmap | `sentinel/roadmap/` |
| Tracce sgym: solo README + manifest | `sentinel/traces/` |

NON nel repo (troppo grandi): lotto tracce real4 `sgym_traces_batch2.zip` (63 MB), csv per entità di X3 (4 × ~6 MB, in cartella condivisa), tracce parquet (152 MB), checkpoint modello (135 MB), PDF delle bozze v4. Il resto di `idao/` è un progetto genomico non correlato: non toccato.

## 2. Cartella condivisa del progetto (cloud, `/mnt/project-files/`)

| Cosa | Percorso |
|---|---|
| Docs | `sentinel/docs/` |
| Zip core f0 / f1, sgym | `sentinel/sentinel-core-f0.zip`, `sentinel-core-f1.zip`, `sgym-rl-gyms.zip` |
| Tracce reali (744 episodi, 16,07 M eventi) | `sentinel/sgym_traces/` (`real1`, `real2`, `real3`, `real4`, `drift1`, `manifest.csv`, `processes.parquet`) |
| Ricerca difesa | `sentinel/defense_research/` |
| Roadmap | `sentinel/roadmap/` |
| Bozze architettura (v3 .md, v4 PDF x2) | radice della cartella |
| Lotto 2 tracce (real4, 256 ep.) | `sentinel/sgym_traces_batch2.zip` |
| Report forensi | radice: `forensic_report_*.txt` (copie in repo) |
| Codice palestre v2 | `sentinel/sgym-rl-gyms-v2.zip` |

## 3. PC di tommaso (non raggiungibile dal cloud)

| Cosa | Percorso |
|---|---|
| Pipeline TPU/JAX (stpu: schema, tokenizer, modello, `research/`) | `C:\Users\deste\.gemini\antigravity\scratch\vel-specie\sentinel_tpu` |
| Estratto del codice di ricerca nel repo | `sentinel/code/sentinel_tpu_research/` (research/, test, modifiche a stpu; senza pipeline stpu né checkpoint) |
| Codice di ricerca rilevamento (`audit_labels.py`, `score_events.py`, `detect.py`, `per_host.py`, `baseline_iforest.py`, `prepare_canonical.py`) | `...\sentinel_tpu\research\` |
| Test ricerca (`test_research.py`) | `...\sentinel_tpu\tests\` |
| Schema `sentinel.event.v1` | `...\sentinel_tpu\schema\sentinel_event_v1.schema.json` (copia canonica anche in `sentinel/code/sgym/schema/`) |
| **Checkpoint migliore** (Stage A small, 135 MB decompresso) | `...\sentinel_tpu\runs\sentinel-stage-a-gpu\final\export\sentinel_stageA_small_v1.zip` |
| Cartelle già approvate per accesso | `C:\Users\deste\Documents`, `C:\Users\deste\Downloads\Nuova cartella (2)`, `...\vel-specie` |

Da portare nel repo (serve un passaggio dal PC): il resto di `sentinel_tpu` (stpu: schema, tokenizer, modello) senza `runs/`; `research/` è già nel repo. Il checkpoint va con Git LFS o come Release GitHub.

| Altro nel PC | Lab verifica modello: `C:\Users\deste\.gemini\antigravity\scratch\sentinel-stage-a-lab` (v1/v2, probe) |
| Forgia dati v3 (WSL Ubuntu) | `~/sentinel_forge_v3_data_fixed` (run overnight, valido), `~/sentinel_forge_v3_data` (bug parser, scartare), codice `~/sentinel_forge_v3_fixed`, log `~/forge_overnight_fixed.log`, venv `~/forge_venv` |

## 4. Kaggle

Kernel `utenticationgsg/sentinel-stage-a-tpu` (account utenticationgsg): senza TPU assegnata; modello small non valutato.

## 5. Container cloud

`/home/claude/sentinel`, `/home/claude/sgym`: effimeri, persi al riciclo. Le copie sopravvissute sono quelle in `/mnt/project-files/` e in questo repo.

## Come ricostruire

- Core: `cd sentinel/code/sentinel-core-f1 && cargo build --release` (Linux >= 6.15, BPF LSM, BTF).
- Palestre: vedi `sentinel/code/sgym/README.md`.
- Tracce: scaricare da `/mnt/project-files/sentinel/sgym_traces/` o rigenerare con `python -m sgym.real.export`.
