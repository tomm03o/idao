# Stato del progetto Sentinel

Data: 13 dicembre 2026, aggiornato 14 dicembre 2026 (ore 10, Roma). Fonti: repo/zip/tracce in `/mnt/project-files/sentinel/`, note di progetto, artifact. Dove un numero viene da un artifact o da un altro thread e non l'ho rimisurato qui, è marcato **[da artifact]**.

## 1. Cosa esiste

| Area | Stato | Prova |
|---|---|---|
| Core F0 (eBPF LSM + Rust) | Consegnato 12-13 dic | 48/48 test unit, 40/40 e2e su kernel 7.0 (QEMU TCG), 17/17 pipeline statistica, G2 Monte Carlo PASS, 77/77 telemetria, clippy 0 warning |
| Palestra RL reale (sgym v2) | Funzionante | 728/728 episodi (472 + real4 256), fino a 2.248 ep/h su 4 vCPU, 0 eventi persi; test kernel 4/4, unit 13/13 |
| Tracce reali esportate | 744 episodi (+ lotto real4 in `sgym_traces_batch2.zip`, 63 MB, benigni con falsi positivi realistici), 16,07 M eventi, 384.227 processi, 577 attacchi (10 famiglie) + 167 benigni | `sgym_traces/README.md`, `manifest.csv` |
| Simulatore JAX + league red/blue | Funzionante, 1 seed | `sgym/docs/RESULTS.md` |
| Pipeline ML TPU (stpu) | Test locale Stage A ok (ppl 1,41 vs trigram 1,88); kernel Kaggle senza TPU (4 CPU) | note di progetto; codice sul PC dell'utente |
| Ricerca difesa vs attaccante LLM | E1, E2, E2b fatti | `defense_research/` |
| Piano dati | Catalogo + verdetti licenze | artifact piano dati |

Non esistono ancora: neural MoE completo, Dual-VM/IVSHMEM, seL4, prove Lean/Aeneas del gate reale, livello anonimato, tier Firecracker (manca /dev/kvm nel container).

## 2. Risultati chiave

**Rilevamento (Stage A / BETH / THEIA)** (dettagli e tabelle in papers/P1; verificati sull'artifact)
- Stage A impara la normalità: perplexity 1,024 vs 1,876 (baseline).
- Rilevamento per singolo processo: ~0,77 AUROC, indipendente dalla scala del modello.
- THEIA per processo: max-sorpresa 0,603 → ACAT 0,872 → ACAT + novità d'identità 0,937 (TPR 88,0% all'1% FP, FPR reale 0,93%). BETH per processo: 0,730 → 0,756 (guadagno piccolo); per sessione 0,941 → 0,955, 7/10 sessioni all'1% FP.
- Caveat: ~14 statistiche provate sugli stessi dati di test, 3 campagne indipendenti in BETH: numeri ottimistici.
- Conclusione: il limite è il numero di campagne indipendenti, non il volume di eventi.

**Core F0 (misurato)**
- 39/39 (poi 40/40) primitive d'attacco reali gestite come da specifica, inclusa la race FIFO trovata e corretta.
- Esfiltrazione di bulk da processo che non ha toccato segreti: messa in quarantena dal budget di egress.
- Potenza: step ×1,3 rilevato in mediana a 379 tick; drip +10% in 2.699 tick (vs 51.315 della soglia naive).
- Calibrazione: servono ≥ ~2000 blocchi (con 500, drip in 17.959 tick e 16% mancato).

**Palestre (misurato, 1 seed)**
- League fuori distribuzione (famiglie mai viste): TPR@1%FP 17% → 94% con red; 91% senza red (pareggio); 27% con solo LM. Il guadagno viene dai dati d'attacco etichettati, non dal red.
- Drift sim→reale con libreria v2: errore sul rilevamento 0,38 → 0,07.
- Il red è collassato su poche catene (9/16 `persist.bashrc`).

**Difesa contro attaccante LLM (E1/E2)**
- E1 su 488 tracce reali: 78/78 esfiltrazioni verificate lasciano ≥14 tuple (parent, comm, syscall, oggetto) mai viste; ma anche i benigni hanno mediana 28,5 tuple nuove → serve attribuzione per entità. 7/16 catene del red a impronta zero (obiettivo sovrapposto al benigno).
- E2: e-process a mistura per entità sopravvive ad attacchi sparsi dove soglia/finestra/CUSUM falliscono (a 100 azioni di padding per azione maligna: 29,5% vs 0-1,5%); FA rate eproc 0,001.
- E2b: il padding di mimetismo perfetto lo sconfigge a m* ≈ 1/θ ≈ n_cal azioni per azione maligna. L'e-process è un costo per l'attaccante, non un muro.
- Priorità proposte: credenziali legate all'host + allowlist execve, poi e-process per entità, poi X2/X3, poi X1 (agente Opus red in sgym).

**Aggiornamenti 14 dicembre**
- League v2 (3 seed, libreria corretta): red 91,4% ± 0,3 vs senza red 87,6% ± 4,0 TPR@1%FP al round 2: **nessuna differenza significativa**. Il collo di bottiglia è la libreria reale, non l'RL. Drift sim→reale su 32 catene: rilevamento 30,5% vs 28,1%, errore 0,07. (P3)
- Bug exfil corretti (DNS, chiavi SSH), episodi ri-verificati; real4 aggiunto con sshd PAM+motd, apt, brute force SSH. (P3)
- Probe lineare sugli stati congelati: 0,99 dentro il gym ma 0,54-0,68 da BETH a gym; v2 si trasferisce peggio di v1. Transfer THEIA 0,60 → 0,854 con modello micro addestrato sulla palestra. (P6)
- X3 e-process per entità su 300 episodi: 97,4% attacchi in allarme, 0,80% entità benigne in allarme, 77% prima dell'obiettivo; ma 65% degli host ha almeno un falso allarme. (P2)
- Forgia dati v3: il run overnight (4 worker, target 200M) è stato **terminato da un SIGTERM esterno dopo 4,5 minuti**: 81 shard, 3,32 M eventi (39.105 evil), ~10.800 ev/s, 1,7% del target, nessun run attivo. Dati in WSL `~/sentinel_forge_v3_data_fixed`; il run precedente (`~/sentinel_forge_v3_data`, 3,0 M eventi) ha il bug del parser, non mescolare. Audit: 4 difetti corretti nella copia (parser, mkdtemp, resume, probe root). Dettagli: `forge-v3-status.md`. Da rilanciare se si vuole il volume.
- Core F1 aggiornato (zip del 13 dic 20:47). Dettagli nel suo README.

## 3. Limiti noti (non nascosti)

1. Compromissione del kernel disattiva tutto (serve Dual-VM / measured boot).
2. Shared memory aperta prima del taint non propaga taint.
3. Destinazioni in allowlist: esfiltrazione permessa per design (resta il volume).
4. Identità = inode dell'eseguibile; una copia è una nuova identità.
5. Garanzie statistiche assumono scambiabilità calibrazione/produzione.
6. PFA troppo conservativo (correzione tipo Simes è il primo miglioramento).
7. Test solo su QEMU TCG, non su bare metal né kernel 6.15-6.17; overhead non misurato (gate G6).
8. Tracce sgym: grammatica unica di 46 primitive; benigno generato (manca systemd, unattended-upgrades, logrotate); cron compresso; rootfs = overlay del container. FPR ottimistico.
9. Container effimero: i dati della palestra vanno persi al riciclo; l'unico archivio sono i file in `/mnt/project-files/`.

## 4. Prossimi passi (ordine consigliato)

1. Fatto (14 dic): league v2 a 3 seed, red non batte il controllo. Prossimo: nuove catene reali nella libreria, più diversità reale (systemd, package install, logrotate).
2. Stage A su dati misti con tokenizer condiviso (training vero, da pianificare con costi Kaggle).
3. Attivare TPU/2×T4 su Kaggle per Stage A sulla pipeline completa.
4. D1: contare le sessioni d'attacco indipendenti in BETH + tasso di dedup prima di scaricare altro (QUT-DV25, DARPA TC E5).
5. Esperimenti difesa X1-X6.
6. Core: shared-memory taint, correzione Simes, test su bare metal.
7. Assemblaggio finale (vedi ASSEMBLAGGIO.md).

## 5. In corso / da raccogliere

Altri thread stanno ancora producendo codice, modelli ed esperimenti. Questo documento va aggiornato man mano; sezione "Registro" sotto.

### Registro
- 2026-12-13: prima stesura (README, STATO, paper P1-P5).
- 2026-12-14: codice ricerca rilevamento + trasferimento THEIA 0,856 aggiunti (P1).
- 2026-12-14: codice ricerca rilevamento + trasferimento THEIA 0,856 aggiunti (P1).
- 2026-12-14: aggiornamento da tutti i thread (league v2, real4, probe P6, X3, forgia v3); PR aggiornata.
- 2026-12-13: docs e codice importati in tomm03o/idao/sentinel/ (PR); aggiunto core F1 e DOVE_E_TUTTO.md.
