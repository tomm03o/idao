# veldash: dashboard web degli esperimenti Vel

Applicazione locale, **in sola lettura**, che si collega a tutto ciò che produce il progetto e lo mostra in un browser:

| Vista | Cosa mostra |
|---|---|
| **Panoramica** | avvisi, run in corso con avanzamento ed eventi/s, GPU/CPU/RAM, GPU_LOCK, kernel Kaggle, esperimenti, run conclusi |
| **Esperimenti** | matrice condizioni × seed, verdetti e criteri di uscita (`analysis.json`), **confronto tra run con ogni seed come punto, media e livello atteso per caso (null)**, andamento nel tempo per condizione con banda min–max tra i seed, `report.md` e grafici |
| **Run** (dal vivo) | popolazione, nascite/morti per causa, energia/integrità/dolore/piacere, lignaggi, azioni, interazioni, compiti, comunicazione (effetto causale sull'ascoltatore), cultura, leggi nascoste contro il caso, danni, auto-previsione contro baseline, sonde, **mappa** (presenza, agenti, morti), manifest |
| **Pre-addestramento** | tutti i `curve*.jsonl` (`velmind.phylo`), sovrapponibili (priore contro linea nulla `--no-learn`), cause di morte, pulsioni, vivi per giorno |
| **Kaggle** | stato dei kernel `vel-*` (`kernels list/status`), cronologia, errori, output scaricati: autoverifica, hardware, test pulito, ablazioni, Sistema 2, log |
| **Macchina** | GPU (uso, VRAM, temperatura, potenza), CPU per core, RAM, dischi, processi dei job con VRAM, file `GPU_LOCK` (con rilevazione del lock orfano) |
| **File e log** | sfoglia le sorgenti; log con coda che si aggiorna, filtro e evidenziazione di errori; JSON ad albero; JSONL con grafico delle colonne; CSV; immagini |

Ogni grafico ha tooltip, legenda cliccabile e un pulsante **tabella** (stessi dati in forma accessibile); tema chiaro/scuro.

## Avvio (Windows, dal portatile)

```powershell
pip install psutil kaggle        # psutil: dati macchina; kaggle: stato dei kernel (se non c'è già)
cd <cartella del repository idao>
python vel-dashboard\dashboard.py `
  --root "C:\Users\deste\claude-work" `
  --kaggle-out "<cartella del repository idao>\kaggle_out" `
  --external "gemini=C:\Users\deste\.gemini\antigravity\scratch\vel-specie" `
  --open
```

Si apre `http://localhost:8765/`. Senza installare nulla: la dashboard usa solo la libreria standard (psutil è facoltativo). `--root` si può ripetere: vengono scansionate ricorsivamente (7 livelli) cartelle con `manifest.json` + `events/` o `events.jsonl`.

Opzioni utili:

| Opzione | Significato |
|---|---|
| `--root DIR` | cartelle con run/esperimenti (`emergence all --root runs_*`, habitat, vel.cli) |
| `--kaggle-out DIR` | dove `kaggle_run.py` scarica (`kaggle_out/<target>/...`); il primo è anche la destinazione dello scarico automatico |
| `--external ETICHETTA=DIR` | cartella di un altro progetto (es. Gemini), solo lettura |
| `--log PATH` | file/cartelle di log in più |
| `--gpu-lock FILE` | percorso di `GPU_LOCK` (altrimenti cerca `GPU_LOCK` nelle radici e nella cartella superiore) |
| `--no-kaggle`, `--kaggle-pull off`, `--kaggle-interval S`, `--kaggle-filter vel-`, `--kaggle-ref utente/kernel` | controllo del polling Kaggle |
| `--proc-pattern TESTO`, `--all-gpu-procs` | altro testo che identifica i processi dei job nella vista Macchina; con `--all-gpu-procs` si elencano anche i processi non-job che usano la GPU (di default solo i processi Python dei job) |
| `--port N`, `--no-index-all`, `--stale-min M`, `--cache-dir DIR` | porta; indicizza solo run vivi/aperti; minuti senza scritture oltre i quali un run `running` è dato per fermo (default 15); cache degli indici |

## Come legge i dati

* **Run in corso**: gli shard `events/*.jsonl.gz` hanno l'ultimo archivio gzip *troncato*; ogni giro legge solo i byte nuovi (stato dello zlib conservato) e non fallisce mai per EOF. Vale anche per `events.jsonl` con ultima riga a metà. Ogni evento aggiorna contatori e serie a bin (la larghezza del bin raddoppia, con fusione esatta, oltre 600 bin): la memoria non dipende dalla lunghezza del run.
* **Run finiti**: indicizzati una volta, sintesi in `~/.veldash/cache` legata a nome/dimensione/mtime degli shard.
* **Stato di un run**: dal manifest (`running|complete|stopped|failed|invalid`). `running` senza scritture da più di `--stale-min` minuti diventa **fermo?** (processo morto). Manifest senza `status` (writer di `vel-world`): inferito dall'attività dei file.
* **Livelli di caso**: i valori vengono da `metrics.json` di ogni run (`null_mean`, `null_sd`, `z`, `p`); nulla è ricalcolato dalla dashboard. Nella vista Run, per leggi nascoste e auto-previsione la barra grigia è il caso/baseline scritto dal simulatore (`p_chance`, `baseline`).
* **Kaggle**: solo tramite la CLI `kaggle`. Un kernel in corso **non** espone log né risultati parziali (limite di Kaggle): la dashboard mostra stato e cronologia, e quando il kernel è `complete` scarica l'output in `--kaggle-out` (stesso comando di `kaggle_run.py pull`) e lo mostra.

## Sicurezza

* Ascolta solo su `127.0.0.1`; `--host` diverso richiede `--allow-remote`. Si verifica anche l'header `Host` (difesa da DNS rebinding).
* Solo `GET`/`HEAD`; ogni altro metodo risponde 405. Nessuna scrittura sulle sorgenti (l'unica scrittura è la cache dell'indice e, se `--kaggle-pull auto`, il download dell'output Kaggle in `--kaggle-out`).
* I file si leggono solo dentro le radici configurate (anche contro `..` e symlink); `access_token`, `kaggle.json`, `.env`, `*.pem`, `*.key`, la cartella `.kaggle` ecc. non si elencano né si leggono.
* Il token Kaggle resta in `~/.kaggle` (o `KAGGLE_API_TOKEN`): lo legge soltanto la CLI. La dashboard non apre quei file e ripulisce da segreti (`KGAT_…`, Bearer, `api_key=`, `sk-…`, `ghp_…`, valori delle variabili d'ambiente note) ogni riga di log, errore e comando che mostra.
* Su Windows le letture usano `FILE_SHARE_DELETE`, così chi scrive può ancora rinominare/cancellare manifest e `GPU_LOCK` mentre li leggiamo.

## Prova senza esperimenti veri

```bash
python vel-dashboard/tools/demo_live.py --out demo_runs/demo/core/seed_000 --ticks 40000 --tick-rate 150 &
python vel-dashboard/dashboard.py --root demo_runs --no-kaggle
```

`demo_live.py` scrive un run sintetico "dal vivo" (gzip troncato, manifest `running`) in formato `emergence_lab`; i numeri servono solo a riempire i grafici.

## Test

```bash
cd vel-dashboard && pip install pytest && python -m pytest
```

I test coprono lettura incrementale di gzip troncati, aggregazione, esperimenti/metriche/livelli di caso, cache, server (solo GET, Host, confinamento dei percorsi), mascheramento dei segreti, CLI `kaggle` finta (lista, stato, scarico una sola volta, errori senza token) e `nvidia-smi` finto.

## Limiti noti

* Provata su Linux con run reali di `emergence_lab` e un run sintetico dal vivo; il percorso Windows (`FILE_SHARE_DELETE`, `nvidia-smi`, `psutil`) è scritto ma **non eseguito su Windows**: al primo avvio sul portatile va guardata la vista Macchina.
* `GPU_LOCK` assente = GPU libera (la pagina Macchina lo dice e mostra dove ha cercato). Il formato non è fissato: si mostra il contenuto; se contiene un `pid` (JSON o testo) si verifica che il processo esista.
* I dati di Gemini si leggono come JSON/JSONL/CSV/immagini generici (nessun parser dedicato al suo `all_phases_results.json`).
