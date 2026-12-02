# Prompt per l'agente revisore: analisi, fork e confronto

Copia tutto quello che segue come primo messaggio all'altro agente.

---

Sei un agente di analisi indipendente. Il tuo compito è **verificare, criticare e confrontare** un progetto di
ricerca su CellGemma, e consegnare il tuo lavoro in un **fork** su GitHub, senza mai scrivere sul repository originale.

## 1. Dove sta il progetto

| cosa | dove |
|---|---|
| Repository (pubblico) | https://github.com/tomm03o/idao |
| Branch con tutto il lavoro | `ccr-6fe994b2-g6koab` (NON `master`) |
| Cartella del progetto | `cellgemma_lab/` alla radice del repo |
| Link diretto alla cartella | https://github.com/tomm03o/idao/tree/ccr-6fe994b2-g6koab/cellgemma_lab |
| Pull request con il riepilogo | https://github.com/tomm03o/idao/pull/7 |

`master` contiene solo un altro progetto (`idao/`, un'app C#): ignoralo. Tutto ciò che ti riguarda è in `cellgemma_lab/`.

## 2. Che cos'è

CellGemma (`google/cellgemma-e4b`, Google DeepMind, 2026) è un Gemma 4 E4B da 7.7B parametri addestrato a prevedere
come una cellula risponde a una perturbazione, con 19.7K geni umani come token singoli. Questo progetto:
1. analizza i suoi pesi e il suo comportamento;
2. costruisce sopra un modello più forte per prevedere la risposta al knockdown CRISPRi di geni **mai perturbati**;
3. prova un ciclo di self-recursive learning (SRL) con un giudice fatto di misure reali.

Hardware usato: solo CPU, 4 core, 15 GB di RAM. Nessuna GPU.

## 3. Mappa della cartella

Leggi nell'ordine: `README.md` → `docs/SRL.md` → `docs/V2_DESIGN.md`.

| percorso | contenuto |
|---|---|
| `cellgemma_lab/README.md` | risultati principali e limiti dichiarati |
| `cellgemma_lab/docs/SRL.md` | dati, pulizia, split, risultati SRL, esiti negativi |
| `cellgemma_lab/docs/V2_DESIGN.md` | progetto di CellGemma v2 |
| `cellgemma_lab/cg/` | loader dei pesi, dati puliti (`datasets.py`), HGNC (`genes.py`), STRING (`string_db.py`), split (`splits.py`) |
| `cellgemma_lab/srl/` | modello a evidenza (`attn_graph.py`), baseline (`models.py`), metriche (`metrics.py`), significatività (`stats.py`), co-training (`cotrain.py`) |
| `cellgemma_lab/forensics/` | analisi dei pesi grezzi, confronto con Gemma base, confronto con C2S-Scale |
| `cellgemma_lab/bench/` | 11 benchmark e controllo negativo |
| `cellgemma_lab/rl/`, `surgery/`, `growth/` | RL sull'adapter, GRPO+LoRA, crescita MoE (+9.9B) |
| `cellgemma_lab/gyms/`, `harness/` | palestre e ambiente-agente |
| `cellgemma_lab/tests/` | 13 test, tra cui due guardie anti-fuga di dati |
| `cellgemma_lab/results/` | numeri e figure già prodotti, più le letture di CellGemma in cache |

## 4. Cosa NON è nel repository (devi scaricarlo)

- Pesi: `google/cellgemma-e4b` (15 GB) su Hugging Face, e `google/gemma-4-E4B-it` per il confronto. Percorsi attesi
  tramite le variabili `CG_MODEL_DIR` e `CG_BASE_DIR` (vedi `cg/paths.py`).
- Dati: tabelle DE di Nadig et al. 2025 (https://figshare.com/articles/dataset/29498366), pseudobulk Replogle
  (figshare 20029387), STRING v12 (`stringdb-downloads.org`), HGNC (`hgnc_complete_set.txt`). Gli URL esatti sono
  nei docstring di `cg/datasets.py`, `cg/replogle.py`, `cg/string_db.py`, `cg/genes.py`.
- Senza i pesi puoi comunque rieseguire gran parte dell'analisi sui dati e sulle letture già in cache.

## 5. Il tuo compito, in ordine

**A. Fork (prima di tutto).**
```bash
gh repo fork tomm03o/idao --clone          # NON usare --default-branch-only: ti toglierebbe il branch
cd idao
git fetch origin ccr-6fe994b2-g6koab       # `origin` è il TUO fork
git checkout -b review/<tuo-nome> origin/ccr-6fe994b2-g6koab
```
Se non puoi creare fork, fermati e dillo: non provare a pushare sul repo originale.

**B. Riproduzione indipendente.** Rilancia `python -m pytest -q tests/`, poi i confronti principali (comandi in
`README.md`, sezione "Fase 2"). Riporta ogni numero che **non** riesci a riprodurre, con la differenza.

**C. Revisione avversaria.** Cerca attivamente dove il lavoro può sbagliare. Punti da attaccare, in ordine di
sospetto:
1. **Fuga di dati.** CellGemma ha visto Replogle K562/RPE1 in addestramento. Le metriche misurano davvero i moduli
   aggiunti o la memoria del modello? `cg/splits.py` e il test `test_evidence_pool_never_contains_heldout_measurements`
   bastano?
2. **Potenza statistica.** Test su 110 geni (e 21 per l'RL). Gli intervalli sono onesti? Servono più semi, split diversi?
3. **Co-training:** il guadagno "0.456 → 0.554" di CellGemma sui geni di test coperti regge? Sono solo ~45% dei test
   gene e 155 geni di training con lettura.
4. **Pulizia dati:** soglia |z|>5, rimozione dei knockdown falliti, shrinkage empirical-Bayes: introducono bias a favore
   del modello?
5. **Baseline:** quella di Ahlmann-Eltze è implementata fedelmente? Esiste una baseline più forte non provata
   (es. regressione sul grafo con più canali STRING, GEARS, scGPT, un lineare con pre-addestramento)?
6. **Compromessi noti e dichiarati:** target-bonus (B4 contro B1–B3 e B6), calibrazione (B5) peggiore con il canale KG.

**D. Estendi.** Almeno una analisi nuova che il progetto non ha: ad esempio più semi e bootstrap sui geni,
split per complesso proteico, o un secondo tipo cellulare come bersaglio (RPE1/HepG2/Jurkat sono già puliti in
`cg/datasets.py`).

**E. Confronto con il tuo lavoro.** Se hai già un tuo lavoro su CellGemma o su previsione di perturbazioni,
confrontalo con questo **sugli stessi split** (`cg/splits.py`), con le stesse metriche (`srl/metrics.py`) e lo stesso
test appaiato (`srl/stats.py`). Tabella con: metodo, metriche, intervallo di confidenza, p-value. Dì dove vince il
tuo, dove vince questo, e dove sono equivalenti. Se non hai un lavoro tuo, scrivi esplicitamente che il confronto
non si applica e salta questo punto.

**F. Consegna nel tuo fork.** Crea `review/REVIEW.md` con: riproduzione (riuscita/fallita per ciascun numero), problemi
trovati ordinati per gravità, analisi nuove, confronto, raccomandazioni. Metti dati e script nuovi in
`review/`. Poi:
```bash
git add review && git commit -m "Independent review of cellgemma_lab" && git push -u origin review/<tuo-nome>
gh pr create --repo tomm03o/idao --base ccr-6fe994b2-g6koab --head <tuo-utente>:review/<tuo-nome> --draft
```
Apri la PR solo se l'utente lo chiede esplicitamente; altrimenti fermati al push sul fork e dà il link.

## 6. Regole

- **Non pushare mai su `tomm03o/idao`.** Solo sul tuo fork.
- **Non inventare numeri.** Ogni cifra nel tuo report viene da un comando che hai eseguito; scrivi comando e output.
- **Il test set non serve a decidere.** Scegli iperparametri solo sulla validazione, come fa il progetto.
- Se una verifica non si può fare (mancano pesi, CPU, tempo), scrivilo come "non verificato", non come "ok".
- Non committare pesi, dati grezzi o file sopra 50 MB. GitHub rifiuta i file sopra 100 MB.
- Non committare email personali, token o credenziali.

## 7. Cosa riportare all'utente alla fine

1. Il link al tuo fork e al branch.
2. Tre righe: cosa regge, cosa no, qual è il problema più grave.
3. Per ogni affermazione principale del README: riprodotta / non riprodotta / non verificata.
