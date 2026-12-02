# CellGemma v2.0 — progetto (derivato dalle misure di questo laboratorio)

Ogni scelta qui sotto è motivata da una misura fatta in questo repository. Riferimenti tra parentesi
quadre ai file di `results/`.

## 1. Cosa abbiamo misurato su v1 (google/cellgemma-e4b)

| osservazione | numero | fonte |
|---|---|---|
| Gli embedding-gene codificano la rete funzionale | kNN partner noti 29.8× sopra il caso (22.2× escludendo nomi simili; Gemma base 11.9×, C2S-Scale 10.7×), AUROC 0.665 | [embedding_geometry.json, cross_model.json] |
| Il singolo token-gene contiene la risposta "generica" di ogni dataset | R² 0.18–0.86 (media 0.54) | [embedding_geometry.json] |
| Fine-tuning = rete quasi nuova | solo 2–15% dell'energia di ogni matrice lungo Gemma-4 base, update ad alto rango | [weight_diff.log] |
| Architettura a due stadi | il residuo letto dalla testa è scritto dai layer 24–41 (peso ≥0.2), layer 0–22 ≤0.003 | [raw_params_deep.json] |
| Punti ciechi di vocabolario | 258 token-gene collassati in 2 vettori (CT45/CT47, IGHD, KIR…) | [gene_embedding_duplicates.json] |
| Il modello sotto-usa il grafo dato in testo | top-100: 1.4% vicini KG vs 2.5% reali | [bench/leaderboard.md, B7] |
| Il decoder ufficiale inverte segni | coerenza di segno 68% media, K562 la peggiore | [B8] |
| Il mean-shift distribuito ha scala sbagliata | std 2× dei dati, r=0.94 | gene_head |
| Sa che la cellula conta, ma lo sottostima | interazione perturbazione×contesto K562/RPE1 ρ=0.195 (p=1e-8); predizioni conservate tra cellule 0.51 vs 0.27 reali | [context_dependence.json] |
| La lettura densa batte il campionamento | Pearson residuo 0.144 zero-shot; testa 0.256 vs 0.104 senza modello | [gene_head_L41.json] |
| Il segnale per-perturbazione è vero | controllo mescolato → caso su B1–B6 | [B1–B7] |
| Più contesto grafo = meglio | RL con canale KG: ricompensa test +43% vs +28% senza | [rl/r16*/log.jsonl] |

## 2. Principi per v2

1. **Uscita densa, non una lista campionata.** v1 emette ~1000 token alla volta a T=0.7 e poi un MLP
   cieco al gene ricostruisce le ampiezze. v2: testa di regressione per gene (2 scalari: direzione e ampiezza)
   letta dalla stessa posizione su cui oggi si sceglie il primo gene; la lista resta un'uscita ausiliaria.
   Costo d'inferenza: 1 prefill (~15 s su CPU) invece di ~6 minuti di generazione.
2. **Ingresso quantitativo della cellula.** Il prompt di v1 trasmette solo il *rango* dei top-1000 geni.
   v2: ogni token-gene del Source riceve un embedding additivo del suo livello di espressione (bucket di
   log1p, appreso), in stile "value embedding" di scGPT. Niente cambia nel formato testuale.
3. **Grafo come vettore, non come testo.** Il frammento KG in testo occupa fino a ~2K token e viene
   sotto-usato. v2: un canale di contesto = media (o attenzione) sugli embedding dei vicini KG del
   bersaglio, iniettato nel residuo come già fatto dall'adapter RL (`rl/adapter.py`), che lo dimostra.
4. **Capacità dove si decide.** Upcycling MoE dei layer 24–41 (`growth/moe_upcycle.py`): +9.9B parametri,
   costo trascurabile in prefill, KV del prompt invariati. Gli esperti si specializzano per modalità di
   perturbazione (CRISPRi, CRISPRa, farmaci, citochine) tramite un router che vede anche il tipo di
   perturbazione.
5. **Vocabolario senza buchi.** I 258 geni collassati vanno re-inizializzati dalla media delle sottoparole
   del modello base o da descrizioni testuali, e riaddestrati con campionamento bilanciato.
6. **Mean-shift calibrato per dataset** e distribuito con la sua normalizzazione dichiarata.

## 3. Incrocio con altri dataset di espressione

| dataset | cosa aggiunge | uso in v2 |
|---|---|---|
| Replogle K562 genome-wide (GWPS, ~10K knockdown) | 5× più perturbazioni genetiche, stessa cellula | addestramento + split per complessi |
| Replogle RPE1, HepG2, Jurkat | stesse perturbazioni in contesti diversi | perdita di interazione perturbazione×contesto (B10) |
| Tahoe-100M, sciPlex, LINCS L1000 | farmaci × dosi × linee | testa di dose-risposta, MoA |
| CELLxGENE Census | stati cellulari primari | pre-training dei value embedding |
| scPerturb (armonizzato) | ~50 screen | benchmark esterni senza fuga di dati |
| Perturb-seq combinatoriali (Norman) | epistasi | perdita sull'interazione additiva |

Regola: ogni dataset entra con split per **perturbazione, complesso proteico e contesto cellulare**, in modo
che i benchmark misurino la generalizzazione e non la memoria (v1 ha visto Replogle K562: le nostre metriche
misurano la generalizzazione dei moduli aggiunti, non del modello di linguaggio).

## 4. Altri modelli Google / partner: cosa riusare

| modello | stato | parte utile |
|---|---|---|
| Gemma-4-E4B-it (base) | analizzato | conoscenza testuale dei nomi dei geni → inizializzazione dei token collassati |
| C2S-Scale-Gemma-2 (Yale+Google, 2B/27B) | confronto statico in `results/cross_model.json`: embedding quasi identici a Gemma base (CKA 0.63), kNN funzionale 10.7× a nomi controllati vs 22.2× di CellGemma, ~0 conoscenza statica di abbondanza/risposte | la sua biologia è nel contesto: distillare i suoi stati contestuali (non i token) nei value embedding di v2 |
| TxGemma (2B/9B/27B) | gated (serve token HF con licenza accettata) | embedding di molecole/SMILES e proprietà ADMET come canale farmaco per Tahoe/sciPlex |

## 5. Addestramento

1. **SFT** sul formato attuale + testa densa (MSE sui residui misurati, pesata per rumore di controllo).
2. **RL continuo a due livelli** (già implementati):
   - livello testa, su CPU e stati in cache: `rl/train_continuous.py` (Plackett-Luce, GRPO, KL esatto);
   - livello modello, su GPU: `surgery/grpo_lora.py` con ricompensa = correlazione con la cellula misurata.
3. **Curriculum**: perturbazioni difficili campionate di più (EMA della ricompensa), ricarica automatica
   di nuove letture mentre si raccolgono.
4. **Agenti**: un LLM generale impara a usare CellGemma tramite `harness/` con `harness/agent_grpo.py`;
   l'ambiente (`harness/agent_env.py`) nasconde la verità della domanda e fa pagare ogni chiamata.

## 6. Criteri di uscita (tutti già misurabili con `./cgx bench`)

- B1 Spearman residuo top-200 ≥ 0.35 (v1: 0.234)
- B2 direzione bilanciata ≥ 0.75 (v1: 0.653)
- B4 bersaglio nel top 1% ≥ 0.8 (v1: 0.536)
- B7 rapporto di uso del KG ∈ [0.8, 1.2] (v1: 0.56)
- B8 coerenza di segno del decoder = 1.0 (v1: 0.68)
- B10 interazione di contesto ≥ 0.30 (v1: 0.195) e conservazione predetta tra cellule entro ±0.05 di quella
  misurata (v1: 0.51 vs 0.27)
