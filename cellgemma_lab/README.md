# CellGemma lab

Laboratorio per studiare, misurare e modificare **CellGemma** (`google/cellgemma-e4b`, Google DeepMind,
set. 2026): Gemma 4 E4B (42 layer, 7.73B parametri nei pesi, 19.7K geni umani come token singoli)
addestrato a prevedere come una cellula risponde a una perturbazione.

Tutto gira su CPU (4 core, 15 GB RAM): il checkpoint da 15.5 GB viene mappato in memoria senza copiarlo.

## Avvio rapido

```bash
./cgx info                     # modello, dati, letture in cache
./cgx compare MYC              # predizione di CellGemma vs misura reale (Replogle K562)
./cgx predict TP53 --k 30      # geni su/giù (lettura densa, ~15 s se non in cache)
./cgx bench                    # 11 benchmark -> results/bench/leaderboard.md
./cgx rl --steps 2000 --kg     # RL continuo della testa di scelta dei geni
./cgx agent-eval               # politiche di riferimento nell'ambiente-agente
./cgx tools                    # strumenti JSON per agenti LLM
```

Pesi: `google/cellgemma-e4b` in `/home/user/models/cellgemma` (variabile `CG_MODEL_DIR`).
Dati: Replogle et al. 2022, pseudobulk K562 e RPE1 (figshare, scaricati da `cg/replogle.py`).

## Struttura

| cartella | contenuto |
|---|---|
| `cg/` | loader zero-copy, prompt come da model card, lettura densa, dati Replogle, decoder ufficiale, fetch di tensori dall'Hub |
| `forensics/` | pesi grezzi, geometria degli embedding, confronto con Gemma-4 base, confronto con C2S-Scale |
| `bench/` | suite di 11 benchmark con controllo negativo |
| `surgery/` | raccolta letture, testa gene-aware, GRPO+LoRA sul modello intero, valutazione della pipeline originale |
| `rl/` | RL continuo su stati in cache (adapter residuo + canale KG) |
| `growth/` | crescita +9.9B parametri con upcycling MoE che preserva la funzione |
| `harness/` | API `Lab`, CLI `cgx`, registro esperimenti, strumenti per agenti, ambiente a episodi, GRPO per agenti |
| `interp/` | RSA per layer, dipendenza dal contesto K562/RPE1, attribuzione a gradiente |
| `docs/V2_DESIGN.md` | progetto di CellGemma v2 derivato dalle misure |

## Risultati principali

**Pesi (senza dati):**
- Gli embedding dei geni codificano la rete funzionale: kNN partner noti 22× sopra il caso anche escludendo
  geni con nomi simili (Gemma-4 base 12×, C2S-Scale 11×).
- Un singolo token-gene predice l'abbondanza (R² 0.71–0.79) e la risposta generica alle perturbazioni di
  ogni dataset (R² media 0.54, fino a 0.86).
- Rispetto a Gemma-4 base solo il 2–15% dell'energia di ogni matrice è rimasta lungo i pesi originali:
  è una rete quasi nuova, con update ad alto rango.
- Due stadi: il vettore letto dalla testa è scritto quasi solo dai layer 24–41; i layer 0–23 producono le
  K/V condivise.
- 258 token-gene sono collassati in 2 vettori (cos > 0.98): per il modello sono lo stesso gene.

**Comportamento (197 knockdown K562, verità Replogle):**

| sistema | Pearson Δ | Pearson residuo | direzione top-50 |
|---|---|---|---|
| mean-shift empirico | 0.253 | 0.000 | 74% |
| lettura densa zero-shot | 0.301 | 0.144 | 78% |
| testa gene-aware (lettura + cellula + grafo) | **0.339** | **0.256** | **80%** |
| baseline senza modello (cellula + grafo) | 0.272 | 0.104 | 75% |

- Il gene silenziato è nel top 1% dei "giù" nel 54% dei casi.
- Contesto cellulare (stessi 100 knockdown in K562 e RPE1): il modello predice l'interazione
  perturbazione×cellula (Spearman 0.195 vs 0.008 del controllo, p = 1.1·10⁻⁸), ma le sue predizioni sono
  quasi il doppio più simili tra le due cellule (0.51) di quanto lo siano le risposte reali (0.27).
- Il controllo con perturbazioni mescolate scende al livello del caso su tutti i benchmark per-perturbazione.
- Il decoder ufficiale è coerente nel segno solo nel 68% della griglia d'ingresso (K562 il peggiore).
- Il `mean_delta_global` distribuito ha scala circa 2× rispetto ai dati normalizzati come da model card.

**Interpretabilità dinamica:**
- RSA per layer (197 knockdown): la risposta misurata è rappresentata all'ultimo token del prompt con un
  picco a L27 (RSA 0.237; R² 0.35 per le prime 16 componenti della risposta reale), poi passa alla posizione
  di decisione `+` nei layer 30–41. Controllo "solo grafo": 0.034.
- Attribuzione a gradiente (MYC, HBS1L): il peso sta soprattutto sullo stato della cellula (Source 24–28) e
  sul mean-shift (14–16), pochissimo sulla descrizione della perturbazione (2–3). Per MYC il modello guarda
  MYC stesso nella cellula. Occlusione dei 20 geni più attribuiti: effetto 5–30× quello di 20 geni a caso.
- Confronto completo con Gemma base: l'update ad alto rango e allineato ai geni sta nei layer 24–41
  (r50 250 vs ~40; lettura dei geni 4.6× vs ~1.3×).

**RL continuo (2000 passi, 21 perturbazioni di test mai viste, `results/bench/leaderboard_rl_test.md`):**

| benchmark | CellGemma | RL | RL + canale KG | controllo |
|---|---|---|---|---|
| B1 Spearman residuo top-200 | 0.072 | 0.288 | 0.316 | 0.005 |
| B2 direzione bilanciata | 58.7% | 70.1% | 72.0% | 48.3% |
| B3 arricchimento effetto | 1.96 | 3.01 | 3.13 | 0.56 |
| B6 RSA tra perturbazioni | 0.180 | 0.352 | 0.318 | −0.005 |
| B7 uso del grafo (ideale 1.0) | 0.47 | 0.86 | 0.84 | 0.33 |
| B4 bersaglio nel top 1% | 52.6% | 52.6% | 36.8% | 15.8% |

Il canale KG peggiora B4 e B5 (calibrazione) perché la ricompensa non premiava il gene bersaglio. Con il
termine `--target-bonus` si ottiene una frontiera di Pareto: peso 2.0 → bersaglio nel top 1% 63% ma B2 61%;
peso 0.5 → B2 70.5%, B6 0.367 (il migliore), bersaglio 42%. Tutte le varianti sono nel leaderboard.

**GRPO sul modello intero:** un passo completo su CPU (33.7M parametri LoRA, gradiente non nullo) in ~10 min
con 12 token generati: il codice è pronto, l'addestramento vero richiede GPU.

**Agente LLM che usa CellGemma (`harness/agent_env.py`, 120 episodi di test):** precisione@20 sui geni in
aumento 0.34 con CellGemma vs 0.008 a caso; direzione di un gene 83% combinando CellGemma con knockdown
misurati simili, 74% con CellGemma da solo, 39% a caso. Per "quale knockdown ha l'effetto maggiore" la
confidenza della lettura non aiuta (14% vs 22% a caso): è un'informazione che il modello non codifica.

**Crescita:** +9.91B parametri (17.64B logici) nei layer 24–41; verificata sul modello reale
(correlazione dei log-prob 0.99989, overlap top-50 96–98%, stack inferiore identico al bit).

## Fase 2: dati puliti, stato dell'arte, self-recursive learning (`docs/SRL.md`)

- **Dati:** 5 screen Perturb-seq di Nadig et al. 2025 con errore standard per ogni voce. Pulizia in
  `cg/datasets.py`: simboli HGNC, knockdown falliti, soglia di fenotipo calibrata, shrinkage empirical-Bayes.
- **Grafo:** il grafo di CellGemma è al 98.7% STRING (`cg/string_db.py`), quindi nessuna fuga dai dati di perturbazione.
- **Modello:** `srl/attn_graph.py`, attenzione appresa sull'evidenza di 5 screen con fonti mappate in K562.
  Batte media, lineare di Ahlmann-Eltze e vicini STRING/KG su geni mai visti, con significatività
  (R² pesato +39%, p = 2·10⁻⁹; top-20 DE p = 0.003).
- **SRL:** l'auto-training puro è rifiutato dal giudice (camera dell'eco). Il co-training con CellGemma come vista
  indipendente, con RL sull'adapter di CellGemma guidato dalle etichette verificate, è in `srl/cotrain.py`.
- **Palestre:** `gyms/registry.py` (predizione, contesto, laboratorio, agente). Nel laboratorio a pochi dati, 25
  esperimenti scelti per copertura superano 400 esperimenti casuali.
- **Riproduzione:** `python srl/run_evidence.py --tasks T1,T1m,T2`, `python srl/stats.py ...`,
  `python gyms/lab_gym.py --start-n 150`, `python srl/cotrain.py --rounds 3 --rl-steps 400`.

## Limiti onesti

- CellGemma ha visto Replogle K562 in addestramento: le metriche misurano i moduli aggiunti (teste,
  adapter), non la generalizzazione del modello di linguaggio.
- GRPO sul modello intero e GRPO per agenti sono completi e verificati nel flusso, ma un addestramento vero
  richiede GPU (la generazione su CPU è ~0.33 s/token).
- TxGemma è gated su Hugging Face: serve un token con licenza accettata.
