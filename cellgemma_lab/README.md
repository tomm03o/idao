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
- Il controllo con perturbazioni mescolate scende al livello del caso su tutti i benchmark per-perturbazione.
- Il decoder ufficiale è coerente nel segno solo nel 68% della griglia d'ingresso (K562 il peggiore).
- Il `mean_delta_global` distribuito ha scala circa 2× rispetto ai dati normalizzati come da model card.

**RL continuo (perturbazioni di test mai viste):** ricompensa 2.37 → 3.39 (+43%) con il canale KG,
2.37 → 3.04 (+28%) senza; direzione corretta 60→69% (su) e 58→67% (giù).

**Crescita:** +9.91B parametri (17.64B logici) nei layer 24–41; verificata sul modello reale
(correlazione dei log-prob 0.99989, overlap top-50 96–98%, stack inferiore identico al bit).

## Limiti onesti

- CellGemma ha visto Replogle K562 in addestramento: le metriche misurano i moduli aggiunti (teste,
  adapter), non la generalizzazione del modello di linguaggio.
- GRPO sul modello intero e GRPO per agenti sono completi e verificati nel flusso, ma un addestramento vero
  richiede GPU (la generazione su CPU è ~0.33 s/token).
- TxGemma è gated su Hugging Face: serve un token con licenza accettata.
- Il confronto con Gemma base copre per ora i layer 0–12.
