# Risultati misurati

Hardware: 4 core CPU, 16 GB RAM, nessuna GPU. Modello: Qwen2.5-0.5B-Instruct (494M parametri, congelato)
+ 2 memorie neurali (layer 12 e 18, 8 teste × 64) + LoRA r=16 su tutte le proiezioni.
Tutti i numeri sotto vengono da `runs/` (non versionato, si rigenera con gli script).

## 1. Meta-training della memoria (`scripts/meta_train.py`)

600 step, batch 4 episodi, ~2 h di CPU in totale (incluse le ripartenze). Valutazione generativa (greedy) su
24 episodi con **valori mai visti in training**, interrogati in una conversazione nuova:

| step | con memoria | senza memoria |
|---:|---:|---:|
| 100 | 16% | 4% |
| 200 | 33% | 0% |
| 300 | 33% | 4% |
| 300 → valori a vocabolario aperto nel training | | |
| 400 | 49% | 0% |
| 450 | 58% | 4% |
| 600 | **60%** | 0% |

Guadagno di memoria (CE sulle risposte con esperienza vs memoria vuota, stessi pesi): da 0.01 nat/token
(step 10) a ~1–2 nat/token. Il meta-learning ha scelto da solo di usare quasi solo il layer 18
(gain 1.15) e di spegnere il 12 (gain −0.04).

## 2. Valutazione estesa (`scripts/eval_memory.py`, 40 episodi, 83 domande, valori held-out)

| condizione | tutte | 1ª persona | 3ª persona | fatti aggiornati | "non me l'hai detto" |
|---|---:|---:|---:|---:|---:|
| senza memoria | 0% | 0% | 0% | 0% | 0% |
| **con memoria (solo pesi veloci)** | **65%** | 67% | 67% | 86% | 0% |
| fatti incollati nel contesto (riferimento) | 87% | 90% | 100% | 86% | 0% |

Capacità (2 conversazioni, 3 domande): 3 fatti **74%**, 6 fatti 67%, 9 fatti 49%.
Interferenza (conversazioni non correlate scritte in mezzo, ~19 domande ciascuna, quindi rumoroso):
0 → 56%, 2 → 53%, 5 → 26%, 10 → 45%.

Deriva dalle capacità generali (KL dal modello **originale** sulle sue stesse risposte a domande generali):
0.013 nat/token dopo il meta-training. Esempi a confronto: l'originale risponde "Londra" alla capitale della
Francia, il meta-addestrato "Parigi"; per il resto le risposte sono quasi identiche (il modello da 0.5B è debole
in italiano in entrambi i casi).

## 3. Addestrarlo parlandogli (`scripts/talk_train.py`)

Utente fittizio "Elio", 4 conversazioni separate con 9 fatti: 5 di tipi visti nel meta-training (nome, cane,
progetto, città con trasloco, colore) e 4 di **tipi mai visti** (codice del garage, mestiere insolito, figlia,
allergia). Poi domande in conversazioni nuove (greedy).

| fase | v1 (lr 1e-4, KL 0.1) | v2 (lr 3e-5, KL 0.5) |
|---|---:|---:|
| memoria vuota | 0/9 | 0/9 |
| A. solo memoria veloce | 5/9 | 5/9 (tipi visti 4/5, nuovi 1/4) |
| B. dopo **una** correzione per errore (pesi lenti + correzione scritta in memoria) | 4/9, risposte degeneri ("di mobili di mobili …") | **7/9** (visti 5/5, nuovi 2/4) |
| C. solo pesi lenti (memoria cancellata) | 3/9 | 0/9 |
| D. dopo il sonno (replay + merge), memoria cancellata | **5/9** | 1/9 |
| E. dopo il sonno, con memoria | 5/9 | 7/9 |

KL dal modello originale (v2): 0.013 → 0.049 nat/token dopo il sonno.

Lettura onesta: **la memoria veloce funziona e generalizza parzialmente a tipi di fatti nuovi**; le correzioni
funzionano soprattutto perché vengono scritte in memoria. Il trasferimento nei pesi lenti mostra il classico
dilemma stabilità/plasticità: con lr alto i fatti entrano nei pesi (5/9 a memoria cancellata) ma la generazione
degrada; con lr prudente la generazione resta sana ma i pesi lenti da soli non trattengono i fatti.

## 4. Palestre RL

### Bandito testuale — apprendimento durante l'inferenza a pesi congelati (`scripts/eval_bandit.py`)
4 leve, una paga col 90%, le altre col 10%; 10 round per task; 64 task; politica campionata; nessun
aggiornamento dei pesi. L'osservazione non contiene la storia.

| round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | ritorno |
|---|---|---|---|---|---|---|---|---|---|---|---:|
| senza memoria | .20 | .34 | .23 | .22 | .27 | .48 | .33 | .30 | .33 | .30 | 3.00 (= caso) |
| **con memoria** | .20 | .34 | .50 | .58 | .64 | .67 | .72 | .61 | .72 | .67 | **5.66** |

I round 1–2 coincidono (stessi seed, memoria ancora vuota): la differenza nasce solo da ciò che il modello
scrive in memoria giocando.

**Limite scoperto e misurato:** se la perdita viene raccontata nominando la leva ("the red lever did not pay
out"), la memoria fa scegliere *quella* leva al 99,7%: memorizza "contesto → token successivo" e copia il colore
indipendentemente dall'esito. Per questo l'esperimento usa `report_losses=False` (le perdite sono "no payout",
informazione in meno, non in più). Rendere le scritture sensibili all'esito richiede meta-training con negazioni o
RL sui gate di scrittura (che con gli snapshot di memoria staccati PPO oggi non raggiunge).

Senza perdite raccontate, zero-shot, dopo una vincita la politica sceglie quella leva con p = 0.98–0.997
(da 0.09–0.35 a memoria vuota).

### PPO sui pesi lenti (`scripts/train_rl.py`)
- **FrozenLake 4×4 (mappe casuali)**: 0 successi in 2 iterazioni (256 passi) → gradiente nullo; con la
  ricompensa così sparsa e questo budget CPU l'esperimento è stato interrotto.
- **Blackjack** (lr 3e-5, 10 iterazioni, 1.280 mani): nessun cambiamento della politica greedy
  (−0.211 prima e dopo su 128 mani fisse); le variazioni nei rollout campionati sono entro il rumore (±0.09).
- **Blackjack** (lr 2e-4, 14 iterazioni, 1.792 mani): PPO instabile all'inizio (KL 0.67 alla prima iterazione,
  ritorno nei rollout fino a −0.70), poi recupera (−0.27 … +0.04 nelle ultime iterazioni, rumoroso). Su 256 mani
  fisse in greedy: **−0.297 prima → −0.387 dopo**. Ma la politica è cambiata in modo *dipendente dallo stato*:

  | totale (banco 10) | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | P(carta) prima | .16 | .16 | .16 | .17 | .17 | .16 | .16 | .17 | .17 | .16 | .17 | .17 | .17 |
  | P(carta) dopo | .78 | .59 | .75 | .78 | .77 | .74 | .71 | .71 | .71 | .71 | .66 | .66 | **.00** |

  Prima il modello ignorava del tutto il totale; dopo ha imparato "chiedi carta con totali bassi, mai a 20", ma
  non ancora la soglia ≈17: chiedendo carta a 18–19 il ritorno greedy peggiora. Servono molti più campioni (il
  Blackjack tabellare richiede ~10⁵ mani) o una GPU.

## Sintesi

* **Apprendimento durante l'inferenza: funziona.** Pesi congelati, solo memoria veloce: 65% di richiamo di fatti
  mai visti tra conversazioni separate (0% senza), bandito 5,66 vs 3,00.
* **Pesi lenti online:** funzionano ma sono il punto debole — nel dialogo c'è un compromesso netto
  stabilità/plasticità; in RL PPO cambia la politica nella direzione giusta solo grossolanamente con questo budget.
* **Limiti noti:** non sa dire "non me l'hai detto" (0%); interferenza tra fatti con contesto simile
  ("si chiama …"); la memoria copia token senza distinguere l'esito (bandito con perdite nominate);
  capacità che cala oltre ~6 fatti per episodio.
