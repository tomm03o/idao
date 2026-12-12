# Mente v2: risultati misurati

Questo documento riporta solo ciò che è stato eseguito, con il numero di semi e i limiti di
ciascuna misura. I pilot del container valgono come esplorazione, non come conferma: per una
conferma servono almeno 20 semi appaiati e le ablazioni (`docs/PROGRAMMA_SPERIMENTALE.md`
di emergence_lab).

## 1. Mondo giocattolo di coordinamento (`world: toy`)

Pilot da 40 mila tick, un seme, mondo 12×12, `vision_blind` 3. La misura è il numero di pasti
ogni 2000 tick.

| Condizione | Media | Ultimi 8 punti |
|---|---|---|
| consiglio oracolo ogni 4 tick | 23,9 | 20,8 |
| consiglio oracolo permutato (stesso costo, informazione distrutta) | 24,6 | 25,6 |
| nucleo da solo, `act_every` 8 | da 22 a 5 (peggiora) | 2–6 |

Il nucleo non sfrutta nemmeno un consiglio perfetto: oracolo e permutato sono
indistinguibili. Con decisioni ogni 8 tick la politica collassa nel tempo. In questo mondo la
ricompensa è troppo rada per PPO in poche decine di migliaia di passi. Non è una prova
contro l'architettura, ma è la prova che il mondo giocattolo così com'è non serve a
selezionarla.

## 2. Mondo Vel, una sola vita di popolazione (seme 3, 150 giorni da 64 tick)

| | vivi al giorno 80 | nascite vere | esito |
|---|---|---|---|
| nucleo che apprende (`core`) | 12 | 1 | 1 vivo al giorno 150 |
| pesi congelati (`frozen`) | 12 | 0 | estinto al tick 9477 |

L'apprendimento nel corso di una vita non cambia la sopravvivenza. Ci sono tre cause,
verificate una per una:

1. **Bug, corretto in 97dc246.** Le finestre sotto `min_train_steps` (64) venivano scartate.
   Con 64 tick al giorno e una decisione ogni 4 tick, un lignaggio con meno di 4 vivi non si
   addestrava mai. L'apprendimento si fermava proprio quando la popolazione calava: sul
   portatile compariva `nan` nell'entropia.
2. **La ricompensa non contiene la riproduzione.** Il piacere del mondo è solo la riduzione
   dello scarto omeostatico. Accoppiarsi costa energia, richiede consenso reciproco entro 12
   tick, e i figli arrivano oltre l'orizzonte di sconto. Correzione: pulsioni innate di
   concepimento, nascita e cura delle larve, lette dall'interocezione (`core/drives.py`).
   La cura conta solo verso le larve: vel-world oggi accetta `feed` verso qualunque Vel, e due
   adulti che si nutrono a vicenda incasserebbero il piacere.
3. **Il campione è troppo piccolo.** In una vita ci sono circa 60 mila decisioni, mentre PPO
   su foraggiamento e navigazione ne chiede 10⁶–10⁷. Correzione: pre-addestramento
   filogenetico su molti mondi (`velmind.phylo`), cioè il priore di specie da cui nasce ogni
   rete di lignaggio. Gli organi della comunicazione vengono reinizializzati, così la lingua
   emerge nella vita.

## 3. Pre-addestramento filogenetico senza fitness inclusiva

Episodi da 60 giorni su mondi diversi (semi 1000+), una rete di specie. Il controllo sono gli
stessi semi a pesi fermi (`--no-learn`). Ci sono 21 episodi appaiati.

- **Agenti-giorno**, appreso meno fermo:
  - media −77, mediana −39, Wilcoxon p = 0,17;
  - primi 10 episodi −6, ultimi 10 **−135**.
- **Morti per violenza** (somma su 10 episodi):

  | | primi 10 | ultimi 10 |
  |---|---|---|
  | appreso | 35 | **76** |
  | fermo | 17 | 15 |

- **Concepimenti** (appreso): 0.

L'apprendimento con ricompensa solo individuale **peggiora** la sopravvivenza e insegna a
ferire i conspecifici, perché il dolore della vittima non entra nella ricompensa di chi
colpisce. È il problema che in natura risolve la selezione di parentela. Correzione:
`CoreConfig.kin_weight` (Hamilton, 0,5 come la parentela tra fratelli; default nel mondo Vel).
Alla ricompensa si somma 0,5 × la ricompensa media degli altri vivi del lignaggio, e la morte
di un consanguineo costa ai vivi del lignaggio 0,5 × il valore della morte. L'ablazione
`no_kin` è nel piano Kaggle con il claim "la fitness inclusiva riduce la violenza"
(`viab.cause_share.violence`).

Verifica della correzione nel container: `learn_kin` contro gli stessi 30 semi a pesi fermi è
in corso. Il numero va qui quando c'è, senza anticiparlo.

## 4. Sistema 2 sul portatile (RTX 4060 8 GB)

Banco di HFLocalBackend con Qwen3-1.7B-Base bf16, prompt di circa 680 token, 24 token generati,
senza motore di servizio né prefix cache:

| batch | req/s |
|---|---|
| 1 | 0,62 |
| 16 | 2,00 |
| 16 con regex | 1,70 |

VRAM di picco 5,1 GB. Basta per circa 8 agenti consultati ogni 16 tick a 4 tick/s. È un
limite inferiore: vLLM con prefix cache su Kaggle dà il numero vero (`bench.json`).

## 5. Ablazione su CPU del portatile (commit cb8c81f)

È stata fermata. Su quel commit tutte le condizioni sono confuse dal bug del punto 2.1 e
dall'assenza delle pulsioni. I risultati parziali (`runs_core`) non vanno usati.

## 6. Il piano che può davvero rispondere (Kaggle, `kaggle/README.md`)

Sull'host TPU v5e-8 (fino a 224 vCPU):

- **Pre-addestramento.** Circa 200 episodi per round, fusione FedAvg. Equivale a circa 10⁶
  decisioni per round e a 10⁷ in un paio d'ore. Alla fine il test pulito, priore contro pesi
  casuali su semi mai visti.
- **Ablazioni del nucleo.** Condizioni `core`, `no_prior`, `no_drives`, `no_kin`, `silent`,
  `scrambled`, `frozen`, con 20 semi appaiati.

| Claim fissato prima dei run | Metrica | Contro |
|---|---|---|
| il priore di specie migliora la sopravvivenza | `viab.n_alive_mean` | `no_prior` |
| le pulsioni innate fanno nascere figli | `viab.births_per_death` | `no_drives` |
| la fitness inclusiva riduce la violenza | `viab.cause_share.violence` | `no_kin` |
| il sonno (PPO) migliora la sopravvivenza | `viab.n_alive_mean` | `frozen` |
| il campo è un canale causale | `lang.cic` | `silent`, `scrambled` |

Sul 2×T4: il Sistema 2 servito con vLLM nelle condizioni `llm`, `permuted` e `zeroed`, a
parità di costo, partendo dal priore prodotto dalla TPU.
