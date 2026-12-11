# PlasticLM — un piccolo LLM che impara mentre fa inferenza

PlasticLM prende un modello linguistico pre-addestrato piccolo (default **Qwen2.5-0.5B-Instruct**,
ma funziona con qualsiasi decoder Hugging Face con `model.model.layers`, es. SmolLM2, Llama, Qwen3) e lo
trasforma in un sistema con **due livelli di plasticità** (modello "complementary learning systems"):

| | Pesi veloci (memoria neurale) | Pesi lenti (adapter LoRA) |
|---|---|---|
| **Quando imparano** | *dentro ogni forward pass*: inferenza = training | dopo un'interazione: feedback, correzioni, ricompense RL |
| **Come** | discesa del gradiente interna (delta rule normalizzata) su coppie chiave→valore | gradiente esterno (SFT / REINFORCE / PPO) + KL verso il modello consolidato + replay |
| **Persistenza** | stato salvabile, sopravvive tra conversazioni ed episodi | si consolidano nel backbone con `sleep()` (merge) |
| **Cosa ricordano** | episodi specifici: "il mio cane si chiama Zarkon" | abilità e correzioni stabili |

Il backbone pre-addestrato resta congelato; disattivando adapter e memoria si riottiene *esattamente* il modello
originale, che fa da riferimento per la regolarizzazione (niente seconda copia in RAM).

## Architettura

### Memoria neurale (`plastic_lm/memory.py`)
Un ramo sul residual stream di alcuni layer (default 12 e 18 su 24). Per ogni token:

* **chiave** `k_t` = proiezione del contesto al token *precedente* (conv causale inizializzata come shift);
* **valore** `v_t` = proiezione dell'**embedding del token corrente** (in Qwen gli embedding sono legati alla
  testa LM, quindi la lettura punta direttamente al token predetto);
* **query** `q_t` = proiezione del contesto corrente, inizializzata uguale alla proiezione delle chiavi.

La memoria è una matrice per testa (8 teste × 64) riscritta a blocchi di 16 token con la *delta rule
normalizzata*:

```
S_t = mom_t · S_{t-1} − Σ_i lr_i/(ε+|k_i|²) · k_i (k_i W_{t-1} − v_i)ᵀ
W_t = W_init + (1 − decay_t)(W_{t-1} − W_init) + S_t
```

`lr`, `mom`, `decay` sono **gate dipendenti dai dati** prodotti dalla rete (la rete decide quanto scrivere ogni
token). La lettura restituisce solo ciò che l'esperienza ha scritto (`M_t(q) − M_init(q)`), passa per un gate
che vede la confidenza del recupero e un guadagno scalare inizializzato a zero: **all'inizializzazione il
modello è identico al base** (verificato: differenza 0.0 sui logit).

Le letture sono causali a livello di blocco e la semantica è identica in training (sequenze intere) e in
generazione token per token (testato: `tests/test_core.py::test_streaming_equals_full_sequence`).

### Meta-training (`scripts/meta_train.py`)
Insegna al modello *come* imparare in inferenza. Ogni episodio è una piccola "vita": in 1–3 conversazioni
separate (KV-cache azzerata tra l'una e l'altra) un utente racconta fatti su di sé e su altri, a volte li cambia;
poi, in una **conversazione nuova**, viene interrogato. L'unico ponte tra le conversazioni è la memoria, quindi la
loss sulle risposte può scendere solo se il modello impara a scrivere chiavi/valori utili mentre legge e a
recuperarli dopo. Il gradiente esterno attraversa le scritture interne (gradiente interno scritto
analiticamente, verificato contro autograd).

I valori di valutazione (nomi, città, parole inventate, numeri) sono in pool disgiunti da quelli di training:
si misura memoria, non conoscenza pregressa. Una banca di risposte generate dal modello originale tiene il modello
vicino al riferimento (KL) per non perdere le capacità generali.

### Pesi lenti online (`plastic_lm/online.py`)
`OnlineLearner` aggiorna gli adapter mentre il modello è in uso: `sft` (correzioni), `reinforce` (pollice su/giù),
`sleep` (replay di tutto ciò che è stato imparato + merge nel backbone). Ogni update ha KL verso il modello
consolidato e replay di esperienze passate (difese contro il catastrophic forgetting).

### Palestre RL (`plastic_lm/envs/text_envs.py`, `plastic_lm/rl/ppo.py`)
Wrapper testuali di Gymnasium toy-text (FrozenLake, CliffWalking, Taxi-v4, Blackjack) con dinamica e ricompense
originali, più `TextBandit`, un bandito in cui l'osservazione non contiene la storia: solo la memoria veloce può
migliorare le scelte dentro un task. La politica è il modello stesso: π(a|s) = softmax dei logit del prossimo token
ristretti alle parole-azione. PPO aggiorna gli adapter (e una value head) ogni N passi *mentre l'agente gioca*;
dopo ogni passo l'agente scrive in memoria una riga che descrive la transizione.

### Chat che impara (`plastic_lm/chat.py`, `scripts/chat.py`)
Ogni token della conversazione passa una sola volta nel modello (KV-cache estesa incrementalmente) e viene scritto
in memoria. Una sessione è il contesto a breve termine; `/nuova` lo azzera ma la memoria resta.
Comandi: `/bene` `/male` `/correggi …` `/dormi` `/ricorda …` `/dimentica` `/stato` `/salva` `/esci`.

## Come si usa

```bash
cd plastic_lm
pip install -e .                       # torch, transformers, gymnasium
pytest -q tests/                       # 24 test

python scripts/build_general_bank.py   # risposte di riferimento del modello base (già in data/)
python scripts/meta_train.py --out runs/meta --steps 600
python scripts/eval_memory.py --ckpt runs/meta --out runs/eval_memory.json
python scripts/talk_train.py --ckpt runs/meta --out runs/talk          # addestramento parlandogli
python scripts/eval_bandit.py --ckpt runs/meta                       # bandito, pesi congelati, memoria on/off
python scripts/train_rl.py --env blackjack --ckpt runs/meta --out runs/rl_blackjack --no_memory
python scripts/train_rl.py --env bandit --ckpt runs/meta --out runs/rl_bandit
python scripts/chat.py --ckpt runs/meta --state runs/io               # parlaci tu
```

Tutto gira su CPU (4 core, 16 GB); una GPU accelera tutto ~20-50×.

## Diario di progetto: cosa non ha funzionato e perché

Questi fallimenti sono la parte più istruttiva; ognuno è stato diagnosticato con una misura, non a intuito.

1. **Scorciatoia del formato** (run v1, step 100: 0/43 risposte corrette con memoria). Il modello aveva imparato il
   formato delle risposte e a indovinare valori plausibili dal prior ("Turin", "Opel"), senza usare la memoria.
2. **Anisotropia**: gli stati nascosti di Qwen proiettati a caso hanno coseno medio 0.3–0.5 tra token diversi
   (poche dimensioni "massive", es. la 490). Chiavi tutte simili ⇒ la memoria impara la media.
   Fix: centro calibrato sottratto prima delle proiezioni (coseno medio → −0.02).
3. **La memoria come adapter generico** (run v2/v3): la lettura di una memoria *vuota* era già un segnale utile da
   sfruttare, quindi il ramo veniva usato come capacità extra. Fix: si legge solo `M_t(q) − M_init(q)`.
   (In quel run anche la mia misura del guadagno era confusa: confrontava CE prima e dopo lo step di ottimizzazione.)
4. **Store sbagliato**: con query e chiavi da proiezioni casuali indipendenti il matching era rumore; legate
   all'init, la chiave giusta è la n.1 su 73 in tutte le teste. Ma la memoria MLP con prior casuale restituiva
   vettori di norma ~6 quasi ortogonali al valore giusto (rango del token corretto: 881°). Con memoria lineare
   a delta rule normalizzata e prior zero, **senza alcun training** il token giusto è al 5° posto su 151k e la CE
   sulle risposte scende di 0.36 nat/token.

## Risultati

Tutti i numeri misurati (meta-training, valutazione estesa, addestramento parlandogli, palestre RL, limiti
scoperti) sono in [`RESULTS.md`](RESULTS.md). In breve: con i pesi congelati, la sola memoria veloce porta il
richiamo di fatti mai visti tra conversazioni separate da 0% a **65%**, e nel bandito testuale il ritorno da
3,00 (caso) a **5,66/10** con una curva di apprendimento visibile dentro il task.
