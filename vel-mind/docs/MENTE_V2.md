# Mente dei Vel v2: audit e architettura a doppio processo

Stato: implementato e testato su CPU (`velmind.core`, `velmind.habitat`). 23 test deterministici nuovi, nessun mock. I run con il LLM vero sono pronti per la RTX 4060 del portatile e non sono ancora stati eseguiti. I risultati sperimentali sono nella sezione 6 e lì sono marcati come misurati o in corso.

## 0. Cosa significa "cervello perfetto"

Non esiste. Esiste il progetto **meglio giustificato sotto il budget reale**: una RTX 4060 da 8 GB, 4 CPU nel cloud, nessun cluster. Per ogni scelta qui sotto ci sono tre cose: il motivo, l'alternativa scartata e l'ablazione che la mette alla prova. Complessità in più senza una misura che la giustifichi è un difetto.

Due obiezioni dirette al piano originale:

* **La fase 1, cioè il pretraining continuato di 0,5B su 200–500M token, non sta sulla 4060.** Il calcolo: 6 · 0,5e9 · 0,5e9 ≈ 1,5e18 FLOP. A ~6 TFLOP/s effettivi in bf16 fanno circa 70 ore. Ma il vero limite è la memoria: Adam completo su 0,5B parametri vuole circa 8 GB solo per pesi, gradienti e momenti. Con 8 GB di VRAM e senza bitsandbytes non entra. Restano tre strade: LoRA più embedding e lm_head addestrabili, un modello da 0,1–0,2B, oppure la fase 1 in cloud. Va deciso prima di scriverne il codice.
* **Senza la fase 1, il LLM come politica tick per tick è inerte.** Le parole inventate sono token casuali per un modello base: non ha nessun prior sul loro significato. L'audit del lavoro di Gemini lo ha osservato in modo indipendente: la sua mente "LLM a ogni tick" nell'habitat era inerte.

## 1. Audit della mente v1 (PR 11): i problemi veri

| # | Problema | Evidenza | Correzione |
| --- | --- | --- | --- |
| 1 | **La morte viene premiata.** La ricompensa è `piacere − dolore`, con dolore ≥ 0 sempre (`drive_discomfort`). `learning/sleep.py` tronca il ritorno alla morte senza valore terminale, quindi morire prima "perde meno". | `test_death_is_not_rewarded_...`: con il ritorno troncato la politica sceglie di morire > 50% delle volte; con la morte come stato assorbente < 5%. | `PPOConfig.death_pain`: la morte vale `−death_pain/(1−γ)`, mai troncamento. |
| 2 | **La baseline non dipende dallo stato.** Vantaggio = `G − media del lignaggio`: misura dove ti trovavi (vicino al cibo o no), non cosa hai scelto. Varianza enorme con poche centinaia di decisioni al giorno. | `compute_advantages` in `sleep.py`. | Critico V(h) appreso + GAE(γ, λ). |
| 3 | **Il parlato a corto raggio va perso.** Population emette al tick t dopo aver già chiamato `receive(t)`. I segnali a ritardo 0 (contatto, e aria entro ~v/2 = 4 celle) arrivano a un receive già fatto e vengono scartati: è proprio il parlato tra vicini. | `test_close_range_speech_is_heard_next_tick`. | Timbro t+1 (la parola parte al tick dopo), corretto anche in `population.py`. |
| 4 | **Bersaglio sbagliato.** Il codec indicizza i percetti nell'ordine del prompt (ordinati per rilevanza), il mondo li interpreta nell'ordine della sua lista. `mate`, `feed`, `give` e `attack` colpivano l'entità sbagliata. | `actioncodec.decode` + `population._absorb`. | `Population._world_indexed`: rimappatura per identità. |
| 5 | **Gli eventi della mente non erano mai validi per lo schema v1.0.** `id` stringa (`"3:120"`), `referent` stringa invece che dizionario, `mode="air"`. Le metriche `lang.*` leggono solo `mode="field"`, quindi le utterance erano invisibili anche senza `strict`. | `emergence.schema.validate_event`. | Id interi sequenziali, referente come dizionario (`kind`, `dir8`, `dist`), `mode="field"`. |
| 6 | **Il canale "di campo" è un dizionario fisso.** `UtteranceCodec` mappa parola → frame e l'ascoltatore decodifica per coseno. Nello spazio dei frame non può emergere nulla: le metriche misurano il codebook. | `utterance.py`. | Teste di parola e d'ascolto continue, apprese (sezione 2). |
| 7 | **Nessun collo di bottiglia di trasmissione.** Con pesi per lignaggio ogni nuovo individuo nasce già fluente: manca la pressione di Kirby verso lingue strutturate. | — | Apprendimento iterato (`core/iterated.py`). |
| 8 | **Mancava l'adattatore habitat.** `phase3_habitat.yaml` puntava a `da_concordare.habitat:run`: mondo, mente e sonno non erano mai stati misurati insieme. | config di emergence_lab. | `velmind.habitat:run`, collaudato con `emergence all` (0 errori di schema). |

## 2. Architettura: doppio processo

```
                 ┌──────────────── Sistema 2 (raro, GPU) ────────────────┐
                 │ LLM base: render → memoria → salienza → prompt vincolato │
                 │ → consiglio d'azione (latenza e costo in token)          │
                 └───────────────┬────────────────────────────────────────┘
                                 │ consiglio (intento + argomenti + età) come INPUT
 sensi ─► codifica d'insieme ─► attenzione ─► GRU ─► intento / argomenti (puntatore) ─► corpo
 campo ─► testa d'ascolto L ──┘        │            ├─► parola: cancello + frame N(S(h), σ²) ─► campo
 mappa cognitiva (posa + luoghi) ──────┘            ├─► critico V(h)
                                                    └─► predizione della propria interocezione
                  Sistema 1: nucleo appreso, ogni 4 tick, CPU, ~1,8e5 parametri per lignaggio
```

**Sistema 1, il nucleo** (`core/net.py`, `core/encoding.py`):
* *Percezione come insiemi, non come testo.* Ogni percetto è un token con tipo, senso, `(cos, sin)` del bearing, `log` della distanza e attributi. Attenzione con maschere di padding. L'ordine è quello del mondo, così l'argomento `percept` dell'azione è un **puntatore** sui token (Vinyals 2015): niente rimappature e niente bug #4 possibili.
* *Azione fattorizzata* intento → argomenti, condizionata dall'intento scelto. Log-probabilità esatte per PPO e maschera d'azione (un intento con bersaglio non è campionabile senza bersagli).
* *Teste di parola e d'ascolto continue* (S e L del documento) attaccate allo stato del nucleo. La parola è gaussiana con σ indipendente dallo stato, quindi l'informazione stato→frame ha forma chiusa `½ Σ log(1+Var μ/σ²)`. Su questa forma si costruisce il bias di segnalazione positiva di Eccles et al. 2019 (`PPOConfig.signal_coef`), insieme all'ascolto positivo (`listen_coef`). Entrambi sono ablabili e spenti di default finché non sono misurati.
* *Mappa cognitiva* (`core/cogmap.py`): integrazione del percorso da bussola e propriocezione, più la memoria dei luoghi con evidenza negativa (un sito esaurito si dimentica). Motivo: la baseline scriptata muore in 2,5 anni perché "non ritrova il sale", l'oracolo sopravvive perché conosce le mappe, e una GRU con BPTT di 32 passi non ricorda un luogo visto tre giorni prima. Non sceglie azioni: dà soltanto token "c'era X là". Non si eredita, quindi la conoscenza dei luoghi può passare tra individui solo dal campo.
* *Decisioni semi-MDP* (`act_every=4`). Misurato sul mondo giocattolo: con una decisione indipendente a ogni tick l'esplorazione è browniana e la politica collassa su "riposa", perché riposare allunga la vita. Ritorno e sconto sono esatti: `Σ γ^j r` e `γ^k`.

**Apprendimento nel sonno** (`core/ppo.py`): PPO ricorrente con lo stato nascosto salvato, GAE, morte assorbente, ricompensa scalata per la deviazione del ritorno, predizione autosupervisionata della propria interocezione (è anche la misura `self.model`), interruzione per KL.

**Tra generazioni** (`core/iterated.py`): ogni `period` sonni gli organi della comunicazione rinascono e imparano dalla generazione precedente su un campione limitato (collo di bottiglia), poi riprende il rinforzo. Percezione, memoria motoria e critico restano: la sopravvivenza non si re-impara, la lingua sì.

**Sistema 2, il LLM come consigliere** (`core/advisor.py`). Il LLM non comanda, consiglia: il consiglio entra nell'osservazione e PPO decide quanto fidarsene. Il rischio opposto, sollevato nel confronto con Gemini, è che il nucleo impari dai sensi grezzi e scavalchi il LLM. Non lo si previene per costruzione (sarebbe imporre il risultato): lo si **misura** con `advice_control` a parità di costo di pensiero. In `zeroed` il nucleo non vede mai il consiglio; in `permuted` riceve il consiglio destinato a un altro. Contributo causale del LLM = metrica(none) − metrica(permuted).

## 3. Perché non "LLM ovunque" e perché non "niente LLM"

* Il calcolo è scarso dove serve frequenza: un tick per individuo. Il nucleo costa ~1e5 FLOP per decisione; il LLM 0,5B costa ~1e9 FLOP per token, per ~100 token di prompt nuovi più ~12 generati.
* Il LLM porta ciò che il nucleo non ha: un generatore combinatorio di testo (cultura scritta, monologo), una memoria episodica in linguaggio e, dopo la fase 1, un prior sul mondo. Va messo dove queste cose contano: eventi salienti, pianificazione, cultura.
* La lingua del campo nasce nel nucleo perché è lì che c'è un gradiente (RL attraverso il canale, bias di Eccles, apprendimento iterato). Quando la modalità latente sulla RTX sarà pronta, le stesse teste si possono attaccare agli stati nascosti del LLM (`backends/hf_local` ha già gli hook).

## 4. Riproducibilità

Seme unico per run. Reti inizializzate con `fork_rng` (non toccano lo stato globale di torch). Campionamento con un `torch.Generator` dedicato per mente. Rumore del canale a contatore. `test_same_seed_same_behaviour_and_checkpoint_roundtrip` verifica azioni identiche a parità di seme e il ripristino esatto dei pesi.

## 5. Come si lancia

```bash
pip install -e vel-world -e vel-mind -e emergence_lab
cd vel-mind && python -m pytest tests/test_core.py tests/test_core_advisor.py
# ablazioni del nucleo su vel-world (CPU)
cd ../emergence_lab && emergence all ../vel-mind/configs/core_vel_ablation.yaml --root runs_core
# Sistema 2 con Qwen locale sulla RTX (impostare MODEL_PATH nel yaml)
emergence all ../vel-mind/configs/core_vel_llm_advisor.yaml --root runs_llm
```

Spec dell'adattatore: `velmind/habitat.py`. Mondi `vel` e `toy`; `mind.*` accetta gli override di `CoreConfig`, `advisor.*` aggiunge il Sistema 2, `init_from` e `checkpoint_out` gestiscono i pesi.

## 6. Risultati

Vedi `docs/MENTE_V2_RISULTATI.md` (aggiornato a ogni run).

## 7. Cosa hanno cambiato i pilot (dettagli in `MENTE_V2_RISULTATI.md`)

Tre aggiunte, ognuna motivata da una misura e ognuna con la sua ablazione:

| Aggiunta | Problema misurato | Ablazione |
|---|---|---|
| pulsioni innate (`core/drives.py`): concepimento, nascita, cura delle larve | 1 nascita su 24 fondatori in 150 giorni, sia apprendendo sia a pesi fermi: la ricompensa del mondo non contiene la riproduzione | `drives: null` |
| priore di specie (`velmind.phylo`, `CoreConfig.prior`) | in una vita (~6e4 decisioni) il nucleo non batte i pesi congelati | `no_prior` |
| fitness inclusiva (`CoreConfig.kin_weight` = 0,5) | con sola ricompensa individuale il pre-addestramento impara la violenza tra conspecifici (morti 35 → 76) | `kin_weight: 0` |

Correzione di un bug con effetto grande: l'esperienza sotto `min_train_steps` veniva buttata,
quindi i lignaggi con meno di 4 vivi non imparavano mai.

Il pre-addestramento è parallelo: più processi fanno ciascuno il proprio PPO, e a ogni round i
pesi vengono mediati (FedAvg). Così sfrutta tutti i core dell'host TPU di Kaggle; lancio e
dimensionamento sono descritti in `kaggle/README.md`.
