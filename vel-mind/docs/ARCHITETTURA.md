# Mente dei Vel: architettura del livello cognitivo (velmind)

Stato: implementato e testato su CPU con modelli finti e modelli tiny random-init. **Nessun LLM vero è stato eseguito**: il container non ha GPU né accesso a Hugging Face. Tutto ciò che dipende dalla qualità di un modello reale è marcato "da misurare".

## 1. Decisioni di progetto, con le obiezioni al documento

1. **Due modalità, un'interfaccia.** Il documento mescola due cose diverse: una mente che *legge e scrive testo* (qualunque backend) e una mente *latente* con soft token, teste di parola/ascolto e attivazioni (serve accesso ai pesi). Le ho separate. La modalità testo (`Population` + `ActionCodec` + `UtteranceCodec`) gira su vLLM, llama.cpp, Ollama o API; la modalità latente (`backends.hf_local`, `heads/`) solo in-process con PyTorch. Obiezione: partire dal canale latente è rischioso perché non si sa se il canale funziona prima di avere la mente; il canale testo quantizzato è l'ablazione "dizionario" del documento e serve da baseline e da banco di prova del mondo.
2. **Il pensiero è scarso, il corpo no.** Il controllore motorio agisce a ogni tick; la mente si consulta per **salienza** (sorpresa, dolore, eventi sociali, nuovi concetti comparsi) o per timer personale con jitter, mai più spesso di `k_min` (`scheduler.py`). Un `K` fisso per tutti sincronizza la mandria e spreca calcolo quando non cambia nulla. Il tetto di chiamate per tick si adatta alla latenza reale (AIMD, `BudgetController`).
3. **Il costo di pensare è in token, non in secondi.** `ThinkCost` converte token generati e token di prompt *non serviti dalla cache* in energia metabolica e in ritardo di tick. Così "pensare e parlare consumano energia" del documento è una meccanica del mondo, l'esperimento è riproducibile su qualunque hardware, e l'agente impara che pensare a lungo ritarda l'azione.
4. **Decodifica vincolata, non parsing ottimista.** Il completamento della mente ha una grammatica (`ActionCodec.regex()`): intento + argomenti + parlato opzionale. I backend che sanno vincolare (vLLM structured outputs, llama.cpp GBNF via `regex_gbnf`, `HFLocalBackend`) non producono mai azioni invalide; gli altri sono convalidati lato client e un fallimento è un contatore (`parse_failure_rate`), non un'azione inventata: l'individuo prosegue con l'ultimo intento.
5. **Nessun id e nessuna parola umana nel prompt.** Il mondo parla solo con id opachi (`terrain/water`); `Lexicon` li mappa su parole inventate, biiettive e stabili tra generazioni (aggiungere concetti non cambia le parole esistenti). Test di non-fuga in `test_render.py` e `test_population.py`.
6. **Log a delta.** Un prompt che ripete ogni tick le righe di stato invariate costa token e confonde il modello base. `Population` rende solo ciò che cambia, con un refresh completo ogni `delta_refresh_ticks`.
7. **Prefisso stabile per la prefix cache.** Layout: identità e semantica consolidata (cambiano solo al sonno) → finestra append-only a pagine → ricordi recuperati (volatili, dopo) → cue. `PrefixTracker` misura la quota di prefisso condivisa. Con 24 individui nel mondo vero e una politica casuale è circa 0,27 (limite superiore dei token serviti dalla cache); è un numero da migliorare con dati reali, non da difendere.
8. **Apprendimento a quattro scale (decisione mia, da difendere con esperimenti).**
   | Scala | Meccanismo | Dove |
   | --- | --- | --- |
   | tick–giorno | memoria in-context: finestra, episodica con punteggio recency/importanza/rilevanza, semantica consolidata nel sonno | `memory.py` |
   | giorno–generazione | **LoRA per lignaggio**, non per individuo, con regressione pesata dal vantaggio sugli episodi pooled | `learning/sleep.py` |
   | generazione | corpus culturale che **si accumula** (mai sostituito), ancorato al testo reso dal mondo, filtro di grounding | `learning/corpus.py`, `grounding.py`, `generation.py` |
   | evoluzione | selezione per fitness, ricombinazione degli adapter dei genitori via media dei ΔW e SVD troncata | `learning/lora_merge.py` |
   Obiezione al "sonno riaddestra i pesi di ogni individuo": migliaia di adapter addestrati ogni giorno non sono sostenibili e non servono. Le differenze individuali nascono da genoma (tratti nel prompt) più memoria in-context; i pesi si differenziano per lignaggio.
9. **Il campo è fisica, non una funzione di utilità.** `field.py` implementa le equazioni del documento (lobo di emissione, attenuazione 1/(1+(d/r0)²), assorbimento per banda lungo il raggio, ritardo, rumore, somma di sorgenti, contatto, tracce, emanazione involontaria) con indice spaziale: 2.000 agenti con 5% di parlanti a ~50–100 ms/tick. `heads/channel_torch.py` è il gemello differenziabile per l'avvio delle teste, con test di parità numerica.
10. **Controlli causali nel ciclo.** `channel_control` = `silent | scrambled | random_speaker` e `run_listen_trials` (Lowe et al.: stesso contesto con messaggio fattuale, mescolato, azzerato, sostituito; `p_action` sugli intenti) producono gli eventi che il thread esperimenti ha chiesto.

## 2. Flusso per tick

```
world.observe → FieldChannel.receive → Renderer (lessico) → AgentMemory.observe
  → ThinkScheduler.select → PromptBuilder → Backend.generate_batch (vincolo regex)
  → ActionCodec.decode → decisione in volo (ritardo = token generati)
  → rilascio → FieldChannel.emit (costo) → world.step(outputs, thinking_cost)
```

## 3. Contratto con gli altri thread

* Mondo (`vel-world`, PR #10): implementa `schema.World`. Il thread mondo chiama il mezzo `terrain_medium()`; per `Population` serve `terrain()`, quindi basta un adattatore di una riga (provato: `Population` gira su `VelWorld` per 640 tick con 24 individui, 0% di parse failure con politica casuale).
* Esperimenti (`emergence_lab`): `events.EventSink` è soddisfatto da `emergence.runlog.RunWriter`. Emessi: `utterance` (con `referent` letto da `GroundTruth.per_agent[id]["referent"]` se il mondo lo fornisce), `listen_trial`. `manifest_extra()` porta `action_vocab`, campionamento (temperatura, top-p, seed), vincolo, controllo di canale, throughput (chiamate/s, chiamate/tick) e utilizzo token.
* Non ancora emessi, perché richiedono la modalità latente: `activation_snapshot`, `concept_alignment`, `self_prediction`.

## 4. Throughput: stima da misurare

Per chiamata: ~100 token di prompt nuovi (il resto in cache) + ~12 generati. Un modello da 0,5B su una RTX ha costo ~1 GFLOP/token; l'ordine di grandezza è 10⁴ token/s aggregati in batch, cioè 10²–10³ chiamate/s. Con 1.000 individui e una chiamata ogni ~12 tick servono ~80 chiamate/tick: compatibile con ~1 tick/s. È una stima da carta. Il numero vero si ottiene con `python -m velmind.bench` contro il server sulla RTX di casa (vedi README).

## 5. Limiti noti

* La modalità testo porta il contenuto del campo come parole decodificate da un codebook: è il baseline, non la lingua libera del documento.
* Il toy world è piccolo: la baseline "oracolo" mostra che il canale è causale, ma il pavimento non informato (proseguire dritto) è forte; vedi `experiments/coordination.py` e il report.
* Il grounding dei claim richiede che il mondo esponga fatti in `GroundTruth.facts`; `Population` non estrae ancora claim strutturati dal parlato, quindi `EpisodeRecord.claims` è vuoto.
* Nessuna misura della fuga dei concetti: serve un modello vero e la mappa dei concetti (passo 1 della chirurgia).
