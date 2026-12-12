# Schema eventi v1.0

## `census`
Censimento periodico della popolazione (cadenza a scelta del simulatore).

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `n_alive` | si |
| `year` | no |
| `n_births` | no |
| `n_deaths` | no |

## `birth`
Nascita di un individuo. parents e' [] per la fondazione, [madre,padre] altrimenti.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `agent` | si |
| `parents` | si |
| `group` | no |
| `lineage` | no |
| `genome` | no |
| `mind_id` | no |
| `pos` | no |

## `death`
Morte di un individuo.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `agent` | si |
| `cause` | si |
| `age_ticks` | si |

## `state`
Istantanea periodica dello stato interno. pain/pleasure >= 0; reward = ricompensa omeostatica accumulata dall'ultimo state dello stesso agente.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `agent` | si |
| `energy` | si |
| `integrity` | si |
| `pain` | si |
| `pleasure` | si |
| `reward` | si |
| `salt` | no |
| `temp` | no |
| `pos` | no |

## `action`
Segmento di comportamento di classe grossolana `task` (forage, drink, craft, build, trade, teach, explore, rest, fight, care, signal, calm, ...) con durata dur.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `agent` | si |
| `task` | si |
| `dur` | si |
| `target` | no |
| `pos` | no |

## `utterance`
Emissione sul campo (o traccia chimica se mode='trace'). frames e' un riferimento all'array 'frames'; referent e' il contenuto VERO secondo il simulatore.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `id` | si |
| `speaker` | si |
| `listeners` | si |
| `frames` | si |
| `cost` | si |
| `mode` | no |
| `referent` | no |
| `addressed` | no |

## `listen_trial`
Intervento causale sul canale (Lowe et al.): stesso contesto, messaggio fattuale, mescolato, azzerato o sostituito; p_action = distribuzione dell'ascoltatore sul vocabolario d'azioni fisso del manifest.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `context` | si |
| `listener` | si |
| `utterance` | si |
| `condition` | si |
| `p_action` | si |
| `substitute` | no |
| `reward` | no |

## `interaction`
Interazione diadica src -> dst.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `kind` | si |
| `src` | si |
| `dst` | si |
| `amount` | no |
| `ref` | no |

## `task`
Compito del mondo: solo/joint; joint richiede >= min_participants individui.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `id` | si |
| `kind` | si |
| `participants` | si |
| `success` | si |
| `payoff` | si |
| `min_participants` | no |

## `item`
Creazione di un oggetto culturale. parents = oggetti consultati/copiati/editati prima di crearlo (provenienza ESPLICITA, niente inferenza con LLM).

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `id` | si |
| `kind` | si |
| `creator` | si |
| `parents` | si |
| `vec` | no |
| `cell` | no |
| `label` | no |

## `item_use`
Uso di un oggetto. reward_delta = variazione di ricompensa attribuibile all'uso (contro il controfattuale senza oggetto, se il simulatore lo sa calcolare).

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `item` | si |
| `agent` | si |
| `use` | si |
| `reward_delta` | no |

## `item_eval`
Valutazione esterna e fissa della qualita' di un oggetto (agente standard con l'oggetto vs senza). Mai un giudizio di agenti o di LLM.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `item` | si |
| `score` | si |
| `evaluator` | no |

## `law_opportunity`
Occasione in cui una legge nascosta poteva essere sfruttata. p_chance = probabilita' che una politica casuale compia l'azione sfruttatrice. myth_acted: l'agente ha agito secondo il mito falso.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `law` | si |
| `agent` | si |
| `exploited` | si |
| `p_chance` | si |
| `myth_acted` | no |

## `harm`
Esposizione a un danno (dolore). source identifica il tipo di pericolo.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `agent` | si |
| `source` | si |
| `intensity` | si |
| `dur` | si |
| `first_exposure` | si |

## `self_prediction`
Predizione di uno stato/azione propri e valore effettivo. baseline = predittore banale (persistenza) calcolato dal simulatore sugli stessi dati.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `agent` | si |
| `target` | si |
| `horizon` | si |
| `predicted` | si |
| `actual` | si |
| `baseline` | no |

## `activation_snapshot`
Vettore di attivazioni catturato per le sonde NOSTRE (mai reiniettato nel mondo). kind: emanation | mind | speaker. labels = variabili vere del simulatore.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `agent` | si |
| `kind` | si |
| `vec` | si |
| `labels` | si |

## `concept_alignment`
Allineamento delle attivazioni di un agente a una direzione-concetto umana (misura della fuga). control=True per la popolazione di confronto addestrata da zero.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `agent` | si |
| `concept` | si |
| `score` | si |
| `control` | si |
| `layer` | no |

## `run_stop`
Arresto del run (criterio etico/di viabilita'/di budget). Scritto dal runner o dal sim.

| campo | obbligatorio |
| --- | --- |
| `type` | si (comune) |
| `t` | si (comune) |
| `gen` | si (comune) |
| `reason` | si |
| `detail` | no |
