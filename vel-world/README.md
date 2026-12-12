# vel-world: mondo e corpi dei Vel (fase 0)

Simulatore deterministico del mondo descritto in "Specie: habitat progettato per l'emergenza".
Un solo `seed` determina terreno, chimica nascosta, clima e fondatori; stesso seed = stesso mondo
tra condizioni (disegno appaiato per le ablazioni).

## Cosa contiene
| Modulo | Funzione |
| --- | --- |
| `config.py` | Tutte le costanti del mondo (valori iniziali del documento), override con chiavi puntate |
| `terrain.py` | Griglia 256x256: quota, mare, fiumi (flusso D8), stagni, roccia, grotte, sale, anomalie magnetiche, 8 sostanze |
| `sky.py` | Giorno 64 tick, stagione 30 giorni, anno 4 stagioni, due lune (17 e 29 giorni), maree: massimo assoluto ogni 493 giorni |
| `climate.py` | Temperatura per cella (stagione, giorno, quota, acqua, meteo AR(1)), siccita' con ciclo nascosto di 3,7 anni |
| `chemistry.py` | 8 sostanze + 40 reazioni nascoste su 3 livelli, condizioni di temperatura/umidita'/pressione/fuoco/catalizzatore, corpus popolare con 50% delle reazioni e 20% di miti |
| `genome.py` | 32 geni -> fenotipo (corpo, sensi, bande del campo, emanazione, pesi dolore/piacere) |
| `ecology.py` | Piante coltivabili, alghe, erbivori piccoli/grandi, predatori, carcasse, parassita dell'acqua stagnante |
| `world.py` | `VelWorld`: corpi, omeostasi, dolore/piacere, 16 intenti, riproduzione con larve, morti, osservazioni, ground truth |
| `api.py` | Specchio del contratto mondo-mente (`velmind.schema`) + `TerrainMedium` concreto |
| `policy.py` | Baseline: `ScriptedPolicy` (solo da osservazioni) e `RandomPolicy` |
| `runlog.py`, `cli.py` | Eventi JSONL (schema eventi 1.0) e entry point |

## Contratto con la mente (velmind)
`VelWorld` espone: `action_space()`, `concepts()`, `agent_states()`, `observe()`, `terrain_medium()`,
`step(outputs, thinking_cost)`, `ground_truth()`. I percetti usano solo id opachi (`terrain/water`,
`resource/plant`, `entity/predator`...). `bearing` e' relativo all'orientamento del corpo (0 = avanti, antiorario positivo);
il parametro `dir` di `intent/move` e' in passi di 45 gradi antiorari dal fronte. Un parametro `target` e' l'indice nella lista
`percepts` dell'osservazione corrente.
Nota: il metodo si chiama `terrain_medium()` (il nome `terrain` e' l'array del terreno); un adattatore di una riga
espone `terrain()` se il protocollo lo richiede.

Il canale di campo (propagazione, ritardo, rumore) e' di velmind: il mondo fornisce posizioni, sensibilita' di banda,
`emanation_eps` e assorbimento del mezzo per banda. Il mondo sottrae `thinking_cost` all'energia metabolica. Le tracce
chimiche (`MindOutput.trace`) sono scritte e decadono nel mondo; leggerle e' `world.trace_frame[y, x]`.

## Esecuzione
```
pip install -e .[dev]
python -m vel.cli --run-dir runs/a --seed 0 --days 120 --policy scripted
python -m vel.cli --run-dir runs/b --seed 0 --days 120 --policy random --set ecology.predator_init=0
pytest
```
Entry point per l'harness: `vel.cli:run(spec, writer)` con `spec = {"seed", "days", "policy", "config": {chiave.puntata: valore}}`.

## Asimmetria informativa (perche' parlare puo' convenire)
Senza di essa ogni Vel sente da se' cibo e predatori e la parola e' puro costo. Tre meccaniche, tutte in `config.info`
(piu' due flag), ciascuna con interruttore di ablazione e deterministica per seed (i depositi usano un flusso casuale dedicato:
stesso seed = stessi depositi anche se si spegne il resto):

| Meccanica | Cosa fa | Interruttore |
| --- | --- | --- |
| Depositi nascosti | ~1,2 ogni 10.000 celle (8 su 256x256), vita 3 giorni, 6 unita' di cibo (2,5x velocita' e 2x efficienza della pianta) o 1,5 di sale. Percepiti (`resource/cache_food`, `resource/cache_salt`) solo da chi ha il gene `range_chem` sopra 0,5, a un raggio 2-16 che cresce col gene; gli altri solo se ci stanno sopra | `info.caches_enabled` |
| Sentinelle | I predatori si vedono da 5-16 celle solo con il gene `range_light` sopra 0,5; sotto soglia solo da 2,5 celle (un predatore copre quella distanza in meno tempo di quanto un Vel fugga) | `info.sentinel_enabled` |
| Accerchiamento | Una grande preda richiede >=2 cacciatori con `intent/hunt` nello stesso tick, su celle DIVERSE entro `info.hunt_reach` (2). Due nella stessa cella falliscono. I grandi erbivori non fuggono piu' dai Vel | `info.hunt_mode = "colocated"` (vecchia regola), `ecology.large_herbivore_flees_vel` |

`ground_truth().per_agent[id]` aggiunge `referent_sensed` (l'individuo percepisce da se' il proprio referente: parlarne non gli serve),
`cache_radius`, `sentinel_radius`; `facts` elenca i depositi (`cache/<id> at cell/y,x`). `referent` ora include `resource/cache_food|salt`
e il predatore anche oltre 12 celle se e' entro il raggio massimo.

Verifica di sostenibilita' con le meccaniche accese (oracolo, 450 giorni, seed 1/2/4): 12/27/14 vivi a 361 giorni contro 24/n.d./10 con tutto spento: nessuna regressione sistematica (la varianza tra seed domina; l'oracolo non usa depositi, sentinelle ne' accerchiamento).

Cura: `intent/feed` funziona solo verso una LARVA propria o di parenti (genitore, figlio, fratello); altrimenti `success=False`, `detail.not_kin`/`not_larva`.
Il padre e' ora tracciato (`birth.parents = [madre, padre]`) e i percetti `entity/vel` portano `attrs.kin`. Ablazione: `species.care_kin_only = False`.

## Stato e limiti noti (misurati, seed 3)
Nota: un "anno del mondo" sono 4 stagioni x 30 giorni = 120 giorni (7680 tick); 10 anni = 1200 giorni.

| Baseline | Risultato |
| --- | --- |
| `OraclePolicy` (conosce cibo, sale, acqua sicura, partner; stessi intenti e fisica) | **1289 giorni (10,7 anni): popolazione 24 -> 115, 11 generazioni, predatori 7-16, erbivori 250-470.** Morti: vecchiaia 169, freddo 67, fame 69, predatori 5. Il mondo e' sopravvivibile. |
| `ScriptedPolicy` (solo sensi, nessuna memoria) | Si estingue in circa 2,5 anni: non costruisce rifugi, non coltiva, non ritrova il sale. E' il controllo cieco, non un test di sopravvivibilita'. |

L'oracolo NON e' un controllo per le metriche di emergenza: legge le mappe vere. Serve solo a provare che il mondo non e' rotto.

Calibrazioni fatte per ottenere cio' (tutte in `config.py`, ablabili): termoregolazione parziale (il corpo compensa meta' dello scarto ambientale, l'acqua raffredda), infezione del parassita ridotta,
bite/efficienza degli erbivori, necrofagia dei predatori, immigrazione di predatori dalla terraferma quando scendono sotto 12 (`ecology.predator_immigration_n = 0` per un'isola chiusa).
Senza immigrazione i predatori si estinguono dopo il primo picco degli erbivori.

Aperto:
- `ground_truth()`: fatti chimici, variabili globali (maree, siccita', parassita) e per agente il `referent` (concetto vero piu' saliente entro 12 celle). `item_eval`, `law_opportunity`, `item_use`, `listen_trial` non sono emessi.
- Il costo di pensare e' sottratto cosi' come arriva da velmind; non e' ancora tarato rispetto al metabolismo.
- Throughput: ~0,8 s per giorno del mondo con ~100 Vel, ~400 erbivori, ~12 predatori (CPU singola, decisioni ogni 4 tick).
- Mondi piccoli (`terrain.size < 256`) richiedono di scalare a mano le popolazioni animali: vedi `small()` in `tests/test_world.py`.
