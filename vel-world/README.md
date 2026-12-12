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

## Stato e limiti noti (misurati, seed 3, 1200 giorni = 3,3 anni)
- La popolazione fondatrice scriptata **si estingue in circa 2,5 anni** (24 -> 56 nati in totale, poi calo). Cause di morte a 265 giorni:
  vecchiaia 20, freddo 14, fame 10, sale 5, predatori 5. E' il comportamento atteso di una baseline che non costruisce rifugi,
  non coltiva e non scopre la chimica: il criterio "10 anni di vite coerenti" della fase 0 NON e' ancora soddisfatto da agenti scriptati.
  Prossimo passo: una baseline "oracolo" che usa le leggi vere (rifugi, semina, fuoco) per dimostrare che il mondo e' sopravvivibile,
  distinta dalla baseline cieca usata come controllo nelle metriche.
- Ecologia animale: gli erbivori oscillano con le stagioni (200-1500), i predatori **si estinguono dopo il primo picco** (cap 100 poi crollo). Da tarare.
- `ground_truth()` espone fatti chimici e variabili globali (maree, siccita', parassita); `item_eval`, `law_opportunity`, `utterance` con referent non ancora emessi.
- Throughput: circa 0,11 s per giorno del mondo con 24-40 Vel, ~1000 erbivori, 100 predatori (CPU singola, 256x256).
- Salt: i fondatori partono a meno di 14 celle da un giacimento; la baseline cieca non lo ritrova e il sale ne limita la riproduzione.
