# emergence_lab

Harness sperimentale per la specie Vel: contratto di log, run config-driven con seed appaiati, metriche di emergenza con null, confronto tra condizioni, verdetti, gate di fase e arresto etico online.

Il programma sperimentale (ipotesi, controlli, fasi, budget, punti deboli del progetto) è in [`docs/PROGRAMMA_SPERIMENTALE.md`](docs/PROGRAMMA_SPERIMENTALE.md). Lo schema degli eventi, che è il contratto con il simulatore e con la mente, è in [`docs/EVENT_SCHEMA.md`](docs/EVENT_SCHEMA.md) (generato da `src/emergence/schema.py`).

```
pip install -e ".[plots,dev]"
python -m pytest                                   # ~5 minuti, tutti i moduli
emergence all configs/synth_demo.yaml --root runs  # collaudo end-to-end su mondo sintetico
emergence calibrate --seeds 30 --workers 4         # potenza e falsi positivi per metrica
```

## Struttura

| modulo | ruolo |
| --- | --- |
| `schema.py`, `validate.py` | contratto eventi e controllo di coerenza referenziale |
| `runlog.py` | `RunWriter` (sink richiamabile, shard gz + array float32), `RunReader` |
| `config.py`, `runner.py` | YAML → piano condizioni × seed; adapter Python o comando esterno; ripresa; parallelo |
| `ethics.py` | `StopMonitor`: dolore, estinzione, popolazione, budget; arresto pulito |
| `metrics/` | `viability`, `language`, `culture`, `social`, `mind`; tutte con null |
| `probes.py` | sonde lineari con split per agente, baseline e selettività (Hewitt e Liang) |
| `analysis.py`, `report.py`, `plots.py` | contrasti appaiati, Holm/BH, verdetti, gate, report markdown |
| `synth.py`, `calibrate.py` | mondo sintetico con ground truth e calibrazione delle metriche |

## Collegare un simulatore

```yaml
world:
  adapter: "vel.cli:run"            # run(spec: dict, writer) -> dict | None
  # oppure: command: ["python", "-m", "mysim", "--run-dir", "{run_dir}", "--seed", "{seed}"]
  params: {days: 1200, policy: scripted, config: {}}
```

`writer` è un `RunWriter`: `writer(event_dict)` o `writer.emit(type, t, gen, **campi)`; gli array (frame, vettori) con `writer.add_array(nome, righe)`, che ritorna il riferimento da mettere nell'evento. Con `strict_schema: true` (default) un evento non valido ferma il run con l'errore preciso.
