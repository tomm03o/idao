# Piano di assemblaggio finale (da eseguire a processi conclusi)

Non ancora eseguito: altri thread producono ancora codice, modelli ed esperimenti.

## Struttura target (repo portabile `sentinel/`)

```
sentinel/
  README.md, STATO.md
  core/        <- sentinel-core-f0.zip (Rust + eBPF)
  gym/         <- sgym-rl-gyms.zip
  tpu/         <- vel-specie/sentinel_tpu (stpu: schema, tokenizer, modello, research/)
  research/defense/   <- defense_research/
  traces/      <- sgym_traces (Parquet; README + manifest; grandi: LFS o release)
  models/      <- checkpoint Stage A + manifest (hash, dati, config, metriche)
  docs/papers/ <- P1-P5 + nuovi
  schema/      <- sentinel_event_v1.schema.json (unica copia canonica)
```

## Checklist

- [ ] Raccogliere dal PC dell'utente `sentinel_tpu` (read-only già concesso) e checkpoint.
- [ ] Una sola copia dello schema `sentinel.event.v1`; test che core, gym e tpu la condividano.
- [ ] Per ogni modello: config, seed, dati, metrica, hash in `models/MANIFEST.md`.
- [ ] Per ogni esperimento: comando di riproduzione + file dei risultati + n. di seed.
- [ ] Rieseguire i test: `cargo test` (48), pytest sgym, pytest research (5), validate telemetria (77).
- [ ] Aggiornare STATO.md con numeri finali; marcare cosa è stato rimisurato.
- [x] Repo deciso: `tomm03o/idao`, cartella `sentinel/` (13 dic 2026). File grossi (tracce parquet, checkpoint) fuori da git: vedi DOVE_E_TUTTO.md.
