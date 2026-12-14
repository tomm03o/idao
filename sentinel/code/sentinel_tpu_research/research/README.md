# research/: rilevamento per processo (Sentinel)

Report: https://claude.ai/artifact/N6x39PrWcNrRBNy6jgBEpW

- audit_labels.py: audit etichette BETH e tetto teorico
- score_events.py: sorpresa/entropia/varentropia per evento da un checkpoint stpu
- detect.py: statistiche per processo e sessione (Mondrian conformal, e-process + CUSUM, evidenza per campo, prevalenza nella flotta, novita' d'identita' first-seen, ACAT)
- per_host.py: calibrazione per host con burn-in e quantile tracking online
- baseline_iforest.py: Isolation Forest del paper BETH
- prepare_canonical.py: finestre da una cartella canonica qualsiasi
- gym_canon.py, gym_canon_merge.py: episodi sgym (locali + batch 2 real4) -> cartella canonica stpu
- transfer_head.py: testa a pesi non negativi su -log p conformal, addestrata sulla palestra, valutata su BETH/THEIA
- tests/test_research.py: 5 test sulle proprieta' matematiche
Modifiche a stpu: beth.py (extra_val_hosts), train.py (--extra-val-hosts).

## Origine e contesto

Estratto da `vel-specie/sentinel_tpu` (PC di tommaso) il 14 dicembre 2026: solo `research/`, `tests/test_research.py` e le due modifiche a `stpu` (`stpu/data/beth.py`, `stpu/train.py`). Il resto della pipeline stpu (schema, tokenizer, modello) e i checkpoint NON sono qui: vedi `sentinel/DOVE_E_TUTTO.md`. Gli script presuppongono percorsi e pacchetto `stpu` del PC.

Risultato finale del trasferimento (testa addestrata sulla palestra, valutata su THEIA): AUROC 0,856, TPR 40,8%, FPR reale 0,56%. Con il background da server realistico (real4), sugli host rumorosi i falsi allarmi reali salgono al 5,2% con soglia all'1%: serve calibrazione per host. Dettagli in `sentinel/docs/papers/P1-rilevamento.md`.
