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
