"""Registro delle famiglie di metriche. Importare questo pacchetto le registra tutte."""
from __future__ import annotations

import importlib

from .base import (  # noqa: F401
    DEGENERATE, ERROR, METRICS, OK, SKIPPED, MetricValue, degenerate, metric,
    run_family, run_metrics,
)

_MODULES = ("viability", "language", "culture", "social", "mind")

for _m in _MODULES:
    try:
        importlib.import_module(f"{__name__}.{_m}")
    except ModuleNotFoundError as e:  # il modulo puo' non esistere ancora; altri errori no
        if e.name != f"{__name__}.{_m}":
            raise
