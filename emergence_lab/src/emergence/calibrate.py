"""Calibrazione delle metriche su mondo sintetico: potenza (effetto piantato) e falsi positivi (null).

Per ogni metrica con p per seed riporta
  * FP  = frazione di seed del mondo NULL con p < alpha (atteso <= ~alpha),
  * TPR = frazione di seed del mondo PIANTATO con p < alpha e segno atteso (potenza per-seed).
Una metrica con FP alto non va usata per dichiarare emergenza; una con TPR basso nel mondo piantato
(effetto massimo, rumore basso) non rileva niente di piu' debole nel mondo vero.

Limiti dichiarati: il mondo sintetico e' piu' pulito di Vel (niente confondenti di luogo, demografia
sovrapposta, deriva); la calibrazione dice cosa NON funziona, non garantisce cosa funzionera'.
"""
from __future__ import annotations

import multiprocessing as mp
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .runlog import RunReader, RunWriter
from .synth import run as synth_run

PLANTED = dict(lang_strength=1.0, listen_dependence=1.0, culture_transmission=1.0, cooperation=1.0,
               specialization=1.0, law_discovery=1.0, privacy=0.6, concept_leak=1.0, self_model=1.0)

# direzione attesa dell'effetto piantato (segno di z/eccesso); le metriche non elencate sono 'greater'
EXPECT_LOWER = {"disc.myth_abandonment", "priv.probe_trend.pain_high"}


def _one(args: tuple[str, int, dict, list[str] | None, dict | None]) -> dict[str, tuple[float | None, float | None, float | None, str]]:
    from .metrics import run_metrics  # registra nei worker

    label, seed, spec, fams, params = args
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "r"
        with RunWriter(d, {"seed": seed}) as w:
            synth_run({"seed": seed, **spec}, w)
        res = run_metrics(RunReader(d), fams, params, seed=seed)
    return {k: (v.value, v.p, v.z if v.z is not None else v.excess, v.status) for k, v in res.items()}


def calibrate(
    n_seeds: int = 20, families: list[str] | None = None, params: Mapping[str, Mapping[str, Any]] | None = None,
    alpha: float = 0.05, workers: int = 1, base_seed: int = 1000, extra_spec: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Ritorna {metrica: {fp, tpr, n_null, n_planted, status_null, status_planted, mean_null, mean_planted}}."""
    jobs = []
    for label, spec in (("null", dict(extra_spec or {})), ("planted", {**PLANTED, **dict(extra_spec or {})})):
        for i in range(n_seeds):
            jobs.append((label, base_seed + i, spec, families, dict(params) if params else None))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            outs = list(ex.map(_one, jobs))
    else:
        outs = [_one(j) for j in jobs]
    agg: dict[str, dict[str, list]] = defaultdict(lambda: {"null": [], "planted": []})
    for (label, *_), o in zip(jobs, outs):
        for k, rec in o.items():
            agg[k][label].append(rec)
    table: dict[str, dict[str, Any]] = {}
    for k, d in sorted(agg.items()):
        row: dict[str, Any] = {}
        for label in ("null", "planted"):
            recs = d[label]
            ok = [r for r in recs if r[3] == "ok" and r[0] is not None]
            row[f"n_{label}"] = len(ok)
            row[f"status_{label}"] = sorted({r[3] for r in recs})
            row[f"mean_{label}"] = float(np.mean([r[0] for r in ok])) if ok else None
            withp = [r for r in ok if r[1] is not None]
            row[f"n_p_{label}"] = len(withp)
            if withp:
                sgn = -1.0 if k in EXPECT_LOWER else 1.0
                hit = [(r[1] < alpha) and (r[2] is None or np.sign(r[2]) == sgn or r[2] == 0) for r in withp]
                row["fp" if label == "null" else "tpr"] = float(np.mean(hit))
            else:
                row["fp" if label == "null" else "tpr"] = None
        table[k] = row
    return table


def to_markdown(table: Mapping[str, Mapping[str, Any]], n_seeds: int, alpha: float = 0.05) -> str:
    fmt = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
    rows = ["| metrica | FP (null) | TPR (piantato) | n null/pian. | media null | media pian. | note |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, r in table.items():
        note = []
        if r["fp"] is not None and r["fp"] > 0.15:
            note.append("FP ALTO")
        if r["tpr"] is not None and r["tpr"] < 0.5:
            note.append("potenza bassa")
        if r["fp"] is None and r["tpr"] is None:
            note.append("senza null per seed")
        st = set(r["status_null"]) | set(r["status_planted"])
        if st - {"ok"}:
            note.append("stati: " + "/".join(sorted(st - {"ok"})))
        mn = lambda x: "—" if x is None else f"{x:.3g}"  # noqa: E731
        rows.append(f"| `{k}` | {fmt(r['fp'])} | {fmt(r['tpr'])} | {r['n_null']}/{r['n_planted']} | "
                    f"{mn(r['mean_null'])} | {mn(r['mean_planted'])} | {', '.join(note)} |")
    head = (f"Calibrazione su mondo sintetico: {n_seeds} seed per braccio, alpha={alpha}. "
            f"FP atteso <= ~{alpha}; TPR = potenza per singolo seed con effetto massimo piantato.\n\n")
    return head + "\n".join(rows) + "\n"
