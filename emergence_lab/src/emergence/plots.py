"""Grafici delle serie per generazione: media tra seed con banda IC95 per condizione (richiede matplotlib)."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .analysis import ResultTable  # noqa: E402
from .config import Experiment  # noqa: E402

PALETTE = ["#2F6DB5", "#D4552B", "#3A9E6F", "#8A5BB8", "#C69A1E", "#5F6B7A"]


def plot_series(exp: Experiment, table: ResultTable, out_dir: Path, max_plots: int = 40) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    metrics = sorted({m for c in table.series.values() for m in c})[:max_plots]
    for m in metrics:
        fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=140)
        drew = False
        for k, c in enumerate(table.conditions):
            seeds = [s for s in table.series.get(c, {}).get(m, []) if s]
            if not seeds:
                continue
            gens = sorted({g for s in seeds for g in s})
            mat = np.full((len(seeds), len(gens)), np.nan)
            for i, s in enumerate(seeds):
                for j, g in enumerate(gens):
                    if g in s:
                        mat[i, j] = s[g]
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mean = np.nanmean(mat, axis=0)
            col = PALETTE[k % len(PALETTE)]
            ax.plot(gens, mean, color=col, lw=2, label=f"{c} (n={len(seeds)})")
            if len(seeds) >= 3:
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    se = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(mat), axis=0).clip(1))
                ax.fill_between(gens, mean - 1.96 * se, mean + 1.96 * se, color=col, alpha=0.18, lw=0)
            drew = True
        if not drew:
            plt.close(fig)
            continue
        ax.set_xlabel("generazione")
        ax.set_title(m, fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = out_dir / (m.replace("/", "_") + ".png")
        fig.savefig(p)
        plt.close(fig)
        written.append(p)
    return written
