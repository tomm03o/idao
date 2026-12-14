"""Metriche di valutazione senza dipendenze esterne oltre numpy."""
from __future__ import annotations

import numpy as np


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """AUROC per ranghi (Mann-Whitney) con ranghi medi sui pari merito. None se manca una classe."""
    s = np.asarray(scores, np.float64)
    y = np.asarray(labels).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), np.float64)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    y = np.asarray(labels).astype(bool)
    if y.sum() == 0:
        return None
    order = np.argsort(-np.asarray(scores, np.float64), kind="mergesort")
    yy = y[order]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / yy.sum())


def tpr_at_fpr(scores: np.ndarray, labels: np.ndarray, fpr: float) -> float | None:
    """Recall alla soglia che dà al più ``fpr`` di falsi positivi sui negativi."""
    y = np.asarray(labels).astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    neg = np.sort(np.asarray(scores, np.float64)[~y])
    k = int(np.floor(fpr * len(neg)))
    thr = neg[len(neg) - 1 - k] if k < len(neg) else -np.inf
    return float((np.asarray(scores)[y] > thr).mean())
