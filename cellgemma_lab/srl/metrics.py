"""Evaluation metrics for perturbation-response prediction (all computed on RAW log2 fold changes).

Per test perturbation p with truth y (LFC over G genes), standard errors s and prediction yhat:
  pearson_delta        corr(yhat, y) over all genes                          (model-card / GEARS 'Pearson delta')
  pearson_delta_de20   corr over the 20 genes with largest |y/s|              (GEARS top-20 DE)
  specific_all         corr(yhat - m, y - m), m = mean training response    (systema-style: removes the generic
  specific_de200       same on the 200 strongest DE genes                     response that the mean baseline gets free)
  direction_de20       sign agreement on the top-20 DE genes
  wr2                  1 - sum w (yhat - y)^2 / sum w (y - ybar)^2, w = 1/s^2   (noise-aware R^2)
  retrieval_rank       rank of p's own truth among all test truths by corr(yhat, truth) / n_test
                       (0 = perfect discrimination; a method that predicts the same profile for every
                       perturbation, e.g. the mean, sits at ~0.5)
"""
from __future__ import annotations

import numpy as np


def _corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def evaluate(pred: np.ndarray, truth: np.ndarray, se: np.ndarray, train_mean: np.ndarray) -> dict:
    P = pred.shape[0]
    truth = np.nan_to_num(truth)
    se = np.where(np.isfinite(se) & (se > 0), se, np.inf)
    z = np.abs(truth / se)
    out = {k: [] for k in ("pearson_delta", "pearson_delta_de20", "specific_all", "specific_de200", "direction_de20", "wr2")}
    for k in range(P):
        y, yh, s = truth[k], pred[k], se[k]
        de20 = np.argsort(-z[k])[:20]
        de200 = np.argsort(-z[k])[:200]
        out["pearson_delta"].append(_corr(yh, y))
        out["pearson_delta_de20"].append(_corr(yh[de20], y[de20]))
        out["specific_all"].append(_corr(yh - train_mean, y - train_mean))
        out["specific_de200"].append(_corr(yh[de200] - train_mean[de200], y[de200] - train_mean[de200]))
        out["direction_de20"].append(float((np.sign(yh[de20]) == np.sign(y[de20])).mean()))
        w = 1.0 / (s * s)
        w[~np.isfinite(w)] = 0
        num = (w * (yh - y) ** 2).sum()
        den = (w * (y - (w * y).sum() / max(w.sum(), 1e-12)) ** 2).sum()
        out["wr2"].append(float(1 - num / den) if den > 0 else 0.0)
    res = {k: float(np.mean(v)) for k, v in out.items()}
    # perturbation discrimination
    pc = pred - pred.mean(1, keepdims=True)
    tc = truth - truth.mean(1, keepdims=True)
    pc /= np.linalg.norm(pc, axis=1, keepdims=True) + 1e-12
    tc /= np.linalg.norm(tc, axis=1, keepdims=True) + 1e-12
    S = pc @ tc.T
    ranks = [(S[k] > S[k, k]).sum() / max(P - 1, 1) for k in range(P)]
    res["retrieval_rank"] = float(np.mean(ranks))
    res["n"] = int(P)
    return res
