"""Statistica per confronti tra condizioni. L'unita' di replica e' il SEED (l'intera simulazione),
mai l'agente o il timestep. Tutto qui e' deterministico dato `rng`."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy import stats as sps


def as_array(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(list(x), dtype=float)
    return a[np.isfinite(a)]


def permutation_p(obs: float, null: np.ndarray, tail: str = "greater") -> float:
    """p con correzione +1 (Phipson & Smyth): (#null >= obs + 1) / (B + 1)."""
    null = np.asarray(null, dtype=float)
    b = null.size
    if tail == "greater":
        k = int(np.sum(null >= obs))
    elif tail == "less":
        k = int(np.sum(null <= obs))
    elif tail == "two-sided":
        c = null.mean()
        k = int(np.sum(np.abs(null - c) >= abs(obs - c)))
    else:
        raise ValueError(tail)
    return (k + 1) / (b + 1)


def z_vs_null(obs: float, null: np.ndarray) -> float:
    null = np.asarray(null, dtype=float)
    sd = null.std(ddof=1) if null.size > 1 else 0.0
    if sd <= 1e-12:
        return float("nan")
    return float((obs - null.mean()) / sd)


def gini(x: Sequence[float]) -> float:
    a = np.sort(np.asarray(x, dtype=float))
    if a.size == 0 or a.sum() <= 0:
        return 0.0
    n = a.size
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * a) / (n * a.sum())) - (n + 1) / n)


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    """Differenza standardizzata a - b con correzione per piccoli campioni."""
    a, b = as_array(a), as_array(b)
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return float("nan")
    sp2 = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    if sp2 <= 1e-24:
        return float("nan") if a.mean() == b.mean() else math.copysign(float("inf"), a.mean() - b.mean())
    d = (a.mean() - b.mean()) / math.sqrt(sp2)
    j = 1 - 3 / (4 * (na + nb) - 9)
    return float(d * j)


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """P(a>b) - P(a<b), in [-1,1]. Robusto, non parametrico."""
    a, b = as_array(a), as_array(b)
    if a.size == 0 or b.size == 0:
        return float("nan")
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def welch_p(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = as_array(a), as_array(b)
    if a.size < 2 or b.size < 2:
        return float("nan")
    if a.std(ddof=1) == 0 and b.std(ddof=1) == 0:
        return 1.0 if a.mean() == b.mean() else 0.0
    return float(sps.ttest_ind(a, b, equal_var=False).pvalue)


def mannwhitney_p(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = as_array(a), as_array(b)
    if a.size < 2 or b.size < 2:
        return float("nan")
    try:
        return float(sps.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        return 1.0


def paired_p(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 2:
        return float("nan")
    d = a - b
    if np.all(d == 0):
        return 1.0
    try:
        return float(sps.wilcoxon(d).pvalue)
    except ValueError:
        return 1.0


def bootstrap_ci(
    x: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    rng: np.random.Generator | None = None,
    n_boot: int = 4000,
    alpha: float = 0.05,
    method: str = "bca",
) -> tuple[float, float]:
    """Intervallo bootstrap sulla statistica `stat` ricampionando i seed. BCa di default
    (con fallback a percentile se degenere). Con n < 20 e' ottimistico: va dichiarato."""
    x = as_array(x)
    if x.size < 2:
        return (float("nan"), float("nan"))
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = np.array([stat(x[i]) for i in idx])
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    if method == "bca":
        theta = stat(x)
        prop = np.mean(boots < theta)
        if 0 < prop < 1:
            z0 = sps.norm.ppf(prop)
            jack = np.array([stat(np.delete(x, i)) for i in range(x.size)])
            jm = jack.mean()
            num = np.sum((jm - jack) ** 3)
            den = 6.0 * (np.sum((jm - jack) ** 2) ** 1.5)
            acc = num / den if den > 0 else 0.0

            def adj(q: float) -> float:
                zq = sps.norm.ppf(q)
                return float(sps.norm.cdf(z0 + (z0 + zq) / (1 - acc * (z0 + zq))))

            lo_q, hi_q = adj(lo_q), adj(hi_q)
    return (float(np.quantile(boots, lo_q)), float(np.quantile(boots, hi_q)))


def bootstrap_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    rng: np.random.Generator | None = None,
    n_boot: int = 4000,
    alpha: float = 0.05,
    paired: bool = False,
) -> tuple[float, float]:
    """IC percentile della differenza delle medie a-b (ricampiona i seed)."""
    rng = rng or np.random.default_rng(0)
    if paired:
        a_, b_ = np.asarray(a, float), np.asarray(b, float)
        m = np.isfinite(a_) & np.isfinite(b_)
        d = (a_ - b_)[m]
        if d.size < 2:
            return (float("nan"), float("nan"))
        idx = rng.integers(0, d.size, size=(n_boot, d.size))
        boots = d[idx].mean(axis=1)
    else:
        a_, b_ = as_array(a), as_array(b)
        if a_.size < 2 or b_.size < 2:
            return (float("nan"), float("nan"))
        ia = rng.integers(0, a_.size, size=(n_boot, a_.size))
        ib = rng.integers(0, b_.size, size=(n_boot, b_.size))
        boots = a_[ia].mean(axis=1) - b_[ib].mean(axis=1)
    return (float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2)))


def holm(pvals: Sequence[float]) -> np.ndarray:
    """Correzione di Holm-Bonferroni (controllo FWER). NaN restano NaN."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    order = np.argsort(p[ok])
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[ok][i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out


def benjamini_hochberg(pvals: Sequence[float]) -> np.ndarray:
    """q-value BH (controllo FDR)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)[::-1]
    ranks = np.arange(m, 0, -1)
    adj = np.minimum.accumulate(pv[order] * m / ranks)
    q = np.empty(m)
    q[order] = np.minimum(1.0, adj)
    out[ok] = q
    return out


def mann_kendall(y: Sequence[float]) -> tuple[float, float, float]:
    """Test di trend monotono su una serie (tau di Kendall vs indice) e pendenza Theil-Sen.
    Ritorna (tau, p, slope). Usare per seed, poi testare le pendenze tra seed: i punti
    di una serie sono autocorrelati e non vanno mai messi in un unico campione."""
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return (float("nan"), float("nan"), float("nan"))
    x = np.arange(y.size)[ok]
    yy = y[ok]
    if np.all(yy == yy[0]):
        return (0.0, 1.0, 0.0)
    tau, p = sps.kendalltau(x, yy)
    slope = sps.theilslopes(yy, x)[0]
    return (float(tau), float(p), float(slope))


def n_seeds_for_power(effect_d: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Seed per gruppo per un t-test a due campioni (approssimazione normale)."""
    if effect_d <= 0:
        raise ValueError("effect_d deve essere > 0")
    za = sps.norm.ppf(1 - alpha / 2)
    zb = sps.norm.ppf(power)
    return int(math.ceil(2 * ((za + zb) / effect_d) ** 2 + za**2 / 4))
