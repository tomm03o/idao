"""Morris elementary-effects screening (Morris 1991; Campolongo et al. 2007 mu*).

For expensive simulators (one retraction episode is ~10 s) variance-based
Sobol indices need N(k+2) runs with N in the hundreds; Morris screening
ranks k factors with r(k+1) runs (r ~ 10-20), which is what we can afford
for deciding *which assumption to measure first*.

Design: r random one-at-a-time trajectories on a p-level grid in [0,1]^k
with step Delta = p / (2 (p - 1)).  For factor i,
    EE_i = (y(x + Delta e_i) - y(x)) / Delta
and the statistics are mu*_i = mean |EE_i| (importance), sigma_i = std EE_i
(nonlinearity / interactions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MorrisDesign:
    X: np.ndarray  # (r*(k+1), k) points in [0,1]^k
    changed: np.ndarray  # (r*k,) factor index changed at each step
    delta: float
    r: int
    k: int


def morris_design(k: int, r: int, p: int = 4, rng: np.random.Generator | None = None) -> MorrisDesign:
    if p < 2 or p % 2:
        raise ValueError("p must be an even integer >= 2")
    rng = rng or np.random.default_rng()
    delta = p / (2.0 * (p - 1))
    levels = np.arange(p) / (p - 1)
    base_levels = levels[levels <= 1.0 - delta + 1e-12]
    pts, changed = [], []
    for _ in range(r):
        x = rng.choice(base_levels, size=k)
        signs = rng.choice([-1.0, 1.0], size=k)
        # start from the point where the move direction is admissible
        x = np.where(signs > 0, x, x + delta)
        order = rng.permutation(k)
        traj = [x.copy()]
        for i in order:
            x = x.copy()
            x[i] = x[i] + signs[i] * delta
            traj.append(x)
            changed.append(i)
        pts += traj
    X = np.clip(np.asarray(pts), 0.0, 1.0)
    return MorrisDesign(X=X, changed=np.asarray(changed), delta=delta, r=r, k=k)


@dataclass(frozen=True)
class MorrisResult:
    mu_star: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    mu_star_ci: np.ndarray  # bootstrap 95 % half-width


def morris_analyse(design: MorrisDesign, y: np.ndarray, n_boot: int = 1000, rng: np.random.Generator | None = None) -> MorrisResult:
    y = np.asarray(y, dtype=float)
    k, r = design.k, design.r
    ee = np.full((r, k), np.nan)
    for t in range(r):
        base = t * (k + 1)
        for s in range(k):
            i = design.changed[t * k + s]
            x0, x1 = design.X[base + s], design.X[base + s + 1]
            step = x1[i] - x0[i]
            ee[t, i] = (y[base + s + 1] - y[base + s]) / step
    mu_star = np.nanmean(np.abs(ee), axis=0)
    mu = np.nanmean(ee, axis=0)
    sigma = np.nanstd(ee, axis=0, ddof=1) if r > 1 else np.zeros(k)
    rng = rng or np.random.default_rng(0)
    boots = np.empty((n_boot, k))
    for b in range(n_boot):
        idx = rng.integers(0, r, r)
        boots[b] = np.nanmean(np.abs(ee[idx]), axis=0)
    ci = 0.5 * (np.percentile(boots, 97.5, axis=0) - np.percentile(boots, 2.5, axis=0))
    return MorrisResult(mu_star=mu_star, mu=mu, sigma=sigma, mu_star_ci=ci)
