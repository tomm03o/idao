"""Bayesian calibration of tissue parameters from bench indentation data.

Forward model
-------------
For the decoupled Demiray material with a fixed Poisson ratio the strain
energy is proportional to mu (kappa/mu fixed), so the punch force scales
exactly with the small-strain modulus:

    F(delta; E0, b) = E0 * phi(delta / a, b) * a^2      (geometry fixed)

phi is tabulated once by the FEM (``scripts/indentation_study.py``) on a grid
of b and interpolated (cubic in delta/a, linear in log(1 + b)).  Calibration
is then cheap enough for MCMC.

Statistical model
-----------------
    log F_obs = log F(delta; E0, b) + eps,   eps ~ N(0, sigma^2)
(multiplicative error: load-cell error and specimen variability scale with
force).  Priors: log E0 ~ N(log E_prior, s_E^2), b ~ U(0, b_max),
log sigma ~ U(log 0.01, log 0.5).  Posterior sampled with the adaptive
Metropolis algorithm of Haario, Saksman & Tamminen (2001).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass
class IndentationSurrogate:
    bs: np.ndarray  # (nb,)
    depth_over_a: np.ndarray  # (nd,) common grid
    phi: np.ndarray  # (nb, nd) force / (E0 a^2)
    radius: float

    @classmethod
    def from_study(cls, study: dict, n_grid: int = 40) -> "IndentationSurrogate":
        res = [r for r in study["results"] if r["status"] == "ok" and r["curve"]]
        if len(res) < 2:
            raise ValueError("need at least two converged b values")
        E0 = study["E0"]
        a = study["setup"]["radius"]
        dmax = min(max(c["depth_over_radius"] for c in r["curve"]) for r in res)
        grid = np.linspace(0.0, dmax, n_grid)
        bs, phis = [], []
        for r in sorted(res, key=lambda r: r["b"]):
            d = np.array([0.0] + [c["depth_over_radius"] for c in r["curve"]])
            f = np.array([0.0] + [c["force_n"] for c in r["curve"]]) / (E0 * a * a)
            phis.append(CubicSpline(d, f)(grid))
            bs.append(r["b"])
        return cls(np.asarray(bs), grid, np.asarray(phis), a)

    def force(self, depth: np.ndarray, E0: float, b: float) -> np.ndarray:
        x = np.asarray(depth) / self.radius
        if np.any(x > self.depth_over_a[-1] + 1e-12):
            raise ValueError("depth outside the tabulated range")
        lb = np.log1p(self.bs)
        t = np.log1p(np.clip(b, self.bs[0], self.bs[-1]))
        j = int(np.clip(np.searchsorted(lb, t) - 1, 0, len(lb) - 2))
        w = (t - lb[j]) / (lb[j + 1] - lb[j])
        row = (1 - w) * self.phi[j] + w * self.phi[j + 1]
        return E0 * self.radius**2 * np.interp(x, self.depth_over_a, row)


@dataclass
class CalibrationResult:
    samples: np.ndarray  # (n, 3): E0, b, sigma
    acceptance: float
    names: tuple[str, ...] = ("E0_pa", "b", "sigma_log")

    def summary(self) -> dict:
        out = {}
        for i, n in enumerate(self.names):
            s = self.samples[:, i]
            out[n] = {"median": float(np.median(s)), "q05": float(np.quantile(s, 0.05)), "q95": float(np.quantile(s, 0.95))}
        out["corr_E0_b"] = float(np.corrcoef(np.log(self.samples[:, 0]), self.samples[:, 1])[0, 1])
        out["acceptance"] = self.acceptance
        return out


def calibrate(
    surrogate: IndentationSurrogate,
    depth: np.ndarray,
    force: np.ndarray,
    E_prior: float = 5e3,
    E_prior_log_sd: float = 1.5,
    b_max: float | None = None,
    n_samples: int = 20000,
    burn: int = 5000,
    rng: np.random.Generator | None = None,
) -> CalibrationResult:
    rng = rng or np.random.default_rng(0)
    depth = np.asarray(depth, float)
    logF = np.log(np.asarray(force, float))
    b_hi = float(surrogate.bs[-1] if b_max is None else min(b_max, surrogate.bs[-1]))
    b_lo = float(surrogate.bs[0])

    def log_post(th: np.ndarray) -> float:
        lE, b, ls = th
        if not (b_lo <= b <= b_hi) or not (np.log(0.01) <= ls <= np.log(0.5)):
            return -np.inf
        pred = surrogate.force(depth, np.exp(lE), b)
        if np.any(pred <= 0):
            return -np.inf
        s = np.exp(ls)
        r = logF - np.log(pred)
        ll = -0.5 * np.sum(r * r) / s**2 - len(r) * ls
        lp = -0.5 * ((lE - np.log(E_prior)) / E_prior_log_sd) ** 2
        return float(ll + lp)

    # start at the best point of a coarse grid
    best, best_lp = None, -np.inf
    for lE in np.log(E_prior) + np.linspace(-3, 3, 25):
        for b in np.linspace(b_lo, b_hi, 21):
            th = np.array([lE, b, np.log(0.05)])
            lp = log_post(th)
            if lp > best_lp:
                best, best_lp = th, lp
    assert best is not None
    d = 3
    x, lp = best.copy(), best_lp
    cov = np.diag([0.05, 0.05 * (b_hi - b_lo + 1e-9), 0.1]) ** 2
    sd = 2.38**2 / d
    chain = np.empty((n_samples + burn, d))
    accepted = 0
    mean = x.copy()
    C = cov.copy()
    for t in range(n_samples + burn):
        prop_cov = C * sd + 1e-10 * np.eye(d) if t > 500 else cov
        y = rng.multivariate_normal(x, prop_cov)
        lpy = log_post(y)
        if np.log(rng.uniform()) < lpy - lp:
            x, lp = y, lpy
            if t >= burn:
                accepted += 1
        chain[t] = x
        # recursive mean/covariance (Haario et al. 2001)
        n = t + 1
        delta = x - mean
        mean = mean + delta / (n + 1)
        C = C + (np.outer(delta, x - mean) - C) / (n + 1)
    post = chain[burn:]
    samples = np.column_stack([np.exp(post[:, 0]), post[:, 1], np.exp(post[:, 2])])
    return CalibrationResult(samples=samples, acceptance=accepted / n_samples)
