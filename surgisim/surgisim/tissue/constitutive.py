"""Constitutive models for soft tissue.

All models are written for the *incompressible uniaxial* case, which is the
loading state of the bench tests we can actually run on phantoms / ex vivo
tissue (tension or unconfined compression of a strip or cylinder).  The
quantity returned by ``nominal_stress`` is the first Piola-Kirchhoff stress
P = F / A0 (force over undeformed cross-section), in Pa, as a function of the
stretch ratio lambda = L / L0.

Why these models
----------------
* Soft tissue is strongly strain-stiffening: the literature reports moduli for
  the *same organ* that differ by more than an order of magnitude depending on
  the strain level at which they were measured (elastography works at
  micro-strain, indentation at tens of percent).  A single Young's modulus is
  therefore not a tissue property, it is a property of (tissue, strain level).
  Ogden and Fung-exponential laws capture that stiffening with few parameters.
* Tissue is viscoelastic.  Quasi-linear viscoelasticity (QLV, Fung) with a
  Prony series is the standard first model and has an exact recursive update,
  so it is cheap enough to run inside an RL step.
* The physics engine (MuJoCo flex) is linear-elastic.  ``secant_modulus``
  bridges the two: it returns the linear modulus that reproduces the nonlinear
  law's stress at the strain the task actually operates at.  That error is
  explicit and testable rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares


# --------------------------------------------------------------------------- #
# Hyperelastic laws
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NeoHookean:
    """Incompressible neo-Hookean solid.  W = mu/2 (I1 - 3)."""

    mu: float  # initial shear modulus [Pa]

    def __post_init__(self) -> None:
        if not self.mu > 0:
            raise ValueError("neo-Hookean shear modulus must be positive")

    def nominal_stress(self, stretch: np.ndarray | float) -> np.ndarray:
        lam = np.asarray(stretch, dtype=float)
        _check_stretch(lam)
        return self.mu * (lam - lam ** -2)

    @property
    def initial_shear_modulus(self) -> float:
        return self.mu

    @property
    def initial_youngs_modulus(self) -> float:
        return 3.0 * self.mu


@dataclass(frozen=True)
class Ogden:
    """Incompressible N-term Ogden solid.

    Strain energy convention:
        W = sum_i (mu_i / alpha_i) (l1^a_i + l2^a_i + l3^a_i - 3)
    which gives an initial shear modulus mu0 = 1/2 sum_i mu_i alpha_i and the
    uniaxial nominal stress
        P(l) = sum_i mu_i (l^(a_i - 1) - l^(-a_i/2 - 1)).
    Material stability (Drucker / positive definiteness at the reference
    state) requires mu_i * alpha_i > 0 for every term.
    """

    mu: tuple[float, ...]
    alpha: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.mu) != len(self.alpha) or len(self.mu) == 0:
            raise ValueError("Ogden mu and alpha must be non-empty and the same length")
        for m, a in zip(self.mu, self.alpha):
            if a == 0 or m * a <= 0:
                raise ValueError(f"unstable Ogden term mu={m}, alpha={a}: need mu*alpha > 0")

    def nominal_stress(self, stretch: np.ndarray | float) -> np.ndarray:
        lam = np.asarray(stretch, dtype=float)
        _check_stretch(lam)
        out = np.zeros_like(lam)
        for m, a in zip(self.mu, self.alpha):
            out = out + m * (lam ** (a - 1.0) - lam ** (-a / 2.0 - 1.0))
        return out

    @property
    def initial_shear_modulus(self) -> float:
        return 0.5 * float(sum(m * a for m, a in zip(self.mu, self.alpha)))

    @property
    def initial_youngs_modulus(self) -> float:
        return 3.0 * self.initial_shear_modulus

    @classmethod
    def from_initial_modulus(cls, youngs_modulus: float, alpha: float) -> "Ogden":
        """One-term Ogden with a prescribed small-strain Young's modulus.

        Useful when a diagnostic (e.g. transient elastography) gives the
        small-strain modulus and the nonlinearity ``alpha`` has to be drawn
        from a population prior.
        """
        if youngs_modulus <= 0:
            raise ValueError("Young's modulus must be positive")
        mu0 = youngs_modulus / 3.0
        return cls(mu=(2.0 * mu0 / alpha,), alpha=(alpha,))


@dataclass(frozen=True)
class FungExponential:
    """1-D exponential law  sigma = a (exp(b * eps) - 1),  eps = lambda - 1.

    Used by several organ-indentation studies (e.g. Carter et al. 2001) to fit
    the concave-up stress-strain response.  Small-strain modulus E0 = a * b.
    Valid in tension and compression for |eps| below ~0.3 (beyond that the
    exponential grows without the lateral-contraction physics).
    """

    a: float  # [Pa]
    b: float  # [-]

    def __post_init__(self) -> None:
        if self.a <= 0 or self.b <= 0:
            raise ValueError("Fung exponential parameters must be positive")

    def nominal_stress(self, stretch: np.ndarray | float) -> np.ndarray:
        lam = np.asarray(stretch, dtype=float)
        _check_stretch(lam)
        return self.a * (np.exp(self.b * (lam - 1.0)) - 1.0)

    @property
    def initial_youngs_modulus(self) -> float:
        return self.a * self.b

    @property
    def initial_shear_modulus(self) -> float:
        return self.initial_youngs_modulus / 3.0


HyperelasticLaw = NeoHookean | Ogden | FungExponential


def tangent_modulus(law: HyperelasticLaw, stretch: float, h: float = 1e-6) -> float:
    """dP/dlambda at ``stretch`` (central difference, Pa)."""
    lo, hi = stretch - h, stretch + h
    return float((law.nominal_stress(hi) - law.nominal_stress(lo)) / (2.0 * h))


def secant_modulus(law: HyperelasticLaw, strain: float) -> float:
    """Linear modulus that reproduces ``law`` at engineering strain ``strain``.

    E_sec = P(1 + strain) / strain.  As strain -> 0 this tends to the initial
    Young's modulus.  This is what a linear-elastic simulator should be given
    when the task operates around ``strain``.
    """
    if abs(strain) < 1e-9:
        return float(law.initial_youngs_modulus)
    return float(law.nominal_stress(1.0 + strain) / strain)


def _check_stretch(lam: np.ndarray) -> None:
    if np.any(lam <= 0):
        raise ValueError("stretch must be strictly positive")


# --------------------------------------------------------------------------- #
# Quasi-linear viscoelasticity
# --------------------------------------------------------------------------- #


@dataclass
class PronyQLV:
    """Fung quasi-linear viscoelasticity with a Prony-series relaxation.

    sigma(t) = integral_0^t G(t - s) d sigma_e(s)/ds ds
    G(t)     = g_inf + sum_i g_i exp(-t / tau_i),   g_inf + sum g_i = 1

    ``step`` uses the exact recursive update for a piecewise-linear elastic
    stress history, so the cost is O(n_terms) per step regardless of the
    length of the history.
    """

    law: HyperelasticLaw
    g: tuple[float, ...]
    tau: tuple[float, ...]
    _h: np.ndarray = field(init=False, repr=False)
    _sigma_e_prev: float = field(init=False, default=0.0, repr=False)

    def __post_init__(self) -> None:
        if len(self.g) != len(self.tau):
            raise ValueError("g and tau must have the same length")
        if any(t <= 0 for t in self.tau):
            raise ValueError("relaxation times must be positive")
        if any(gi < 0 for gi in self.g) or sum(self.g) >= 1.0:
            raise ValueError("need g_i >= 0 and sum(g_i) < 1 (g_inf > 0)")
        self._h = np.zeros(len(self.g))

    @property
    def g_inf(self) -> float:
        return 1.0 - float(sum(self.g))

    def reset(self) -> None:
        self._h[:] = 0.0
        self._sigma_e_prev = 0.0

    def step(self, stretch: float, dt: float) -> float:
        if dt <= 0:
            raise ValueError("dt must be positive")
        sigma_e = float(self.law.nominal_stress(stretch))
        d_sigma = sigma_e - self._sigma_e_prev
        g = np.asarray(self.g)
        tau = np.asarray(self.tau)
        x = dt / tau
        decay = np.exp(-x)
        # (1 - e^-x)/x, numerically safe for small x
        gain = np.where(x > 1e-8, -np.expm1(-x) / np.maximum(x, 1e-300), 1.0 - x / 2.0)
        self._h = decay * self._h + g * gain * d_sigma
        self._sigma_e_prev = sigma_e
        return self.g_inf * sigma_e + float(self._h.sum())

    def relaxation_function(self, t: np.ndarray | float) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        out = np.full_like(t, self.g_inf)
        for gi, ti in zip(self.g, self.tau):
            out = out + gi * np.exp(-t / ti)
        return out


# --------------------------------------------------------------------------- #
# Calibration from bench data (this is where proprietary data enters)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FitResult:
    law: HyperelasticLaw
    rmse: float  # [Pa]
    r2: float


def fit_ogden(
    stretch: Sequence[float],
    nominal_stress: Sequence[float],
    n_terms: int = 2,
    seed: int = 0,
    n_restarts: int = 8,
) -> FitResult:
    """Least-squares Ogden fit with the stability constraint mu_i alpha_i > 0.

    Parametrisation: alpha_i free in [-30, 30] \\ {0}, and the positive
    product k_i = mu_i * alpha_i is optimised in log space, so every candidate
    the optimiser visits is a stable material.  Multiple random restarts guard
    against the well-known non-uniqueness of Ogden fits.
    """
    lam = np.asarray(stretch, dtype=float)
    p = np.asarray(nominal_stress, dtype=float)
    if lam.shape != p.shape or lam.ndim != 1 or lam.size < 2 * n_terms:
        raise ValueError("need 1-D arrays of equal length with at least 2*n_terms points")
    scale = max(float(np.max(np.abs(p))), 1e-12)
    rng = np.random.default_rng(seed)

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        log_k = x[:n_terms]
        alpha = x[n_terms:]
        alpha = np.where(np.abs(alpha) < 1e-3, np.copysign(1e-3, alpha + 1e-12), alpha)
        mu = np.exp(log_k) / alpha
        return mu, alpha

    def residual(x: np.ndarray) -> np.ndarray:
        mu, alpha = unpack(x)
        model = np.zeros_like(lam)
        for m, a in zip(mu, alpha):
            model += m * (lam ** (a - 1.0) - lam ** (-a / 2.0 - 1.0))
        return (model - p) / scale

    best = None
    e_guess = max(abs(tangent_slope_at_one(lam, p)), 1e-6)
    for _ in range(n_restarts):
        alpha0 = rng.uniform(1.0, 20.0, n_terms) * rng.choice([-1.0, 1.0], n_terms, p=[0.3, 0.7])
        k0 = np.full(n_terms, np.log(2.0 * e_guess / 3.0 / n_terms))
        x0 = np.concatenate([k0, alpha0])
        lb = np.concatenate([np.full(n_terms, -50.0), np.full(n_terms, -30.0)])
        ub = np.concatenate([np.full(n_terms, 50.0), np.full(n_terms, 30.0)])
        sol = least_squares(residual, x0, bounds=(lb, ub), method="trf", max_nfev=4000)
        if best is None or sol.cost < best.cost:
            best = sol
    assert best is not None
    mu, alpha = unpack(best.x)
    law = Ogden(mu=tuple(float(m) for m in mu), alpha=tuple(float(a) for a in alpha))
    pred = law.nominal_stress(lam)
    return FitResult(law=law, rmse=_rmse(pred, p), r2=_r2(pred, p))


def fit_fung(stretch: Sequence[float], nominal_stress: Sequence[float]) -> FitResult:
    lam = np.asarray(stretch, dtype=float)
    p = np.asarray(nominal_stress, dtype=float)
    eps = lam - 1.0
    scale = max(float(np.max(np.abs(p))), 1e-12)

    def residual(x: np.ndarray) -> np.ndarray:
        a, b = np.exp(x)
        return (a * (np.exp(b * eps) - 1.0) - p) / scale

    e0 = max(abs(tangent_slope_at_one(lam, p)), 1e-6)
    best = None
    for b0 in (1.0, 5.0, 15.0):
        sol = least_squares(residual, np.log([e0 / b0, b0]), method="trf", max_nfev=4000)
        if best is None or sol.cost < best.cost:
            best = sol
    assert best is not None
    a, b = np.exp(best.x)
    law = FungExponential(a=float(a), b=float(b))
    pred = law.nominal_stress(lam)
    return FitResult(law=law, rmse=_rmse(pred, p), r2=_r2(pred, p))


def tangent_slope_at_one(lam: np.ndarray, p: np.ndarray) -> float:
    """Slope of the data closest to the reference configuration."""
    order = np.argsort(np.abs(lam - 1.0))
    idx = order[: max(3, min(len(lam), 5))]
    A = np.vstack([lam[idx] - 1.0, np.ones(len(idx))]).T
    slope, _ = np.linalg.lstsq(A, p[idx], rcond=None)[0]
    return float(slope)


def _rmse(pred: np.ndarray, obs: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - obs) ** 2)))


def _r2(pred: np.ndarray, obs: np.ndarray) -> float:
    ss_res = float(np.sum((obs - pred) ** 2))
    ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
