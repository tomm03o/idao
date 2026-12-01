"""Tissue specification handed to the simulator, and the bridge from the
nonlinear viscoelastic model to the linear flex solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constitutive import Ogden, PronyQLV, secant_modulus
from .damage import GraspInjuryParams, TensionTearModel


def prony_loss_tangent(g: tuple[float, ...], tau: tuple[float, ...], omega: float) -> float:
    """tan(delta) of a normalised Prony series at angular frequency ``omega``.

    E'(w)/E0  = g_inf + sum g_i w^2 tau_i^2 / (1 + w^2 tau_i^2)   (relaxed-modulus normalisation
    E''(w)/E0 = sum g_i w tau_i / (1 + w^2 tau_i^2)                 with G(0) = 1)
    """
    g_arr = np.asarray(g, dtype=float)
    t_arr = np.asarray(tau, dtype=float)
    g_inf = 1.0 - g_arr.sum()
    wt = omega * t_arr
    storage = g_inf + np.sum(g_arr * wt**2 / (1.0 + wt**2))
    loss = np.sum(g_arr * wt / (1.0 + wt**2))
    return float(loss / storage)


def stiffness_proportional_damping(g: tuple[float, ...], tau: tuple[float, ...], freq_hz: float) -> float:
    """Damping time constant c (s) of a stiffness-proportional (Kelvin-Voigt)
    model with the same loss tangent at ``freq_hz``: tan(delta) = omega * c."""
    omega = 2.0 * np.pi * freq_hz
    return prony_loss_tangent(g, tau, omega) / omega


@dataclass(frozen=True)
class TissueSpec:
    organ: str
    law: Ogden
    prony_g: tuple[float, ...]
    prony_tau: tuple[float, ...]
    poisson: float
    density: float  # kg/m^3
    thickness: float  # m
    grasp_injury: GraspInjuryParams
    tear: TensionTearModel
    jaw_friction: float
    operating_strain: float = 0.10
    operating_freq_hz: float = 1.0

    @property
    def small_strain_modulus(self) -> float:
        return self.law.initial_youngs_modulus

    @property
    def sim_youngs_modulus(self) -> float:
        """Linear modulus for the flex solver: secant of the Ogden law at the
        operating strain of the task, times the dynamic storage ratio of the
        Prony series at the operating frequency (the solver's elasticity is
        rate-independent)."""
        e_sec = secant_modulus(self.law, self.operating_strain)
        g = np.asarray(self.prony_g)
        wt = 2.0 * np.pi * self.operating_freq_hz * np.asarray(self.prony_tau)
        storage = (1.0 - g.sum()) + np.sum(g * wt**2 / (1.0 + wt**2))
        return float(e_sec * storage)

    @property
    def sim_damping(self) -> float:
        return stiffness_proportional_damping(self.prony_g, self.prony_tau, self.operating_freq_hz)

    def viscoelastic_model(self) -> PronyQLV:
        return PronyQLV(law=self.law, g=self.prony_g, tau=self.prony_tau)
