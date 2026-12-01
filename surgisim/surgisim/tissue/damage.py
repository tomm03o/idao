"""Tissue injury models driven by force histories.

Grasp (compression) injury
--------------------------
Barrie et al. 2018 (Surg Endosc, doi:10.1007/s00464-018-6172-6) grasped
porcine colon in vivo at 10/20/40/50/70 N for 5/30/60 s and looked for
histological muscle-layer changes.  Reported outcome (longitudinal muscle):

    injury at >= 50 N for every duration (5, 30, 60 s)
    injury at 20 N x 30 s, 20 N x 60 s, 40 N x 30 s
    no injury reported at 10 N for any duration (incl. 60 s)

A pure force-time-product rule cannot reproduce that table (10 N x 60 s has
a larger product than 20 N x 30 s but no injury).  The minimal model that
does is a *threshold* accumulation:

    D(t) = integral max(0, F(s) - F_th) / F_ref ds,      injury when D >= 1

The admissible region of (F_th, F_ref) implied by the table is derived in
``barrie_admissible_parameters``; the default sits in the middle of it.  It is
fitted to one organ (colon), one species (pig) and one instrument; treat it as
a prior to be replaced by your own bench data, not as human ground truth.

Tension injury
--------------
Pulling on grasped tissue can tear it.  The tear force for a grasp bite is
strongly dependent on bite size, organ and orientation and we do not have a
reliable literature value for the configuration simulated here, so it is
exposed as a sampled parameter (``tear_force_n``) flagged as an assumption in
the parameter database, to be calibrated on the bench.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class GraspInjuryParams:
    threshold_force_n: float = 12.0  # F_th
    reference_impulse_n_s: float = 165.0  # F_ref [N*s]
    instantaneous_limit_n: float = 50.0  # any force >= this is injurious

    def __post_init__(self) -> None:
        if self.threshold_force_n < 0 or self.reference_impulse_n_s <= 0:
            raise ValueError("invalid grasp injury parameters")
        if self.instantaneous_limit_n <= self.threshold_force_n:
            raise ValueError("instantaneous limit must exceed accumulation threshold")


@dataclass
class GraspInjuryAccumulator:
    params: GraspInjuryParams = field(default_factory=GraspInjuryParams)
    damage: float = 0.0
    peak_force_n: float = 0.0

    def reset(self) -> None:
        self.damage = 0.0
        self.peak_force_n = 0.0

    def update(self, force_n: float, dt: float) -> float:
        """Integrate one step; returns the damage increment."""
        if dt <= 0:
            raise ValueError("dt must be positive")
        f = max(0.0, float(force_n))
        self.peak_force_n = max(self.peak_force_n, f)
        inc = max(0.0, f - self.params.threshold_force_n) / self.params.reference_impulse_n_s * dt
        self.damage += inc
        return inc

    @property
    def injured(self) -> bool:
        return self.damage >= 1.0 or self.peak_force_n >= self.params.instantaneous_limit_n

    def max_safe_force(self, hold_time_s: float, margin: float = 1.0) -> float:
        """Largest constant force that stays below injury for ``hold_time_s``.

        ``margin`` < 1 keeps that fraction of the remaining damage budget.
        """
        if hold_time_s <= 0:
            return self.params.instantaneous_limit_n
        budget = max(0.0, 1.0 - self.damage) * margin
        f = self.params.threshold_force_n + budget * self.params.reference_impulse_n_s / hold_time_s
        return float(min(f, self.params.instantaneous_limit_n * 0.999))


# Barrie 2018 outcome table: (force N, time s, injured?) for longitudinal muscle.
BARRIE_2018_OUTCOMES: tuple[tuple[float, float, bool], ...] = (
    (10.0, 5.0, False),
    (10.0, 30.0, False),
    (10.0, 60.0, False),
    (20.0, 5.0, False),
    (20.0, 30.0, True),
    (20.0, 60.0, True),
    (40.0, 5.0, False),
    (40.0, 30.0, True),
    (50.0, 5.0, True),
    (50.0, 30.0, True),
    (50.0, 60.0, True),
    (70.0, 5.0, True),
    (70.0, 30.0, True),
    (70.0, 60.0, True),
)


def predicts_injury(params: GraspInjuryParams, force_n: float, time_s: float) -> bool:
    acc = GraspInjuryAccumulator(params)
    n = max(1, int(np.ceil(time_s / 0.01)))
    dt = time_s / n
    for _ in range(n):
        acc.update(force_n, dt)
    return acc.injured


def barrie_admissible_parameters(
    f_th_grid: np.ndarray | None = None, f_ref_grid: np.ndarray | None = None
) -> np.ndarray:
    """Grid search of (F_th, F_ref) pairs consistent with every reported outcome.

    Returns an (N, 2) array.  Used by tests and by the patient sampler to draw
    grasp-injury parameters from the set the data does not rule out.
    """
    f_th_grid = np.linspace(0.0, 19.5, 79) if f_th_grid is None else f_th_grid
    f_ref_grid = np.linspace(20.0, 1500.0, 297) if f_ref_grid is None else f_ref_grid
    ok = []
    for f_th in f_th_grid:
        for f_ref in f_ref_grid:
            p = GraspInjuryParams(f_th, f_ref, 50.0)
            consistent = True
            for force, t, injured in BARRIE_2018_OUTCOMES:
                # closed form for constant force (no need to integrate)
                d = max(0.0, force - f_th) * t / f_ref
                pred = d >= 1.0 or force >= p.instantaneous_limit_n
                if pred != injured:
                    consistent = False
                    break
            if consistent:
                ok.append((f_th, f_ref))
    return np.asarray(ok, dtype=float).reshape(-1, 2)


@dataclass(frozen=True)
class TensionTearModel:
    """Tear when the tension carried by a grasp bite exceeds ``tear_force_n``.

    A slow-rate fatigue term is included because sustained traction tears at
    lower force than a short pull: the effective threshold decays toward
    ``endurance_fraction`` * tear_force with time constant ``fatigue_tau_s``
    while tension stays above that endurance level.
    """

    tear_force_n: float
    endurance_fraction: float = 0.6
    fatigue_tau_s: float = 60.0

    def effective_threshold(self, time_above_endurance_s: float) -> float:
        e = self.endurance_fraction
        return self.tear_force_n * (e + (1.0 - e) * np.exp(-time_above_endurance_s / self.fatigue_tau_s))


@dataclass
class TensionTearState:
    model: TensionTearModel
    time_above_endurance_s: float = 0.0
    torn: bool = False

    def reset(self) -> None:
        self.time_above_endurance_s = 0.0
        self.torn = False

    def update(self, tension_n: float, dt: float) -> bool:
        if tension_n >= self.model.endurance_fraction * self.model.tear_force_n:
            self.time_above_endurance_s += dt
        else:
            # partial recovery when unloaded
            self.time_above_endurance_s = max(0.0, self.time_above_endurance_s - 0.5 * dt)
        if tension_n >= self.model.effective_threshold(self.time_above_endurance_s):
            self.torn = True
        return self.torn

    def margin(self, tension_n: float) -> float:
        """Fraction of the current threshold still available (1 = unloaded)."""
        thr = self.model.effective_threshold(self.time_above_endurance_s)
        return float(np.clip(1.0 - tension_n / thr, 0.0, 1.0))
