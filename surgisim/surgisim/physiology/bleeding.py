"""Haemorrhage from an injured vessel and its effect on the surgical view.

Physics
-------
A transected small vessel leaks through an orifice; for the Reynolds numbers
involved the outflow is inertia-dominated and follows the orifice equation

    Q = C_d * A_eff(t) * sqrt(2 * dP / rho)

with dP the intraluminal pressure (mean arterial pressure for an artery,
a few mmHg for a vein), rho = 1060 kg/m^3 and C_d ~ 0.6 for a sharp orifice.

Haemostasis
-----------
Primary haemostasis shrinks the effective orifice.  We model
    A_eff(t) = A0 * (a_inf + (1 - a_inf) * exp(-t / tau_h))
with tau_h derived from a clinically measured quantity, the template bleeding
time, via the Harker & Slichter (NEJM 1972) relation for thrombocytopenia
    BT [min] ~= 30.5 - platelets[/uL] / 3850    (platelets 10k-100k /uL)
and a normal BT plateau above 100k/uL.  Anticoagulation (raised INR) impairs
secondary haemostasis; its multiplicative effect on tau_h is an assumption
flagged in the parameter database.  ``a_inf`` (residual opening) grows with
vessel radius: vessels above ~1 mm do not stop spontaneously.

View occlusion
--------------
Pooled blood covers the field: occluded fraction = 1 - exp(-V / V_occ).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MMHG_TO_PA = 133.322
BLOOD_DENSITY = 1060.0  # kg/m^3


def bleeding_time_minutes(platelets_per_ul: float, normal_bt_min: float = 5.0) -> float:
    """Template bleeding time from platelet count (Harker & Slichter 1972)."""
    if platelets_per_ul <= 0:
        raise ValueError("platelet count must be positive")
    if platelets_per_ul >= 100_000:
        return normal_bt_min
    bt = 30.5 - platelets_per_ul / 3850.0
    return float(max(bt, normal_bt_min))


@dataclass(frozen=True)
class VesselInjury:
    radius_m: float
    pressure_pa: float
    haemostasis_tau_s: float
    residual_fraction: float  # a_inf
    discharge_coefficient: float = 0.6

    def __post_init__(self) -> None:
        if self.radius_m <= 0 or self.pressure_pa < 0 or self.haemostasis_tau_s <= 0:
            raise ValueError("invalid vessel injury")
        if not 0.0 <= self.residual_fraction <= 1.0:
            raise ValueError("residual fraction must be in [0, 1]")

    def flow_m3_s(self, t_since_injury_s: float) -> float:
        a0 = np.pi * self.radius_m**2
        frac = self.residual_fraction + (1.0 - self.residual_fraction) * np.exp(
            -t_since_injury_s / self.haemostasis_tau_s
        )
        v = np.sqrt(2.0 * self.pressure_pa / BLOOD_DENSITY)
        return float(self.discharge_coefficient * a0 * frac * v)


def residual_fraction_for_radius(radius_m: float, r_half_m: float = 0.6e-3, steepness: float = 6.0) -> float:
    """Logistic: ~0 for capillaries, ~0.5 at r_half, -> 1 for >1 mm vessels."""
    return float(1.0 / (1.0 + np.exp(-steepness * (radius_m - r_half_m) / r_half_m)))


@dataclass(frozen=True)
class BleedingParams:
    mean_arterial_pressure_mmhg: float
    haemostasis_tau_s: float
    venous_pressure_mmhg: float = 8.0
    occlusion_volume_m3: float = 5e-6  # 5 mL covers ~63% of a small field
    suction_rate_m3_s: float = 0.0

    @property
    def arterial_pressure_pa(self) -> float:
        return self.mean_arterial_pressure_mmhg * MMHG_TO_PA

    @property
    def venous_pressure_pa(self) -> float:
        return self.venous_pressure_mmhg * MMHG_TO_PA


@dataclass
class BleedingState:
    params: BleedingParams
    injuries: list[tuple[float, VesselInjury]] = field(default_factory=list)  # (t0, injury)
    pooled_volume_m3: float = 0.0
    total_loss_m3: float = 0.0
    time_s: float = 0.0

    def reset(self) -> None:
        self.injuries.clear()
        self.pooled_volume_m3 = 0.0
        self.total_loss_m3 = 0.0
        self.time_s = 0.0

    def injure(self, radius_m: float, arterial: bool) -> VesselInjury:
        p = self.params.arterial_pressure_pa if arterial else self.params.venous_pressure_pa
        inj = VesselInjury(
            radius_m=radius_m,
            pressure_pa=p,
            haemostasis_tau_s=self.params.haemostasis_tau_s,
            residual_fraction=residual_fraction_for_radius(radius_m),
        )
        self.injuries.append((self.time_s, inj))
        return inj

    def advance(self, dt: float, suction: float = 0.0) -> float:
        """Advance; ``suction`` in [0,1] scales the suction rate. Returns flow."""
        if dt <= 0:
            raise ValueError("dt must be positive")
        q = sum(inj.flow_m3_s(self.time_s - t0) for t0, inj in self.injuries)
        self.total_loss_m3 += q * dt
        removed = float(np.clip(suction, 0.0, 1.0)) * self.params.suction_rate_m3_s * dt
        self.pooled_volume_m3 = max(0.0, self.pooled_volume_m3 + q * dt - removed)
        self.time_s += dt
        return q

    @property
    def occlusion(self) -> float:
        return float(1.0 - np.exp(-self.pooled_volume_m3 / self.params.occlusion_volume_m3))

    @property
    def active_flow_m3_s(self) -> float:
        return float(sum(inj.flow_m3_s(self.time_s - t0) for t0, inj in self.injuries))
