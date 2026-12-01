"""Synthetic pre-operative work-ups for training-time domain randomisation.

Profiles are generated from the same latent model the sampler conditions on,
then fields are dropped at realistic availability rates, so the policy is
trained across patients whose simulations are anywhere from mostly
prior-driven to mostly observation-driven - exactly the spread it will meet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sampler import DiagnosticProfile, LatentModel


@dataclass(frozen=True)
class Availability:
    """Probability that each item is present in a work-up (assumptions)."""

    lsm: float = 0.25
    cap: float = 0.2
    platelets: float = 0.95
    inr: float = 0.9
    bmi: float = 0.95
    vitals: float = 0.98
    motion_imaging: float = 0.1


def synthetic_profile(
    latent: LatentModel,
    rng: np.random.Generator,
    availability: Availability = Availability(),
    ventilated: bool = True,
) -> DiagnosticProfile:
    z = rng.multivariate_normal(np.zeros(3), latent.prior_cov)
    has = lambda p: bool(rng.uniform() < p)  # noqa: E731

    lsm = float(np.exp(latent.predict("log_lsm", z, rng))) if has(availability.lsm) else None
    lsm = None if lsm is None else float(np.clip(lsm, 2.0, 75.0))
    iqr = float(rng.uniform(0.05, 0.3)) if lsm is not None else None
    cap = float(np.clip(latent.predict("cap", z, rng), 100, 400)) if has(availability.cap) else None
    plt = float(np.clip(np.exp(latent.predict("log_platelets", z, rng)), 1e4, 1.2e6)) if has(availability.platelets) else None
    anticoag = bool(rng.uniform() < 0.08)
    inr = None
    if has(availability.inr):
        inr = float(np.clip(np.exp(latent.predict("log_inr", z, rng)), 0.8, 6.0))
        if anticoag:
            inr = float(np.clip(inr * rng.uniform(1.8, 3.0), 0.8, 6.0))
    bmi = float(np.clip(latent.predict("bmi", z, rng), 15, 60)) if has(availability.bmi) else None
    vit = has(availability.vitals)
    return DiagnosticProfile(
        age_years=float(rng.uniform(25, 85)),
        bmi=bmi,
        liver_stiffness_kpa=lsm,
        lsm_iqr_over_median=iqr,
        cap_db_m=cap,
        platelets_per_ul=plt,
        inr=inr,
        anticoagulated=anticoag,
        mean_arterial_pressure_mmhg=float(np.clip(rng.normal(80, 10), 55, 115)) if vit else None,
        heart_rate_bpm=float(np.clip(rng.normal(70, 10), 45, 120)) if vit else None,
        respiratory_rate_per_min=float(rng.uniform(10, 16)) if (vit and ventilated) else None,
        mechanically_ventilated=ventilated,
        deep_neuromuscular_block=bool(rng.uniform() < 0.5),
        measured_liver_si_motion_mm=float(np.clip(rng.normal(10, 5), 3, 25)) if has(availability.motion_imaging) else None,
        prior_abdominal_surgery=bool(rng.uniform() < 0.3),
    )
