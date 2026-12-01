"""Diagnostics-conditioned generation of virtual patients.

The generative model
--------------------
Three latent, standardised patient factors

    z = [fibrosis, steatosis, coagulopathy] ~ N(0, C)

drive the observable diagnostics through linear-Gaussian measurement models
(in transformed units: log for LSM, platelets and INR):

    y_k = a_k + h_k . z + e_k,     e_k ~ N(0, r_k^2)

Given whatever subset of diagnostics a real patient has, the posterior
p(z | y_obs) is Gaussian and computed exactly.  A virtual patient is then:

  * observed quantities  -> their measured value (plus measurement noise
    where the instrument has known dispersion, e.g. LSM IQR/median),
  * unobserved quantities -> drawn from the posterior predictive through z,
    so e.g. a high liver stiffness with no blood test still shifts the
    platelet / INR prior toward cirrhosis-like coagulopathy,
  * mechanics and physiology -> derived from those values through the
    tissue, bleeding and motion models, with remaining population priors
    from the parameter database.

Each scalar in the resulting case records its provenance
(observed / posterior / prior / assumption) so the planner and any audit can
see how much of a "patient-specific" simulation is actually patient-specific.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from ..params import ParameterDatabase, load_database
from ..physiology.bleeding import BleedingParams, bleeding_time_minutes
from ..physiology.respiration import CardiacParams, RespiratoryParams
from ..tissue.constitutive import Ogden
from ..tissue.damage import GraspInjuryParams, TensionTearModel, barrie_admissible_parameters
from ..tissue.spec import TissueSpec

Organ = Literal["colon", "liver"]
Provenance = Literal["observed", "posterior", "prior", "assumption", "derived"]

FIBROSIS_CUTOFFS_KPA = {"F2": 7.1, "F3": 9.5, "F4": 12.5}  # Castera 2005


class DiagnosticProfile(BaseModel):
    """What a real pre-operative work-up may provide.  Every field is optional."""

    age_years: float | None = Field(None, ge=0, le=120)
    bmi: float | None = Field(None, ge=10, le=80)
    liver_stiffness_kpa: float | None = Field(None, gt=0, le=75, description="Transient elastography LSM")
    lsm_iqr_over_median: float | None = Field(None, ge=0, le=1)
    cap_db_m: float | None = Field(None, ge=100, le=400, description="Controlled attenuation parameter")
    platelets_per_ul: float | None = Field(None, gt=0, le=1.5e6)
    inr: float | None = Field(None, gt=0.5, le=10)
    anticoagulated: bool | None = None
    mean_arterial_pressure_mmhg: float | None = Field(None, ge=30, le=180)
    heart_rate_bpm: float | None = Field(None, ge=25, le=220)
    respiratory_rate_per_min: float | None = Field(None, ge=4, le=60)
    mechanically_ventilated: bool = True
    deep_neuromuscular_block: bool | None = None
    measured_liver_si_motion_mm: float | None = Field(None, ge=0, le=60)
    prior_abdominal_surgery: bool | None = None

    @model_validator(mode="after")
    def _lsm_quality(self) -> "DiagnosticProfile":
        if self.lsm_iqr_over_median is not None and self.liver_stiffness_kpa is None:
            raise ValueError("lsm_iqr_over_median given without liver_stiffness_kpa")
        return self

    def fibrosis_stage_from_lsm(self) -> str | None:
        if self.liver_stiffness_kpa is None:
            return None
        stage = "F0-F1"
        for name, cut in FIBROSIS_CUTOFFS_KPA.items():
            if self.liver_stiffness_kpa >= cut:
                stage = name
        return stage


# --------------------------------------------------------------------------- #
# Latent Gaussian model
# --------------------------------------------------------------------------- #

LATENT_NAMES = ("fibrosis", "steatosis", "coagulopathy")


@dataclass(frozen=True)
class LinearObservation:
    name: str
    offset: float
    loading: np.ndarray  # (3,)
    noise_sd: float


@dataclass(frozen=True)
class LatentModel:
    prior_cov: np.ndarray  # (3, 3)
    observations: dict[str, LinearObservation]

    @classmethod
    def from_database(cls, db: ParameterDatabase) -> "LatentModel":
        v = lambda k: db[k].dist.args["value"]  # noqa: E731 - fixed entries
        c = np.eye(3)
        c[0, 1] = c[1, 0] = v("latent.corr_fibrosis_steatosis")
        c[0, 2] = c[2, 0] = v("latent.corr_fibrosis_coagulopathy")
        lsm_prior = db["liver.transient_elastography_healthy_kpa"].dist.args
        obs = {
            "log_lsm": LinearObservation(
                "log_lsm",
                float(np.log(lsm_prior["median"])),
                np.array([v("latent.log_lsm_loading_fibrosis"), v("latent.log_lsm_loading_steatosis"), 0.0]),
                float(np.log(lsm_prior["gsd"])),
            ),
            "cap": LinearObservation(
                "cap",
                v("latent.cap_mean_db_m"),
                np.array([0.0, v("latent.cap_loading_steatosis"), 0.0]),
                v("latent.cap_noise_db_m"),
            ),
            "log_platelets": LinearObservation(
                "log_platelets",
                v("latent.log_platelets_mean"),
                np.array([0.0, 0.0, v("latent.log_platelets_loading_coagulopathy")]),
                v("latent.log_platelets_noise"),
            ),
            "log_inr": LinearObservation(
                "log_inr",
                0.0,
                np.array([0.0, 0.0, v("latent.log_inr_loading_coagulopathy")]),
                v("latent.log_inr_noise"),
            ),
            "bmi": LinearObservation(
                "bmi",
                v("latent.bmi_mean"),
                np.array([0.0, v("latent.bmi_loading_steatosis"), 0.0]),
                v("latent.bmi_noise"),
            ),
        }
        if np.any(np.linalg.eigvalsh(c) <= 0):
            raise ValueError("latent prior covariance is not positive definite")
        return cls(prior_cov=c, observations=obs)

    def posterior(self, y: dict[str, float], extra_noise: dict[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Exact Gaussian posterior of z given observed transformed values."""
        if not y:
            return np.zeros(3), self.prior_cov.copy()
        extra_noise = extra_noise or {}
        names = sorted(y)
        H = np.vstack([self.observations[n].loading for n in names])
        r = np.array([self.observations[n].noise_sd ** 2 + extra_noise.get(n, 0.0) ** 2 for n in names])
        resid = np.array([y[n] - self.observations[n].offset for n in names])
        prior_prec = np.linalg.inv(self.prior_cov)
        post_prec = prior_prec + H.T @ (H / r[:, None])
        post_cov = np.linalg.inv(post_prec)
        post_mean = post_cov @ (H.T @ (resid / r))
        post_cov = 0.5 * (post_cov + post_cov.T)
        return post_mean, post_cov

    def predict(self, name: str, z: np.ndarray, rng: np.random.Generator) -> float:
        o = self.observations[name]
        return float(o.offset + o.loading @ z + o.noise_sd * rng.standard_normal())


@lru_cache(maxsize=1)
def _barrie_set() -> np.ndarray:
    s = barrie_admissible_parameters()
    if s.size == 0:
        raise RuntimeError("no grasp-injury parameters are consistent with Barrie 2018")
    return s


# --------------------------------------------------------------------------- #
# Patient case
# --------------------------------------------------------------------------- #


@dataclass
class PatientCase:
    organ: Organ
    tissue: TissueSpec
    bleeding: BleedingParams
    respiration: RespiratoryParams
    cardiac: CardiacParams
    organ_motion_attenuation: float
    cough_rate_per_min: float
    cough_displacement_m: float
    spontaneous_bleed_probability: float
    injury_vessel_radius_median_m: float
    arterial_probability: float
    latent_mean: np.ndarray
    latent_sample: np.ndarray
    values: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Provenance] = field(default_factory=dict)

    def patient_specific_fraction(self) -> float:
        tracked = [p for p in self.provenance.values()]
        if not tracked:
            return 0.0
        return sum(p in ("observed", "posterior") for p in tracked) / len(tracked)

    def summary(self) -> dict:
        """Compact, JSON-serialisable description for planners and logs."""
        t = self.tissue
        return {
            "organ": self.organ,
            "tissue": {
                "small_strain_modulus_kpa": round(t.small_strain_modulus / 1e3, 2),
                "sim_modulus_kpa": round(t.sim_youngs_modulus / 1e3, 2),
                "ogden_alpha": round(t.law.alpha[0], 2),
                "thickness_mm": round(t.thickness * 1e3, 2),
                "grasp_injury_threshold_n": round(t.grasp_injury.threshold_force_n, 1),
                "grasp_injury_reference_impulse_n_s": round(t.grasp_injury.reference_impulse_n_s, 0),
                "grasp_injury_instantaneous_limit_n": t.grasp_injury.instantaneous_limit_n,
                "tear_force_n": round(t.tear.tear_force_n, 2),
                "jaw_friction": round(t.jaw_friction, 2),
            },
            "bleeding": {
                "map_mmhg": round(self.bleeding.mean_arterial_pressure_mmhg, 0),
                "haemostasis_tau_s": round(self.bleeding.haemostasis_tau_s, 0),
            },
            "motion": {
                "si_amplitude_mm": round(self.respiration.amplitude_si_m * self.organ_motion_attenuation * 1e3, 2),
                "breathing_period_s": round(self.respiration.period_s, 2),
                "cough_rate_per_min": round(self.cough_rate_per_min, 2),
            },
            "diagnostic_values": {k: round(v, 4) for k, v in self.values.items()},
            "provenance": dict(self.provenance),
            "patient_specific_fraction": round(self.patient_specific_fraction(), 2),
        }


class PatientSampler:
    def __init__(self, db: ParameterDatabase | None = None) -> None:
        self.db = db or load_database()
        self.latent = LatentModel.from_database(self.db)

    # -- helpers ---------------------------------------------------------- #
    def _prior(self, key: str, rng: np.random.Generator) -> float:
        return self.db.sample(key, rng)

    def sample(self, profile: DiagnosticProfile, organ: Organ, rng: np.random.Generator) -> PatientCase:
        db = self.db
        values: dict[str, float] = {}
        prov: dict[str, Provenance] = {}

        # ---- latent posterior ------------------------------------------- #
        y: dict[str, float] = {}
        extra: dict[str, float] = {}
        if profile.liver_stiffness_kpa is not None:
            y["log_lsm"] = float(np.log(profile.liver_stiffness_kpa))
            if profile.lsm_iqr_over_median is not None:
                # IQR = 1.349 sigma for a normal; on the log scale sigma ~ IQR/M / 1.349
                extra["log_lsm"] = profile.lsm_iqr_over_median / 1.349
        if profile.cap_db_m is not None:
            y["cap"] = profile.cap_db_m
        if profile.platelets_per_ul is not None:
            y["log_platelets"] = float(np.log(profile.platelets_per_ul))
        if profile.inr is not None and not profile.anticoagulated:
            # INR under vitamin-K antagonists reflects the drug, not the liver
            y["log_inr"] = float(np.log(profile.inr))
        if profile.bmi is not None:
            y["bmi"] = profile.bmi
        mean, cov = self.latent.posterior(y, extra)
        z = rng.multivariate_normal(mean, cov)

        def latent_value(name: str, observed: float | None, transform) -> float:
            if observed is not None:
                prov[name] = "observed"
                return observed
            prov[name] = "posterior" if y else "prior"
            return transform(self.latent.predict(name if name != "lsm_kpa" else "log_lsm", z, rng))

        lsm = latent_value("lsm_kpa", profile.liver_stiffness_kpa, np.exp)
        if profile.liver_stiffness_kpa is not None and profile.lsm_iqr_over_median is not None:
            lsm = float(lsm * np.exp(extra["log_lsm"] * rng.standard_normal()))
        values["lsm_kpa"] = lsm
        prov["lsm_kpa"] = "observed" if profile.liver_stiffness_kpa is not None else prov["lsm_kpa"]

        platelets = (
            profile.platelets_per_ul
            if profile.platelets_per_ul is not None
            else float(np.exp(self.latent.predict("log_platelets", z, rng)))
        )
        prov["platelets_per_ul"] = "observed" if profile.platelets_per_ul is not None else ("posterior" if y else "prior")
        values["platelets_per_ul"] = platelets

        inr = profile.inr if profile.inr is not None else float(np.exp(self.latent.predict("log_inr", z, rng)))
        prov["inr"] = "observed" if profile.inr is not None else ("posterior" if y else "prior")
        values["inr"] = inr

        if profile.bmi is not None:
            values["bmi"] = profile.bmi
            prov["bmi"] = "observed"
        else:
            values["bmi"] = float(np.clip(self.latent.predict("bmi", z, rng), 15.0, 60.0))
            prov["bmi"] = "posterior" if y else "prior"

        # ---- tissue mechanics ------------------------------------------ #
        tissue = self._tissue(organ, lsm, prov, values, rng)

        # ---- haemostasis ------------------------------------------------ #
        bt_normal = self._prior("bleeding.normal_bleeding_time_min", rng)
        bt = bleeding_time_minutes(platelets, normal_bt_min=bt_normal)
        frac = self._prior("bleeding.tau_from_bt_fraction", rng)
        gain = self._prior("bleeding.inr_tau_gain", rng)
        tau_h = frac * bt * 60.0 * (1.0 + gain * max(0.0, inr - 1.0))
        if profile.anticoagulated and profile.inr is None:
            tau_h *= 2.0  # DOAC: INR uninformative; assumption documented in README
            prov["anticoagulation_effect"] = "assumption"
        values["bleeding_time_min"] = bt
        values["haemostasis_tau_s"] = tau_h
        prov["haemostasis_tau_s"] = "derived"

        if profile.mean_arterial_pressure_mmhg is not None:
            map_mmhg = profile.mean_arterial_pressure_mmhg
            prov["map_mmhg"] = "observed"
        else:
            map_mmhg = self._prior("vitals.map_mmhg_anaesthesia", rng)
            prov["map_mmhg"] = "assumption"
        values["map_mmhg"] = map_mmhg
        bleeding = BleedingParams(
            mean_arterial_pressure_mmhg=map_mmhg,
            haemostasis_tau_s=tau_h,
            occlusion_volume_m3=self._prior("bleeding.occlusion_volume_m3", rng),
            suction_rate_m3_s=2.0e-6,  # 120 mL/min laparoscopic suction-irrigation at partial duty
        )

        # ---- motion ------------------------------------------------------ #
        ventilated = profile.mechanically_ventilated
        if profile.respiratory_rate_per_min is not None:
            rr = profile.respiratory_rate_per_min
            prov["respiratory_rate"] = "observed"
        else:
            rr = self._prior("vitals.ventilator_rate_per_min" if ventilated else "vitals.spontaneous_rate_per_min", rng)
            prov["respiratory_rate"] = "assumption"
        if profile.measured_liver_si_motion_mm is not None:
            amp = profile.measured_liver_si_motion_mm * 1e-3
            prov["liver_si_amplitude"] = "observed"
        else:
            amp = self._prior("motion.liver_si_amplitude_m", rng)
            prov["liver_si_amplitude"] = "prior"
        suffix = "ventilated" if ventilated else "spontaneous"
        resp = RespiratoryParams(
            amplitude_si_m=amp,
            ap_ratio=self._prior("motion.ap_to_si_ratio", rng),
            period_s=60.0 / rr,
            shape_n=int(round(self._prior("motion.lujan_n", rng))),
            amplitude_cv=self._prior(f"motion.amplitude_cv_{suffix}", rng),
            period_cv=self._prior(f"motion.period_cv_{suffix}", rng),
            phase0=float(rng.uniform()),
        )
        if profile.heart_rate_bpm is not None:
            hr = profile.heart_rate_bpm
            prov["heart_rate"] = "observed"
        else:
            hr = self._prior("vitals.heart_rate_bpm", rng)
            prov["heart_rate"] = "assumption"
        cardiac = CardiacParams(amplitude_m=self._prior("motion.cardiac_amplitude_m", rng), heart_rate_bpm=hr)
        attenuation = 1.0 if organ == "liver" else self._prior("motion.colon_attenuation", rng)
        cough_rate = 0.0 if profile.deep_neuromuscular_block else self._prior("motion.cough_rate_per_min", rng)
        prov["cough_rate"] = "observed" if profile.deep_neuromuscular_block is not None else "assumption"

        spont = self._prior("bleeding.spontaneous_bleed_probability", rng)
        if profile.prior_abdominal_surgery:
            spont = min(1.0, 2.0 * spont)  # adhesiolysis bed; assumption

        return PatientCase(
            organ=organ,
            tissue=tissue,
            bleeding=bleeding,
            respiration=resp,
            cardiac=cardiac,
            organ_motion_attenuation=attenuation,
            cough_rate_per_min=cough_rate,
            cough_displacement_m=self._prior("motion.cough_displacement_m", rng),
            spontaneous_bleed_probability=spont,
            injury_vessel_radius_median_m=db["bleeding.injury_vessel_radius_m"].dist.args["median"],
            arterial_probability=self._prior("bleeding.arterial_probability", rng),
            latent_mean=mean,
            latent_sample=z,
            values=values,
            provenance=prov,
        )

    def _tissue(
        self,
        organ: Organ,
        lsm_kpa: float,
        prov: dict[str, Provenance],
        values: dict[str, float],
        rng: np.random.Generator,
    ) -> TissueSpec:
        p = self._prior
        if organ == "liver":
            e0 = lsm_kpa * 1e3 * p("latent.lsm_quasistatic_factor", rng)
            prov["small_strain_modulus"] = prov["lsm_kpa"] if prov["lsm_kpa"] != "prior" else "prior"
            alpha = p("liver.ogden_alpha", rng)
            g = (p("liver.prony_g", rng) / 2.0, p("liver.prony_g", rng) / 2.0)
            tau = (p("liver.prony_tau1_s", rng), p("liver.prony_tau2_s", rng))
            thickness = p("liver.retracted_edge_thickness_m", rng)
            prov["retracted_thickness"] = "assumption"
        else:
            e0 = p("colon.small_strain_youngs_modulus_pa", rng)
            prov["small_strain_modulus"] = "assumption"
            alpha = p("colon.ogden_alpha", rng)
            g = (p("colon.prony_g", rng) / 2.0, p("colon.prony_g", rng) / 2.0)
            tau = (p("colon.prony_tau1_s", rng), p("colon.prony_tau2_s", rng))
            bmi = values.get("bmi", 25.0)
            thickness = p("colon.retracted_bundle_thickness_base_m", rng) + max(0.0, bmi - 25.0) * p(
                "colon.retracted_bundle_thickness_per_bmi_m", rng
            )
            thickness = float(np.clip(thickness, 0.003, 0.02))
            prov["retracted_thickness"] = "derived" if "bmi" in values else "assumption"
        values["small_strain_modulus_pa"] = e0
        f_th, f_ref = _barrie_set()[rng.integers(len(_barrie_set()))]
        grasp = GraspInjuryParams(
            threshold_force_n=float(f_th),
            reference_impulse_n_s=float(f_ref),
            instantaneous_limit_n=p("tissue.grasp_instantaneous_limit_n", rng),
        )
        prov["grasp_injury"] = "derived"
        tear = TensionTearModel(tear_force_n=p("tissue.tear_force_n", rng))
        prov["tear_force"] = "assumption"
        return TissueSpec(
            organ=organ,
            law=Ogden.from_initial_modulus(e0, alpha),
            prony_g=g,
            prony_tau=tau,
            poisson=p("tissue.poisson_ratio", rng),
            density=p("tissue.density_kg_m3", rng),
            thickness=thickness,
            grasp_injury=grasp,
            tear=tear,
            jaw_friction=p("tissue.jaw_friction_coefficient", rng),
        )
