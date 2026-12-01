#!/usr/bin/env python3
"""Global sensitivity (Morris screening) of the retraction task to the
parameters that are currently *assumptions* or wide literature ranges.

Controller fixed (scripted expert + shield), random seed fixed (common random
numbers), so output differences come only from the factors.  Each factor
sweeps its full prior via the inverse CDF of its database distribution
(2nd-98th percentile).  The ranking says which bench measurement reduces
outcome uncertainty most.

Usage: python scripts/sensitivity.py --r 10 --workers 4 --out results/sensitivity
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.stats import norm

FACTORS = [
    "colon.small_strain_youngs_modulus_pa",
    "colon.ogden_alpha",
    "colon.prony_g",
    "tissue.poisson_ratio",
    "colon.retracted_bundle_thickness_base_m",
    "tissue.tear_force_n",
    "tissue.jaw_friction_coefficient",
    "tissue.grasp_threshold_force_n",
    "tissue.grasp_reference_impulse_n_s",
    "motion.liver_si_amplitude_m",
    "motion.colon_attenuation",
    "motion.ap_to_si_ratio",
    "vitals.ventilator_rate_per_min",
    "motion.cough_rate_per_min",
    "motion.cough_displacement_m",
    "bleeding.spontaneous_bleed_probability",
]
OUTPUTS = ["exposure_last5s", "peak_tension_n", "max_slip_ratio", "injury_damage", "blood_loss_ml", "success"]


def values_from_unit(u: np.ndarray) -> dict[str, float]:
    from surgisim.params import load_database

    db = load_database()
    out = {}
    for key, ui in zip(FACTORS, u):
        z = float(norm.ppf(0.02 + 0.96 * ui))
        out[key] = db[key].dist.quantile_from_z(z)
    return out


def run_point(args: tuple[np.ndarray, int, float]) -> dict:
    u, seed, episode_s = args
    from surgisim.control.skills import SkillExecutor
    from surgisim.envs.retraction import RetractionConfig, TissueRetractionEnv
    from surgisim.eval import episode_metrics
    from surgisim.patient.sampler import DiagnosticProfile, PatientSampler
    from surgisim.physiology.respiration import RespiratoryParams
    from surgisim.tissue.constitutive import Ogden
    from surgisim.tissue.damage import GraspInjuryParams, TensionTearModel

    v = values_from_unit(u)
    ps = PatientSampler()
    case = ps.sample(DiagnosticProfile(bmi=25.0), "colon", np.random.default_rng(seed))
    t = case.tissue
    t = dataclasses.replace(
        t,
        law=Ogden.from_initial_modulus(v["colon.small_strain_youngs_modulus_pa"], v["colon.ogden_alpha"]),
        prony_g=(v["colon.prony_g"] / 2, v["colon.prony_g"] / 2),
        poisson=v["tissue.poisson_ratio"],
        thickness=v["colon.retracted_bundle_thickness_base_m"],
        tear=TensionTearModel(v["tissue.tear_force_n"]),
        jaw_friction=v["tissue.jaw_friction_coefficient"],
        grasp_injury=GraspInjuryParams(v["tissue.grasp_threshold_force_n"], v["tissue.grasp_reference_impulse_n_s"], 50.0),
    )
    case.tissue = t
    r = case.respiration
    case.respiration = RespiratoryParams(
        amplitude_si_m=v["motion.liver_si_amplitude_m"], ap_ratio=v["motion.ap_to_si_ratio"],
        period_s=60.0 / v["vitals.ventilator_rate_per_min"], shape_n=r.shape_n, amplitude_cv=r.amplitude_cv,
        period_cv=r.period_cv, phase0=r.phase0,
    )
    case.organ_motion_attenuation = v["motion.colon_attenuation"]
    case.cough_rate_per_min = v["motion.cough_rate_per_min"]
    case.cough_displacement_m = v["motion.cough_displacement_m"]
    case.spontaneous_bleed_probability = v["bleeding.spontaneous_bleed_probability"]

    env = TissueRetractionEnv(RetractionConfig(organ="colon", episode_s=episode_s, randomize_start=False))
    env.reset(seed=seed, options={"case": case})
    track = {"peak_tension_n": 0.0, "max_slip_ratio": 0.0}

    def on_step(info: dict) -> None:
        track["peak_tension_n"] = max(track["peak_tension_n"], info["tension_n"])
        if info["grasped"] and info["grip_force_n"] > 0:
            ratio = info["tension_n"] / (2 * t.jaw_friction * info["grip_force_n"])
            track["max_slip_ratio"] = max(track["max_slip_ratio"], ratio)

    ex = SkillExecutor(env, on_step=on_step)
    for skill in (lambda: ex.approach(), lambda: ex.grasp(6.0), lambda: ex.retract()):
        if skill().status != "success":
            break
    if not ex.done:
        ex.hold((env.max_steps - env.step_count) * env.cfg.control_dt)
    while env.step_count < env.max_steps and not env.tear.torn and not env.injury.injured:
        env.step(np.array([0, 0, 0, -1.0 if env.grasped_vid is None else -0.5 + 1.5 * 6.0 / 40.0]))
    m = episode_metrics(env)
    return {**{k: m[k] for k in ("exposure_last5s", "injury_damage", "blood_loss_ml")},
            "success": float(m["success"]), **track}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--episode-s", type=float, default=12.0)
    ap.add_argument("--out", default="results/sensitivity")
    a = ap.parse_args()
    from surgisim.uq.morris import morris_analyse, morris_design

    design = morris_design(len(FACTORS), a.r, p=4, rng=np.random.default_rng(a.seed))
    jobs = [(x, a.seed, a.episode_s) for x in design.X]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        ys = pool.map(run_point, jobs, chunksize=1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"factors": FACTORS, "r": a.r, "runs": len(ys), "outputs": {}}
    lines = [f"# Morris screening, retraction task (r={a.r}, {len(ys)} simulations)", ""]
    for o in OUTPUTS:
        y = np.array([row[o] for row in ys])
        res = morris_analyse(design, y)
        order = np.argsort(-res.mu_star)
        report["outputs"][o] = [
            {"factor": FACTORS[i], "mu_star": float(res.mu_star[i]), "mu_star_ci95": float(res.mu_star_ci[i]),
             "mu": float(res.mu[i]), "sigma": float(res.sigma[i])} for i in order
        ]
        lines += [f"## {o} (range {y.min():.3g} - {y.max():.3g})", "", "| rank | factor | mu* | ±95% | sigma |", "|---|---|---|---|---|"]
        for rank, i in enumerate(order[:8], 1):
            lines.append(f"| {rank} | {FACTORS[i]} | {res.mu_star[i]:.3g} | {res.mu_star_ci[i]:.2g} | {res.sigma[i]:.3g} |")
        lines.append("")
    (out / "morris.json").write_text(json.dumps({"design": design.X.tolist(), "y": ys, **report}, indent=1))
    (out / "morris.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
