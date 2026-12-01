#!/usr/bin/env python3
"""Benchmark controllers on identical virtual patients and stress scenarios.

Controllers
  scripted          reference expert (skills) through the safety shield
  scripted_noshield same expert without the shield (ablation)
  sac               learned policy (--sac path/to/model.zip)
  rules             rule-based task planner + skills
  claude            Claude task planner + skills (needs API credentials)

Scenarios (each applied to the same seeds)
  population        patients from the synthetic pre-operative population
  cirrhotic         LSM 20 kPa, platelets 50k/uL, INR 1.8, MAP 90
  coughing          light anaesthesia: 3 sudden motion events per minute, 2 cm
  slippery          jaw friction 0.15 (below the population prior)
  fragile           tear force 1.5 N (below the population prior)

Usage
  python scripts/benchmark.py --episodes 10 --sac runs/sac_colon/best_model.zip --out results/benchmark_colon
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

SCENARIOS = ("population", "cirrhotic", "coughing", "slippery", "fragile", "heavy_fragile", "heavy_slippery", "long_hold")
EPISODE_S = {"long_hold": 60.0}  # retraction is held for minutes in surgery; Barrie 2018 tested up to 60 s


def build_case(organ: str, scenario: str, seed: int):
    from surgisim.patient.population import synthetic_profile
    from surgisim.patient.sampler import DiagnosticProfile, PatientSampler
    from surgisim.tissue.damage import TensionTearModel

    ps = PatientSampler()
    rng = np.random.default_rng(seed)
    if scenario == "cirrhotic":
        profile = DiagnosticProfile(liver_stiffness_kpa=20.0, platelets_per_ul=50_000, inr=1.8,
                                    mean_arterial_pressure_mmhg=90, deep_neuromuscular_block=True)
    else:
        profile = synthetic_profile(ps.latent, rng)
    case = ps.sample(profile, organ, rng)
    if scenario == "coughing":
        case.cough_rate_per_min = 3.0
        case.cough_displacement_m = 0.02
    elif scenario == "slippery":
        case.tissue = dataclasses.replace(case.tissue, jaw_friction=0.15)
    elif scenario == "fragile":
        case.tissue = dataclasses.replace(case.tissue, tear=TensionTearModel(tear_force_n=1.5))
    elif scenario in ("heavy_fragile", "heavy_slippery"):
        # thick, stiff bundle (upper tail of the priors): high retraction tension
        from surgisim.tissue.constitutive import Ogden

        heavy = dataclasses.replace(
            case.tissue, thickness=0.012, law=Ogden.from_initial_modulus(2.5e5, case.tissue.law.alpha[0])
        )
        if scenario == "heavy_fragile":
            heavy = dataclasses.replace(heavy, tear=TensionTearModel(tear_force_n=1.8))
        else:
            heavy = dataclasses.replace(heavy, jaw_friction=0.12)
        case.tissue = heavy
    return profile, case


def run_one(job: tuple) -> dict:
    controller, organ, scenario, seed, sac_path = job
    from surgisim.control.skills import scripted_retraction
    from surgisim.envs.retraction import RetractionConfig, TissueRetractionEnv
    from surgisim.eval import episode_metrics

    profile, case = build_case(organ, scenario, seed)
    cfg = RetractionConfig(organ=organ, shield=(controller != "scripted_noshield"), episode_s=EPISODE_S.get(scenario, 15.0))
    env = TissueRetractionEnv(cfg)
    t0 = time.time()
    extra: dict = {}
    if controller in ("scripted", "scripted_noshield"):
        env.reset(seed=seed, options={"case": case})
        scripted_retraction(env)
        while env.step_count < env.max_steps and not env.tear.torn and not env.injury.injured:
            env.step(np.array([0, 0, 0, -1.0 if env.grasped_vid is None else -0.5 + 1.5 * max(env.grip_force, 1.0) / 40.0]))
        m = episode_metrics(env)
    elif controller == "sac":
        import torch
        from stable_baselines3 import SAC

        torch.set_num_threads(1)
        model = SAC.load(sac_path, device="cpu")
        obs, _ = env.reset(seed=seed, options={"case": case})
        done = False
        while not done:
            obs, _, term, trunc, _ = env.step(model.predict(obs, deterministic=True)[0])
            done = term or trunc
        m = episode_metrics(env)
    elif controller in ("rules", "claude"):
        from surgisim.planner.orchestrator import run_planned_episode
        from surgisim.planner.planners import ClaudePlanner, RuleBasedPlanner

        planner = RuleBasedPlanner() if controller == "rules" else ClaudePlanner()

        env.fixed_case = case  # reset() prefers a fixed case over the profile: pins the scenario
        log, m = run_planned_episode(env, planner, profile, seed=seed)
        extra = {"planner_calls": len(log.plans), "stop_reason": log.stop_reason,
                 "mean_planner_latency_s": float(np.mean(log.planner_latency_s)) if log.planner_latency_s else 0.0}
    else:
        raise ValueError(controller)
    m.update({"controller": controller, "scenario": scenario, "seed": seed, "wall_s": time.time() - t0, **extra})
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", default="colon", choices=["colon", "liver"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--controllers", default="scripted,scripted_noshield,rules")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--sac", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/benchmark")
    a = ap.parse_args()

    controllers = a.controllers.split(",")
    if a.sac and "sac" not in controllers:
        controllers.append("sac")
    jobs = [(c, a.organ, s, 900 + i, a.sac) for c in controllers for s in a.scenarios.split(",") for i in range(a.episodes)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)

    from surgisim.eval import summarise

    table = {}
    for c in controllers:
        for s in a.scenarios.split(","):
            sel = [r for r in rows if r["controller"] == c and r["scenario"] == s]
            table[f"{c}/{s}"] = summarise(sel)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes.json").write_text(json.dumps(rows, indent=1))
    (out / "summary.json").write_text(json.dumps(table, indent=1))
    lines = [
        f"# Benchmark ({a.organ}, {a.episodes} episodes per cell)",
        "",
        "| controller | scenario | success | exposure (last 5 s) | tear | injury | slips/ep | blood loss mL | peak grip N | injury damage mean / max |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, s in table.items():
        c, sc = key.split("/")
        lines.append(
            f"| {c} | {sc} | {s['success_rate']:.2f} | {s['mean_exposure_last5s']:.2f} | {s['tear_rate']:.2f} | "
            f"{s['injury_rate']:.2f} | {s['mean_slips']:.2f} | {s['mean_blood_loss_ml']:.2f} | {s['mean_peak_grip_n']:.1f} | "
            f"{s['mean_injury_damage']:.2f} / {s['max_injury_damage']:.2f} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
