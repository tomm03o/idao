"""Evaluation protocol shared by training, benchmarks and the planner demo.

An episode is a *success* when, over the last 5 s, the mean exposure of the
target is >= the configured threshold, and no tear or grasp injury occurred.
Metrics are aggregated over a fixed list of seeds so that every controller
sees exactly the same virtual patients.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from .envs.retraction import RetractionConfig, TissueRetractionEnv


def episode_metrics(env: TissueRetractionEnv) -> dict:
    info = env._info()
    last = env.exposure_hist[-int(round(5.0 / env.cfg.control_dt)) :] or [0.0]
    exp_last = float(np.mean(last))
    torn = bool(info["torn"])
    injured = bool(env.injury.injured)
    return {
        "exposure_last5s": exp_last,
        "success": bool(exp_last >= env.cfg.success_exposure and not torn and not injured),
        "torn": torn,
        "injured": injured,
        "slips": int(info["slips"]),
        "blood_loss_ml": float(info["blood_loss_ml"]),
        "peak_grip_n": float(env.injury.peak_force_n),
        "injury_damage": float(env.injury.damage),
        "shield": dict(info["shield_interventions"]),
        "steps": env.step_count,
    }


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    agg_shield: dict[str, float] = {}
    for r in rows:
        for k, v in r["shield"].items():
            agg_shield[k] = agg_shield.get(k, 0) + v / n
    return {
        "episodes": n,
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "mean_exposure_last5s": float(np.mean([r["exposure_last5s"] for r in rows])),
        "tear_rate": float(np.mean([r["torn"] for r in rows])),
        "injury_rate": float(np.mean([r["injured"] for r in rows])),
        "mean_slips": float(np.mean([r["slips"] for r in rows])),
        "mean_blood_loss_ml": float(np.mean([r["blood_loss_ml"] for r in rows])),
        "mean_peak_grip_n": float(np.mean([r["peak_grip_n"] for r in rows])),
        "mean_injury_damage": float(np.mean([r["injury_damage"] for r in rows])),
        "max_injury_damage": float(np.max([r["injury_damage"] for r in rows])),
        "shield_interventions_per_episode": {k: round(v, 2) for k, v in sorted(agg_shield.items())},
    }


def evaluate_policy_fn(
    policy: Callable[[np.ndarray], np.ndarray],
    organ: str = "colon",
    seeds: Iterable[int] = range(500, 520),
    config: RetractionConfig | None = None,
) -> dict:
    cfg = config or RetractionConfig(organ=organ)
    rows = []
    for s in seeds:
        env = TissueRetractionEnv(cfg)
        obs, _ = env.reset(seed=int(s))
        done = False
        while not done:
            obs, _, term, trunc, _ = env.step(policy(obs))
            done = term or trunc
        m = episode_metrics(env)
        m["seed"] = int(s)
        rows.append(m)
        env.close()
    return {"summary": summarise(rows), "episodes": rows}


def evaluate_scripted(organ: str = "colon", seeds: Iterable[int] = range(500, 520), grip_n: float = 6.0,
                      config: RetractionConfig | None = None) -> dict:
    from .control.skills import scripted_retraction

    cfg = config or RetractionConfig(organ=organ)
    rows = []
    for s in seeds:
        env = TissueRetractionEnv(cfg)
        env.reset(seed=int(s))
        scripted_retraction(env, grip_n=grip_n)
        # finish the episode if the script stopped early (e.g. failed grasp)
        while env.step_count < env.max_steps and not env.tear.torn and not env.injury.injured:
            env.step(np.array([0.0, 0.0, 0.0, -1.0 if env.grasped_vid is None else -0.5 + 1.5 * grip_n / 40.0]))
        m = episode_metrics(env)
        m["seed"] = int(s)
        rows.append(m)
        env.close()
    return {"summary": summarise(rows), "episodes": rows}
