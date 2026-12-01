#!/usr/bin/env python3
"""Train a retraction policy with SAC, seeded with scripted demonstrations.

Pipeline
  1. Collect expert demonstrations (scripted skills through the safety
     shield) on randomly sampled virtual patients, in parallel.
  2. Seed the SAC replay buffer with them (RL from demonstrations: the
     critic sees successful trajectories from step 0, which removes the
     exploration bottleneck of grasping a deformable edge).
  3. Train SAC on parallel environments, each episode a new patient drawn
     from the diagnostics-conditioned population.
  4. Periodically evaluate on a fixed held-out patient set; keep the best.

Usage
  python scripts/train_sac.py --organ colon --steps 150000 --out runs/sac_colon
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np


def make_env(organ: str, seed: int, shield: bool = True, reward_kw: dict | None = None):
    def _thunk():
        from surgisim.envs.retraction import RetractionConfig, TissueRetractionEnv

        env = TissueRetractionEnv(RetractionConfig(organ=organ, shield=shield, **(reward_kw or {})))
        env.reset(seed=seed)
        return env

    return _thunk


def collect_demo(args: tuple[str, int, dict]) -> dict[str, np.ndarray]:
    organ, seed, reward_kw = args
    from surgisim.control.skills import scripted_retraction
    from surgisim.envs.retraction import RetractionConfig, TissueRetractionEnv
    from surgisim.envs.wrappers import TransitionRecorder

    rng = np.random.default_rng(seed)
    env = TransitionRecorder(TissueRetractionEnv(RetractionConfig(organ=organ, **reward_kw)))
    env.reset(seed=seed)
    grip = float(rng.uniform(4.0, 9.0))  # diversity in the demonstrations
    scripted_retraction(env, grip_n=grip)
    return env.log.arrays()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--organ", default="colon", choices=["colon", "liver"])
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--demo-episodes", type=int, default=24)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/sac")
    ap.add_argument("--grip-cost", type=float, default=0.0025, help="reward cost per newton of grip")
    ap.add_argument("--shield-penalty", type=float, default=0.0, help="reward cost per grip-cap/tension override")
    ap.add_argument("--workspace-penalty", type=float, default=0.0)
    a = ap.parse_args()

    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    torch.set_num_threads(1)
    reward_kw = {"grip_cost_per_n": a.grip_cost, "shield_penalty": a.shield_penalty, "workspace_penalty": a.workspace_penalty}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1) demonstrations ---------------------------------------------------
    with mp.get_context("spawn").Pool(a.n_envs) as pool:
        demos = pool.map(collect_demo, [(a.organ, 10_000 + i, reward_kw) for i in range(a.demo_episodes)])
    n_demo = sum(len(d["reward"]) for d in demos)
    print(f"[{time.time() - t0:6.0f}s] collected {a.demo_episodes} demos, {n_demo} transitions", flush=True)

    # 2) SAC with demo-seeded buffer ----------------------------------------
    venv = VecMonitor(SubprocVecEnv([make_env(a.organ, a.seed * 1000 + i, reward_kw=reward_kw) for i in range(a.n_envs)], start_method="spawn"))
    model = SAC(
        "MlpPolicy",
        venv,
        learning_rate=3e-4,
        buffer_size=400_000,
        batch_size=512,
        gamma=0.98,
        tau=0.01,
        train_freq=1,
        gradient_steps=1,
        learning_starts=2_000,
        ent_coef="auto",
        policy_kwargs={"net_arch": [256, 256, 256]},
        seed=a.seed,
        verbose=0,
        device="cpu",
    )
    rb = model.replay_buffer
    flat = {k: np.concatenate([d[k] for d in demos]) for k in demos[0]}
    n = (len(flat["reward"]) // a.n_envs) * a.n_envs
    for k in range(0, n, a.n_envs):
        sl = slice(k, k + a.n_envs)
        term, trunc = flat["terminated"][sl], flat["truncated"][sl]
        # SB3 keeps "TimeLimit.truncated" so it bootstraps through time limits
        infos = [{"TimeLimit.truncated": bool(tr and not te)} for te, tr in zip(term, trunc)]
        rb.add(flat["obs"][sl], flat["next_obs"][sl], flat["action"][sl], flat["reward"][sl], term | trunc, infos)
    print(f"[{time.time() - t0:6.0f}s] replay buffer seeded with {n} demonstration transitions", flush=True)

    # 3) training with periodic held-out evaluation --------------------------
    from surgisim.eval import evaluate_policy_fn

    history: list[dict] = []
    best = {"score": -np.inf}

    class EvalCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.next_eval = a.eval_every

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_eval:
                self.next_eval += a.eval_every
                res = evaluate_policy_fn(
                    lambda o: self.model.predict(o, deterministic=True)[0],
                    organ=a.organ,
                    seeds=range(500, 500 + a.eval_episodes),
                )
                res["timesteps"] = self.num_timesteps
                res["wall_s"] = time.time() - t0
                history.append(res)
                print(f"[{res['wall_s']:6.0f}s] t={self.num_timesteps} " + json.dumps(res["summary"]), flush=True)
                score = res["summary"]["success_rate"] + 0.5 * res["summary"]["mean_exposure_last5s"]
                if score > best["score"]:
                    best["score"] = score
                    self.model.save(out / "best_model")
                (out / "eval_history.json").write_text(json.dumps(history, indent=1))
            return True

    model.learn(total_timesteps=a.steps, callback=EvalCallback(), log_interval=10)
    model.save(out / "final_model")
    (out / "eval_history.json").write_text(json.dumps(history, indent=1))
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    print(f"[{time.time() - t0:6.0f}s] done", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
