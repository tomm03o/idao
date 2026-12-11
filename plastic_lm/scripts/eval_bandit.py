"""Inference-time learning in the text bandit with FROZEN weights: memory on vs off.

The policy samples its action (exploration); the only thing that can change its
behaviour inside a task is what it writes to and reads from its fast memory.
"""
import argparse
import json

import torch

from plastic_lm.envs.text_envs import make_env
from plastic_lm.model import PlasticLM
from plastic_lm.rl.ppo import LMPolicy, evaluate_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/meta")
    ap.add_argument("--tasks", type=int, default=64)
    ap.add_argument("--report_losses", type=int, default=0)
    ap.add_argument("--out", default="runs/eval_bandit.json")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    m = PlasticLM.load(args.ckpt).eval()
    m.consolidate()
    factory = lambda s: make_env("bandit", seed=s, report_losses=bool(args.report_losses))
    pol = LMPolicy(m, factory(0))
    res = {}
    for mem in (True, False):
        r = evaluate_policy(m, factory, args.tasks, use_memory=mem, greedy=False, n_envs=8, policy=pol)
        res["memory" if mem else "no_memory"] = r
        print("memory" if mem else "no_memory", round(r["return"], 3),
              {k: round(v, 2) for k, v in r["per_round"].items()}, flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
