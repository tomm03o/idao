"""Train a PlasticLM agent in a text gym with PPO, while it keeps writing its fast memory.

    python scripts/train_rl.py --env frozenlake --ckpt runs/meta --out runs/rl_frozenlake
    python scripts/train_rl.py --env bandit --ckpt runs/meta --out runs/rl_bandit

Before and after training the agent is evaluated (greedy) with and without its
fast memory, so the contribution of slow learning (PPO on adapters) and of
inference-time learning (memory) can be told apart.
"""

import argparse
import json
import os
import time

import torch

from plastic_lm.envs.text_envs import make_env
from plastic_lm.model import PlasticConfig, PlasticLM
from plastic_lm.rl.ppo import PPOConfig, PPOTrainer, evaluate_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="frozenlake", choices=["frozenlake", "cliff", "taxi", "blackjack", "bandit"])
    ap.add_argument("--env_kw", default="{}", help="json kwargs for the env, e.g. '{\"size\": 4}'")
    ap.add_argument("--ckpt", default="runs/meta")
    ap.add_argument("--base", default=None, help="use a plain base model instead of --ckpt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--n_envs", type=int, default=8)
    ap.add_argument("--rollout", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr_memory", type=float, default=0.0)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--kl", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--train_from", type=int, default=12, help="first decoder layer whose adapters train")
    ap.add_argument("--no_memory", action="store_true")
    ap.add_argument("--memory_reset", default="episode")
    ap.add_argument("--reward_scale", type=float, default=1.0)
    ap.add_argument("--eval_episodes", type=int, default=32)
    ap.add_argument("--skip_eval_before", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = args.out or f"runs/rl_{args.env}"
    os.makedirs(out, exist_ok=True)
    env_kw = json.loads(args.env_kw)
    if args.base:
        model = PlasticLM(PlasticConfig(base_model=args.base))
    else:
        model = PlasticLM.load(args.ckpt)
    # the meta-learned adapters become part of the backbone; RL learns in a fresh adapter
    model.consolidate()
    factory = lambda s: make_env(args.env, seed=s, **env_kw)
    log = open(os.path.join(out, "log.jsonl"), "a")

    def evaluate(tag, policy=None):
        res = {}
        for mem in ([True, False] if not args.no_memory else [False]):
            r = evaluate_policy(model, factory, args.eval_episodes, use_memory=mem, n_envs=args.n_envs,
                                memory_reset=args.memory_reset, policy=policy)
            res["memory" if mem else "no_memory"] = r
            print(f"EVAL {tag} memory={mem}: return={r['return']:.3f} success={r['success']:.3f} "
                  f"per_round={ {k: round(v, 2) for k, v in list(r['per_round'].items())[:12]} }", flush=True)
        log.write(json.dumps({"eval": tag, **res}) + "\n")
        log.flush()
        return res

    envs = [factory(args.seed * 1000 + i) for i in range(args.n_envs)]
    cfg = PPOConfig(n_envs=args.n_envs, rollout_steps=args.rollout, epochs=args.epochs, minibatch=args.minibatch,
                    lr_lora=args.lr, lr_memory=args.lr_memory, ent_coef=args.ent, kl_coef=args.kl, gamma=args.gamma,
                    use_memory=not args.no_memory, commit=not args.no_memory, memory_reset=args.memory_reset,
                    train_layers_from=args.train_from, reward_scale=args.reward_scale)
    trainer = PPOTrainer(model, envs, cfg, seed=args.seed)
    if not args.skip_eval_before:
        evaluate("before", trainer.policy)
    t0 = time.time()
    for it in range(args.iters):
        rec = trainer.train_iteration()
        rec["elapsed_min"] = (time.time() - t0) / 60
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    trainer.save(out)
    evaluate("after", trainer.policy)


if __name__ == "__main__":
    main()
