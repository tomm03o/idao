"""Continuous reinforcement learning of CellGemma's gene-choice head against measured cell responses.

Environment  one CRISPRi knockdown p (Replogle K562). State = CellGemma's cached residual streams at the
             first '+' and '▁-' decision positions (+ the target's KG-neighbour context vector).
Action       a ranked list of K up genes and K down genes, sampled without replacement from the policy
             (Plackett-Luce, i.e. Gumbel-top-K on the logits) -- the same object CellGemma emits.
Reward       DCG-weighted measured specific residual of the chosen genes:
                 R = [sum_i w_i s_p(U_i) - sum_i w_i s_p(D_i)] / (sum_i w_i * mean|s_p|),  w_i = 1/log2(i+2)
             s_p = measured delta(p) minus the mean response over TRAINING perturbations. R > 0 means the list
             points at genes that really move in the predicted direction, beyond the generic response.
Update       group-relative advantage (G samples per p, as in GRPO), REINFORCE on exact Plackett-Luce
             log-probs, plus an exact KL(pi || pi_CellGemma) over the full 19.7K-gene softmax.
Continuous   runs for --steps, or forever with --forever: every --reload steps it re-reads the read-out
             directory, so perturbations collected meanwhile join the pool (stable hash split), and a
             prioritised curriculum samples hard perturbations more often (EMA of reward). Keeps the best
             adapter on the validation split; reports test benchmarks of base vs adapted at every eval.

Usage: python rl/train_continuous.py --steps 1500 --rank 16 --kg
       python rl/train_continuous.py --forever --kg          # keeps going while readouts are being collected
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg.paths import RESULTS  # noqa: E402
from rl.adapter import ResidualAdapter  # noqa: E402
from rl.state_cache import load_state_cache  # noqa: E402

OUT = RESULTS / "rl"


def split_of(p: str) -> str:
    h = int(hashlib.md5(p.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def pl_sample(z: torch.Tensor, k: int, n: int, temp: float = 1.0) -> torch.Tensor:
    """n Plackett-Luce rankings of length k from logits z [V] via Gumbel-top-k. Returns [n, k] indices."""
    g = -torch.log(-torch.log(torch.rand(n, z.shape[-1]).clamp(1e-20, 1.0)))
    return torch.topk(z.unsqueeze(0) / temp + g, k, dim=-1).indices


def pl_logprob(logp: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Exact log-prob of rankings idx [n,k] under softmax log-probs logp [V]."""
    lp = logp[idx]                                   # [n, k]
    p = lp.exp()
    used = torch.cumsum(p, -1) - p                   # mass already removed before position i
    return (lp - torch.log1p(-used.clamp(max=1 - 1e-6))).sum(-1)


class Env:
    def __init__(self, dataset: str, k: int, target_bonus: float = 0.0):
        self.dataset, self.k = dataset, k
        self.target_bonus = target_bonus
        self.w = torch.tensor([1.0 / math.log2(i + 2) for i in range(k)])
        self.reload()

    def reload(self):
        self.sc = load_state_cache(self.dataset)
        sp = [split_of(p) for p in self.sc.perts]
        self.idx = {s: [i for i, x in enumerate(sp) if x == s] for s in ("train", "val", "test")}
        ms = self.sc.true[self.idx["train"]].mean(0)
        self.spec = torch.from_numpy(self.sc.true - ms)               # [P, G] over measured genes
        V = self.sc.W.shape[0]
        self.spec_vocab = torch.zeros(len(self.sc.perts), V)          # measured genes placed in vocab space
        self.spec_vocab[:, self.sc.gidx] = self.spec
        self.scale = self.spec.abs().mean(1)

    def reward(self, p: int, up: torch.Tensor, dn: torch.Tensor) -> torch.Tensor:
        s = self.spec_vocab[p]
        r = (s[up] * self.w).sum(-1) - (s[dn] * self.w).sum(-1)
        r = r / (self.w.sum() * self.scale[p] + 1e-9)
        t = self.sc.target_row[p]
        if self.target_bonus and t >= 0:
            # CRISPRi must lower its own target: reward placing it early in the DOWN list (DCG weight of its
            # rank), penalise putting it in the UP list. Fixes the B4 regression seen with reward = residual only.
            hit_dn = ((dn == t).float() * self.w).sum(-1)
            hit_up = ((up == t).float() * self.w).sum(-1)
            r = r + self.target_bonus * (hit_dn - hit_up)
        return r


def policy_logp(adapter, env: Env, p_idx: torch.Tensor, which: str) -> torch.Tensor:
    sc = env.sc
    h = sc.h_up[p_idx] if which == "up" else sc.h_down[p_idx]
    h2 = adapter(h, sc.kg_ctx[p_idx], which) if adapter is not None else h
    return torch.log_softmax(sc.logits(h2), -1)


@torch.no_grad()
def evaluate(adapter, env: Env, split: str) -> dict:
    """Deterministic metrics on a split: greedy top-K lists and the benchmark-style direction/effect scores."""
    ids = torch.tensor(env.idx[split])
    if len(ids) == 0:
        return {}
    out = {}
    for name, ad in (("base", None), ("adapted", adapter)):
        lu = policy_logp(ad, env, ids, "up")
        ld = policy_logp(ad, env, ids, "down")
        R, up_ok, dn_ok = [], [], []
        for j, p in enumerate(ids.tolist()):
            meas_u = lu[j][env.sc.gidx]
            meas_d = ld[j][env.sc.gidx]
            s = env.spec[p]
            U = torch.topk(lu[j], env.k).indices
            D = torch.topk(ld[j], env.k).indices
            R.append(float(env.reward(p, U, D)))
            up_ok.append(float((s[torch.topk(meas_u, 50).indices] > 0).float().mean()))
            dn_ok.append(float((s[torch.topk(meas_d, 50).indices] < 0).float().mean()))
        out[name] = {"greedy_reward": float(np.mean(R)), "dir_up": float(np.mean(up_ok)), "dir_down": float(np.mean(dn_ok))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="k562")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--forever", action="store_true")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--kg", action="store_true")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=0.02, help="KL(pi || pi_CellGemma) weight")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--reload", type=int, default=500)
    ap.add_argument("--curriculum", type=float, default=0.5, help="share of batch drawn by difficulty")
    ap.add_argument("--target-bonus", type=float, default=0.0, help="reward for ranking the knocked-down gene as down")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tag = args.tag or f"r{args.rank}{'_kg' if args.kg else ''}"
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    env = Env(args.dataset, args.k, args.target_bonus)
    adapter = ResidualAdapter(rank=args.rank, use_kg=args.kg)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)
    log = open(out / "log.jsonl", "a")
    ema = {}
    best = -1e9
    rng = np.random.default_rng(args.seed)
    step = 0
    print(f"pool: train {len(env.idx['train'])} val {len(env.idx['val'])} test {len(env.idx['test'])}", flush=True)
    while args.forever or step < args.steps:
        step += 1
        if args.forever and step % args.reload == 0:
            n_before = len(env.sc.perts)
            env.reload()
            if len(env.sc.perts) != n_before:
                print(f"reloaded pool: {n_before} -> {len(env.sc.perts)} perturbations", flush=True)
        tr = env.idx["train"]
        n_cur = int(args.batch * args.curriculum)
        e = np.array([ema.get(i, 0.0) for i in tr])
        pr = np.exp(-(e - e.mean()) / (e.std() + 1e-6))
        pr /= pr.sum()
        batch = list(rng.choice(tr, n_cur, p=pr)) + list(rng.choice(tr, args.batch - n_cur))
        b = torch.tensor(batch)
        lu = policy_logp(adapter, env, b, "up")
        ld = policy_logp(adapter, env, b, "down")
        with torch.no_grad():
            l0u = policy_logp(None, env, b, "up")
            l0d = policy_logp(None, env, b, "down")
        loss_pg, rewards = 0.0, []
        for j, p in enumerate(batch):
            with torch.no_grad():
                U = pl_sample(lu[j].detach(), args.k, args.group, args.temp)
                D = pl_sample(ld[j].detach(), args.k, args.group, args.temp)
                R = env.reward(p, U, D)
                A = (R - R.mean()) / (R.std() + 1e-6)
            logp = pl_logprob(lu[j], U) + pl_logprob(ld[j], D)
            loss_pg = loss_pg - (A * logp).mean() / args.k
            rewards.append(float(R.mean()))
            ema[p] = 0.9 * ema.get(p, float(R.mean())) + 0.1 * float(R.mean())
        kl = ((lu.exp() * (lu - l0u)).sum(-1) + (ld.exp() * (ld - l0d)).sum(-1)).mean()
        loss = loss_pg / len(batch) + args.beta * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        rec = {"step": step, "reward": float(np.mean(rewards)), "kl": float(kl), "loss": float(loss)}
        if step % args.eval_every == 0:
            rec["val"] = evaluate(adapter, env, "val")
            rec["test"] = evaluate(adapter, env, "test")
            score = rec["val"]["adapted"]["greedy_reward"]
            torch.save({"state": adapter.state_dict(), "args": vars(args), "step": step}, out / "adapter_latest.pt")
            if score > best:
                best = score
                torch.save({"state": adapter.state_dict(), "args": vars(args), "step": step}, out / "adapter_best.pt")
            print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    print("done; best val greedy reward", best)


if __name__ == "__main__":
    main()
