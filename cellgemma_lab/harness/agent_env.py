"""Episodic environment for agents that do biology WITH CellGemma through the tool box.

An episode = one question about a held-out knockdown whose measurements are hidden from the agent:
  T1 rank_down      "Name the 20 genes most decreased when P is knocked down in K562."
  T2 rank_up        same for increased genes
  T3 gene_direction "After knocking down P, does gene G go up or down?" (G among the strongest measured changes)
  T4 strongest      "Which of these 4 knockdowns changes the transcriptome the most?"
The agent acts with JSON tool calls (harness/tools.py) and ends with {"answer": ...}.
Reward = task score in [0,1] (precision vs measurement / correctness) - cost_per_call * #calls
         - cost_per_model_second * CellGemma seconds spent. Tasks are generated from a perturbation split
         (stable hash): train questions for learning, test questions for evaluation.

Policies plug in via `policy(observation) -> action` where an action is {"tool": name, "args": {...}} or
{"answer": ...}. Included: a scripted policy that combines CellGemma with measured analogues, a
CellGemma-only policy and a random policy -- they validate the environment and give reference scores
an LLM agent trained with RL (e.g. GRPO over full episodes) must beat.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field

import numpy as np

from harness.lab import Lab
from harness.tools import ToolBox


def split_of(p: str) -> str:
    return "train" if int(hashlib.md5(p.encode()).hexdigest(), 16) % 100 < 80 else "test"


@dataclass
class Episode:
    task: str
    question: str
    pert: str | list[str]
    truth: dict
    max_steps: int = 8
    steps: int = 0
    transcript: list = field(default_factory=list)


class CellGemmaAgentEnv:
    def __init__(self, lab: Lab | None = None, split: str = "train", cost_per_call: float = 0.01,
                 cost_per_model_second: float = 0.002, seed: int = 0, cached_only: bool = True):
        self.lab = lab or Lab()
        self.rng = random.Random(seed)
        self.cost_call = cost_per_call
        self.cost_model = cost_per_model_second
        d = self.lab.data
        nde = d.n_de()
        pool = [p for p, n in zip(d.perts, nde) if n >= 30 and split_of(p) == split]
        if cached_only:  # keep episodes cheap: only perturbations whose CellGemma read-out is cached
            cached = {f.stem for f in self.lab.cache_dir.glob("*.npz")}
            pool = [p for p in pool if p in cached]
        self.pool = pool
        self.nde = dict(zip(d.perts, nde))

    def reset(self, task: str | None = None) -> dict:
        task = task or self.rng.choice(["rank_down", "rank_up", "gene_direction", "strongest"])
        d = self.lab.data
        if task == "strongest":
            ps = self.rng.sample(self.pool, 4)
            truth = {"answer": max(ps, key=lambda p: self.nde[p])}
            q = f"Which of these K562 CRISPRi knockdowns changes the transcriptome the most: {', '.join(ps)}?"
            pert = ps
        else:
            p = self.rng.choice(self.pool)
            m = self.lab.measured(p, k=200)
            if task in ("rank_down", "rank_up"):
                key = "down" if task == "rank_down" else "up"
                truth = {"genes": [g for g, _ in m[key][:100]]}
                q = f"Name the 20 genes most {'decreased' if key == 'down' else 'increased'} when {p} is knocked down in K562 cells."
            else:
                cands = [(g, +1) for g, _ in m["up"][:30]] + [(g, -1) for g, _ in m["down"][:30]]
                g, s = self.rng.choice([c for c in cands if c[0] != p])
                truth = {"answer": "up" if s > 0 else "down", "gene": g}
                q = f"After knocking down {p} in K562 cells, does {g} go up or down?"
            pert = p
        self.ep = Episode(task, q, pert, truth)
        hidden = set(pert) if isinstance(pert, list) else {pert}
        self.tools = ToolBox(self.lab, hidden=hidden)
        return {"question": q, "tools": self.tools.specs(), "task": task}

    def step(self, action: dict) -> tuple[dict, float, bool]:
        ep = self.ep
        ep.steps += 1
        if "answer" in action or ep.steps > ep.max_steps:
            score = self._score(action.get("answer"))
            calls = len(self.tools.calls)
            model_s = sum(c["model_s"] for c in self.tools.calls)
            reward = score - self.cost_call * calls - self.cost_model * model_s
            ep.transcript.append({"answer": action.get("answer"), "score": score})
            return {"done": True, "score": score, "calls": calls}, reward, True
        obs = self.tools.call(action["tool"], action.get("args", {}))
        ep.transcript.append({"call": action, "result": obs})
        return {"result": obs}, 0.0, False

    def _score(self, answer) -> float:
        ep = self.ep
        if answer is None:
            return 0.0
        if ep.task in ("rank_down", "rank_up"):
            genes = [str(g).upper() for g in (answer if isinstance(answer, list) else [])][:20]
            if not genes:
                return 0.0
            return len(set(genes) & set(ep.truth["genes"])) / 20.0  # precision@20 against the measured top-100
        return float(str(answer).strip().lower() == str(ep.truth["answer"]).lower() or
                     str(answer).strip().upper() == str(ep.truth["answer"]).upper())


# ------------------------------------------------------------------ reference policies
def scripted_policy(obs_history: list[dict], env: CellGemmaAgentEnv) -> dict:
    """CellGemma prediction, re-ranked with measured responses of the perturbations CellGemma deems similar."""
    ep = env.ep
    n = len(obs_history)
    if ep.task == "strongest":
        if n < len(ep.pert):
            return {"tool": "predict_response", "args": {"gene": ep.pert[n], "k": 50}}
        # predicted effect strength: how peaked CellGemma's read-out is (top-50 mass) -- read from the lab
        strength = {}
        for p in ep.pert:
            pr = env.lab.predict(p)
            strength[p] = float(np.sort(pr["lp_down"])[-50:].mean() + np.sort(pr["lp_up"])[-50:].mean())
        return {"answer": max(strength, key=strength.get)}
    p = ep.pert
    if n == 0:
        return {"tool": "predict_response", "args": {"gene": p, "k": 100}}
    if n == 1:
        return {"tool": "similar_perturbations", "args": {"gene": p, "k": 3}}
    sims = obs_history[1]["result"].get("similar", [])
    if 2 <= n < 2 + len(sims):
        return {"tool": "measured_response", "args": {"gene": sims[n - 2], "k": 100}}
    pred = obs_history[0]["result"]
    key = "down" if ep.task in ("rank_down",) else "up"
    if ep.task == "gene_direction":
        g = ep.truth["gene"]
        up, dn = pred.get("up", []), pred.get("down", [])
        votes = (1 if g in up else 0) - (1 if g in dn else 0)
        for o in obs_history[2:]:
            r = o["result"]
            votes += 0.5 * ((g in r.get("up", [])) - (g in r.get("down", [])))
        return {"answer": "up" if votes > 0 else "down"}
    score = {}
    for rank, g in enumerate(pred.get(key, [])):
        score[g] = score.get(g, 0) + 1.0 / (rank + 1)
    for o in obs_history[2:]:
        for rank, g in enumerate(o["result"].get(key, [])):
            score[g] = score.get(g, 0) + 0.7 / (rank + 1)
    return {"answer": [g for g, _ in sorted(score.items(), key=lambda x: -x[1])[:20]]}


def cellgemma_only_policy(obs_history, env):
    ep = env.ep
    if ep.task == "strongest":
        return scripted_policy(obs_history, env)
    if not obs_history:
        return {"tool": "predict_response", "args": {"gene": ep.pert, "k": 100}}
    pred = obs_history[0]["result"]
    if ep.task == "gene_direction":
        g = ep.truth["gene"]
        return {"answer": "up" if g in pred.get("up", []) and g not in pred.get("down", []) else "down"}
    return {"answer": pred.get("down" if ep.task == "rank_down" else "up", [])[:20]}


def random_policy(obs_history, env):
    ep = env.ep
    rng = env.rng
    if ep.task == "strongest":
        return {"answer": rng.choice(ep.pert)}
    if ep.task == "gene_direction":
        return {"answer": rng.choice(["up", "down"])}
    return {"answer": rng.sample(env.lab.data.genes, 20)}


def evaluate_policy(policy, n: int = 100, split: str = "test", seed: int = 0) -> dict:
    env = CellGemmaAgentEnv(split=split, seed=seed)
    by_task: dict[str, list] = {}
    rewards = []
    for _ in range(n):
        obs = env.reset()
        hist: list[dict] = []
        while True:
            a = policy(hist, env)
            o, r, done = env.step(a)
            if done:
                by_task.setdefault(env.ep.task, []).append(o["score"])
                rewards.append(r)
                break
            hist.append(o)
    return {"n": n, "pool": len(env.pool), "mean_reward": float(np.mean(rewards)),
            "score_by_task": {k: float(np.mean(v)) for k, v in by_task.items()}}


if __name__ == "__main__":
    for name, pol in (("scripted_cellgemma_plus_analogues", scripted_policy), ("cellgemma_only", cellgemma_only_policy),
                      ("random", random_policy)):
        print(name, json.dumps(evaluate_policy(pol, n=120)), flush=True)
