"""Lab-in-the-loop gym: choose which knockdown experiments to run so that the responses of a set of TARGET genes
(never measured themselves) become predictable.

State      measured evidence (K562Essential training genes at start) + the set of candidate experiments
           (genes measured in K562GenomeWide, hidden until 'bought'; target/val genes are never candidates)
Action     a batch of B candidate genes to measure
Effect     their genome-wide responses are revealed, mapped to K562Essential space (ridge map fitted on genes
           measured in both screens within the training split) and added as evidence
Reward     improvement of the objective (mean of top-20-DE Pearson and specific Pearson on the targets) of a
           fast graph learner (STRING>=700 U CellGemma-KG weighted neighbour average)
Policies   random | coverage (greedy: neighbours of targets with the fewest measured neighbours) |
           uncertainty (expected variance reduction under the neighbour model) | cg_diversity (k-center in
           CellGemma token space restricted to target neighbourhoods) | oracle_peek is NOT provided (no cheating).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import datasets as DS  # noqa: E402
from cg import kg  # noqa: E402
from cg import string_db as SD  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from srl.benchmark import Task  # noqa: E402
from srl.metrics import evaluate  # noqa: E402


class LabGym:
    def __init__(self, split_targets: str = "test", batch: int = 25, budget: int = 400, seed: int = 0,
                 start_n: int | None = None):
        """start_n: if given, the lab starts knowing only `start_n` random training genes; the other training genes
        become buyable experiments too (low-data regime: which knockdowns to screen first)."""
        self.task = Task("K562Essential", split="gene")
        self.ps = self.task.ps
        self.gw = DS.load("K562GenomeWide")
        self.batch, self.budget = batch, budget
        self.rng = np.random.default_rng(seed)
        tr = self.task.idx["train"]
        all_train = [self.ps.perts[i] for i in tr]
        if start_n:
            r0 = np.random.default_rng(1000 + seed)
            self.train_genes = list(r0.choice(all_train, start_n, replace=False))
            self.buyable_ess = [g for g in all_train if g not in set(self.train_genes)]
        else:
            self.train_genes = all_train
            self.buyable_ess = []
        self.targets = [self.ps.perts[i] for i in self.task.idx[split_targets]]
        self.target_rows = self.task.idx[split_targets]
        excluded = {self.ps.perts[i] for s in ("val", "test") for i in self.task.idx[s]}
        # graph
        s700 = SD.graph("combined_score", 700)
        adj = kg.adjacency()
        self.nb = {}
        for g in set(self.targets) | set(self.gw.perts) | set(self.train_genes):
            self.nb[g] = set(adj.get(g, ())) | set(s700.get(g, {}))
        # map GW -> essential space on shared training genes
        cols = np.array([self.gw.gene_index(g) if self.gw.gene_index(g) is not None else -1 for g in self.ps.genes])
        ok = cols >= 0
        def gw_vec(g):
            v = np.zeros(len(self.ps.genes), np.float32)
            v[ok] = np.nan_to_num(self.gw.shrunk[self.gw.index(g), cols[ok]])
            return v
        shared = [g for g in self.train_genes if g in self.gw._pi]
        A = np.stack([gw_vec(g) for g in shared])
        B = np.nan_to_num(self.ps.shrunk[[self.ps.index(g) for g in shared]])
        # per-gene scalar calibration (slope) is robust with 8K genes and ~1.4K shared perturbations
        self.slope = ((A * B).sum(0) + 1e-6) / ((A * A).sum(0) + 1e-3)
        self.gw_vec = lambda g: gw_vec(g) * self.slope
        self.candidates = [g for g in self.gw.perts if g not in excluded and g not in set(all_train)
                           and self.gw.n_sig[self.gw.index(g)] >= 1] + self.buyable_ess
        self.buyable_ess_set = set(self.buyable_ess)
        # inverse index: candidate -> targets it neighbours (policies need it at every step)
        self.touches = {c: [t for t in self.targets if c in self.nb.get(t, ())] for c in self.candidates}
        self.reset()

    # ---------------------------------------------------------------- gym API
    def reset(self) -> dict:
        self.evidence = {g: np.nan_to_num(self.ps.shrunk[self.ps.index(g)]) for g in self.train_genes}
        self.src = {g: "ess" for g in self.train_genes}
        self.strength = {g: float(self.ps.n_sig[self.ps.index(g)]) for g in self.train_genes}
        self.bought: list[str] = []
        self.mean = np.mean(list(self.evidence.values()), 0)
        if not hasattr(self, "w_gw"):
            self._calibrate()
        self.score = self._evaluate()
        return self.observation()

    def _calibrate(self, n: int = 400):
        """Leave-one-out on TRAINING genes only (never candidates, never targets):
        gamma: neighbour weight ~ (1 + n_sig)^gamma ; w_gw: weight of genome-wide evidence relative to essential,
        estimated by replacing half of each training gene's neighbours with their own genome-wide measurement."""
        rng = np.random.default_rng(1)
        tr = [g for g in self.train_genes if self.ps.n_sig[self.ps.index(g)] >= 10]
        sample = list(rng.choice(tr, min(n, len(tr)), replace=False))
        rows = np.array([self.ps.index(g) for g in sample])
        best = None
        for gamma in (0.0, 0.25, 0.5, 0.75, 1.0):
            for w_gw in (0.0, 0.1, 0.25, 0.5, 1.0):
                P = []
                for g in sample:
                    vs, ws = [], []
                    for q in self.nb.get(g, ()):
                        if q == g or q not in self.evidence:
                            continue
                        base_w = (1 + self.strength[q]) ** gamma
                        if q in self.gw._pi and rng.random() < 0.5:
                            vs.append(self.gw_vec(q))
                            ws.append(w_gw * (1 + self.gw.n_sig[self.gw.index(q)]) ** gamma)
                        else:
                            vs.append(self.evidence[q])
                            ws.append(base_w)
                    ws = np.array(ws)
                    P.append((np.array(vs) * ws[:, None]).sum(0) / ws.sum() if len(vs) and ws.sum() > 0 else self.mean)
                r = evaluate(np.stack(P), self.ps.lfc[rows], self.ps.se[rows], self.mean)
                obj = (r["pearson_delta_de20"] + r["specific_de200"]) / 2
                if best is None or obj > best[0]:
                    best = (obj, gamma, w_gw)
        _, self.gamma, self.w_gw = best
        self.calibration = {"loo_objective": best[0], "gamma": self.gamma, "w_gw": self.w_gw}

    def observation(self) -> dict:
        return {"targets": self.targets, "n_measured": len(self.evidence), "bought": list(self.bought),
                "remaining_budget": self.budget - len(self.bought), "available": [c for c in self.candidates if c not in self.evidence],
                "score": self.score}

    def step(self, genes: list[str]) -> tuple[dict, float, bool]:
        genes = [g for g in genes if g in set(self.candidates) and g not in self.evidence][: self.batch]
        for g in genes:
            if g in self.buyable_ess_set:           # experiment in the essential screen itself
                self.evidence[g] = np.nan_to_num(self.ps.shrunk[self.ps.index(g)])
                self.src[g] = "ess"
                self.strength[g] = float(self.ps.n_sig[self.ps.index(g)])
            else:
                self.evidence[g] = self.gw_vec(g)
                self.src[g] = "gw"
                self.strength[g] = float(self.gw.n_sig[self.gw.index(g)])
            self.bought.append(g)
        new = self._evaluate()
        reward = new["objective"] - self.score["objective"]
        self.score = new
        done = len(self.bought) >= self.budget
        return self.observation(), reward, done

    # ---------------------------------------------------------------- fast learner
    def _predict(self, g: str) -> np.ndarray:
        """Reliability-weighted neighbour average (weights calibrated on training genes, see _calibrate)."""
        vs, ws = [], []
        for q in self.nb.get(g, ()):
            if q in self.evidence:
                w = (1 + self.strength[q]) ** self.gamma * (self.w_gw if self.src[q] == "gw" else 1.0)
                if w > 0:
                    vs.append(self.evidence[q])
                    ws.append(w)
        if not vs:
            return self.mean
        ws = np.array(ws)
        return (np.array(vs) * ws[:, None]).sum(0) / ws.sum()

    def _evaluate(self) -> dict:
        P = np.stack([self._predict(g) for g in self.targets])
        r = evaluate(P, self.ps.lfc[self.target_rows], self.ps.se[self.target_rows], self.mean)
        r["objective"] = (r["pearson_delta_de20"] + r["specific_de200"]) / 2
        return r


# -------------------------------------------------------------------- policies
def policy_random(gym: LabGym):
    av = gym.observation()["available"]
    return list(gym.rng.choice(av, min(gym.batch, len(av)), replace=False))


def policy_coverage(gym: LabGym):
    """Greedy: each pick maximises sum over targets of 1/(1 + #measured neighbours) it would touch."""
    av = set(gym.observation()["available"])
    cnt = {t: sum(1 for q in gym.nb.get(t, ()) if q in gym.evidence) for t in gym.targets}
    picks = []
    for _ in range(gym.batch):
        best, bv = None, 0.0
        for c in av:
            v = sum(1.0 / (1 + cnt[t]) for t in gym.touches[c])
            if v > bv:
                best, bv = c, v
        if best is None:
            break
        picks.append(best)
        av.discard(best)
        for t in gym.touches[best]:
            cnt[t] += 1
    return picks


def policy_uncertainty(gym: LabGym):
    """Neighbour-average variance proxy: targets whose measured neighbours disagree most get priority; pick the
    candidate neighbours of the most uncertain targets (weighted by how many uncertain targets they touch)."""
    unc = {}
    for t in gym.targets:
        vs = [gym.evidence[q] for q in gym.nb.get(t, ()) if q in gym.evidence]
        unc[t] = 1.0 if len(vs) < 2 else float(np.mean(np.var(np.stack(vs), 0)) / (len(vs)) * 1e3)
    av = set(gym.observation()["available"])
    score = {c: sum(unc[t] for t in gym.touches[c]) for c in av}
    return [c for c, s in sorted(score.items(), key=lambda kv: -kv[1])[: gym.batch] if s > 0]


def policy_cg_diversity(gym: LabGym):
    """k-center in CellGemma token space over candidates that neighbour at least one target."""
    from srl import views as V

    av = [c for c in gym.observation()["available"] if gym.touches[c]]
    if not av:
        return policy_random(gym)
    F = V.vocab_view("cg_token", av)
    meas = [g for g in gym.evidence if g in set(gym.bought)]
    M = V.vocab_view("cg_token", meas) if meas else np.zeros((0, F.shape[1]), np.float32)
    dmin = np.full(len(av), 2.0) if len(M) == 0 else (1 - (F @ M.T)).min(1)
    picks = []
    for _ in range(min(gym.batch, len(av))):
        j = int(np.argmax(dmin))
        picks.append(av[j])
        dmin = np.minimum(dmin, 1 - F @ F[j])
        dmin[j] = -1
    return picks


POLICIES = {"random": policy_random, "coverage": policy_coverage, "uncertainty": policy_uncertainty,
            "cg_diversity": policy_cg_diversity}


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--start-n", type=int, default=0)
    ap.add_argument("--budget", type=int, default=400)
    a = ap.parse_args()
    curves = {}
    for name, pol in POLICIES.items():
        reps = 3
        runs = []
        for rep in range(reps):
            gym = LabGym(seed=rep, start_n=a.start_n or None, budget=a.budget)
            obs = gym.reset()
            if rep == 0 and name == "random":
                print("calibration (training genes only):", gym.calibration, flush=True)
            curve = [(0, gym.score["objective"], gym.score["pearson_delta_de20"], gym.score["specific_de200"])]
            done = False
            while not done:
                obs, r, done = gym.step(pol(gym))
                curve.append((len(gym.bought), gym.score["objective"], gym.score["pearson_delta_de20"], gym.score["specific_de200"]))
            runs.append(curve)
        curves[name] = np.mean(np.array(runs, dtype=float), 0).tolist()
        c = curves[name]
        print(f"{name:14s} start {c[0][1]:.4f} -> after {int(c[-1][0])} experiments {c[-1][1]:.4f} "
              f"(de20 {c[-1][2]:.3f}, specific {c[-1][3]:.3f})", flush=True)
    out = RESULTS / "gyms"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"lab_gym_curves_start{a.start_n or 'full'}.json").write_text(json.dumps(curves, indent=1))


if __name__ == "__main__":
    main()
