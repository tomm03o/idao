"""Head-to-head benchmark on identical splits: baselines from the literature vs multi-view KRR (and later SRL).

Tasks
  T1  unseen perturbation in K562 (K562Essential): the test gene was never perturbed in ANY dataset we train on.
      Views allowed: CellGemma weights, KG, training-data co-variation, CellGemma read-outs (leak caveat: CellGemma
      was fine-tuned on Replogle K562; reported separately as 'cg_readout views').
  T1m same, unseen-MODULE split (whole KG modules held out).
  T2  new cell context: predict K562 response of a test gene that WAS measured in RPE1/HepG2/Jurkat.
Training targets: empirical-Bayes shrunk LFC (cg/datasets.py). Evaluation: raw LFC (srl/metrics.py).
Hyper-parameters of every method are chosen on the validation split; test is touched once at the end.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import datasets as DS  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from cg.splits import gene_split, module_split  # noqa: E402
from srl import views as V  # noqa: E402
from srl.metrics import evaluate  # noqa: E402
from srl.models import KGNeighbours, LinearAhlmannEltze, MeanBaseline, MultiViewKRR  # noqa: E402

OUT = RESULTS / "srl"


def objective(r: dict) -> float:
    return (r["pearson_delta_de20"] + r["specific_de200"] + (1 - 2 * r["retrieval_rank"])) / 3


class Task:
    def __init__(self, target: str = "K562Essential", split: str = "gene", strong_only_eval: bool = True,
                 cross_context: bool = False):
        self.ps = DS.load(target)
        perts = self.ps.perts
        if split == "gene":
            lab = {p: gene_split(p) for p in perts}
        else:
            lab = module_split(tuple(perts))
        strong = self.ps.strong
        self.idx = {s: np.array([i for i, p in enumerate(perts) if lab[p] == s]) for s in ("train", "val", "test")}
        # train on everything in the train split (weak perturbations are informative 'near-zero' responses);
        # validate/test on strong perturbations (weak ones have no signal to predict) unless asked otherwise
        if strong_only_eval:
            for s in ("val", "test"):
                self.idx[s] = np.array([i for i in self.idx[s] if strong[i]])
        self.genes_readout = self.ps.genes
        self.Y = np.nan_to_num(self.ps.shrunk)
        self.raw = self.ps.lfc
        self.se = self.ps.se
        self.cross_context = cross_context
        self.name = f"{target}_{split}{'_T2' if cross_context else ''}"

    def views(self, use_cg_readout: bool = True) -> tuple[dict[str, np.ndarray], dict]:
        perts = self.ps.perts
        F = {"cg_token": V.vocab_view("cg_token", perts), "cg_ple_upper": V.vocab_view("cg_ple_upper", perts),
             "kg_heat": V.kg_heat_view(perts),
             "expr_cov": V.expr_cov_view(perts, self.Y[self.idx["train"]], self.genes_readout)}
        info = {}
        if use_cg_readout:
            S, Z, have = V.cg_readout_views(perts, self.genes_readout)
            F["cg_state"], F["cg_readout"] = S, Z
            info["cg_readout_coverage"] = {s: float(have[self.idx[s]].mean()) for s in self.idx}
        if self.cross_context:
            others = [DS.load(n) for n in ("RPE1Essential", "HepG2Essential", "JurkatEssential")]
            F["cross_context"] = V.cross_context_view(perts, others, self.genes_readout)
            info["cross_context_coverage"] = {s: float((np.abs(F["cross_context"][self.idx[s]]).sum(1) > 0).mean()) for s in self.idx}
        return F, info

    def score(self, pred: np.ndarray, split: str, train_mean: np.ndarray) -> dict:
        ix = self.idx[split]
        return evaluate(pred, self.raw[ix], self.se[ix], train_mean)


def tune_krr(task: Task, F: dict, views: list[str], sweeps: int = 3) -> tuple[MultiViewKRR, dict]:
    tr, va = task.idx["train"], task.idx["val"]
    Ytr = task.Y[tr]
    m = Ytr.mean(0)
    grid_w = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    grid_l = [0.03, 0.1, 0.3, 1.0, 3.0]
    w = {v: 1.0 for v in views}
    lam = 0.3
    cache: dict = {}

    def run(wd, l):
        key = (tuple(sorted(wd.items())), l)
        if key not in cache:
            if not any(wd.values()):
                cache[key] = -1e9
            else:
                mdl = MultiViewKRR(wd, l).fit(Ytr, F=F, tr_idx=tr)
                cache[key] = objective(task.score(mdl.predict(len(va), te_idx=va), "val", m))
        return cache[key]

    best = run(w, lam)
    for _ in range(sweeps):
        improved = False
        for v in views:
            for c in grid_w:
                cand = dict(w, **{v: c})
                s = run(cand, lam)
                if s > best + 1e-5:
                    best, w, improved = s, cand, True
        for l in grid_l:
            s = run(w, l)
            if s > best + 1e-5:
                best, lam, improved = s, l, True
        if not improved:
            break
    return MultiViewKRR(w, lam).fit(Ytr, F=F, tr_idx=tr), {"weights": w, "lambda": lam, "val_objective": best}


def run_task(task: Task, use_cg_readout: bool) -> dict:
    t0 = time.time()
    F, info = task.views(use_cg_readout)
    tr, va, te = task.idx["train"], task.idx["val"], task.idx["test"]
    Ytr = task.Y[tr]
    m = Ytr.mean(0)
    genes = task.ps.perts
    res = {"task": task.name, "n": {s: int(len(v)) for s, v in task.idx.items()}, "info": info, "methods": {}}
    res["methods"]["mean"] = {"test": task.score(MeanBaseline().fit(Ytr).predict(len(te)), "test", m)}
    # Ahlmann-Eltze linear: tune k, lambda on val
    best = None
    for k, lam in itertools.product([5, 10, 20, 40, 80], [0.01, 0.1, 1.0, 10.0]):
        mdl = LinearAhlmannEltze(k, lam).fit(Ytr, train_genes=[genes[i] for i in tr], readout_genes=task.genes_readout)
        s = objective(task.score(mdl.predict(len(va), test_genes=[genes[i] for i in va]), "val", m))
        if best is None or s > best[0]:
            best = (s, k, lam, mdl)
    res["methods"]["linear_ahlmann_eltze"] = {"k": best[1], "lambda": best[2],
                                              "test": task.score(best[3].predict(len(te), test_genes=[genes[i] for i in te]), "test", m)}
    kn = KGNeighbours().fit(Ytr, train_genes=[genes[i] for i in tr])
    res["methods"]["kg_neighbours"] = {"test": task.score(kn.predict(len(te), test_genes=[genes[i] for i in te]), "test", m)}
    # single-view KRRs (ablation) and the tuned multi-view model
    for v in F:
        mdl, hp = tune_krr(task, F, [v], sweeps=1)
        res["methods"][f"krr[{v}]"] = {"hp": hp, "test": task.score(mdl.predict(len(te), te_idx=te), "test", m)}
    mdl, hp = tune_krr(task, F, list(F))
    res["methods"]["multiview_krr"] = {"hp": hp, "test": task.score(mdl.predict(len(te), te_idx=te), "test", m)}
    res["seconds"] = round(time.time() - t0, 1)
    return res


def table(res: dict) -> str:
    keys = ["pearson_delta", "pearson_delta_de20", "specific_de200", "direction_de20", "wr2", "retrieval_rank"]
    lines = [f"### {res['task']}  (train {res['n']['train']}, val {res['n']['val']}, test {res['n']['test']})",
             "| method | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, r in res["methods"].items():
        lines.append(f"| {name} | " + " | ".join(f"{r['test'][k]:.3f}" for k in keys) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="T1,T1m,T2")
    ap.add_argument("--no-cg-readout", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    allres = {}
    specs = {"T1": dict(split="gene"), "T1m": dict(split="module"), "T2": dict(split="gene", cross_context=True)}
    for t in a.tasks.split(","):
        task = Task("K562Essential", **specs[t])
        r = run_task(task, use_cg_readout=not a.no_cg_readout)
        allres[t] = r
        print(table(r), flush=True)
        print(json.dumps({k: v["hp"] for k, v in r["methods"].items() if k == "multiview_krr"}), flush=True)
    tag = "no_cg_readout" if a.no_cg_readout else "with_cg_readout"
    (OUT / f"benchmark_{tag}.json").write_text(json.dumps(allres, indent=1, default=float))
    (OUT / f"benchmark_{tag}.md").write_text("\n\n".join(table(r) for r in allres.values()) + "\n")


if __name__ == "__main__":
    main()
