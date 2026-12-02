"""Paired significance of our model vs the best baseline, per test perturbation.

For each test perturbation we compute the per-perturbation metrics (top-20-DE Pearson, specific top-200 Pearson,
noise-weighted R^2) for both methods on the SAME raw LFC truth, then report the mean difference, a 95% paired
bootstrap CI (10,000 resamples of perturbations) and the Wilcoxon signed-rank p-value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import kg  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from srl.benchmark import Task  # noqa: E402
from srl.metrics import evaluate  # noqa: E402


def per_pert(pred, task: Task, split: str, m) -> dict[str, np.ndarray]:
    ix = task.idx[split]
    out = {"pearson_delta_de20": [], "specific_de200": [], "wr2": []}
    for k in range(len(ix)):
        r = evaluate(pred[k:k + 1], task.raw[ix[k:k + 1]], task.se[ix[k:k + 1]], m)
        for key in out:
            out[key].append(r[key])
    return {k: np.array(v) for k, v in out.items()}


def kg_knn(task: Task, split: str) -> np.ndarray:
    adj = kg.adjacency()
    tr = task.idx["train"]
    trg = {task.ps.perts[i]: task.Y[i] for i in tr}
    m = task.Y[tr].mean(0)
    return np.stack([np.mean([trg[q] for q in adj.get(task.ps.perts[i], ()) if q in trg], 0)
                     if any(q in trg for q in adj.get(task.ps.perts[i], ())) else m for i in task.idx[split]])


def main(pred_file: str = "evidence_pred_K562Essential_gene.npz", label: str = "evidence_attention"):
    task = Task("K562Essential", split="gene")
    m = task.Y[task.idx["train"]].mean(0)
    ours = np.load(RESULTS / "srl" / pred_file)["test"].astype(np.float32)
    base = kg_knn(task, "test")
    A, B = per_pert(ours, task, "test", m), per_pert(base, task, "test", m)
    rng = np.random.default_rng(0)
    res = {"ours": label, "baseline": "kg_neighbours (best baseline)", "n_test": int(len(task.idx["test"])), "metrics": {}}
    for k in A:
        d = A[k] - B[k]
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
        res["metrics"][k] = {"ours": float(A[k].mean()), "baseline": float(B[k].mean()), "diff": float(d.mean()),
                             "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                             "wilcoxon_p": float(wilcoxon(d).pvalue), "frac_perts_better": float((d > 0).mean())}
    (RESULTS / "srl" / f"stats_{label}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
