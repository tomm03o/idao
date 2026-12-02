"""Train/evaluate the evidence-attention regressor on T1 / T1m / T2 and compare with the strongest baselines.

Baselines added here (prior-knowledge graph averaging, the strongest family found):
  string_knn[700]   mean shrunk K562 response of STRING (combined >= 700) training neighbours
  kg_neighbours     same with CellGemma's KG (98.7% contained in STRING)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import datasets as DS  # noqa: E402
from cg import string_db as SD  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from srl import views as V  # noqa: E402
from srl.attn_graph import SOURCES, EvidenceRegressor, apply_calibration, gene_calibration  # noqa: E402
from srl.benchmark import Task, objective  # noqa: E402

OUT = RESULTS / "srl"


def union_genes() -> list[str]:
    s = set()
    for src in SOURCES:
        s |= set(DS.load(src).perts)
    return sorted(s)


def build_views(task: Task, genes: list[str]) -> dict[str, np.ndarray]:
    tr = task.idx["train"]
    return {"cg_token": V.vocab_view("cg_token", genes), "cg_ple_upper": V.vocab_view("cg_ple_upper", genes),
            "expr_cov": V.expr_cov_view(genes, task.Y[tr], task.genes_readout)}


def graph_knn(task: Task, g: dict, split: str) -> np.ndarray:
    tr = task.idx["train"]
    trg = {task.ps.perts[i]: task.Y[i] for i in tr}
    m = task.Y[tr].mean(0)
    out = []
    for i in task.idx[split]:
        nb = [trg[q] for q in g.get(task.ps.perts[i], {}) if q in trg]
        out.append(np.mean(nb, 0) if nb else m)
    return np.stack(out)


def run(task: Task, t2: bool, epochs: int, seeds: int, use_cellgemma: bool = False) -> dict:
    t0 = time.time()
    genes = union_genes()
    views = build_views(task, genes)
    tr_genes = [task.ps.perts[i] for i in task.idx["train"]]
    m = task.Y[task.idx["train"]].mean(0)
    res = {"task": task.name + ("_T2" if t2 else ""), "n": {s: int(len(v)) for s, v in task.idx.items()}, "methods": {}}
    from cg import kg
    adj = {g: {q: 1 for q in nb} for g, nb in kg.adjacency().items()}
    for name, g in (("kg_neighbours", adj), ("string_knn[700]", SD.graph("combined_score", 700)),
                    ("string_knn[400]", SD.graph("combined_score", 400)), ("string_knn[database]", SD.graph("database", 1))):
        res["methods"][name] = {"val": task.score(graph_knn(task, g, "val"), "val", m),
                                "test": task.score(graph_knn(task, g, "test"), "test", m)}
    eval_genes = {task.ps.perts[i] for s in ("val", "test") for i in task.idx[s]}
    preds_va, preds_te, maps, cal = [], [], None, []
    shared: dict = {}
    for sd in range(seeds):  # small ensemble over seeds (variance reduction, also an uncertainty estimate)
        er = EvidenceRegressor(task.ps.name, t2=t2, seed=sd, use_cellgemma=use_cellgemma).fit(tr_genes, views, genes, epochs=epochs, eval_genes=eval_genes,
                                                                   shared=shared)
        maps = er.pool.maps
        pv, _ = er.predict([task.ps.perts[i] for i in task.idx["val"]])
        pt, prior_w = er.predict([task.ps.perts[i] for i in task.idx["test"]])
        preds_va.append(pv)
        preds_te.append(pt)
        cal.append(gene_calibration(er, tr_genes))
    pv, pt = np.mean(preds_va, 0), np.mean(preds_te, 0)
    res["methods"]["evidence_attention"] = {"val": task.score(pv, "val", m), "test": task.score(pt, "test", m),
                                            "source_maps": maps, "mean_prior_weight_test": float(np.mean(prior_w)),
                                            "cellgemma_source": er.pool.cg_info}
    # per-read-out-gene calibration, shrinkage k chosen on validation
    num, den, mc = np.mean([c[0] for c in cal], 0), np.mean([c[1] for c in cal], 0), cal[0][2]
    best = None
    for k in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 1e9):
        o = objective(task.score(apply_calibration(pv, num, den, mc, k), "val", m))
        if best is None or o > best[0]:
            best = (o, k)
    k = best[1]
    res["methods"]["evidence_attention+genecal"] = {"k": k, "val": task.score(apply_calibration(pv, num, den, mc, k), "val", m),
                                                    "test": task.score(apply_calibration(pt, num, den, mc, k), "test", m)}
    pt = apply_calibration(pt, num, den, mc, k)
    pv = apply_calibration(pv, num, den, mc, k)
    res["seconds"] = round(time.time() - t0, 1)
    np.savez_compressed(OUT / f"evidence_pred_{res['task']}_{'cg' if use_cellgemma else 'base'}.npz", test=pt.astype(np.float16), val=pv.astype(np.float16))
    return res


def table(res: dict) -> str:
    keys = ["pearson_delta", "pearson_delta_de20", "specific_de200", "direction_de20", "wr2", "retrieval_rank"]
    lines = [f"### {res['task']} (train {res['n']['train']}, val {res['n']['val']}, test {res['n']['test']})",
             "| method | " + " | ".join(keys) + " | val objective |", "|---|" + "---|" * (len(keys) + 1)]
    for name, r in res["methods"].items():
        lines.append(f"| {name} | " + " | ".join(f"{r['test'][k]:.3f}" for k in keys) + f" | {objective(r['val']):.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="T1")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--cellgemma", action="store_true", help="add CellGemma read-outs as an evidence source")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    specs = {"T1": ("gene", False), "T1m": ("module", False), "T2": ("gene", True)}
    allres = {}
    for t in a.tasks.split(","):
        split, t2 = specs[t]
        r = run(Task("K562Essential", split=split), t2, a.epochs, a.seeds, use_cellgemma=a.cellgemma)
        if a.cellgemma:
            print("cellgemma source:", r["methods"]["evidence_attention"]["cellgemma_source"], flush=True)
        allres[t] = r
        print(table(r), flush=True)
        print("source maps:", json.dumps(r["methods"]["evidence_attention"]["source_maps"]), flush=True)
    tag = a.tag or ("cellgemma" if a.cellgemma else "base")
    (OUT / f"evidence_results_{tag}.json").write_text(json.dumps(allres, indent=1, default=float))
    (OUT / f"evidence_results_{tag}.md").write_text("\n\n".join(table(r) for r in allres.values()) + "\n")


if __name__ == "__main__":
    main()
