"""Self-recursive learning (SRL) for knockdown-response prediction, judged by held-out measurements.

    round 0   teacher T0 = evidence-attention ensemble on real labels only
    round r   1. propose: T_{r-1} predicts responses for UNLABELLED genes U (never measured in K562)
              2. verify : keep u only if  (a) ensemble members agree: mean pairwise corr >= tau_agree
                                          (b) enough evidence: weight on the 'prior/mean' slot <= tau_prior
                          reliability(u) = agreement * (1 - prior weight)   (used as an input feature)
              3. learn  : student S_r trained on real labels + verified pseudo-labels (separate 'pseudo' source,
                          the attention learns how much to trust it)
              4. judge  : accept S_r as T_r only if the VALIDATION objective improves; otherwise stop.
    Test metrics are computed for every round for transparency, but never used for any decision.

Modes
  inductive     U = unmeasured neighbours of training/val/test genes; eval genes are never in the pool
  transductive  U additionally contains the val/test genes themselves (their predictions, never their
                measurements): test genes that are neighbours of each other share evidence
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import kg  # noqa: E402
from cg import string_db as SD  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from harness.registry import Run  # noqa: E402
from srl.attn_graph import EvidenceRegressor  # noqa: E402
from srl.benchmark import Task, objective  # noqa: E402
from srl.run_evidence import build_views, union_genes  # noqa: E402


def ensemble(task, tr_genes, views, genes, pseudo, seeds, epochs, eval_genes):
    shared: dict = {}
    return [EvidenceRegressor(task.ps.name, seed=s, pseudo=pseudo).fit(tr_genes, views, genes, epochs=epochs,
                                                                      eval_genes=eval_genes, shared=shared) for s in range(seeds)]


def predict_ens(models, gl):
    preds, priors, zs = [], [], []
    for m in models:
        full, prior = m.predict(gl)
        preds.append(full)
        priors.append(prior)
        zs.append((full - m.pool.mean) @ m.pool.V.T)
    return np.mean(preds, 0), np.mean(priors, 0), np.stack(zs)


def agreement(zs: np.ndarray) -> np.ndarray:
    S = zs.shape[0]
    out = np.zeros(zs.shape[1])
    n = 0
    for i in range(S):
        for j in range(i + 1, S):
            a, b = zs[i], zs[j]
            a = a - a.mean(1, keepdims=True)
            b = b - b.mean(1, keepdims=True)
            out += (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
            n += 1
    return out / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--tau-agree", type=float, default=0.85)
    ap.add_argument("--tau-prior", type=float, default=0.5)
    ap.add_argument("--mode", choices=["inductive", "transductive"], default="inductive")
    ap.add_argument("--max-pseudo", type=int, default=3000)
    ap.add_argument("--max-universe", type=int, default=2500)
    a = ap.parse_args()
    task = Task("K562Essential", split="gene")
    genes = union_genes()
    views = build_views(task, genes)
    tr_genes = [task.ps.perts[i] for i in task.idx["train"]]
    va_genes = [task.ps.perts[i] for i in task.idx["val"]]
    te_genes = [task.ps.perts[i] for i in task.idx["test"]]
    eval_genes = set(va_genes) | set(te_genes)
    m = task.Y[task.idx["train"]].mean(0)
    # unlabeled universe: neighbours (KG U STRING>=700) of train/val/test genes, never measured in any K562 screen
    from cg import datasets as DS

    k562_measured = set(DS.load("K562Essential").perts) | set(DS.load("K562GenomeWide").perts)
    s700 = SD.graph("combined_score", 700)
    adj = kg.adjacency()
    U = set()
    for g in tr_genes + va_genes + te_genes:
        U |= set(adj.get(g, ())) | set(s700.get(g, {}))
    U = sorted(u for u in U if u not in k562_measured and u not in eval_genes)
    # keep the unlabeled genes that can matter: neighbours of evaluation genes first, then by #labelled neighbours
    near_eval = set()
    for g in va_genes + te_genes:
        near_eval |= set(adj.get(g, ())) | set(s700.get(g, {}))
    tr_set = set(tr_genes)
    U.sort(key=lambda u: (u not in near_eval, -sum(1 for q in set(adj.get(u, ())) | set(s700.get(u, {})) if q in tr_set)))
    U = U[: a.max_universe]
    if a.mode == "transductive":
        U = sorted(set(U) | eval_genes)
    log = {"mode": a.mode, "n_unlabeled_universe": len(U), "rounds": []}
    with Run(f"srl_{a.mode}", config=vars(a)) as run:
        t0 = time.time()
        models = ensemble(task, tr_genes, views, genes, None, a.seeds, a.epochs, eval_genes)
        pv, _, _ = predict_ens(models, va_genes)
        pt, _, _ = predict_ens(models, te_genes)
        best_val = objective(task.score(pv, "val", m))
        r0 = {"round": 0, "n_pseudo": 0, "val_objective": best_val, "test": task.score(pt, "test", m), "accepted": True,
              "sec": round(time.time() - t0)}
        log["rounds"].append(r0)
        run.log(**{k: v for k, v in r0.items() if k != "test"}, **{f"test_{k}": v for k, v in r0["test"].items()})
        print(json.dumps(r0), flush=True)
        teacher, pseudo = models, None
        for r in range(1, a.rounds + 1):
            t0 = time.time()
            # 1. propose
            P, prior, zs = predict_ens(teacher, U)
            agree = agreement(zs)
            # 2. verify
            ok = (agree >= a.tau_agree) & (prior <= a.tau_prior)
            rel = agree * (1 - prior)
            order = np.argsort(-rel * ok)[: a.max_pseudo]
            order = [i for i in order if ok[i]]
            zmean = zs.mean(0)
            cand_pseudo = [(U[i], zmean[i], float(rel[i])) for i in order]
            # 3. learn
            student = ensemble(task, tr_genes, views, genes, cand_pseudo, a.seeds, a.epochs, eval_genes)
            pv, _, _ = predict_ens(student, va_genes)
            pt, _, _ = predict_ens(student, te_genes)
            val = objective(task.score(pv, "val", m))
            accepted = val > best_val + 1e-4
            rec = {"round": r, "n_proposed": len(U), "n_verified": len(cand_pseudo), "mean_reliability": float(np.mean([c[2] for c in cand_pseudo])) if cand_pseudo else 0,
                   "val_objective": val, "test": task.score(pt, "test", m), "accepted": bool(accepted), "sec": round(time.time() - t0)}
            log["rounds"].append(rec)
            run.log(**{k: v for k, v in rec.items() if k != "test"}, **{f"test_{k}": v for k, v in rec["test"].items()})
            print(json.dumps(rec), flush=True)
            # 4. judge
            if not accepted:
                break
            best_val, teacher, pseudo = val, student, cand_pseudo
        final = [x for x in log["rounds"] if x["accepted"]][-1]
        log["final"] = final
        run.summary(final_round=final["round"], final_test=final["test"], final_val=final["val_objective"])
    out = RESULTS / "srl"
    (out / f"srl_loop_{a.mode}.json").write_text(json.dumps(log, indent=1, default=float))


if __name__ == "__main__":
    main()
