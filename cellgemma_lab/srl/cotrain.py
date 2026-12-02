"""Self-recursive learning as CO-TRAINING between two conditionally independent views (Blum & Mitchell 1998).

Why: plain self-training (srl/loop.py) was rejected by the validation judge -- pseudo-labels produced from the same
evidence the student already uses are an echo chamber and dilute direct evidence. A pseudo-label carries new
information only if it comes from an independent source. Here:
  view A  evidence-attention ensemble: STRING/KG graph + measured responses pooled from 5 screens
  view B  CellGemma: a ridge head on CellGemma's internal state for the knockdown prompt (layer-27 residual,
          the best-RSA layer) + its dense read-out; knowledge from CellGemma's pre-training (other cells, drugs,
          cytokines, atlases), not from STRING
Round r:
  1. fit A_r on real labels + pseudo-labels proposed by B_{r-1}     (B teaches A)
  2. fit B_r on real labels + pseudo-labels proposed by A_{r-1}     (A teaches B = surgery on CellGemma's head)
  3. verify on unlabeled genes U (never measured in K562, CellGemma read-out available):
        accept u iff corr(A(u), B(u)) >= tau  and  A's prior-slot weight <= 0.5
     i.e. two independent sources agree. Accepted labels: P_A <- B(u), P_B <- A(u), reliability = agreement.
  4. judge: the combined predictor C = A + CellGemma-source evidence must improve the VALIDATION objective;
     otherwise the round is rejected and the loop stops. Test is reported every round, never used.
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
from cg.paths import RESULTS  # noqa: E402
from harness.registry import Run  # noqa: E402
from srl.benchmark import Task, objective  # noqa: E402
from srl.loop import ensemble, predict_ens  # noqa: E402
from srl.run_evidence import build_views, union_genes  # noqa: E402
from srl.views import cg_readout_views  # noqa: E402


class CellGemmaHead:
    """Ridge (dual form) from CellGemma features to the K562 response PCA coordinates."""

    def __init__(self, V: np.ndarray, mean: np.ndarray, readout_genes: list[str], zfn=None):
        """zfn: optional callable genes -> dense read-out scores [n, G] (e.g. CellGemma with an RL adapter)."""
        self.V, self.mean, self.readout_genes = V, mean, readout_genes
        self.zfn = zfn
        self._feat: dict[str, np.ndarray] = {}

    def features(self, genes: list[str]) -> tuple[np.ndarray, np.ndarray]:
        need = [g for g in genes if g not in self._feat]
        if need:
            S, Z, have = cg_readout_views(need, self.readout_genes)
            if self.zfn is not None and have.any():
                from srl.views import _unit

                idx = np.where(have)[0]
                Z = Z.copy()
                Z[idx] = _unit(self.zfn([need[i] for i in idx]), center=False)
            for g, s, z, h in zip(need, S, Z, have):
                self._feat[g] = np.concatenate([s, z]) if h else None
        have = np.array([self._feat[g] is not None for g in genes])
        X = np.stack([self._feat[g] if self._feat[g] is not None else np.zeros(2560 + len(self.readout_genes), np.float32)
                      for g in genes])
        return X, have

    def fit(self, genes: list[str], Z: np.ndarray, w: np.ndarray, lam: float | None = None):
        X, have = self.features(genes)
        X, Z, w = X[have], Z[have], w[have]
        sw = np.sqrt(w)[:, None]
        Xw, Zw = X * sw, Z * sw
        if lam is None:  # 5-fold CV on the given (real) labels
            rng = np.random.default_rng(0)
            perm = rng.permutation(len(X))
            best = None
            for l in (0.1, 0.3, 1.0, 3.0, 10.0):
                err = 0.0
                for f in range(5):
                    te = perm[f::5]
                    tr = np.setdiff1d(perm, te)
                    A = Xw[tr]
                    W = A.T @ np.linalg.solve(A @ A.T + l * np.eye(len(tr)), Zw[tr])
                    err += ((X[te] @ W - Z[te]) ** 2).sum()
                if best is None or err < best[0]:
                    best = (err, l)
            lam = best[1]
        self.lam = lam
        self.W = Xw.T @ np.linalg.solve(Xw @ Xw.T + lam * np.eye(len(Xw)), Zw)
        self.n_fit = int(len(X))
        return self

    def predict_z(self, genes: list[str]) -> tuple[np.ndarray, np.ndarray]:
        X, have = self.features(genes)
        return X @ self.W, have


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--rl-steps", type=int, default=0, help="RL steps of CellGemma's policy adapter per round "
                                                           "(rewards: real labels + verified pseudo-labels)")
    a = ap.parse_args()
    task = Task("K562Essential", split="gene")
    P = task.ps.perts
    tr = [P[i] for i in task.idx["train"]]
    va = [P[i] for i in task.idx["val"]]
    te = [P[i] for i in task.idx["test"]]
    m = task.Y[task.idx["train"]].mean(0)
    genes = union_genes()
    views = build_views(task, genes)
    measured = set(DS.load("K562Essential").perts) | set(DS.load("K562GenomeWide").perts)
    have_ro = {f.stem for f in (RESULTS / "readouts_k562").glob("*.npz")}
    U = sorted(g for g in have_ro if g not in measured and g not in set(va) | set(te))
    log = {"n_U_with_readout": len(U), "rounds": []}

    with Run("srl_cotrain", config=vars(a)) as run:
        P_A, P_B = None, None
        zfn, adapter = None, None
        best_val = -1e9
        for r in range(a.rounds + 1):
            t0 = time.time()
            A = ensemble(task, tr, views, genes, P_A, a.seeds, a.epochs, set(va) | set(te))
            pool = A[0].pool
            Ztr = (np.nan_to_num(task.ps.shrunk[[task.ps.index(g) for g in tr]]) - pool.mean) @ pool.V.T
            wtr = np.ones(len(tr))
            B = CellGemmaHead(pool.V, pool.mean, task.genes_readout, zfn=zfn)
            if P_B:
                gB = tr + [g for g, _, _ in P_B]
                ZB = np.concatenate([Ztr, np.stack([z for _, z, _ in P_B])])
                wB = np.concatenate([wtr, np.array([rel for _, _, rel in P_B])])
            else:
                gB, ZB, wB = tr, Ztr, wtr
            B.fit(gB, ZB, wB)
            # evaluation: A alone, B alone (where read-outs exist), A+B blend tuned on val
            pa_v, _, _ = predict_ens(A, va)
            pa_t, _, _ = predict_ens(A, te)
            zb_v, hv = B.predict_z(va)
            zb_t, ht = B.predict_z(te)
            pb_v, pb_t = zb_v @ pool.V + pool.mean, zb_t @ pool.V + pool.mean
            best_mix = (objective(task.score(pa_v, "val", m)), 0.0)
            for wmix in (0.1, 0.2, 0.3, 0.5):
                pv = np.where(hv[:, None], (1 - wmix) * pa_v + wmix * pb_v, pa_v)
                o = objective(task.score(pv, "val", m))
                if o > best_mix[0]:
                    best_mix = (o, wmix)
            wmix = best_mix[1]
            pc_t = np.where(ht[:, None], (1 - wmix) * pa_t + wmix * pb_t, pa_t)
            val = best_mix[0]
            rec = {"round": r, "n_pseudo_A": len(P_A or []), "n_pseudo_B": len(P_B or []), "B_n_fit": B.n_fit, "B_lambda": B.lam,
                   "val_A": objective(task.score(pa_v, "val", m)), "val_combined": val, "mix_weight_B": wmix,
                   "test_A": task.score(pa_t, "test", m), "test_combined": task.score(pc_t, "test", m),
                   "val_coverage_B": float(hv.mean()), "test_coverage_B": float(ht.mean())}
            # B alone on test genes that have read-outs (CellGemma-only skill)
            if ht.any():
                ix = np.array(task.idx["test"])[ht]
                from srl.metrics import evaluate

                rec["test_B_only_on_covered"] = evaluate(pb_t[ht], task.raw[ix], task.se[ix], m)
                rec["test_A_only_on_covered"] = evaluate(pa_t[ht], task.raw[ix], task.se[ix], m)
            accepted = val > best_val + 1e-4
            rec["accepted"] = bool(accepted)
            rec["sec"] = round(time.time() - t0)
            log["rounds"].append(rec)
            run.log(round=r, val_combined=val, accepted=accepted, n_pseudo_A=rec["n_pseudo_A"],
                    test_de20=rec["test_combined"]["pearson_delta_de20"], test_spec=rec["test_combined"]["specific_de200"])
            print(json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)})
                              for k, v in rec.items()}), flush=True)
            if not accepted:
                break
            best_val = val
            # verify on U: two independent views must agree
            if not U:
                break
            _, prior, zs = predict_ens(A, U)
            za = zs.mean(0)
            zb, hu = B.predict_z(U)
            agree = corr_rows(za, zb)
            ok = hu & (agree >= a.tau) & (prior <= 0.5)
            P_A = [(U[i], zb[i], float(agree[i])) for i in np.where(ok)[0]]
            P_B = [(U[i], za[i], float(agree[i])) for i in np.where(ok)[0]]
            if a.rl_steps and (P_B or True):
                # teach CellGemma's own policy: rewards from real training labels + A's verified pseudo-labels
                from rl.pseudo_rl import TargetEnv, adapted_readout, train_adapter

                tr_ro = [g for g in tr if g in have_ro]
                gl = tr_ro + [g for g, _, _ in P_B]
                T = np.concatenate([np.nan_to_num(task.ps.shrunk[[task.ps.index(g) for g in tr_ro]]),
                                    np.stack([z @ pool.V + pool.mean for _, z, _ in P_B]) if P_B else np.zeros((0, len(m)))])
                Wt = np.concatenate([np.ones(len(tr_ro)), np.array([rel for _, _, rel in P_B]) if P_B else np.zeros(0)])
                env = TargetEnv(gl, T, Wt, task.genes_readout)
                adapter = train_adapter(env, steps=a.rl_steps, init=adapter, seed=r)
                zfn = (lambda ad, e: (lambda genes: adapted_readout(ad, genes, task.genes_readout, e)))(adapter, env)
                print(f"RL on CellGemma: {len(tr_ro)} real + {len(P_B)} pseudo targets, {a.rl_steps} steps", flush=True)
            print(f"verification: {int(ok.sum())}/{len(U)} unlabeled genes accepted (median agreement "
                  f"{float(np.median(agree[hu])) if hu.any() else 0:.3f})", flush=True)
        final = [x for x in log["rounds"] if x["accepted"]][-1]
        log["final"] = final
        run.summary(final_round=final["round"], final_val=final["val_combined"], final_test=final["test_combined"])
    (RESULTS / "srl" / "srl_cotrain.json").write_text(json.dumps(log, indent=1, default=float))


if __name__ == "__main__":
    main()
