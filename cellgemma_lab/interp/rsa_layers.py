"""Where in depth does CellGemma represent the *cell's response* to a perturbation?

Representational similarity analysis over cached read-outs (surgery/collect_readouts.py):
  for each layer l, S_model[l] = cosine similarity between perturbations of the residual stream at the last
  prompt position; S_true = Pearson similarity between perturbations of the MEASURED residual response
  (true delta - mean shift). RSA(l) = Spearman(S_model[l], S_true) over all perturbation pairs.
Also:
  * linear decodability (ridge, K-fold over perturbations) of the true residual's top PCs from h_l
  * the same for the KG-sentence-only control (similarity of the perturbation texts' KG neighbourhoods),
    which tells whether the model adds anything beyond the knowledge graph it was handed.
  * logit-lens over depth at the sign position: rank of the true top up/down genes under each layer's
    read-out (when does the answer emerge?).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import kg  # noqa: E402
from cg import replogle as RP  # noqa: E402
from cg.paths import RESULTS  # noqa: E402

RD = RESULTS / "readouts_k562"


def cos_sim(X):
    X = X - X.mean(0)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return X @ X.T


def ridge_kfold_r2(X, Y, alpha_grid=(1e1, 1e2, 1e3, 1e4, 1e5), folds=5, seed=0):
    rng = np.random.default_rng(seed)
    n = len(X)
    perm = rng.permutation(n)
    preds = np.zeros_like(Y)
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        mu, ym = X[tr].mean(0), Y[tr].mean(0)
        Xc = X[tr] - mu
        # dual form (n << d): K = Xc Xc^T
        K = Xc @ Xc.T
        s, U = np.linalg.eigh(K)
        best, best_err = None, np.inf
        cut = int(len(tr) * 0.8)
        for a in alpha_grid:  # inner hold-out
            Ki = Xc[:cut] @ Xc[:cut].T
            A = np.linalg.solve(Ki + a * np.eye(cut), Y[tr][:cut] - Y[tr][:cut].mean(0))
            P = Xc[cut:] @ Xc[:cut].T @ A + Y[tr][:cut].mean(0)
            err = ((P - Y[tr][cut:]) ** 2).mean()
            if err < best_err:
                best, best_err = a, err
        A = U @ np.diag(1 / (s + best)) @ U.T @ (Y[tr] - ym)
        preds[te] = (X[te] - mu) @ Xc.T @ A + ym
    return float(1 - ((Y - preds) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def main():
    d = RP.load()
    from surgery.collect_readouts import k562_inputs

    ctrl, baseline, _ = k562_inputs(d)
    ms = baseline - ctrl
    files = sorted(RD.glob("*.npz"))
    perts = [f.stem for f in files]
    H = np.stack([np.load(f)["h_prompt"].astype(np.float32) for f in files])  # [P, 42, 2560]
    Hup = np.stack([np.load(f)["h_up"].astype(np.float32) for f in files])
    T = np.stack([d.X[d.perts.index(p)] - d.ctrl - ms for p in perts])  # true residual [P, G]
    S_true = np.corrcoef(T)
    iu = np.triu_indices(len(perts), 1)
    # KG control: Jaccard of KG neighbourhoods of the perturbed genes
    adj = kg.adjacency()
    nb = [adj.get(p, set()) | {p} for p in perts]
    S_kg = np.array([[len(a & b) / max(1, len(a | b)) for b in nb] for a in nb])
    out = {"n_perturbations": len(perts), "rsa_kg_control": float(spearmanr(S_kg[iu], S_true[iu]).statistic)}
    # top-16 PCs of the true residual responses as decoding targets
    Tc = T - T.mean(0)
    U, S, Vt = np.linalg.svd(Tc, full_matrices=False)
    Y = U[:, :16] * S[:16]
    rsa, rsa_up, r2 = [], [], []
    for l in range(H.shape[1]):
        rsa.append(float(spearmanr(cos_sim(H[:, l])[iu], S_true[iu]).statistic))
        rsa_up.append(float(spearmanr(cos_sim(Hup[:, l])[iu], S_true[iu]).statistic))
        r2.append(ridge_kfold_r2(H[:, l].astype(np.float64), Y))
        print(f"layer {l:2d}: RSA(prompt) {rsa[-1]:.3f}  RSA(+pos) {rsa_up[-1]:.3f}  R2(top16 PCs) {r2[-1]:.3f}", flush=True)
    out.update(rsa_prompt=rsa, rsa_up=rsa_up, ridge_r2_top16=r2,
               var_frac_top16=float((S[:16] ** 2).sum() / (S**2).sum()))
    (RESULTS / "rsa_layers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main()
