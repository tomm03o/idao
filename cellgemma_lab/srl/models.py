"""Predictors of knockdown responses for unseen perturbations.

Baselines (faithful re-implementations, tuned on the validation split like our model):
  MeanBaseline          average training response (strong; systema / Ahlmann-Eltze show many DL models ~ this)
  LinearAhlmannEltze    Y ~ G W P^T + b with G = top-k PCs of training read-out loadings, P = the perturbed
                        gene's own read-out loading (Ahlmann-Eltze, Huber, Anders, Nat Methods 2025)
  KGNeighbours          mean training response of the gene's KG neighbours (falls back to the mean)
Ours:
  MultiViewKRR          kernel ridge regression over perturbations with K = sum_v a_v K_v (views in views.py),
                        weights a_v and ridge lambda fitted on validation by coordinate ascent; gives the GP
                        predictive variance used by the active-learning gym.
"""
from __future__ import annotations

import numpy as np

from cg import kg


class MeanBaseline:
    name = "mean"

    def fit(self, Ytr, **kw):
        self.m = Ytr.mean(0)
        return self

    def predict(self, n, **kw):
        return np.tile(self.m, (n, 1))


class LinearAhlmannEltze:
    name = "linear_ahlmann_eltze"

    def __init__(self, k: int = 10, lam: float = 0.1):
        self.k, self.lam = k, lam

    def fit(self, Ytr, train_genes, readout_genes, **kw):
        self.b = Ytr.mean(0)
        Yc = (Ytr - self.b).T                                    # genes x perts
        U, S, _ = np.linalg.svd(Yc, full_matrices=False)
        self.G = (U[:, :self.k] * S[:self.k]) / np.sqrt(Yc.shape[1])   # gene embedding [G, k]
        self.gi = {g: i for i, g in enumerate(readout_genes)}
        Ptr = self._P(train_genes)
        G, lam = self.G, self.lam
        A = np.linalg.solve(G.T @ G + lam * np.eye(self.k), G.T @ Yc)
        self.W = A @ Ptr @ np.linalg.inv(Ptr.T @ Ptr + lam * np.eye(self.k))
        return self

    def _P(self, genes):
        P = np.zeros((len(genes), self.k))
        for r, g in enumerate(genes):
            j = self.gi.get(g)
            if j is not None:
                P[r] = self.G[j]
        return P

    def predict(self, n, test_genes, **kw):
        return (self.G @ self.W @ self._P(test_genes).T).T + self.b


class KGNeighbours:
    name = "kg_neighbours"

    def fit(self, Ytr, train_genes, **kw):
        self.m = Ytr.mean(0)
        self.tr = {g: Ytr[i] for i, g in enumerate(train_genes)}
        return self

    def predict(self, n, test_genes, **kw):
        adj = kg.adjacency()
        out = []
        for g in test_genes:
            nb = [self.tr[x] for x in adj.get(g, ()) if x in self.tr]
            out.append(np.mean(nb, 0) if nb else self.m)
        return np.stack(out)


class MultiViewKRR:
    name = "multiview_krr"

    def __init__(self, weights: dict[str, float], lam: float = 1.0):
        self.weights, self.lam = dict(weights), lam

    def kernel(self, F: dict[str, np.ndarray], a: np.ndarray, b: np.ndarray) -> np.ndarray:
        K = np.zeros((len(a), len(b)), np.float64)
        for v, w in self.weights.items():
            if w:
                K += w * (F[v][a] @ F[v][b].T)
        return K

    def fit(self, Ytr, F, tr_idx, **kw):
        self.F, self.tr = F, tr_idx
        self.m = Ytr.mean(0)
        K = self.kernel(F, tr_idx, tr_idx)
        self.Kinv = np.linalg.inv(K + self.lam * np.eye(len(tr_idx)))
        self.alpha = self.Kinv @ (Ytr - self.m)
        return self

    def predict(self, n, te_idx, **kw):
        Ks = self.kernel(self.F, te_idx, self.tr)
        return Ks @ self.alpha + self.m

    def variance(self, te_idx) -> np.ndarray:
        """GP posterior variance (per perturbation) under the combined kernel."""
        Ks = self.kernel(self.F, te_idx, self.tr)
        kss = np.diag(self.kernel(self.F, te_idx, te_idx))
        return np.maximum(kss - np.einsum("ij,jk,ik->i", Ks, self.Kinv, Ks), 0.0)
