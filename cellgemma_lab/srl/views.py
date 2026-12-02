"""Perturbation 'views': independent descriptions of WHAT a perturbed gene is, each turned into unit-norm features
so that the cosine kernel K_v(p, q) = <f_v(p), f_v(q)> is a similarity between perturbations.

  cg_token       CellGemma gene-token embedding (tied input/output vector)            -- weights only
  cg_ple_upper   CellGemma per-layer embeddings of layers 23-41 (where forensics found the functional structure)
  kg_heat        heat-kernel diffusion on CellGemma's knowledge graph (spectral, 256 modes)
  expr_cov       how the gene co-varies as a READ-OUT across training perturbations (Ahlmann-Eltze et al.)
  cross_context  the gene's own knockdown response in OTHER cell lines (only for the cross-context task T2)
  cg_state       CellGemma's contextual state for the knockdown prompt (layer 27, best RSA) -- needs read-outs
  cg_readout     CellGemma dense read-out score (lp_up - lp_down) over the read-out genes  -- needs read-outs
Missing features (gene not in a view) are zero vectors: that view then contributes nothing for that gene.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from cg import kg
from cg.paths import MODEL_DIR, RESULTS
from cg.readout import gene_id_range
from cg.st_mmap import MappedCheckpoint
from cg.vocab import gene_tokens

CACHE = Path("/home/user/data/clean/views")


def _unit(F: np.ndarray, center: bool = True) -> np.ndarray:
    present = np.abs(F).sum(1) > 0
    if center and present.any():
        F = F.copy()
        F[present] -= F[present].mean(0)
    n = np.linalg.norm(F, axis=1, keepdims=True)
    return np.where(n > 0, F / np.maximum(n, 1e-12), 0.0).astype(np.float32)


@lru_cache(maxsize=1)
def _vocab_matrix(name: str) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.npy"
    if f.exists():
        return np.load(f)
    ck = MappedCheckpoint(MODEL_DIR)
    lo, hi = gene_id_range()
    if name == "cg_token":
        M = ck.get("model.embed_tokens.weight")[lo:hi].float().numpy()
    elif name == "cg_ple_upper":
        P = ck.get("model.embed_tokens_per_layer.weight")[lo:hi].float().numpy().reshape(hi - lo, 42, 256)
        M = P[:, 23:, :].reshape(hi - lo, -1)
        # PCA to 512 dims (exact cosine up to discarded variance, keeps memory small)
        Mc = M - M.mean(0)
        _, _, Vt = np.linalg.svd(Mc[np.random.default_rng(0).choice(len(Mc), 6000, replace=False)], full_matrices=False)
        M = Mc @ Vt[:512].T
    else:
        raise KeyError(name)
    np.save(f, M.astype(np.float32))
    return M.astype(np.float32)


def vocab_view(name: str, genes: list[str]) -> np.ndarray:
    M = _vocab_matrix(name)
    lo, _ = gene_id_range()
    gt = gene_tokens()
    F = np.zeros((len(genes), M.shape[1]), np.float32)
    for i, g in enumerate(genes):
        if g in gt:
            F[i] = M[gt[g] - lo]
    return _unit(F)


@lru_cache(maxsize=1)
def _kg_spectrum(k: int = 256):
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh

    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"kg_spectrum_{k}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return list(z["nodes"]), z["U"], z["lam"]
    adj = kg.adjacency()
    nodes = sorted(adj)
    idx = {g: i for i, g in enumerate(nodes)}
    r, c = [], []
    for a, nb in adj.items():
        for b in nb:
            r.append(idx[a])
            c.append(idx[b])
    A = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(nodes), len(nodes)))
    d = np.asarray(A.sum(1)).ravel()
    Dm = sp.diags(1.0 / np.sqrt(np.maximum(d, 1)))
    S = Dm @ A @ Dm                                  # normalised adjacency; Laplacian L = I - S
    lam_s, U = eigsh(S, k=k, which="LA")             # largest eigenvalues of S = smallest of L
    np.savez(f, nodes=np.array(nodes), U=U.astype(np.float32), lam=(1 - lam_s).astype(np.float32))
    return nodes, U.astype(np.float32), (1 - lam_s).astype(np.float32)


def kg_heat_view(genes: list[str], beta: float = 5.0) -> np.ndarray:
    nodes, U, lam = _kg_spectrum()
    idx = {g: i for i, g in enumerate(nodes)}
    scale = np.exp(-beta * lam / 2)
    F = np.zeros((len(genes), U.shape[1]), np.float32)
    for i, g in enumerate(genes):
        j = idx.get(g)
        if j is not None:
            F[i] = U[j] * scale
    return _unit(F, center=False)


def expr_cov_view(genes: list[str], Y_train: np.ndarray, readout_genes: list[str], k: int = 64) -> np.ndarray:
    """Ahlmann-Eltze gene embedding: loadings of each READ-OUT gene on the top-k PCs of the training response
    matrix; a perturbed gene inherits the loadings of itself as a read-out gene."""
    Yc = Y_train - Y_train.mean(0)
    _, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    L = (Vt[:k].T * S[:k]).astype(np.float32)          # [G, k]
    gi = {g: i for i, g in enumerate(readout_genes)}
    F = np.zeros((len(genes), k), np.float32)
    for i, g in enumerate(genes):
        j = gi.get(g)
        if j is not None:
            F[i] = L[j]
    return _unit(F, center=False)


def cross_context_view(genes: list[str], others: list, common_genes: list[str]) -> np.ndarray:
    """Concatenate the gene's shrunk knockdown response in each other cell line (on common read-out genes)."""
    blocks = []
    for ps in others:
        gi = [ps.gene_index(g) for g in common_genes]
        ok = np.array([i is not None for i in gi])
        cols = np.array([i for i in gi if i is not None])
        B = np.zeros((len(genes), len(common_genes)), np.float32)
        for r, g in enumerate(genes):
            if g in ps._pi:
                v = np.zeros(len(common_genes), np.float32)
                v[ok] = ps.shrunk[ps.index(g), cols]
                B[r] = v
        blocks.append(_unit(B, center=False))
    return _unit(np.concatenate(blocks, 1), center=False)


def cg_readout_views(genes: list[str], readout_genes: list[str], dataset: str = "k562") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(state view, read-out view, availability mask) from cached CellGemma read-outs."""
    rd = RESULTS / f"readouts_{dataset}"
    lo, _ = gene_id_range()
    gt = gene_tokens()
    gidx = np.array([gt[g] - lo for g in readout_genes])
    S = np.zeros((len(genes), 2560), np.float32)
    Z = np.zeros((len(genes), len(readout_genes)), np.float32)
    have = np.zeros(len(genes), bool)
    for i, g in enumerate(genes):
        f = rd / f"{g}.npz"
        if f.exists():
            z = np.load(f)
            S[i] = z["h_prompt"][27].astype(np.float32)
            sc = (z["lp_up"].astype(np.float32) - z["lp_down"].astype(np.float32))[gidx]
            Z[i] = sc - sc.mean()
            have[i] = True
    return _unit(S), _unit(Z), have
