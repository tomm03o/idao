"""Evidence-attention regressor: predict a knockdown's response as a learned, gated average of the measured
responses of related perturbations, pooled across five Perturb-seq screens.

For a target gene p (target context: K562Essential):
  candidates q   = STRING neighbours (combined >= 150) U CellGemma-KG neighbours U top-30 by CellGemma token cosine,
                   each available in one or more SOURCES: K562Essential (native), K562GenomeWide, RPE1, HepG2, Jurkat
                   (non-native sources mapped to K562 space by a ridge map fitted on training genes measured in both)
                   + in task T2 only: p itself measured in other cell lines.
  edge features  phi(p,q,src) = [7 STRING channel scores, KG edge, cos(cg_token), cos(cg_ple_upper), cos(expr_cov),
                   source one-hot (5), source reliability, self-in-other-context flag, log #candidates of p]
  attention      s = MLP(phi);  a = softmax over candidates and a learned 'prior' slot s0(p) that stands for the
                   training mean (shrinkage when evidence is weak)
  prediction     yhat_p = a0 * m + sum_q a_q * y_q          (everything in the top-K PCA space of K562 responses)
Training: leave-one-gene-out on training genes (every entry of gene p is removed from p's candidate set in T1),
SE-weighted MSE in PCA space. No CellGemma forward passes needed; fully CPU.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from cg import datasets as DS
from cg import kg
from cg import string_db as SD

SOURCES = ["K562Essential", "K562GenomeWide", "RPE1Essential", "HepG2Essential", "JurkatEssential"]
SOURCE_SLOTS = SOURCES + ["pseudo", "cellgemma"]
# 'pseudo'    = verified self-generated labels (self-recursive learning)
# 'cellgemma' = CellGemma's own dense read-out for the gene, mapped into K562 response space (a model output, not a
#               measurement, so it is allowed for every gene; leak caveat: CellGemma was fine-tuned on Replogle K562)
CH = ["neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database", "textmining", "combined_score"]


class EvidencePool:
    """All labelled responses usable as evidence, mapped into the target's PCA space."""

    def __init__(self, target: DS.PerturbSet, allowed_genes: set[str], k_pca: int = 256, ridge: float = 10.0,
                 other_context_genes: set[str] | None = None, pseudo: list | None = None, use_cellgemma: bool = False):
        """allowed_genes: genes whose responses may be used anywhere (training genes).
        other_context_genes: evaluation genes whose responses in OTHER cell lines may be used (task T2); their
        K562 measurements (K562Essential and K562GenomeWide) are never used."""
        other_context_genes = other_context_genes or set()
        self.target = target
        G = target.genes
        tr_rows = [target.index(g) for g in target.perts if g in allowed_genes]
        Yt = np.nan_to_num(target.shrunk[tr_rows])
        self.mean = Yt.mean(0)
        U, S, Vt = np.linalg.svd(Yt - self.mean, full_matrices=False)
        self.V = Vt[:k_pca].astype(np.float32)                       # [K, G]
        self.k = k_pca
        self.entries: list[tuple[str, str, np.ndarray, float]] = []  # (gene, source, pca vector, reliability)
        self.maps = {}
        for src in SOURCES:
            ps = DS.load(src)
            cols = np.array([ps.gene_index(g) if ps.gene_index(g) is not None else -1 for g in G])
            ok = cols >= 0
            X = np.zeros((len(ps.perts), len(G)), np.float32)
            X[:, ok] = np.nan_to_num(ps.shrunk[:, cols[ok]])
            Z = (X - (self.mean if src == target.name else X[[ps.index(g) for g in ps.perts if g in allowed_genes]].mean(0))) @ self.V.T
            if src != target.name:
                # ridge map from the source's PCA coordinates to the target's, fitted on shared TRAINING genes
                shared = [g for g in ps.perts if g in allowed_genes and g in target._pi]
                A = Z[[ps.index(g) for g in shared]]
                B = (np.nan_to_num(target.shrunk[[target.index(g) for g in shared]]) - self.mean) @ self.V.T
                W = np.linalg.solve(A.T @ A + ridge * np.eye(self.k), A.T @ B)
                pred = A @ W
                r2 = 1 - ((pred - B) ** 2).sum() / ((B - B.mean(0)) ** 2).sum()
                self.maps[src] = {"n_shared": len(shared), "fit_r2": float(r2)}
                Z = Z @ W
                rel = float(max(r2, 0.0))
            else:
                rel = 1.0
            for i, g in enumerate(ps.perts):
                if ps.n_sig[i] < 1 and src == "K562GenomeWide":
                    continue  # genome-wide perturbations with no detectable effect carry no evidence
                if g not in allowed_genes and not (g in other_context_genes and src not in ("K562Essential", "K562GenomeWide")):
                    continue  # leakage guard
                self.entries.append((g, src, Z[i].astype(np.float32), rel))
        for g, z, rel in (pseudo or []):      # (gene, vector in this PCA space, reliability in [0,1])
            self.entries.append((g, "pseudo", np.asarray(z, np.float32), float(rel)))
        self.cg_info = None
        if use_cellgemma:
            self._add_cellgemma(target, allowed_genes, ridge)
        self.by_gene: dict[str, list[int]] = {}
        for j, (g, *_rest) in enumerate(self.entries):
            self.by_gene.setdefault(g, []).append(j)
        self.Z = torch.from_numpy(np.stack([e[2] for e in self.entries]))
        self.src_id = torch.tensor([SOURCE_SLOTS.index(e[1]) for e in self.entries])
        self.rel = torch.tensor([e[3] for e in self.entries], dtype=torch.float32)


def _cg_features(genes: list[str], readout_genes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from srl.views import cg_readout_views

    S, Z, have = cg_readout_views(genes, readout_genes)
    return np.concatenate([S, Z], 1), have


def _add_cellgemma_impl(self, target, allowed_genes, ridge):
    genes = target.perts
    X, have = _cg_features(genes, target.genes)
    tr = [i for i, g in enumerate(genes) if have[i] and g in allowed_genes]
    if len(tr) < 50:
        self.cg_info = {"n_train_with_readout": len(tr), "used": False}
        return
    Y = (np.nan_to_num(target.shrunk[tr]) - self.mean) @ self.V.T
    A = X[tr]
    # ridge in the dual (n << d), lambda by 5-fold CV on training genes
    best = None
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(tr))
    for lam in (0.1, 0.3, 1.0, 3.0, 10.0):
        err = 0.0
        for f in range(5):
            te = perm[f::5]
            trn = np.setdiff1d(perm, te)
            K = A[trn] @ A[trn].T
            W = A[trn].T @ np.linalg.solve(K + lam * np.eye(len(trn)), Y[trn])
            err += ((A[te] @ W - Y[te]) ** 2).sum()
        if best is None or err < best[0]:
            best = (err, lam)
    lam = best[1]
    W = A.T @ np.linalg.solve(A @ A.T + lam * np.eye(len(tr)), Y)
    r2 = 1 - best[0] / ((Y - Y.mean(0)) ** 2).sum()
    # cross-fitting: a training gene's CellGemma entry must be an OUT-OF-FOLD prediction, otherwise the attention
    # sees near-perfect in-sample fits during training and over-trusts this source at test time
    oof = np.zeros_like(Y)
    for f in range(5):
        te = perm[f::5]
        trn = np.setdiff1d(perm, te)
        Wf = A[trn].T @ np.linalg.solve(A[trn] @ A[trn].T + lam * np.eye(len(trn)), Y[trn])
        oof[te] = A[te] @ Wf
    oof_of = {genes[tr[k]]: oof[k] for k in range(len(tr))}
    for i, g in enumerate(genes):
        if have[i]:
            z = oof_of[g] if g in oof_of else X[i] @ W
            self.entries.append((g, "cellgemma", z.astype(np.float32), float(max(r2, 0.0))))
    self.cg_info = {"n_train_with_readout": len(tr), "n_genes_with_readout": int(have.sum()), "cv_r2": float(r2),
                    "lambda": lam, "used": True}


EvidencePool._add_cellgemma = _add_cellgemma_impl


class EvidenceAttention(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(n_feat, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.prior = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, feats: torch.Tensor, mask: torch.Tensor, Zc: torch.Tensor, prior_feat: torch.Tensor):
        s = self.mlp(feats).squeeze(-1).masked_fill(~mask, -1e9)          # [B, C]
        s0 = self.prior(prior_feat)                                         # [B, 1]
        a = torch.softmax(torch.cat([s0, s], 1), 1)
        return (a[:, 1:, None] * Zc).sum(1), a


class EvidenceRegressor:
    def __init__(self, target_name: str = "K562Essential", t2: bool = False, max_cand: int = 160, seed: int = 0,
                 pseudo: list | None = None, pca_basis: tuple | None = None, use_cellgemma: bool = False):
        self.use_cellgemma = use_cellgemma
        self.pseudo = pseudo
        self.pca_basis = pca_basis
        self.target = DS.load(target_name)
        self.t2 = t2
        self.max_cand = max_cand
        self.seed = seed

    # ---------------------------------------------------------------- features
    def _setup(self, train_genes: set[str], views: dict[str, np.ndarray], view_genes: list[str],
               eval_genes: set[str] | None = None, pool: "EvidencePool | None" = None):
        self.pool = pool or EvidencePool(self.target, train_genes, other_context_genes=(eval_genes or set()) if self.t2 else set(),
                                         pseudo=self.pseudo, use_cellgemma=self.use_cellgemma)
        self.view_genes_all = view_genes
        views = dict(views)
        views["cg_token_all"] = views["cg_token"]
        self.vidx = {g: i for i, g in enumerate(view_genes)}
        self.views = views
        self.str_g = {ch: SD.graph(ch, 1 if ch != "combined_score" else 150) for ch in CH}
        self.adj = kg.adjacency()
        self.train_genes = train_genes

    def _view_vec(self, v: str, g: str):
        i = self.vidx.get(g)
        return None if i is None else self.views[v][i]

    def candidates(self, p: str) -> tuple[list[int], np.ndarray]:
        genes = set(self.str_g["combined_score"].get(p, {})) | set(self.adj.get(p, ()))
        tok = self._view_vec("cg_token", p)
        if tok is not None and "cg_token_all" in self.views:
            sims = self.views["cg_token_all"] @ tok
            for j in np.argsort(-sims)[:30]:
                genes.add(self.view_genes_all[j])
        cand = []
        for q in genes:
            if q == p:
                continue
            cand += self.pool.by_gene.get(q, [])
        if self.t2:
            cand += [j for j in self.pool.by_gene.get(p, []) if self.pool.entries[j][1] not in (self.target.name, "cellgemma")]
        # CellGemma's own read-out of p (a model prediction, never a measurement)
        cand += [j for j in self.pool.by_gene.get(p, []) if self.pool.entries[j][1] == "cellgemma"]
        feats = []
        for j in cand:
            q, src, _, rel = self.pool.entries[j]
            f = [self.str_g[ch].get(p, {}).get(q, 0) / 1000.0 for ch in CH]
            f.append(1.0 if q in self.adj.get(p, ()) else 0.0)
            for v in ("cg_token", "cg_ple_upper", "expr_cov"):
                a, b = self._view_vec(v, p), self._view_vec(v, q)
                f.append(float(a @ b) if a is not None and b is not None else 0.0)
            f += [1.0 if src == s else 0.0 for s in SOURCE_SLOTS]
            f += [rel, 1.0 if q == p and src != "cellgemma" else 0.0, np.log1p(len(cand)) / 6]
            feats.append(f)
        nf = 8 + 1 + 3 + len(SOURCE_SLOTS) + 3
        if not cand:
            return [], np.zeros((0, nf), np.float32)
        feats = np.array(feats, np.float32).reshape(len(cand), nf)
        if len(cand) > self.max_cand:  # keep the strongest prior-knowledge links
            cg_col = 12 + SOURCE_SLOTS.index("cellgemma")
            keep = np.argsort(-(feats[:, CH.index("combined_score")] + feats[:, 8] + feats[:, 9] + 2 * feats[:, -2]
                                + 10 * feats[:, cg_col]))[: self.max_cand]
            cand = [cand[k] for k in keep]
            feats = feats[keep]
        return cand, feats

    def _batch(self, genes: list[str]):
        C = [self.candidates(g) for g in genes]
        nf = 8 + 1 + 3 + len(SOURCE_SLOTS) + 3
        Cmax = max(1, max(len(c) for c, _ in C))
        F = torch.zeros(len(genes), Cmax, nf)
        M = torch.zeros(len(genes), Cmax, dtype=torch.bool)
        Zc = torch.zeros(len(genes), Cmax, self.pool.k)
        P = torch.zeros(len(genes), 2)
        for i, (c, f) in enumerate(C):
            if len(c):
                F[i, :len(c)] = torch.from_numpy(f)
                M[i, :len(c)] = True
                Zc[i, :len(c)] = self.pool.Z[c]
            P[i] = torch.tensor([np.log1p(len(c)) / 6, float(f[:, CH.index("combined_score")].max()) if len(c) else 0.0])
        return F, M, Zc, P

    # ---------------------------------------------------------------- train / predict
    def fit(self, train_genes: list[str], views: dict[str, np.ndarray], view_genes: list[str],
            epochs: int = 60, lr: float = 3e-3, verbose: bool = False, eval_genes: set[str] | None = None,
            shared: dict | None = None):
        """shared: dict reused across ensemble members trained on the SAME data (holds the evidence pool and the
        per-gene candidate tensors, which do not depend on the seed)."""
        torch.manual_seed(self.seed)
        shared = shared if shared is not None else {}
        self._setup(set(train_genes), views, view_genes, eval_genes, pool=shared.get("pool"))
        shared["pool"] = self.pool
        tgt = [g for g in train_genes if g in self.target._pi]
        rows = [self.target.index(g) for g in tgt]
        Y = torch.from_numpy(((np.nan_to_num(self.target.shrunk[rows]) - self.pool.mean) @ self.pool.V.T).astype(np.float32))
        w_p = torch.from_numpy(np.log1p(self.target.n_sig[rows]).astype(np.float32) + 0.5)  # strong perturbations count more
        if "cache" not in shared:
            shared["cache"] = {g: self._batch([g]) for g in tgt}
        self._cache = shared["cache"]
        self.model = EvidenceAttention(self._cache[tgt[0]][0].shape[-1])
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        idx = np.arange(len(tgt))
        rng = np.random.default_rng(self.seed)
        for ep in range(epochs):
            rng.shuffle(idx)
            tot = 0.0
            for s in range(0, len(idx), 64):
                b = idx[s:s + 64]
                F, M, Zc, P = self._collate([tgt[i] for i in b])
                pred, _ = self.model(F, M, Zc, P)
                loss = (w_p[b, None] * (pred - Y[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(b)
            if verbose and ep % 10 == 0:
                print(f"epoch {ep} loss {tot / len(idx):.5f}", flush=True)
        return self

    def _collate(self, genes):
        parts = []
        for g in genes:
            if g not in self._cache:
                self._cache[g] = self._batch([g])   # shared across ensemble members
            parts.append(self._cache[g])
        Cmax = max(p[0].shape[1] for p in parts)
        def pad(t, dim_extra):
            out = torch.zeros((len(parts), Cmax) + dim_extra, dtype=t[0].dtype)
            for i, x in enumerate(t):
                out[i, :x.shape[1]] = x[0]
            return out
        F = pad([p[0] for p in parts], (parts[0][0].shape[-1],))
        M = pad([p[1] for p in parts], ())
        Zc = pad([p[2] for p in parts], (self.pool.k,))
        P = torch.cat([p[3] for p in parts], 0)
        return F, M, Zc, P

    @torch.no_grad()
    def predict(self, genes: list[str], chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
        Zs, A0 = [], []
        for s in range(0, len(genes), chunk):
            F, M, Zc, P = self._collate(genes[s:s + chunk])
            z, a = self.model(F, M, Zc, P)
            Zs.append(z.numpy())
            A0.append(a[:, 0].numpy())
        full = np.concatenate(Zs) @ self.pool.V + self.pool.mean
        return full, np.concatenate(A0)          # predictions and the weight on the prior slot (uncertainty proxy)


def gene_calibration(model: "EvidenceRegressor", train_genes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per read-out gene slope of truth on prediction over TRAINING genes (their own entries are never among their
    candidates, so these are leave-one-out predictions). Returns (numerator, denominator, mean) so that the caller
    can apply ridge shrinkage toward 1:  s_g = (num_g + k) / (den_g + k)."""
    tg = [g for g in train_genes if g in model.target._pi]
    pred, _ = model.predict(tg)
    Y = np.nan_to_num(model.target.shrunk[[model.target.index(g) for g in tg]])
    m = model.pool.mean
    d = pred - m
    return (d * (Y - m)).sum(0), (d * d).sum(0), m


def apply_calibration(pred: np.ndarray, num: np.ndarray, den: np.ndarray, m: np.ndarray, k: float) -> np.ndarray:
    s = (num + k) / (den + k)
    return m + (pred - m) * s
