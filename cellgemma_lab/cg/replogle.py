"""Ground truth from Replogle et al. 2022 K562 essential-gene CRISPRi Perturb-seq (pseudobulk).

The file holds mean raw UMI per cell for each perturbation (2285 rows incl. non-targeting guides) over
8563 expressed genes. We reproduce CellGemma's preprocessing (pseudobulk -> library-size normalise ->
log1p). The target sum is matched to CellGemma's K562 controls (sum(expm1(x)) == 12142 in
controls_sample.json), so control profiles and model inputs live on the same scale.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .kg import sentences
from .paths import DATA_DIR
from .vocab import gene_tokens

TARGET_SUM = 12142.0
FILES = {"k562": ("K562_essential_raw_bulk_01.h5ad", "https://ndownloader.figshare.com/files/35773070"),
         "rpe1": ("rpe1_raw_bulk_01.h5ad", "https://ndownloader.figshare.com/files/35775581")}


def _norm(mean_counts: np.ndarray) -> np.ndarray:
    return np.log1p(mean_counts / mean_counts.sum(-1, keepdims=True) * TARGET_SUM)


@dataclass
class ReplogleK562:
    genes: list[str]               # measured genes that are single tokens in CellGemma's vocabulary
    ctrl: np.ndarray               # [n_genes] log1p-normalised non-targeting pseudobulk
    perts: list[str]               # perturbed gene symbols (have a KG sentence)
    X: np.ndarray                  # [n_perts, n_genes] log1p-normalised perturbation pseudobulks
    n_cells: np.ndarray            # cells per perturbation
    ctrl_sd: np.ndarray            # [n_genes] SD across non-targeting guide pseudobulks (noise floor)

    @property
    def delta(self) -> np.ndarray:
        return self.X - self.ctrl

    def n_de(self, z: float = 3.0) -> np.ndarray:
        return (np.abs(self.delta) > z * self.ctrl_sd).sum(1)


@lru_cache(maxsize=4)
def load(name: str = "k562") -> ReplogleK562:
    """name in {'k562','rpe1'}; both are normalised to the same target sum (CellGemma K562 convention)."""
    import anndata as ad

    fname, url = FILES[name]
    f = DATA_DIR / "replogle" / fname
    if not f.exists():
        raise FileNotFoundError(f"download {url} to {f}")
    a = ad.read_h5ad(f)
    gsym = a.var["gene_name"].astype(str).str.upper().to_numpy()
    vocab = gene_tokens()
    keep_g = np.array([g in vocab for g in gsym])
    # duplicated symbols: keep first occurrence
    _, first = np.unique(gsym, return_index=True)
    dup_ok = np.zeros(len(gsym), bool)
    dup_ok[first] = True
    keep_g &= dup_ok
    M = np.asarray(a.X, dtype=np.float64)
    target = a.obs.index.str.split("_").str[1].str.upper().to_numpy()
    ncell = a.obs["num_cells_filtered"].fillna(a.obs["num_cells_unfiltered"]).fillna(0).to_numpy().astype(np.float64)
    is_ctrl = target == "NON-TARGETING"
    # library-size normalisation uses ALL measured genes (as a real pseudobulk would), then subset
    Xall = _norm(M)
    ctrl_counts = (M[is_ctrl] * ncell[is_ctrl, None]).sum(0) / ncell[is_ctrl].sum()
    ctrl = _norm(ctrl_counts[None])[0]
    ctrl_sd = Xall[is_ctrl].std(0) + 1e-3
    kg = sentences()
    rows, names = [], []
    seen = set()
    for i in np.where(~is_ctrl)[0]:
        t = target[i]
        if t in kg and t in vocab and t not in seen:
            seen.add(t)
            rows.append(i)
            names.append(t)
    rows = np.array(rows)
    return ReplogleK562(genes=list(gsym[keep_g]), ctrl=ctrl[keep_g], perts=names, X=Xall[rows][:, keep_g],
                        n_cells=ncell[rows], ctrl_sd=ctrl_sd[keep_g])


def select_perturbations(d: ReplogleK562, n: int, seed: int = 0, min_de: int = 10) -> list[int]:
    """Perturbations with a measurable transcriptional phenotype, random order (seeded)."""
    nde = d.n_de()
    ok = np.where((nde >= min_de) & (d.n_cells >= 25))[0]
    rng = np.random.default_rng(seed)
    return list(rng.permutation(ok)[:n])
