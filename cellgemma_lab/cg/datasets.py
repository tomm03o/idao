"""Cleaned perturbation datasets with per-entry uncertainty.

Source: Nadig et al. 2025 (Nature Genetics) DE tables for Replogle/Nadig Perturb-seq screens:
  K562Essential, RPE1Essential, HepG2Essential, JurkatEssential, K562GenomeWide
  (log2 fold change and its standard error for every perturbation x measured gene).

Cleaning pipeline (every step counted in `qc`):
  1. symbols: perturbations and read-out genes harmonised to current HGNC approved symbols (cg/genes.py);
     read-out rows given as Ensembl ids are mapped through HGNC; duplicates keep the first occurrence
  2. vocabulary: read-out genes restricted to CellGemma's single-token gene vocabulary
  3. missing values: NaN LFC or SE -> weight 0 (never imputed silently)
  4. failed knockdown: if the target gene is measured and its own z = LFC/SE > -2, the perturbation did not
     knock its target down -> flagged `failed_kd` and excluded from training/evaluation targets
  5. phenotype strength: n_sig = #genes with |z| > 5 (expected false positives per perturbation ~0.004 over
     ~8K genes; |z|>3 would give ~21 by chance and call nearly everything 'strong'); 'strong' = n_sig >= 10
  6. empirical-Bayes shrinkage (normal-normal, per gene): tau2_g = max(var_p(LFC) - mean_p(SE^2), eps);
     LFC_shrunk = LFC * tau2/(tau2 + SE^2). Shrunk values are the training targets; evaluation always uses
     the raw LFC (standard practice) plus SE-weighted metrics.
Results are cached as compressed npz per dataset.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .genes import harmonise
from .paths import DATA_DIR
from .vocab import gene_tokens

NADIG = DATA_DIR / "nadig2025"
CACHE = DATA_DIR / "clean"
DATASETS = ["K562Essential", "RPE1Essential", "HepG2Essential", "JurkatEssential", "K562GenomeWide"]
CELL_LINE = {"K562Essential": "k562", "RPE1Essential": "rpe1", "HepG2Essential": "hepg2",
             "JurkatEssential": "jurkat", "K562GenomeWide": "k562"}


@dataclass
class PerturbSet:
    name: str
    perts: list[str]          # approved symbols of perturbed genes (clean, unique)
    genes: list[str]          # approved symbols of read-out genes (in CellGemma vocab)
    lfc: np.ndarray           # [P, G] raw log2 fold change (float32, NaN = missing)
    se: np.ndarray            # [P, G] standard error
    shrunk: np.ndarray        # [P, G] empirical-Bayes shrunk LFC (0 where missing)
    weight: np.ndarray        # [P, G] 1/(SE^2 + tau2) normalised per gene, 0 where missing
    n_sig: np.ndarray         # [P]
    target_z: np.ndarray      # [P] z of the target gene itself (NaN if target not measured)
    qc: dict

    @property
    def strong(self) -> np.ndarray:
        return self.n_sig >= 10

    def index(self, pert: str) -> int:
        return self._pi[pert]

    def __post_init__(self):
        self._pi = {p: i for i, p in enumerate(self.perts)}
        self._gi = {g: i for i, g in enumerate(self.genes)}

    def gene_index(self, g: str) -> int | None:
        return self._gi.get(g)


def _read_table(path: Path):
    import pandas as pd

    header = pd.read_csv(path, nrows=0).columns
    dtypes = {c: np.float32 for c in header[1:]}
    dtypes[header[0]] = str
    return pd.read_csv(path, index_col=0, dtype=dtypes, engine="c")


def _build(name: str) -> PerturbSet:
    lfc_df = _read_table(NADIG / f"{name}_Log2FoldChange.csv.gz")
    se_df = _read_table(NADIG / f"{name}_lfcSE.csv.gz")
    se_df = se_df.reindex(index=lfc_df.index, columns=lfc_df.columns)
    qc: dict = {"raw_shape": list(lfc_df.shape)}
    # 1. symbols
    rows, rs = harmonise([str(x) for x in lfc_df.index])
    cols, cs = harmonise([str(x) for x in lfc_df.columns])
    qc["readout_symbols"] = rs
    qc["perturbation_symbols"] = cs
    vocab = gene_tokens()
    keep_r, seen = [], set()
    for i, g in enumerate(rows):
        if g and g in vocab and g not in seen:
            seen.add(g)
            keep_r.append(i)
    keep_c, seenc = [], set()
    for j, p in enumerate(cols):
        if p and p not in seenc:
            seenc.add(p)
            keep_c.append(j)
    qc["readout_genes_in_vocab"] = len(keep_r)
    qc["perturbations_mapped"] = len(keep_c)
    L = lfc_df.values[np.ix_(keep_r, keep_c)].T.copy()          # [P, G]
    S = se_df.values[np.ix_(keep_r, keep_c)].T.copy()
    genes = [rows[i] for i in keep_r]
    perts = [cols[j] for j in keep_c]
    # 3. missing
    bad = ~np.isfinite(L) | ~np.isfinite(S) | (S <= 0)
    qc["missing_frac"] = float(bad.mean())
    L[bad] = np.nan
    S[bad] = np.nan
    # 4. failed knockdown
    gi = {g: i for i, g in enumerate(genes)}
    tz = np.full(len(perts), np.nan, np.float32)
    for k, p in enumerate(perts):
        j = gi.get(p)
        if j is not None and np.isfinite(L[k, j]):
            tz[k] = L[k, j] / S[k, j]
    failed = np.isfinite(tz) & (tz > -2)
    qc["target_measured"] = int(np.isfinite(tz).sum())
    qc["failed_knockdown"] = int(failed.sum())
    # 5. phenotype
    z = np.where(bad, 0.0, L / np.where(bad, 1.0, S))
    n_sig = (np.abs(z) > 5).sum(1)
    qc["null_expected_sig_per_pert"] = float(2 * 2.87e-7 * len(genes))
    # 6. empirical Bayes per gene
    Lm = np.where(bad, np.nan, L)
    var_l = np.nanvar(Lm, 0)
    mse = np.nanmean(np.where(bad, np.nan, S * S), 0)
    tau2 = np.maximum(var_l - mse, 1e-4)
    S2 = np.where(bad, np.inf, S * S)
    shrunk = np.where(bad, 0.0, L * tau2 / (tau2 + S2)).astype(np.float32)
    w = np.where(bad, 0.0, 1.0 / (S2 + tau2))
    w = (w / (np.nanmean(np.where(bad, np.nan, w), 0) + 1e-12)).astype(np.float32)
    qc["median_shrinkage_factor"] = float(np.nanmedian(np.where(bad, np.nan, tau2 / (tau2 + S2))))
    keep = ~failed
    qc["perturbations_kept"] = int(keep.sum())
    qc["strong_kept"] = int(((n_sig >= 10) & keep).sum())
    sel = np.where(keep)[0]
    return PerturbSet(name, [perts[k] for k in sel], genes, L[sel].astype(np.float32), S[sel].astype(np.float32),
                      shrunk[sel], w[sel], n_sig[sel], tz[sel], qc)


@lru_cache(maxsize=8)
def load(name: str) -> PerturbSet:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        return PerturbSet(name, meta["perts"], meta["genes"], z["lfc"].astype(np.float32), z["se"].astype(np.float32),
                          z["shrunk"].astype(np.float32), z["weight"].astype(np.float32), z["n_sig"], z["target_z"], meta["qc"])
    ps = _build(name)
    np.savez_compressed(f, lfc=ps.lfc.astype(np.float16), se=ps.se.astype(np.float16), shrunk=ps.shrunk.astype(np.float16),
                        weight=ps.weight.astype(np.float16), n_sig=ps.n_sig, target_z=ps.target_z,
                        meta=json.dumps({"perts": ps.perts, "genes": ps.genes, "qc": ps.qc}))
    return ps
