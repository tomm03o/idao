"""Static forensics of CellGemma's gene-token embeddings.

Questions answered (all from weights alone, no forward pass):
  1. How are the 19.7K added gene tokens laid out vs the base text vocabulary (norm, isotropy, effective rank)?
  2. Does geometry encode the gene functional network (KG edges from kg_sentences.json)?
     -> AUROC(cos(edge pairs) vs cos(random pairs)), kNN precision@10, for the main embedding (= tied LM head)
        and for each of the 42 Per-Layer-Embedding (PLE) slices: where in depth is gene *function* injected?
  3. Do gene families (by HGNC prefix) cluster?
  4. Which cellular properties are linearly decodable from a gene's token vector?
       - typical abundance in K562 / Tahoe controls
       - the dataset-wide "generic perturbation response" (mean_delta_global) of every decoder
       - knockdown impact of the gene in Replogle K562 Perturb-seq (if data present)
  5. Principal axes of the gene embedding and their poles (for biological interpretation).

Outputs: results/embedding_geometry.json (+ .npz with per-layer curves) and a text report.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import kg, vocab  # noqa: E402
from cg.paths import DATA_DIR, MODEL_DIR, RESULTS  # noqa: E402
from cg.st_mmap import MappedCheckpoint  # noqa: E402

RNG = np.random.default_rng(0)
N_LAYERS, PLE_DIM = 42, 256


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUROC, exact via ranks (ties averaged)."""
    from scipy.stats import rankdata

    x = np.concatenate([pos, neg])
    r = rankdata(x)
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def center_normalize(X: np.ndarray) -> np.ndarray:
    X = X - X.mean(0, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def participation_ratio(X: np.ndarray) -> float:
    s = np.linalg.svd(X - X.mean(0), compute_uv=False) ** 2
    return float(s.sum() ** 2 / (s**2).sum())


def edge_scores(Xn: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", Xn[pairs[:, 0]], Xn[pairs[:, 1]])


def knn_precision(Xn: np.ndarray, adj_idx: list[set[int]], k: int = 10, n_query: int = 3000) -> tuple[float, float]:
    """Fraction of each gene's k nearest neighbours that are KG neighbours, and the random expectation."""
    q = RNG.choice(np.array([i for i, a in enumerate(adj_idx) if len(a) >= 5]), size=n_query, replace=False)
    Xt = torch.from_numpy(Xn)
    sims = Xt[q] @ Xt.T
    sims[torch.arange(len(q)), torch.from_numpy(q)] = -2
    nn_idx = sims.topk(k, dim=1).indices.numpy()
    hits = [len(set(nn_idx[j]) & adj_idx[i]) / k for j, i in enumerate(q)]
    expect = np.mean([len(adj_idx[i]) / (len(adj_idx) - 1) for i in q])
    return float(np.mean(hits)), float(expect)


def ridge_cv_r2(X: np.ndarray, y: np.ndarray, alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0), folds: int = 5) -> dict:
    """K-fold ridge R^2/Spearman of y from X. Closed form via one eigendecomposition of X'X per fold;
    alpha picked per outer fold by an inner hold-out (last 20% of the training fold)."""
    from scipy.stats import spearmanr

    X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float64))
    y = torch.from_numpy(np.asarray(y, dtype=np.float64))
    n = len(y)
    perm = torch.from_numpy(RNG.permutation(n))
    preds = torch.zeros(n, dtype=torch.float64)

    def fit(Xa, ya):
        mu, ym = Xa.mean(0), ya.mean()
        Xc = Xa - mu
        s, V = torch.linalg.eigh(Xc.T @ Xc)
        b = V.T @ (Xc.T @ (ya - ym))
        return mu, ym, s, V, b

    def predict(model, Xb, a):
        mu, ym, s, V, b = model
        return (Xb - mu) @ (V @ (b / (s + a))) + ym

    for f in range(folds):
        te = perm[f::folds]
        tr = torch.cat([perm[g::folds] for g in range(folds) if g != f])
        cut = int(len(tr) * 0.8)
        inner = fit(X[tr[:cut]], y[tr[:cut]])
        errs = [((predict(inner, X[tr[cut:]], a) - y[tr[cut:]]) ** 2).mean() for a in alphas]
        a_best = alphas[int(torch.stack(errs).argmin())]
        preds[te] = predict(fit(X[tr], y[tr]), X[te], a_best)
    p, yy = preds.numpy(), y.numpy()
    return {"r2": float(1 - ((yy - p) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()),
            "spearman": float(spearmanr(yy, p).statistic), "n": int(n)}


FAMILIES = {
    "ribosomal_RPL": r"^RPL\d", "ribosomal_RPS": r"^RPS\d", "mito_ribosome": r"^MRP[LS]\d",
    "mtDNA_encoded": r"^MT-", "histone": r"^H[1-4]|^H2[AB]", "complexI_NDUF": r"^NDUF",
    "proteasome_PSM": r"^PSM[ABCD]", "zinc_finger_ZNF": r"^ZNF\d", "olfactory_OR": r"^OR\d+[A-Z]+\d",
    "keratin_KRT": r"^KRT\d", "HLA": r"^HLA-", "solute_carrier_SLC": r"^SLC\d", "chaperonin_CCT": r"^CCT\d",
    "ATP_synthase": r"^ATP5", "cytochrome_c_oxidase": r"^COX\d", "interferon_IFIT/ISG": r"^IFI|^ISG|^OAS\d|^MX\d",
    "collagen_COL": r"^COL\d", "protocadherin_PCDH": r"^PCDH", "tRNA_synthetase": r"^[A-Z]ARS1$",
    "kinesin_KIF": r"^KIF\d", "TMEM": r"^TMEM\d", "snRNP_SNRP": r"^SNRP",
}


def family_stats(Xn: np.ndarray, genes: list[str]) -> dict:
    out = {}
    bg = RNG.choice(len(genes), size=(20000, 2))
    bg_cos = edge_scores(Xn, bg)
    for fam, pat in FAMILIES.items():
        idx = np.array([i for i, g in enumerate(genes) if re.match(pat, g)])
        if len(idx) < 5:
            continue
        S = Xn[idx] @ Xn[idx].T
        iu = np.triu_indices(len(idx), 1)
        within = S[iu]
        out[fam] = {"n": int(len(idx)), "mean_within_cos": float(within.mean()),
                    "auroc_vs_random_pairs": auroc(within, bg_cos)}
    out["_background_mean_cos"] = float(bg_cos.mean())
    return out


def load_targets(genes: list[str]) -> dict[str, dict[str, float]]:
    """Gene-level cellular properties used as probe targets."""
    targets: dict[str, dict[str, float]] = {}
    ctrl = json.loads((MODEL_DIR / "controls_sample.json").read_text())
    for ds, blob in ctrl.items():
        expr = np.array([c["expression"] for c in blob["cells"]], dtype=np.float32).mean(0)
        targets[f"mean_log1p_expr_{ds}"] = {g.upper(): float(v) for g, v in zip(blob["genes"], expr)}
    for d in sorted((MODEL_DIR / "decoders").iterdir()):
        md = json.loads((d / "mean_delta_global.json").read_text())
        targets[f"mean_delta_{d.name}"] = {k.upper(): float(v) for k, v in md.items()}
        targets[f"abs_mean_delta_{d.name}"] = {k.upper(): abs(float(v)) for k, v in md.items()}
    f = DATA_DIR / "replogle" / "K562_essential_raw_bulk_01.h5ad"
    if f.exists():
        import anndata as ad

        a = ad.read_h5ad(f)
        X = np.log1p(a.X / a.X.sum(1, keepdims=True) * 1e4)
        names = a.obs.index.str.split("_").str[1].str.upper()
        ctrl_mask = names == "NON-TARGETING"
        mu = X[ctrl_mask].mean(0)
        sd = X[ctrl_mask].std(0) + 1e-3
        z = (X - mu) / sd
        impact = {}
        for n, row in zip(names[~ctrl_mask], z[~ctrl_mask]):
            impact[n] = float(np.log10(1 + (np.abs(row) > 3).sum()))  # log #genes moved >3 control SDs
        targets["replogle_k562_knockdown_impact"] = impact
    return targets


def main():
    ck = MappedCheckpoint(MODEL_DIR)
    gt = vocab.gene_tokens()
    genes = sorted(gt, key=gt.get)
    ids = np.array([gt[g] for g in genes])
    lo, hi = ids.min(), ids.max() + 1
    assert hi - lo == len(ids), "gene tokens expected contiguous"

    E_all = ck.get("model.embed_tokens.weight")
    E = E_all[lo:hi].float().numpy()
    base_sample = E_all[RNG.choice(262000, 20000, replace=False)].float().numpy()
    report: dict = {"n_gene_tokens": len(genes)}

    # --- 1. global geometry
    report["norm_gene_tokens"] = float(np.linalg.norm(E, axis=1).mean())
    report["norm_base_tokens"] = float(np.linalg.norm(base_sample, axis=1).mean())
    mu_g = E.mean(0)
    report["gene_mean_vector_norm_ratio"] = float(np.linalg.norm(mu_g) / np.linalg.norm(E, axis=1).mean())
    report["cos_gene_mean_vs_base_mean"] = float(mu_g @ base_sample.mean(0) / (np.linalg.norm(mu_g) * np.linalg.norm(base_sample.mean(0))))
    report["participation_ratio_gene"] = participation_ratio(E)
    report["participation_ratio_base"] = participation_ratio(base_sample)
    # linear separability of gene vs text tokens: distance between class means in units of within std
    report["gene_vs_text_mean_sep_sd"] = float(np.linalg.norm(mu_g - base_sample.mean(0)) / np.sqrt(E.var(0).sum()))

    # --- 2. KG alignment
    g2i = {g: i for i, g in enumerate(genes)}
    pairs = np.array([(g2i[a], g2i[b]) for a, b in kg.edges() if a in g2i and b in g2i])
    rand = RNG.choice(len(genes), size=(len(pairs), 2))
    rand = rand[rand[:, 0] != rand[:, 1]]
    adj_idx = [set() for _ in genes]
    for a, b in pairs:
        adj_idx[a].add(b)
        adj_idx[b].add(a)
    # degree-preserving null: endpoint i of a real edge re-paired with a random endpoint of another edge
    deg_null = np.stack([pairs[:, 0], RNG.permutation(pairs[:, 1])], 1)

    def kg_metrics(X):
        Xn = center_normalize(X)
        pos = edge_scores(Xn, pairs)
        p10, exp10 = knn_precision(Xn, adj_idx)
        return {"auroc_vs_random": auroc(pos, edge_scores(Xn, rand)),
                "auroc_vs_degree_null": auroc(pos, edge_scores(Xn, deg_null)),
                "knn_precision@10": p10, "knn_random_expectation": exp10,
                "knn_enrichment": p10 / max(exp10, 1e-9)}

    report["n_kg_edges_in_vocab"] = int(len(pairs))
    report["kg_main_embedding"] = kg_metrics(E)

    PLE = ck.get("model.embed_tokens_per_layer.weight")[lo:hi].float().numpy().reshape(len(genes), N_LAYERS, PLE_DIM)
    per_layer = []
    for l in range(N_LAYERS):
        m = kg_metrics(PLE[:, l, :])
        m["participation_ratio"] = participation_ratio(PLE[:, l, :])
        m["mean_norm"] = float(np.linalg.norm(PLE[:, l, :], axis=1).mean())
        per_layer.append(m)
        print(f"PLE layer {l:2d}: AUROC {m['auroc_vs_random']:.3f} deg-null {m['auroc_vs_degree_null']:.3f} "
              f"kNN enr {m['knn_enrichment']:.1f}x PR {m['participation_ratio']:.1f} |x| {m['mean_norm']:.3f}", flush=True)
    report["kg_ple_per_layer"] = per_layer
    # concatenated PLE (42*256 dims) reduced to its top-512 principal subspace (exact for cosines up to the
    # discarded variance; keeps the probe/kNN memory footprint < 100 MB)
    P = PLE.reshape(len(genes), -1)
    P = P - P.mean(0)
    _, sP, VtP = torch.linalg.svd(torch.from_numpy(P[RNG.choice(len(P), 8000, replace=False)]), full_matrices=False)
    PLE_red = (torch.from_numpy(P) @ VtP[:512].T).numpy()
    del P
    report["kg_ple_concat_pca512"] = kg_metrics(PLE_red)
    print("main", report["kg_main_embedding"], "ple-concat", report["kg_ple_concat_pca512"], flush=True)

    # --- 3. families
    report["families_main"] = family_stats(center_normalize(E), genes)

    # --- 4. linear probes
    targets = load_targets(genes)
    probes = {}
    Ec = E - E.mean(0)
    for name, tdict in targets.items():
        sel = [i for i, g in enumerate(genes) if g in tdict]
        if len(sel) < 200:
            continue
        y = np.array([tdict[genes[i]] for i in sel], dtype=np.float64)
        Xs = Ec[sel]
        # shuffled-label control gives the chance level of the probe
        probes[name] = {"main_embedding": ridge_cv_r2(Xs, y),
                        "ple_concat_pca512": ridge_cv_r2(PLE_red[sel], y),
                        "shuffled_control": ridge_cv_r2(Xs, RNG.permutation(y))}
        print(name, probes[name], flush=True)
    report["probes"] = probes

    # --- 5. principal axes
    U, S, Vt = np.linalg.svd(Ec, full_matrices=False)
    pcs = {}
    for k in range(12):
        order = np.argsort(U[:, k])
        pcs[f"PC{k + 1}"] = {"var_frac": float(S[k] ** 2 / (S**2).sum()),
                             "neg_pole": [genes[i] for i in order[:25]],
                             "pos_pole": [genes[i] for i in order[-25:][::-1]]}
    report["principal_axes"] = pcs

    (RESULTS / "embedding_geometry.json").write_text(json.dumps(report, indent=1))
    np.savez(RESULTS / "embedding_geometry_curves.npz",
             ple_auroc=np.array([m["auroc_vs_random"] for m in per_layer]),
             ple_auroc_deg=np.array([m["auroc_vs_degree_null"] for m in per_layer]),
             ple_knn_enr=np.array([m["knn_enrichment"] for m in per_layer]),
             ple_pr=np.array([m["participation_ratio"] for m in per_layer]),
             ple_norm=np.array([m["mean_norm"] for m in per_layer]))
    print(json.dumps({k: v for k, v in report.items() if k not in ("kg_ple_per_layer", "principal_axes", "probes")}, indent=1))


if __name__ == "__main__":
    main()
