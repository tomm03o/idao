"""Cross-model forensics: how much does each model's STATIC gene representation know about cells?

Models (gene vector = input embedding; for subword models = mean of the token embeddings of '▁GENE'):
  cellgemma   google/cellgemma-e4b   dedicated single token per gene (19.7K added tokens)
  gemma4_base google/gemma-4-E4B-it  same architecture, text-only prior (gene names from literature)
  c2s_scale   vandijklab/C2S-Scale-Gemma-2-2B (Yale + Google) genes as subwords, trained on cell sentences
Same metrics on the same genes: KG edge AUROC and kNN enrichment, linear probes for abundance and for the
generic perturbation response of each CellGemma dataset, and cross-model alignment (linear CKA, and R² of
predicting one model's PCA-64 gene space from another's). Static embeddings are a lower bound for subword
models (their gene meaning is partly built in context) -- reported as such.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import kg  # noqa: E402
from cg.hf_range import S as SESSION  # noqa: E402
from cg.hf_range import fetch, resolve  # noqa: E402
from cg.paths import BASE_DIR, MODEL_DIR, RESULTS  # noqa: E402
from cg.st_mmap import MappedCheckpoint  # noqa: E402
from cg.vocab import gene_tokens  # noqa: E402
from forensics.embedding_geometry import auroc, center_normalize, edge_scores, knn_precision, load_targets, ridge_cv_r2  # noqa: E402

CACHE = Path("/home/user/models/cross_model")
RNG = np.random.default_rng(0)


class _SPWrap:
    """sentencepiece model behind the `tokenizers` encode(...).ids interface (Gemma-2 repos ship tokenizer.model)."""

    def __init__(self, path: Path):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=str(path))

    def encode(self, text: str, add_special_tokens: bool = False):
        class _E:
            pass

        e = _E()
        e.ids = self.sp.encode(text)
        return e


def tokenizer_for(repo: str, local: Path):
    from tokenizers import Tokenizer

    local.mkdir(parents=True, exist_ok=True)
    f = local / "tokenizer.json"
    if f.exists():
        return Tokenizer.from_file(str(f))
    r = SESSION.get(resolve(repo, "tokenizer.json"), timeout=300)
    if r.status_code == 200:
        f.write_bytes(r.content)
        return Tokenizer.from_file(str(f))
    m = local / "tokenizer.model"
    if not m.exists():
        r = SESSION.get(resolve(repo, "tokenizer.model"), timeout=300)
        r.raise_for_status()
        m.write_bytes(r.content)
    return _SPWrap(m)


def subword_gene_vectors(E: torch.Tensor, tok, genes: list[str], prefix: str = " ") -> tuple[np.ndarray, list[int]]:
    vecs, ntok = [], []
    for g in genes:
        ids = tok.encode(prefix + g, add_special_tokens=False).ids
        ids = [i for i in ids if i < E.shape[0]]
        vecs.append(E[ids].float().mean(0).numpy() if ids else np.zeros(E.shape[1], np.float32))
        ntok.append(len(ids))
    return np.stack(vecs), ntok


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")))


def pca(X: np.ndarray, k: int) -> np.ndarray:
    Xc = X - X.mean(0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :k] * S[:k]


def main():
    gt = gene_tokens()
    genes = sorted(gt, key=gt.get)
    lo = min(gt.values())
    spaces: dict[str, np.ndarray] = {}
    info: dict = {}
    ck = MappedCheckpoint(MODEL_DIR)
    spaces["cellgemma"] = ck.get("model.embed_tokens.weight")[lo:lo + len(genes)].float().numpy()
    base = MappedCheckpoint(BASE_DIR)
    tok_b = tokenizer_for("google/gemma-4-E4B-it", CACHE / "gemma4_tok")
    spaces["gemma4_base"], nt = subword_gene_vectors(base.get("model.embed_tokens.weight"), tok_b, genes)
    info["gemma4_base_mean_subwords"] = float(np.mean(nt))
    c2s_f = CACHE / "c2s_embed.pt"
    if not c2s_f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.save(fetch("vandijklab/C2S-Scale-Gemma-2-2B", "model.embed_tokens.weight"), c2s_f)
    Ec = torch.load(c2s_f)
    tok_c = tokenizer_for("vandijklab/C2S-Scale-Gemma-2-2B", CACHE / "c2s_tok")
    spaces["c2s_scale"], nt = subword_gene_vectors(Ec, tok_c, genes)
    info["c2s_mean_subwords"] = float(np.mean(nt))
    del Ec

    g2i = {g: i for i, g in enumerate(genes)}
    pairs = np.array([(g2i[a], g2i[b]) for a, b in kg.edges() if a in g2i and b in g2i])
    rand = RNG.choice(len(genes), size=(len(pairs), 2))
    adj_idx = [set() for _ in genes]
    for a, b in pairs:
        adj_idx[a].add(b)
        adj_idx[b].add(a)
    targets = load_targets(genes)
    probe_keys = ["mean_log1p_expr_k562", "mean_log1p_expr_tahoe"] + sorted(k for k in targets if k.startswith("mean_delta_"))
    res = {"info": info, "models": {}}
    for name, X in spaces.items():
        Xn = center_normalize(X)
        p10, e10 = knn_precision(Xn, adj_idx)
        m = {"kg_auroc": auroc(edge_scores(Xn, pairs), edge_scores(Xn, rand)), "kg_knn_enrichment": p10 / e10}
        Xp = pca(X, 256)
        probes = {}
        for k in probe_keys:
            sel = [i for i, g in enumerate(genes) if g in targets[k]]
            y = np.array([targets[k][genes[i]] for i in sel])
            probes[k] = ridge_cv_r2(Xp[sel], y)["r2"]
        m["probe_r2"] = probes
        m["probe_r2_mean_generic_response"] = float(np.mean([v for k, v in probes.items() if k.startswith("mean_delta_")]))
        res["models"][name] = m
        print(name, json.dumps({"kg_auroc": round(m["kg_auroc"], 3), "knn_enr": round(m["kg_knn_enrichment"], 1),
                                "abund_k562": round(probes["mean_log1p_expr_k562"], 3),
                                "generic_resp_mean": round(m["probe_r2_mean_generic_response"], 3)}), flush=True)
    names = list(spaces)
    P = {n: pca(spaces[n], 64) for n in names}
    align = {}
    for a in names:
        for b in names:
            if a < b:
                align[f"{a}~{b}"] = {"cka_pca64": linear_cka(P[a], P[b])}
    for a in names:
        for b in names:
            if a != b:
                # how much of b's gene space is linearly predictable from a's
                r2 = np.mean([ridge_cv_r2(P[a], P[b][:, j])["r2"] for j in range(8)])
                align.setdefault(f"{a}->{b}", {})["r2_top8_pcs"] = float(r2)
    res["alignment"] = align
    (RESULTS / "cross_model.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(align, indent=1))


if __name__ == "__main__":
    main()
