"""Where did fine-tuning put the biology?  CellGemma vs base Gemma-4-E4B-it, tensor by tensor.

For every shared text-decoder matrix W (q,k,v,o,gate,up,down,PLE gate/proj) we compute
ΔW = W_cell - W_base and report
  * rel_frob      ||ΔW||_F / ||W_base||_F             (how much the layer moved)
  * pr            participation ratio of σ(ΔW)^2      (intrinsic rank of the update)
  * r50 / r90     #singular directions holding 50/90% of ||ΔW||^2
  * gene_read     for input-side matrices (q,k,v,gate,up,per_layer_input_gate): fraction of the top-32
                  right-singular subspace of ΔW that lies inside the top-128 PCA subspace of the
                  *gene-token* embeddings, divided by the same fraction for a random 128-dim subspace.
                  >1 means the update specifically learned to READ gene-identity directions.
  * gene_write    for output-side matrices (o, down, per_layer_projection): same for left-singular vectors
                  -> the update WRITES into gene-token (= output head, tied) directions.
Also: RMSNorm-scale drift, layer_scalar drift, and movement of shared-vocabulary embeddings
(which text tokens did the model repurpose?).

The ranks found here are the first-principles choice of LoRA rank / target modules for further
fine-tuning: a LoRA must at least be able to represent the update directions that already exist.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import vocab  # noqa: E402
from cg.paths import BASE_DIR, MODEL_DIR, RESULTS  # noqa: E402
from cg.st_mmap import MappedCheckpoint  # noqa: E402

torch.set_num_threads(4)
G = torch.Generator().manual_seed(0)
IN_SIDE = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "per_layer_input_gate")
OUT_SIDE = ("o_proj", "down_proj", "per_layer_projection")


def spectrum_stats(dW: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor]:
    # full spectrum via eigvalsh of the small Gram matrix (exact, ~5x cheaper than SVD);
    # top-32 singular vectors via randomized SVD (only used for subspace overlaps)
    gram = dW @ dW.T if dW.shape[0] <= dW.shape[1] else dW.T @ dW
    e = torch.linalg.eigvalsh(gram.double()).flip(0).clamp(min=0).float()
    S = e.sqrt()
    U, _, V = torch.svd_lowrank(dW, q=40, niter=3)
    Vh = V.T
    c = torch.cumsum(e, 0) / e.sum()
    return ({"pr": float(e.sum() ** 2 / (e**2).sum()),
             "r50": int((c < 0.5).sum()) + 1, "r90": int((c < 0.9).sum()) + 1,
             "top_sv": [float(x) for x in S[:8]]}, U, Vh)


def subspace_overlap(A: torch.Tensor, B: torch.Tensor) -> float:
    """Mean squared projection of orthonormal columns of A (d x r) onto span of orthonormal B (d x k)."""
    return float(((B.T @ A) ** 2).sum() / A.shape[1])


def main():
    cell = MappedCheckpoint(MODEL_DIR)
    base = MappedCheckpoint(BASE_DIR)
    gt = vocab.gene_tokens()
    lo, hi = min(gt.values()), max(gt.values()) + 1

    E = cell.get("model.embed_tokens.weight")
    Eg = E[lo:hi].float()
    Eg = Eg - Eg.mean(0)
    _, _, Vg = torch.linalg.svd(Eg[torch.randperm(len(Eg), generator=G)[:8000]], full_matrices=False)
    gene_sub = Vg[:128].T.contiguous()  # 2560 x 128 orthonormal: where gene tokens live
    rand_sub = torch.linalg.qr(torch.randn(2560, 128, generator=G))[0]
    # text subspace of the same size for a second reference
    Et = E[torch.randint(0, 262000, (8000,), generator=G)].float()
    Et = Et - Et.mean(0)
    text_sub = torch.linalg.svd(Et, full_matrices=False)[2][:128].T.contiguous()

    rows = []
    names = sorted(k for k in cell.keys() if k in base and k.startswith("model.layers."))
    for k in names:
        Wc, Wb = cell.get(k).float(), base.get(k).float()
        if Wc.shape != Wb.shape:
            print("shape mismatch", k, Wc.shape, Wb.shape)
            continue
        m = re.match(r"model\.layers\.(\d+)\.(.+)\.weight$", k) or re.match(r"model\.layers\.(\d+)\.(.+)$", k)
        layer, mod = int(m.group(1)), m.group(2)
        dW = Wc - Wb
        # W_cell = beta * W_base + W_new (W_new orthogonal to W_base). beta ~ 1 and |W_new| >> |W_base| means the
        # base function was kept (no weight decay) and a much larger new component was learned on top of it.
        beta = float((Wc.flatten() @ Wb.flatten()) / (Wb.flatten() @ Wb.flatten() + 1e-12))
        Wnew = Wc - beta * Wb
        rec = {"name": k, "layer": layer, "module": mod.split(".")[-1], "shape": list(Wc.shape),
               "rel_frob": float(dW.norm() / (Wb.norm() + 1e-12)),
               "norm_ratio_cell_over_base": float(Wc.norm() / (Wb.norm() + 1e-12)),
               "cos_cell_base": float((Wc.flatten() @ Wb.flatten()) / (Wc.norm() * Wb.norm() + 1e-12)),
               "beta_base_coeff": beta, "base_energy_frac": float(1 - Wnew.norm() ** 2 / Wc.norm() ** 2)}
        if Wc.ndim == 2:
            st, U, Vh = spectrum_stats(dW)
            rec.update(st)
            short = rec["module"]
            if short in IN_SIDE and Vh.shape[1] == 2560:
                top = Vh[:32].T
                g, r, t = subspace_overlap(top, gene_sub), subspace_overlap(top, rand_sub), subspace_overlap(top, text_sub)
                rec.update(gene_read=g / r, text_read=t / r)
            if short in OUT_SIDE and U.shape[0] == 2560:
                top = U[:, :32]
                g, r, t = subspace_overlap(top, gene_sub), subspace_overlap(top, rand_sub), subspace_overlap(top, text_sub)
                rec.update(gene_write=g / r, text_write=t / r)
        else:
            rec["mean_abs_delta"] = float(dW.abs().mean())
            rec["base_mean"] = float(Wb.mean())
            rec["cell_mean"] = float(Wc.mean())
        rows.append(rec)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "top_sv"}), flush=True)

    # global tensors
    glob = {}
    for k in ("model.norm.weight", "model.per_layer_model_projection.weight", "model.per_layer_projection_norm.weight"):
        Wc, Wb = cell.get(k).float(), base.get(k).float()
        glob[k] = {"rel_frob": float((Wc - Wb).norm() / Wb.norm())}
    # shared-vocabulary embedding drift (main + PLE): which text tokens were repurposed?
    tok = vocab.tokenizer()
    Eb = base.get("model.embed_tokens.weight")
    nb = Eb.shape[0]
    drift = torch.zeros(nb)
    rowcos = torch.zeros(nb)
    nratio = torch.zeros(nb)
    for s in range(0, nb, 16384):
        a, b = E[s:s + 16384].float(), Eb[s:s + 16384].float()
        drift[s:s + 16384] = (a - b).norm(dim=1) / (b.norm(dim=1) + 1e-6)
        rowcos[s:s + 16384] = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-6)
        nratio[s:s + 16384] = a.norm(dim=1) / (b.norm(dim=1) + 1e-6)
    order = torch.argsort(drift, descending=True)
    glob["embed_shared_vocab"] = {
        "median_rel_drift": float(drift.median()), "frac_rows_changed": float((drift > 1e-3).float().mean()),
        "top_moved_tokens": [(tok.convert_ids_to_tokens(int(i)), float(drift[i])) for i in order[:60]],
        "least_moved_tokens": [(tok.convert_ids_to_tokens(int(i)), float(drift[i])) for i in order[-40:]],
        "median_row_cos": float(rowcos.median()),
        "norm_ratio_rows_median": float(nratio.median())}
    Pc, Pb = cell.get("model.embed_tokens_per_layer.weight"), base.get("model.embed_tokens_per_layer.weight")
    sample = torch.randint(0, nb, (20000,), generator=G)
    pd = ((Pc[sample].float() - Pb[sample].float()).norm(dim=1) / (Pb[sample].float().norm(dim=1) + 1e-6))
    glob["ple_shared_vocab_sample"] = {"median_rel_drift": float(pd.median()), "frac_rows_changed": float((pd > 1e-3).float().mean())}
    for t in ["+", "▁+", "-", "▁-", "Source", "Target", "Mean", "Global", "▁knockdown", "▁functional", "uM"]:
        i = tok.convert_tokens_to_ids(t)
        if i is not None and i < nb:
            glob.setdefault("special_tokens_drift", {})[t] = float(drift[i])

    out = {"tensors": rows, "global": glob}
    (RESULTS / "weight_diff.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(glob, indent=1)[:4000])


if __name__ == "__main__":
    main()
