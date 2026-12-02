"""Read the raw bytes of every CellGemma tensor and report what the numbers alone reveal.

No training data, no base model -- just the distribution of the weights. For each tensor:
  dtype, shape, #params, mean, std, min, max, fraction of exact zeros, kurtosis, and the
  bf16-specific things you can only see in the raw bits:
    * #subnormal / #inf / #nan values
    * fraction of values whose mantissa is exactly 0 (i.e. an exact power of two -- a fingerprint
      of quantisation or of a buffer that was written as a constant)
    * the set of distinct values when it is tiny (constants, masks, scalar buffers)
Then structural read-outs that need no labels:
  * RMSNorm gains: how far each layer's norm gain deviates from 1, where the model amplifies/suppresses
  * layer_scalar (the learned residual gain of every block): the actual depth profile of the network
  * embedding row norms: are gene tokens / special tokens outliers? which single tokens have the
    largest or smallest vectors (the model's most and least "opinionated" tokens)
  * attention q/k/v norm gains and head-dim split (which layers use the 512-dim global heads)
  * per-tensor 'effective rank' via the entropy of the squared singular values on a random slice
This is the honest "by eye" pass: everything here is derivable from the checkpoint with zero priors.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg.paths import MODEL_DIR, RESULTS  # noqa: E402
from cg.st_mmap import MappedCheckpoint  # noqa: E402
from cg.vocab import gene_tokens, tokenizer  # noqa: E402

torch.set_num_threads(4)


CHUNK = 1 << 24  # elements per streamed chunk (32 MB bf16): the 3B-element PLE table never materialises


def _chunks(t: torch.Tensor):
    flat = t.reshape(-1)
    for s in range(0, flat.numel(), CHUNK):
        yield flat[s:s + CHUNK]


def bf16_bits(t: torch.Tensor) -> dict:
    """Inspect the raw 16-bit pattern of a bfloat16 tensor (sign|8 exp|7 mantissa), streamed."""
    n = zero = sub = infn = pow2 = 0
    for c in _chunks(t):
        u = c.view(torch.int16).to(torch.int32) & 0xFFFF
        exp = (u >> 7) & 0xFF
        mant = u & 0x7F
        n += u.numel()
        zero += int((u == 0).sum()) + int((u == 0x8000).sum())
        sub += int(((exp == 0) & (mant != 0)).sum())
        infn += int((exp == 0xFF).sum())
        pow2 += int(((mant == 0) & (exp != 0) & (exp != 0xFF)).sum())
    return {"frac_zero": zero / n, "frac_subnormal": sub / n, "frac_inf_nan": infn / n,
            "frac_exact_pow2": pow2 / n, "n": int(n)}


def moments(x: torch.Tensor) -> dict:
    """Streamed mean/std/min/max/kurtosis in float64 accumulators."""
    n = 0
    s1 = s2 = s3 = s4 = 0.0
    mn, mx = float("inf"), float("-inf")
    for c in _chunks(x):
        f = c.double()
        n += f.numel()
        s1 += float(f.sum()); s2 += float((f * f).sum()); s3 += float((f ** 3).sum()); s4 += float((f ** 4).sum())
        mn = min(mn, float(f.min())); mx = max(mx, float(f.max()))
    mu = s1 / n
    var = max(s2 / n - mu * mu, 0.0)
    sd = var ** 0.5
    m4 = s4 / n - 4 * mu * s3 / n + 6 * mu * mu * s2 / n - 3 * mu ** 4
    return {"mean": mu, "std": sd, "min": mn, "max": mx, "kurtosis": m4 / (var * var + 1e-30),
            "absmax_over_std": max(abs(mn), abs(mx)) / (sd + 1e-30)}


def eff_rank(W: torch.Tensor, cap: int = 2048) -> float:
    if W.ndim != 2:
        return float("nan")
    A = W.float()
    if A.shape[0] > cap:
        A = A[torch.randperm(A.shape[0])[:cap]]
    if A.shape[1] > cap:
        A = A[:, torch.randperm(A.shape[1])[:cap]]
    s = torch.linalg.svdvals(A) ** 2
    p = s / s.sum()
    H = -(p * (p + 1e-30).log()).sum()
    return float(torch.exp(H))  # entropy-based effective rank


def main():
    ck = MappedCheckpoint(MODEL_DIR)
    tok = tokenizer()
    gt = gene_tokens()
    lo, hi = min(gt.values()), max(gt.values()) + 1
    report: dict = {}

    # ---- 1. global tensor table
    rows = []
    for name in sorted(ck.keys()):
        info = ck.info(name)
        t = ck.get(name)
        rec = {"name": name, "dtype": info["dtype"], "shape": info["shape"], "numel": int(np.prod(info["shape"]))}
        if info["dtype"] == "BF16":
            rec.update(bf16_bits(t))
        if t.numel() <= 8:
            rec["values"] = [float(x) for x in t.float().flatten()]
        else:
            rec.update(moments(t))
        rows.append(rec)
    report["tensors"] = rows
    total = sum(r["numel"] for r in rows)
    report["total_params"] = total
    report["param_breakdown"] = {
        "main_embed": int(np.prod(ck.info("model.embed_tokens.weight")["shape"])),
        "per_layer_embed": int(np.prod(ck.info("model.embed_tokens_per_layer.weight")["shape"])),
        "transformer_body": total - int(np.prod(ck.info("model.embed_tokens.weight")["shape"]))
        - int(np.prod(ck.info("model.embed_tokens_per_layer.weight")["shape"])),
    }
    report["embed_frac_of_total"] = (report["param_breakdown"]["main_embed"] + report["param_breakdown"]["per_layer_embed"]) / total

    # ---- 2. depth profile: layer_scalar and norm gains
    ls = [float(ck.get(f"model.layers.{i}.layer_scalar")) for i in range(42)]
    report["layer_scalar_profile"] = ls
    norm_kinds = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                  "post_feedforward_layernorm", "post_per_layer_input_norm"]
    report["norm_gain_mean_by_layer"] = {
        k: [float(ck.get(f"model.layers.{i}.{k}.weight").float().mean()) for i in range(42)] for k in norm_kinds}
    report["final_norm_gain_mean"] = float(ck.get("model.norm.weight").float().mean())

    # ---- 3. embedding row-norm structure (main head, tied)
    E = ck.get("model.embed_tokens.weight")
    rn = torch.zeros(E.shape[0])
    for s in range(0, E.shape[0], 16384):
        rn[s:s + 16384] = E[s:s + 16384].float().norm(dim=1)
    is_gene = torch.zeros(E.shape[0], dtype=torch.bool)
    is_gene[lo:hi] = True
    special = [i for t, i in tok.get_vocab().items() if t.startswith("<") and i < E.shape[0]]
    is_special = torch.zeros(E.shape[0], dtype=torch.bool)
    is_special[special] = True
    is_text = ~is_gene & ~is_special
    report["embed_row_norm"] = {
        "gene_median": float(rn[is_gene].median()), "text_median": float(rn[is_text].median()),
        "special_median": float(rn[is_special].median()),
        "gene_iqr": [float(rn[is_gene].quantile(0.25)), float(rn[is_gene].quantile(0.75))],
        "largest_norm_tokens": [(tok.convert_ids_to_tokens(int(i)), float(rn[i])) for i in rn.argsort(descending=True)[:30]],
        "smallest_norm_gene_tokens": [(tok.convert_ids_to_tokens(int(i + lo)), float(rn[i + lo]))
                                      for i in rn[lo:hi].argsort()[:20]],
        "largest_norm_gene_tokens": [(tok.convert_ids_to_tokens(int(i + lo)), float(rn[i + lo]))
                                     for i in rn[lo:hi].argsort(descending=True)[:20]],
    }

    # ---- 4. attention head-dim and kv-sharing, straight from the shapes
    head = {}
    for i in range(42):
        q = ck.info(f"model.layers.{i}.self_attn.q_proj.weight")["shape"]
        has_kv = f"model.layers.{i}.self_attn.k_proj.weight" in ck
        hd = q[0] // 8
        head[i] = {"q_out": q[0], "head_dim": hd, "global_512": hd == 512, "owns_kv": has_kv}
    report["attention_layout"] = head
    report["n_layers_own_kv"] = sum(v["owns_kv"] for v in head.values())

    # ---- 5. effective rank of a representative set of matrices
    er = {}
    for i in (0, 10, 20, 23, 30, 41):
        for m in ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"):
            k = f"model.layers.{i}.{m}.weight"
            er[k] = {"eff_rank": eff_rank(ck.get(k)), "max_dim": max(ck.info(k)["shape"])}
    report["effective_rank_sample"] = er

    (RESULTS / "raw_params.json").write_text(json.dumps(report, indent=1))

    # ---- human-readable summary
    print(f"total params {total / 1e9:.3f}B  | embeddings {report['embed_frac_of_total'] * 100:.1f}% of all weights")
    print(f"  main embed {report['param_breakdown']['main_embed'] / 1e9:.3f}B  PLE {report['param_breakdown']['per_layer_embed'] / 1e9:.3f}B  body {report['param_breakdown']['transformer_body'] / 1e9:.3f}B")
    print(f"layer_scalar: first {ls[0]:.3f}  min {min(ls):.3f}@L{int(np.argmin(ls))}  max {max(ls):.3f}@L{int(np.argmax(ls))}  last {ls[-1]:.3f}")
    print(f"embed row norm: gene {report['embed_row_norm']['gene_median']:.2f}  text {report['embed_row_norm']['text_median']:.2f}  special {report['embed_row_norm']['special_median']:.2f}")
    print(f"layers owning KV: {report['n_layers_own_kv']}/42 ; global-512 head layers: {[i for i, v in head.items() if v['global_512']]}")
    big = sorted(rows, key=lambda r: r.get("frac_exact_pow2", 0), reverse=True)[:5]
    print("highest frac_exact_pow2:", [(r['name'].replace('model.', ''), round(r.get('frac_exact_pow2', 0), 4)) for r in big])
    kurt = sorted((r for r in rows if "kurtosis" in r), key=lambda r: r["kurtosis"], reverse=True)[:6]
    print("heaviest-tailed tensors (kurtosis):", [(r['name'].replace('model.layers.', 'L').replace('.weight', ''), round(r['kurtosis'], 0)) for r in kurt])
    print("largest-norm tokens:", [t for t, _ in report['embed_row_norm']['largest_norm_tokens'][:12]])


if __name__ == "__main__":
    main()
