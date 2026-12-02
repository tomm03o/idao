"""Second 'by eye' pass on the raw weights: three things the first scan pointed at.

1. Gene tokens whose embedding never moved from initialisation.
   Many rare genes share an almost identical row norm (~14.41). A tight norm cluster is the fingerprint of
   untrained rows (random init vectors of fixed dimension concentrate in norm). We find the cluster, count it,
   test that those rows are mutually near-orthogonal (random) and check that they are the genes never/rarely
   expressed in the controls -> "genes the model effectively does not know".
2. Massive channels. RMSNorm gains have kurtosis up to ~650: a few hidden dimensions carry gains orders of
   magnitude above the rest. We list them per norm and test whether the SAME channels recur across layers
   (a residual-stream 'register' that every block reads/writes).
3. The layer_scalar depth profile against the base model: where training changed the residual gain, and the
   L23 bottleneck (x0.05) right before the KV-shared stack.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg.paths import BASE_DIR, MODEL_DIR, RESULTS  # noqa: E402
from cg.st_mmap import MappedCheckpoint  # noqa: E402
from cg.vocab import gene_tokens  # noqa: E402


def main():
    ck = MappedCheckpoint(MODEL_DIR)
    gt = gene_tokens()
    lo, hi = min(gt.values()), max(gt.values()) + 1
    inv = {v: k for k, v in gt.items()}
    out: dict = {}

    # ---- 1. untrained gene rows
    Eg = ck.get("model.embed_tokens.weight")[lo:hi].float()
    n = Eg.norm(dim=1).numpy()
    hist, edges = np.histogram(n, bins=200)
    peak = int(hist.argmax())
    centre = float((edges[peak] + edges[peak + 1]) / 2)
    tol = 0.02
    in_cluster = np.abs(n - centre) < tol
    idx = np.where(in_cluster)[0]
    rest = np.where(~in_cluster)[0]
    rng = np.random.default_rng(0)

    def mean_abs_cos(ix, k=1500):
        ix = rng.choice(ix, min(k, len(ix)), replace=False)
        X = Eg[ix] / Eg[ix].norm(dim=1, keepdim=True)
        S = (X @ X.T).numpy()
        return float(np.abs(S[np.triu_indices(len(ix), 1)]).mean())

    ctrl = json.loads((MODEL_DIR / "controls_sample.json").read_text())
    detect = Counter()
    for blob in ctrl.values():
        X = np.array([c["expression"] for c in blob["cells"]], dtype=np.float32)
        for g, v in zip(blob["genes"], (X > 0).mean(0)):
            detect[g.upper()] = max(detect[g.upper()], float(v))
    det_in = np.array([detect.get(inv[i + lo], 0.0) for i in idx])
    det_out = np.array([detect.get(inv[i + lo], 0.0) for i in rest])
    out["untrained_gene_rows"] = {
        "norm_peak": centre, "n_in_peak": int(in_cluster.sum()), "frac_of_gene_vocab": float(in_cluster.mean()),
        "mean_abs_cos_within_peak": mean_abs_cos(idx), "mean_abs_cos_other_genes": mean_abs_cos(rest),
        "random_expectation_abs_cos": float(np.sqrt(2 / np.pi / Eg.shape[1])),
        "detected_in_controls_frac_peak": float((det_in > 0).mean()),
        "detected_in_controls_frac_other": float((det_out > 0).mean()),
        "examples": [inv[i + lo] for i in rng.choice(idx, min(40, len(idx)), replace=False)],
        "norm_histogram": {"counts": hist.tolist(), "edges": edges.tolist()},
    }

    # ---- 2. massive channels in norm gains
    kinds = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
             "post_feedforward_layernorm", "post_per_layer_input_norm"]
    top_counter: Counter = Counter()
    per = {}
    for k in kinds:
        tops = []
        for i in range(42):
            w = ck.get(f"model.layers.{i}.{k}.weight").float()
            z = (w - w.median()) / (w.abs().median() + 1e-6)
            t = torch.topk(z.abs(), 5).indices.tolist()
            tops.append({"layer": i, "channels": t, "gain": [float(w[c]) for c in t],
                         "median_gain": float(w.median())})
            top_counter.update(t)
        per[k] = tops
    out["massive_channels"] = {"most_recurrent": top_counter.most_common(15), "per_norm": per}
    w = ck.get("model.norm.weight").float()
    out["final_norm_top_channels"] = [(int(c), float(w[c])) for c in torch.topk(w.abs(), 10).indices]
    # is the embedding itself loaded on those channels?
    E_all = ck.get("model.embed_tokens.weight")
    sample = E_all[torch.randint(0, E_all.shape[0], (20000,))].float()
    ch_rms = sample.pow(2).mean(0).sqrt()
    out["embedding_channel_rms_top"] = [(int(c), float(ch_rms[c])) for c in torch.topk(ch_rms, 10).indices]
    out["embedding_channel_rms_median"] = float(ch_rms.median())

    # ---- 3. layer_scalar vs base
    ls_cell = [float(ck.get(f"model.layers.{i}.layer_scalar")) for i in range(42)]
    prof = {"cell": ls_cell}
    if (BASE_DIR / "model.safetensors").exists():
        base = MappedCheckpoint(BASE_DIR)
        prof["base"] = [float(base.get(f"model.layers.{i}.layer_scalar")) for i in range(42)]
    # cumulative scale applied to everything written before layer i (product of later scalars)
    c = np.array(ls_cell)
    prof["cell_weight_of_layer_output_at_final"] = [float(np.prod(c[i:])) for i in range(42)]
    out["layer_scalar"] = prof

    (RESULTS / "raw_params_deep.json").write_text(json.dumps(out, indent=1))
    u = out["untrained_gene_rows"]
    print(f"untrained-looking gene rows: {u['n_in_peak']} ({u['frac_of_gene_vocab'] * 100:.1f}%) at |e|~{u['norm_peak']:.3f}; "
          f"|cos| within {u['mean_abs_cos_within_peak']:.4f} vs others {u['mean_abs_cos_other_genes']:.4f} "
          f"(random {u['random_expectation_abs_cos']:.4f}); detected in controls {u['detected_in_controls_frac_peak']:.2f} vs {u['detected_in_controls_frac_other']:.2f}")
    print("examples:", u["examples"][:20])
    print("most recurrent massive channels (channel, #norms*layers in top5):", out["massive_channels"]["most_recurrent"][:10])
    print("final norm top channels:", out["final_norm_top_channels"][:6])
    print("embedding channel rms top:", out["embedding_channel_rms_top"][:6], "median", round(out["embedding_channel_rms_median"], 4))
    if "base" in prof:
        print("layer_scalar base:", [round(x, 2) for x in prof["base"]])
    print("weight of each layer's output in the final residual (product of later scalars):",
          [f"{x:.2g}" for x in prof["cell_weight_of_layer_output_at_final"]])


if __name__ == "__main__":
    main()
