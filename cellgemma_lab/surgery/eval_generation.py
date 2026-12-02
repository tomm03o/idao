"""Reference: the released two-stage pipeline (sampled ranked list -> official ExpressionDecoder) on the
same K562 knockdowns used for the dense read-out, so both are scored with identical metrics.

Also scores the *sampled list itself* without the decoder (sign * 1/(rank+1) on listed genes) to separate
Stage-1 quality from Stage-2 (decoder) distortion.

Usage: python surgery/eval_generation.py --n 12 --max-new-tokens 768
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import replogle as RP  # noqa: E402
from cg import runtime as R  # noqa: E402
from cg.decoder import load_decoder, reconstruct  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from surgery.collect_readouts import k562_inputs  # noqa: E402
from surgery.gene_head import pearson  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    d = RP.load()
    ctrl, baseline, _ = k562_inputs(d)
    ms = baseline - ctrl
    dec = load_decoder("k562")
    model = R.load_model()
    out_f = RESULTS / "eval_generation.jsonl"
    done = set()
    if out_f.exists():
        done = {json.loads(l)["pert"] for l in out_f.read_text().splitlines() if l.strip()}
    manifest = json.loads((RESULTS / "readouts_k562" / "manifest.json").read_text())
    valid = set(d.genes)
    for p in manifest["order"][: args.n]:
        if p in done:
            continue
        i = d.perts.index(p)
        prompt = R.build_prompt(f"Gene knockdown: {R.kg_sentence(p)}", d.genes, ctrl, baseline)
        t = time.time()
        text, new = R.generate(model, R.encode(prompt), max_new_tokens=args.max_new_tokens, seed=args.seed)
        dt = time.time() - t
        signed = R.parse_signed_genes(text, valid)
        true = d.X[i] - d.ctrl
        pred = reconstruct(signed, d.genes, baseline, dec) - ctrl
        g2i = {g: k for k, g in enumerate(d.genes)}
        raw = np.zeros(len(d.genes))
        for rank, (g, s) in enumerate(signed):
            raw[g2i[g]] = s / (rank + 1)
        top = np.argsort(-np.abs(true))[:50]
        rec = {"pert": p, "n_new_tokens": int(len(new)), "seconds": dt, "n_genes": len(signed),
               "finished": bool(len(new) < args.max_new_tokens),
               "pearson_delta": pearson(pred, true), "pearson_resid": pearson(pred - ms, true - ms),
               "pearson_delta_top50": pearson(pred[top], true[top]),
               "list_only_spearman_resid": float(__import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(raw, true - ms).statistic),
               "meanshift_pearson_delta": pearson(ms, true), "text_head": text[:400]}
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "text_head"}), flush=True)
        with open(out_f, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
