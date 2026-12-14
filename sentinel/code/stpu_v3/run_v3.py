"""Entry point: addestra Stage A v3 su un corpus preparato (prepare_data.py) e valuta.

    python run_v3.py --data DIR --out DIR --preset full --budget-min 420
    python run_v3.py --data DIR --out DIR --preset smoke --steps 300       # prova su CPU
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import jax

from stpu.v3.corpus import Corpus
from stpu.v3.train import build_cfg, run_training, pack_fp16
from stpu.v3.model import estimate_v3_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preset", default="full", choices=["smoke", "small", "full", "xl"])
    ap.add_argument("--dtype", default="auto"); ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--budget-min", type=float, default=None); ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--w-beth", type=float, default=0.30); ap.add_argument("--w-sgym", type=float, default=0.35)
    ap.add_argument("--w-theia", type=float, default=0.35)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=500); ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--no-resume", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    meta = json.loads((a.data / "meta.json").read_text())
    dtype = a.dtype if a.dtype != "auto" else ("bfloat16" if jax.default_backend() == "tpu" else
                                              "float16" if jax.default_backend() == "gpu" else "float32")
    cfg = build_cfg(meta["vocab_sizes"], meta["ctx_vocab"], dtype, a.preset)
    print("[CFG]", cfg, estimate_v3_params(cfg), flush=True)
    train = Corpus.load(a.data / "train.npz")
    vals = {s: Corpus.load(a.data / f"cal_{s}.npz") for s in meta["sources"]}
    weights = {"beth": a.w_beth, "sgym": a.w_sgym, "theia": a.w_theia}
    weights = {k: v for k, v in weights.items() if k in meta["sources"]}
    r = run_training(train, vals, cfg, a.out, source_weights=weights, batch_size=a.batch_size, lr=a.lr,
                     warmup=a.warmup, steps=a.steps, budget_min=a.budget_min, alpha=a.alpha,
                     eval_every=a.eval_every, ckpt_every=a.ckpt_every, resume=not a.no_resume, seed=a.seed)
    (a.out / "cfg.json").write_text(json.dumps({"preset": a.preset, "dtype": dtype, "weights": weights}, indent=1))
    print("[DONE] best_step", r["best_step"], "best_val", r["best_val"], flush=True)


if __name__ == "__main__":
    main()
