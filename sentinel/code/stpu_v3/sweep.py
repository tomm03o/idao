"""Sweep su TPU/GPU: più configurazioni in sequenza dentro un solo budget di tempo, ciascuna addestrata e valutata.

Perché uno sweep e non un solo modello enorme: con ~7 M di eventi di training un modello più grande vede lo stesso
dato decine di volte (tetto in epoche in `run_training`). Il tempo in più compra ciò che al progetto manca davvero:
SEED RIPETUTI (un solo seed per quasi tutti gli esperimenti finora) e ABLAZIONI (contesto padre sì/no, taglia).

    python sweep.py --data DIR --out DIR --total-min 450
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from flax import serialization
from jax.sharding import Mesh

from stpu.v3.corpus import Corpus
from stpu.v3.model import SentinelStageAV3MoE
from stpu.v3.train import build_cfg, run_training
import evaluate as ev

CONFIGS = [
    # nome, preset, contesto padre, seed
    ("A_full_ctx_s0", "full", True, 0),
    ("B_full_noctx_s0", "full", False, 0),
    ("C_full_ctx_s1", "full", True, 1),
    ("D_full_ctx_s2", "full", True, 2),
    ("E_small_ctx_s0", "small", True, 0),
    ("G_xl_ctx_s0", "xl", True, 0),           # 213 M: verifica che la taglia NON sia la leva (P1: ~0,77 a ogni scala)
    ("F_full_noctx_s1", "full", False, 1),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--total-min", type=float, default=450.0)
    ap.add_argument("--batch-size", type=int, default=128); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-epochs", type=float, default=20.0); ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--sources", nargs="*", default=None, help="restringe sorgenti di training e valutazione")
    ap.add_argument("--smoke", action="store_true", help="tutti i preset diventano 'smoke' (prova del cablaggio)")
    ap.add_argument("--w-beth", type=float, default=0.30); ap.add_argument("--w-sgym", type=float, default=0.35)
    ap.add_argument("--w-theia", type=float, default=0.35)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.data / "meta.json").read_text())
    if a.sources:
        meta["sources"] = [s for s in meta["sources"] if s in a.sources]
    train = Corpus.load(a.data / "train.npz")
    vals = {s: Corpus.load(a.data / f"cal_{s}.npz") for s in meta["sources"]}
    weights = {k: v for k, v in (("beth", a.w_beth), ("sgym", a.w_sgym), ("theia", a.w_theia)) if k in meta["sources"]}
    dtype = "bfloat16" if jax.default_backend() == "tpu" else ("float16" if jax.default_backend() == "gpu" else "float32")
    cfgs = [c for c in CONFIGS if not a.only or c[0] in a.only]
    if a.smoke:
        cfgs = [(n, "smoke", u, sd) for n, _, u, sd in cfgs]
    t_all = time.time()
    summary = {}
    for i, (name, preset, use_ctx, seed) in enumerate(cfgs):
        remaining = a.total_min - (time.time() - t_all) / 60.0
        budget = max(remaining / (len(cfgs) - i) - 6.0, 5.0)        # 6 min per valutazione
        if remaining < 12:
            print(f"[SWEEP] tempo esaurito prima di {name}", flush=True); break
        print(f"\n[SWEEP] {name}: preset={preset} ctx={use_ctx} seed={seed} budget={budget:.0f} min", flush=True)
        cfg = build_cfg(meta["vocab_sizes"], meta["ctx_vocab"] if use_ctx else 0, dtype, preset)
        od = a.out / name
        r = run_training(train, vals, cfg, od, source_weights=weights, batch_size=a.batch_size, lr=a.lr,
                         budget_min=budget, max_epochs=a.max_epochs, warmup=a.warmup, seed=seed, resume=True)
        ecfg = build_cfg(meta["vocab_sizes"], meta["ctx_vocab"] if use_ctx else 0, "float32", preset)
        model = SentinelStageAV3MoE(ecfg)
        st = serialization.msgpack_restore((od / "best_params_fp16.msgpack").read_bytes())
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), st["params"])
        mesh = Mesh(np.array(jax.devices()), ("d",))
        rep = {src: ev.evaluate_source(src, a.data, params, model, mesh, train, meta, 64) for src in meta["sources"]}
        (od / "eval.json").write_text(json.dumps(rep, indent=1, default=float))
        summary[name] = {"preset": preset, "ctx": use_ctx, "seed": seed, "n_params": r["n_params"], "steps": r["steps"],
                         "best_step": r["best_step"], "best_val": r["best_val"], "train_minutes": r["train_minutes"],
                         "eval": {src: {c: {k: v for k, v in rep[src][c].items() if k in ("auroc_global", "auroc_within_host", "auroc_host_only")}
                                        for c in ("acat", "acat_sess", "nov_g")} for src in rep}}
        (a.out / "sweep_summary.json").write_text(json.dumps(summary, indent=1, default=float))
        print(f"[SWEEP] {name} fatto: {json.dumps(summary[name]['eval'], default=float)[:600]}", flush=True)
    print(f"[SWEEP] totale {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
