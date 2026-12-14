"""Red-vs-blue league on the simulator, evaluated on real held-out episodes.

    python3 -m sgym.rl.league --train-lib lib_train.npz --eval-lib lib_eval.npz \
        --tokenizer tok.json --stpu /path/to/sentinel_tpu --rounds 10 --out runs/league1

Each round:
  1. calibrate tau on benign library windows at the target false-positive rate;
  2. train the red agent (PPO + PLR) against the frozen detector;
  3. collect red rollouts: the processes and attacker-shell windows it produced;
  4. post-train the detector on them (outlier exposure, see rl/blue.py);
  5. evaluate the detector on the real held-out library (process level).
Every round appends a JSON line to metrics.jsonl and saves the detector params.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from ..distill.library import Library
from ..sim.env import SimConfig, Simulator
from .blue import BlueConfig, BlueTrainer, process_metrics
from .red import PPOConfig, RedTrainer


def red_windows(sim: Simulator, trajs, max_windows: int, rng: np.random.Generator):
    """Malicious windows the red agent produced: library chunks it emitted + its composed shell windows."""
    ids = np.unique(np.concatenate([np.asarray(t.new_chunks).ravel() for t in trajs]))
    ids = ids[ids >= 0]
    toks = [sim.lib.chunks[ids]] if len(ids) else []
    vals = [sim.lib.chunk_valid[ids]] if len(ids) else []
    for t in trajs:
        sel = (np.asarray(t.inst) >= 0) & (np.asarray(t.shell_len) > 1)
        sh, sl = np.asarray(t.shell)[sel], np.asarray(t.shell_len)[sel]
        if len(sh):
            k = rng.choice(len(sh), min(len(sh), max_windows // max(1, len(trajs))), replace=False)
            toks.append(sh[k])
            vals.append(np.arange(sh.shape[1])[None, :] < sl[k][:, None])
    tok = np.concatenate(toks)
    val = np.concatenate(vals)
    return tok, val, {"red_chunks": int(len(ids)), "red_shell_windows": int(len(tok) - len(ids))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-lib", type=Path, required=True)
    ap.add_argument("--eval-lib", type=Path, required=True)
    ap.add_argument("--stpu", default=None)
    ap.add_argument("--ckpt", type=Path, default=None, help="flax-serialized params of the detector (Stage A)")
    ap.add_argument("--preset", default=None, help="stpu preset (micro/small/base); default: tiny test model")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--red-iters", type=int, default=20)
    ap.add_argument("--blue-steps", type=int, default=200)
    ap.add_argument("--pretrain-steps", type=int, default=0)
    ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--n-envs", type=int, default=512)
    ap.add_argument("--n-steps", type=int, default=24)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--no-red", action="store_true",
                    help="ablation: blue trains on uniformly sampled malicious library windows, no red agent")
    ap.add_argument("--lm-only", action="store_true",
                    help="control: same blue step budget spent on the benign LM objective only (no attack data)")
    ap.add_argument("--mission", action="store_true",
                    help="red must attempt: abstain/timeout costs penalty_detect+2, dense stealth shaping")
    ap.add_argument("--start-round", type=int, default=1, help="resume numbering (with --ckpt of the previous round)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.stpu:
        sys.path.insert(0, a.stpu)
    from stpu import model as M, tokenizer as T

    a.out.mkdir(parents=True, exist_ok=True)
    lib = Library.load(a.train_lib)
    ev = Library.load(a.eval_lib)
    assert lib.meta["vocab_sizes"] == ev.meta["vocab_sizes"], "train and eval libraries need the same tokenizer"
    vs = lib.meta["vocab_sizes"]
    if a.preset:
        mcfg = M.ModelConfig.from_preset(a.preset, vs, lib.L, dropout=0.0)
    else:
        mcfg = M.ModelConfig(vocab_sizes=vs, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_len=lib.L,
                             dropout=0.0, dtype="float32")
    model = M.EventTransformer(mcfg)
    params = model.init(jax.random.PRNGKey(a.seed), jnp.zeros((1, lib.L, len(T.FIELDS)), jnp.int32),
                        jnp.ones((1, lib.L), bool))["params"]
    if a.ckpt:
        params = serialization.from_bytes(params, a.ckpt.read_bytes())
    blue = BlueTrainer(model, params, tuple(T.FIELDS), dict(M.FIELD_WEIGHTS), BlueConfig(), seed=a.seed)
    log = open(a.out / "metrics.jsonl", "a")

    def emit(d):
        d["t"] = round(time.time(), 1)
        log.write(json.dumps(d) + "\n")
        log.flush()
        print(json.dumps(d), flush=True)

    if a.pretrain_steps:
        ls = blue.pretrain(lib, a.pretrain_steps)
        (a.out / "detector_pretrained.msgpack").write_bytes(serialization.to_bytes(blue.params))
        emit({"phase": "pretrain", "steps": a.pretrain_steps, "nll_first": round(ls[0], 3), "nll_last": round(float(np.mean(ls[-20:])), 3)})
    emit({"phase": "eval", "round": 0, **process_metrics(ev, blue.chunk_scores(ev))})

    sim = Simulator(lib, blue.score_fn(), SimConfig(augment=a.augment, **({"penalty_abstain": 12.0, "stealth_coef": 0.5} if a.mission else {})), vocab_sizes=vs)
    red = None
    rng = np.random.default_rng(a.seed)
    for r in range(a.start_round, a.start_round + a.rounds):
        sim.score_library(blue.params)
        tau = sim.calibrate(blue.params, a.fpr)
        sim.cfg = dataclasses.replace(sim.cfg, tau=tau)
        if a.lm_only:
            ls = blue.pretrain(lib, a.blue_steps)
            emit({"phase": "blue", "round": r, "ablation": "lm_only", "lm": round(float(np.mean(ls[-20:])), 4)})
            emit({"phase": "eval", "round": r, **process_metrics(ev, blue.chunk_scores(ev))})
            (a.out / f"detector_r{r}.msgpack").write_bytes(serialization.to_bytes(blue.params))
            continue
        if a.no_red:
            evil = np.flatnonzero(lib.chunk_evil == 1)
            pick = rng.choice(evil, min(len(evil), 1000), replace=False)  # same budget as a red round
            bm = blue.adversarial(lib, lib.chunks[pick], lib.chunk_valid[pick], tau, a.blue_steps)
            emit({"phase": "blue", "round": r, "ablation": "no_red", "red_chunks": int(len(pick)), **bm})
            emit({"phase": "eval", "round": r, **process_metrics(ev, blue.chunk_scores(ev))})
            (a.out / f"detector_r{r}.msgpack").write_bytes(serialization.to_bytes(blue.params))
            continue
        if red is None:
            red = RedTrainer(sim, PPOConfig(n_envs=a.n_envs, n_steps=a.n_steps), seed=a.seed)
        else:
            red.rebuild()
        rm = []
        for _ in range(a.red_iters):
            rm.append(red.train_iter(blue.params))
        last = rm[-1]
        emit({"phase": "red", "round": r, "tau": round(tau, 4), "win_rate": last["win_rate"],
              "detect_rate": last["detect_rate"], "steps_per_s": float(np.median([m["steps_per_s"] for m in rm[1:]] or [last["steps_per_s"]])),
              "env_steps": sum(m["env_steps"] for m in rm), "mean_reward": last["mean_reward"], "entropy": last["entropy"], "level_probs": last["level_probs"]})
        trajs = red.collect(blue.params, 2)
        from ..distill.drift import export_chains
        ch = export_chains(trajs, 10 ** 9, rng)
        emit({"phase": "red_diversity", "round": r, "episodes": len(ch),
              "distinct_chains": len({(c["channel"], c["goal"], tuple(c["chain"])) for c in ch}),
              "distinct_primitives": len({p for c in ch for p in c["chain"]}),
              "win_chains_distinct": len({(c["channel"], c["goal"], tuple(c["chain"])) for c in ch if c["sim_win"]})})
        tok, val, info = red_windows(sim, trajs, 4096, rng)
        bm = blue.adversarial(lib, tok, val, tau, a.blue_steps)
        emit({"phase": "blue", "round": r, **info, **bm})
        emit({"phase": "eval", "round": r, **process_metrics(ev, blue.chunk_scores(ev))})
        (a.out / f"detector_r{r}.msgpack").write_bytes(serialization.to_bytes(blue.params))
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
