"""clean_phylo_jax.py: Clean Phylogenetic Ablation in pure JAX XLA (reuses vel_jax_tpu.py).

Trains three completely clean species priors from scratch on the exact same seeds:
  1. prior_full      (kin_weight=0.5, drives=1.0)
  2. prior_no_kin    (kin_weight=0.0, drives=1.0)
  3. prior_no_drives (kin_weight=0.5, drives=0.0)
Then evaluates all three + random_frozen on 20 unseen paired seeds (70000..70019, 60 days)
with two-sided paired Wilcoxon tests! Runs fast even on standard Kaggle CPU (XLA ~14 w-days/s)
and scales automatically to 2xT4 / 8x TPU v5e-8.
"""
from __future__ import annotations

import functools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, random

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from vel_jax_tpu import (
    ACT_EVERY,
    C_MAX,
    D_HIDDEN,
    adam_init,
    adam_update,
    compute_gae_jax,
    extract_world_metrics,
    init_net_params,
    init_world_jax,
    paired_wilcoxon,
    ppo_loss_fn,
    rollout_one_world,
    run_independent_condition_tpu,
)


def train_clean_prior(name: str, drives_on: float, kin_weight: float, n_rounds: int = 5, worlds_per_chip: int = 16, days: int = 40) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    n_dev = jax.local_device_count()
    W_tot = n_dev * worlds_per_chip
    t_dec = 16
    gamma_k = 0.99 ** ACT_EVERY

    params0 = init_net_params(random.PRNGKey(2026))
    opt0 = adam_init(params0)
    p_rep = jax.tree_util.tree_map(lambda a: jnp.stack([jnp.asarray(a)] * n_dev, axis=0), params0)
    opt_rep = jax.tree_util.tree_map(lambda a: jnp.stack([jnp.asarray(a)] * n_dev, axis=0), opt0)

    @functools.partial(jax.pmap, axis_name="chip")
    def init_w(keys):
        return jax.vmap(init_world_jax)(keys)

    @functools.partial(jax.pmap, axis_name="chip")
    def step_day(params, opt_st, ws_b, h_b, keys_b):
        ws_b, h_b, traj, bv = jax.vmap(
            lambda w, h, k: rollout_one_world(params, w, h, k, t_dec, drives_on, kin_weight, 0)
        )(ws_b, h_b, keys_b)
        adv, ret = jax.vmap(lambda r, v, d, va, b: compute_gae_jax(r, v, d, va, b, gamma_k))(
            traj["reward"], traj["value"], traj["done"], traj["valid"], bv
        )

        def ep(c_, _):
            pc, oc = c_
            (_, _), g = jax.value_and_grad(ppo_loss_fn, has_aux=True)(pc, traj, adv, ret, 0.0, 0.0)
            g = lax.pmean(g, axis_name="chip")
            return adam_update(pc, g, oc, lr=3e-4), None

        (params, opt_st), _ = lax.scan(ep, (params, opt_st), None, length=3)
        return params, opt_st, ws_b, h_b, traj["valid"].astype(jnp.int32).sum()

    history = []
    cum_dec = 0
    for rnd in range(n_rounds):
        t0 = time.perf_counter()
        seeds = np.arange(10000 + rnd * W_tot, 10000 + (rnd + 1) * W_tot, dtype=np.int32).reshape(n_dev, worlds_per_chip)
        ws_b = init_w(jax.vmap(jax.vmap(random.PRNGKey))(seeds))
        h_b = jnp.zeros((n_dev, worlds_per_chip, C_MAX, D_HIDDEN), jnp.float32)
        for d in range(days):
            ks = jax.vmap(jax.vmap(random.PRNGKey))(seeds * 1000 + d + 1)
            p_rep, opt_rep, ws_b, h_b, dc = step_day(p_rep, opt_rep, ws_b, h_b, ks)
            cum_dec += int(np.asarray(dc).sum())
        jax.block_until_ready(p_rep)
        dt = time.perf_counter() - t0
        m = extract_world_metrics(ws_b, np.zeros((n_dev, worlds_per_chip)), np.ones((n_dev, worlds_per_chip)), days)
        row = {
            "round": rnd + 1, "elapsed_s": round(dt, 1), "cum_decisions": cum_dec,
            "n_alive_mean": float(m["n_alive_mean"].mean()),
            "births_mean": float(m["births"].mean()),
            "violence_share": float(m["violence_share"].mean()),
        }
        history.append(row)
        print(f"[JAX-CLEAN {name:16s} R{rnd+1}/{n_rounds}] {dt:5.1f}s | alive={row['n_alive_mean']:.2f} | births={row['births_mean']:.2f} | viol={row['violence_share']:.3f}", flush=True)

    prior = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), p_rep)
    return prior, history


def main() -> int:
    out_dir = Path("/kaggle/working/jax_clean_phylo")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_dev = jax.local_device_count()
    print(f"=== JAX CLEAN PHYLO ABLATION | {n_dev}x {jax.devices()[0].device_kind} ===", flush=True)

    p_full, h_full = train_clean_prior("prior_full", drives_on=1.0, kin_weight=0.5)
    p_nokin, h_nokin = train_clean_prior("prior_no_kin", drives_on=1.0, kin_weight=0.0)
    p_nodrv, h_nodrv = train_clean_prior("prior_no_drives", drives_on=0.0, kin_weight=0.5)

    w_per = max(1, 20 // n_dev)
    eval_seeds = np.arange(70000, 70000 + n_dev * w_per, dtype=np.int32).reshape(n_dev, w_per)

    ev_full = run_independent_condition_tpu("prior_full", p_full, eval_seeds, 60, 1.0, 0.5, 0, False)
    ev_nokin = run_independent_condition_tpu("prior_no_kin", p_nokin, eval_seeds, 60, 1.0, 0.5, 0, False)
    ev_nodrv = run_independent_condition_tpu("prior_no_drives", p_nodrv, eval_seeds, 60, 1.0, 0.5, 0, False)
    ev_rand = run_independent_condition_tpu("random_frozen", None, eval_seeds, 60, 1.0, 0.5, 0, False)

    tests = {
        "jax_full_vs_random_survival":      paired_wilcoxon(ev_full["n_alive_mean"], ev_rand["n_alive_mean"], 0),
        "jax_clean_drives_births":          paired_wilcoxon(ev_full["births"], ev_nodrv["births"], 1),
        "jax_clean_drives_bpd":             paired_wilcoxon(ev_full["births_per_death"], ev_nodrv["births_per_death"], 2),
        "jax_clean_kin_violence_share":     paired_wilcoxon(ev_full["violence_share"], ev_nokin["violence_share"], 3),
        "jax_clean_kin_survival":           paired_wilcoxon(ev_full["n_alive_mean"], ev_nokin["n_alive_mean"], 4),
        "jax_nokin_vs_random_violence":     paired_wilcoxon(ev_nokin["violence_share"], ev_rand["violence_share"], 5),
    }

    summary = {
        "device_kind": jax.devices()[0].device_kind,
        "n_paired_seeds": int(n_dev * w_per),
        "train": {"full": h_full, "no_kin": h_nokin, "no_drives": h_nodrv},
        "evals_summary": {
            k: {mk: {"mean": float(mv.mean()), "std": float(mv.std(ddof=1))} for mk, mv in v.items()}
            for k, v in (("prior_full", ev_full), ("prior_no_kin", ev_nokin), ("prior_no_drives", ev_nodrv), ("random_frozen", ev_rand))
        },
        "tests": tests,
    }
    (out_dir / "summary_jax_clean.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== JAX CLEAN PHYLO TESTS ===", flush=True)
    for k, v in tests.items():
        print(f"  {k:34s}: A={v['a_mean']:.4f} vs B={v['b_mean']:.4f} | diff={v['mean_diff']:+.4f} | W={v['wins']}/{v['n']} | p={v['p_wilcoxon']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
