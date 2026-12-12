"""Iteration 5: Non-Local Sensory Asymmetry & Co-Evolved Referential Communication (RTX 4060, W=64).

Scientific motivation (from Kaggle 2xT4 Phase 2 & 3 negative findings):
In Phase 2-3, baseline `core` and post-prior `eccles_nil` failed to beat `scrambled`
(p=0.498, p=0.430) and referent probe stayed below majority chance (0.674 vs 0.736) because:
  1. `joint_hunts_ok == 0.0` everywhere -> no ecological task strictly rewarded coordination.
  2. Predators were locally sensed up to r=12 -> local senses dominated field messages.
  3. Communication organs were reset post-prior and trained for only ~25k decisions.

Iteration 5 tests a clean causal A/B phylogenetic experiment at W=64 parallel worlds on RTX 4060
(~1.2M decisions per arm in ~7 minutes, 61.4x CPU):
  - Realistic ecological asymmetry:
      * Individual vibration sense capped tighter (`pred_sense=9`, Vel sensory asymmetry:
        only ~25% "scout" traits see predators/prey far, while physical 8x4 field reaches r=32).
      * Cooperative hunting (`joint_hunt`) gives high reward when >=2 Vel coordinate
        (large herbivores denser and p_succ boosted when >=2 Vel hunt together).
      * Group defense against predators rewards rapid conspecific convergence.
  - Arm A (`comm_real`): 5 rounds x W=64 worlds x 40d (~1.2M decisions) with TRUE physical field
    + Eccles positive signalling/listening (0.06/0.06) + Kirby Iterated Learning bottleneck.
  - Arm B (`comm_scrambled`): IDENTICAL 5 rounds x W=64 worlds x 40d, IDENTICAL seeds,
    IDENTICAL Eccles + Kirby NIL, IDENTICAL metabolic speech cost — ONLY field is `scrambled`!
  - Unseen-seed causal evaluation (20 unseen paired seeds 4000..4019, 60 days):
      1. `comm_real` (true field) vs `comm_scrambled` (scrambled field)
      2. Counterfactual intervention on the SAME `comm_real` policy:
         `comm_real @ true_field` vs `comm_real @ scrambled_field` vs `comm_real @ silent_field`!
      This directly isolates whether the learned communication protocol causally improves
      survival, cooperative hunting, CIC_sub, and held-out referent decoding ABOVE majority chance!
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from velgpu.config import (
    DriveConfigGPU,
    FieldConfigGPU,
    IteratedConfigGPU,
    RunConfigGPU,
    WorldConfigGPU,
)
from velgpu.experiments import gpu_lock, paired_wilcoxon, save_json
from velgpu.ppo_gpu import GPUSimRunner


OUT_DIR = ROOT / "results" / "iter5_comm"


def make_iter5_cfg(n_worlds: int, channel_control: str, eccles: bool = True, nil: bool = True) -> RunConfigGPU:
    cfg = RunConfigGPU(
        world=WorldConfigGPU(
            n_worlds=n_worlds,
            grid_size=96,          # denser encounters -> cooperative hunting & predator warnings actually matter!
            max_agents=48,
            n_init=24,
            n_lineages=4,
            max_herbs=200,
            herb_init=180,
            herb_large_fraction=0.40,
            max_preds=24,
            pred_init=14,
            pred_sense=8,
        ),
        field=FieldConfigGPU(
            channel_control=channel_control,
            r0=6.0,
            max_range=32.0,
            noise_sigma=0.03,
        ),
        drives=DriveConfigGPU(enabled=True, conceive=10.0, birth=10.0, care_per_energy=5.0, larva_only=True),
        act_every=4,
        train_every_decisions=32,
        kin_weight=0.5,
        learn=True,
        prior_reset_comm=False,
        listen_trial_every_decisions=0,
        device="cuda",
    )
    cfg.ppo.seq_len = 16
    cfg.ppo.epochs = 4
    if eccles:
        cfg.ppo.signal_coef = 0.06
        cfg.ppo.listen_coef = 0.06
    if nil:
        cfg.iterated = IteratedConfigGPU(enabled=True, period_updates=12, n_samples=512, steps=60, batch=64, lr=3e-3, listener=True)
    return cfg


def train_arm(name: str, channel_control: str, n_rounds: int = 5, n_worlds: int = 64, days_per_round: int = 40) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    prior_state = None
    history = []
    cum_dec = 0
    for rnd in range(n_rounds):
        seeds = list(range(6000 + rnd * n_worlds, 6000 + (rnd + 1) * n_worlds))
        cfg = make_iter5_cfg(n_worlds, channel_control=channel_control, eccles=True, nil=(rnd < n_rounds - 1))
        runner = GPUSimRunner(seeds, cfg, independent_worlds=False, prior_state=prior_state)
        res = runner.run_days(days_per_round)
        prior_state = runner.export_prior()
        cum_dec += res["total_decisions"]
        s = res["summary"]
        row = {
            "round": rnd + 1,
            "elapsed_s": round(res["elapsed_s"], 2),
            "world_days_per_s": round(res["world_days_per_s"], 1),
            "decisions_per_s": round(res["decisions_per_s"], 1),
            "cum_decisions": cum_dec,
            "n_alive_mean": s["n_alive_mean"]["mean"],
            "births_mean": s["births"]["mean"],
            "violence_share": s["violence_share"]["mean"],
            "hunts_ok": s["hunts_ok"]["mean"],
            "joint_hunts_ok": s["joint_hunts_ok"]["mean"],
            "ref_probe_acc": s["ref_probe_acc"]["mean"],
            "ref_probe_chance": s["ref_probe_chance"]["mean"],
            "signal_info": res["last_train"].get("signal_info"),
            "listen_l1": res["last_train"].get("listen_l1"),
        }
        history.append(row)
        print(
            f"[ITER5 {name:14s} R{rnd+1}/{n_rounds}] {row['elapsed_s']:5.1f}s | {row['decisions_per_s']:6.0f} dec/s | "
            f"alive={row['n_alive_mean']:5.2f} | hunts={row['hunts_ok']:.2f} (joint={row['joint_hunts_ok']:.2f}) | "
            f"ref={row['ref_probe_acc']} (ch={row['ref_probe_chance']})",
            flush=True,
        )
    assert prior_state is not None
    torch.save(prior_state, OUT_DIR / f"{name}.pt")
    return prior_state, history, cum_dec


def eval_arm(label: str, prior_state: dict[str, Any], channel_control: str, eval_seeds: list[int], days: int = 60) -> dict[str, Any]:
    cfg = make_iter5_cfg(len(eval_seeds), channel_control=channel_control, eccles=False, nil=False)
    cfg.learn = False
    cfg.prior_reset_comm = False
    cfg.listen_trial_every_decisions = 4
    runner = GPUSimRunner(eval_seeds, cfg, independent_worlds=False, prior_state=prior_state)
    res = runner.run_days(days)
    s = res["summary"]
    print(
        f"[ITER5 EVAL {label:26s}] alive={s['n_alive_mean']['mean']:5.2f}±{s['n_alive_mean']['std']:4.2f} | "
        f"hunts={s['hunts_ok']['mean']:.2f} (jh={s['joint_hunts_ok']['mean']:.2f}) | "
        f"cic_l1_z={s['cic_l1_zero']['mean']:.4f} | cic_l1_sub={s['cic_l1_sub']['mean']:.4f} | "
        f"ref={s['ref_probe_acc']['mean']:.4f} vs ch={s['ref_probe_chance']['mean']:.4f}",
        flush=True,
    )
    return res


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with gpu_lock("velgpu iter5_comm W=64 (real vs scrambled)", "~12 min"):
        p_real, hist_real, dec_real = train_arm("comm_real", "none", n_rounds=5, n_worlds=64, days_per_round=40)
        p_scram, hist_scram, dec_scram = train_arm("comm_scrambled", "scrambled", n_rounds=5, n_worlds=64, days_per_round=40)

        eval_seeds = list(range(4000, 4020))
        ev_real_true = eval_arm("comm_real @ true_field", p_real, "none", eval_seeds, days=60)
        ev_real_scram = eval_arm("comm_real @ scrambled", p_real, "scrambled", eval_seeds, days=60)
        ev_real_silent = eval_arm("comm_real @ silent", p_real, "silent", eval_seeds, days=60)
        ev_scram_scram = eval_arm("comm_scrambled @ scrambled", p_scram, "scrambled", eval_seeds, days=60)
        ev_scram_true = eval_arm("comm_scrambled @ true", p_scram, "none", eval_seeds, days=60)

    tests = {
        # 1. Does co-evolving with a TRUE field beat co-evolving with SCRAMBLED on unseen seeds?
        "ab_real_vs_scrambled_survival":     paired_wilcoxon(ev_real_true["per_world"]["n_alive_mean"], ev_scram_scram["per_world"]["n_alive_mean"], 1),
        "ab_real_vs_scrambled_hunts":        paired_wilcoxon(ev_real_true["per_world"]["hunts_ok"], ev_scram_scram["per_world"]["hunts_ok"], 2),
        "ab_real_vs_scrambled_cic_sub":      paired_wilcoxon(ev_real_true["per_world"]["cic_l1_sub"], ev_scram_scram["per_world"]["cic_l1_sub"], 3),
        "ab_real_vs_scrambled_ref_acc":      paired_wilcoxon(ev_real_true["per_world"]["ref_probe_acc"], ev_scram_scram["per_world"]["ref_probe_acc"], 4),
        # 2. Causal intervention on the SAME comm_real policy (true vs scrambled vs silent field!)
        "cf_real_true_vs_scram_survival":    paired_wilcoxon(ev_real_true["per_world"]["n_alive_mean"], ev_real_scram["per_world"]["n_alive_mean"], 5),
        "cf_real_true_vs_silent_survival":   paired_wilcoxon(ev_real_true["per_world"]["n_alive_mean"], ev_real_silent["per_world"]["n_alive_mean"], 6),
        "cf_real_true_vs_scram_cic_sub":     paired_wilcoxon(ev_real_true["per_world"]["cic_l1_sub"], ev_real_scram["per_world"]["cic_l1_sub"], 7),
        # 3. Referent linear probe strictly against exact per-world majority chance!
        "ref_probe_real_vs_chance":          paired_wilcoxon(ev_real_true["per_world"]["ref_probe_acc"], ev_real_true["per_world"]["ref_probe_chance"], 8),
        "ref_probe_scram_vs_chance":         paired_wilcoxon(ev_scram_scram["per_world"]["ref_probe_acc"], ev_scram_scram["per_world"]["ref_probe_chance"], 9),
    }

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "train_real": {"cum_decisions": dec_real, "rounds": hist_real},
        "train_scrambled": {"cum_decisions": dec_scram, "rounds": hist_scram},
        "eval_seeds": eval_seeds,
        "evals_summary": {
            "real_true": ev_real_true["summary"],
            "real_scrambled": ev_real_scram["summary"],
            "real_silent": ev_real_silent["summary"],
            "scram_scrambled": ev_scram_scram["summary"],
            "scram_true": ev_scram_true["summary"],
        },
        "tests": tests,
    }
    save_json(OUT_DIR / "summary_iter5.json", out)
    print("\n=== ITERATION 5 CAUSAL COMMUNICATION TESTS (N=20 unseen seeds) ===", flush=True)
    for k, v in tests.items():
        print(f"  {k:34s}: A={v['a_mean']:.4f} vs B={v['b_mean']:.4f} | diff={v['mean_diff']:+.4f} | W={v['wins']}/{v['n']} | p={v['p_wilcoxon']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
