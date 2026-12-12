"""Iteration 6: Content-Contrastive Listening Fix for Presence-Bit Collapse (RTX 4060, W=64).

Direct follow-up to Iteration 5's discovery:
In Iteration 5, standard Eccles `listen_coef * ||p(a|m) - p(a|0)||_1` (against `drop_heard=True`)
suffered severe Presence-Bit Collapse:
  - `cic_l1_zero` hit 1.926 / 2.000 (96.3% of theoretical maximum!)
  - `cic_l1_sub` (sensitivity to MESSAGE CONTENT) stayed tiny at 0.0174!
  - Survival DROPPED when hearing messages (12.86 @true vs 19.22 @silent, p=0.00102)
    because agents hijacked their policy on the binary `h_mask` bit to farm listen bonus!

Iteration 6 tests our surgical fix (`PPOConfigGPU.listen_contrastive = True`):
  - Maximize `||p(a | m_i, h_mask=True) - p(a | m_perm, h_mask=True)||_1`
    where `m_perm` is another listener's message in the minibatch (keeping `h_mask=True`!).
  - It is MATHEMATICALLY IMPOSSIBLE to farm this objective via `h_mask`; the only way
    to earn the bonus is to differentiate action distributions based on MESSAGE CONTENT!

Evaluated on the EXACT SAME 20 unseen paired seeds (`4000..4019`, 60 days) as Iteration 5,
comparing `@true_field`, `@scrambled`, `@silent`, and directly paired against Iteration 5!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from velgpu.config import IteratedConfigGPU
from velgpu.experiments import gpu_lock, paired_wilcoxon, save_json
from velgpu.iter5_comm_emergence import eval_arm, make_iter5_cfg
from velgpu.ppo_gpu import GPUSimRunner


OUT_DIR = ROOT / "results" / "iter6_contrastive"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with gpu_lock("velgpu iter6 content-contrastive listen W=64", "~10 min"):
        prior_state = None
        history = []
        cum_dec = 0
        n_rounds = 5
        n_worlds = 64
        days_per_round = 40

        for rnd in range(n_rounds):
            seeds = list(range(6000 + rnd * n_worlds, 6000 + (rnd + 1) * n_worlds))
            cfg = make_iter5_cfg(n_worlds, channel_control="none", eccles=True, nil=(rnd < n_rounds - 1))
            cfg.ppo.listen_contrastive = True   # <--- SURGICAL FIX!
            cfg.ppo.signal_coef = 0.08
            cfg.ppo.listen_coef = 0.08
            runner = GPUSimRunner(seeds, cfg, independent_worlds=False, prior_state=prior_state)
            res = runner.run_days(days_per_round)
            prior_state = runner.export_prior()
            cum_dec += res["total_decisions"]
            s = res["summary"]
            row = {
                "round": rnd + 1,
                "elapsed_s": round(res["elapsed_s"], 2),
                "decisions_per_s": round(res["decisions_per_s"], 1),
                "cum_decisions": cum_dec,
                "n_alive_mean": s["n_alive_mean"]["mean"],
                "births_mean": s["births"]["mean"],
                "hunts_ok": s["hunts_ok"]["mean"],
                "joint_hunts_ok": s["joint_hunts_ok"]["mean"],
                "ref_probe_acc": s["ref_probe_acc"]["mean"],
                "ref_probe_chance": s["ref_probe_chance"]["mean"],
                "signal_info": res["last_train"].get("signal_info"),
                "listen_l1": res["last_train"].get("listen_l1"),
            }
            history.append(row)
            print(
                f"[ITER6 contrastive R{rnd+1}/{n_rounds}] {row['elapsed_s']:5.1f}s | {row['decisions_per_s']:6.0f} dec/s | "
                f"alive={row['n_alive_mean']:5.2f} | hunts={row['hunts_ok']:.2f} (jh={row['joint_hunts_ok']:.2f}) | "
                f"l1_sub_train={row['listen_l1']} | ref={row['ref_probe_acc']} (ch={row['ref_probe_chance']})",
                flush=True,
            )

        assert prior_state is not None
        torch.save(prior_state, OUT_DIR / "contrastive_real.pt")

        eval_seeds = list(range(4000, 4020))
        ev_true = eval_arm("iter6 @ true_field", prior_state, "none", eval_seeds, days=60)
        ev_scram = eval_arm("iter6 @ scrambled", prior_state, "scrambled", eval_seeds, days=60)
        ev_silent = eval_arm("iter6 @ silent", prior_state, "silent", eval_seeds, days=60)

        # Also evaluate Iteration 5 checkpoint on the exact same eval_arm if present for paired comparison
        p5_path = ROOT / "results" / "iter5_comm" / "comm_real.pt"
        ev5_true = eval_arm("iter5_baseline @ true", torch.load(p5_path, weights_only=False), "none", eval_seeds, days=60) if p5_path.exists() else None

    tests = {
        "iter6_true_vs_scrambled_survival": paired_wilcoxon(ev_true["per_world"]["n_alive_mean"], ev_scram["per_world"]["n_alive_mean"], 1),
        "iter6_true_vs_silent_survival":    paired_wilcoxon(ev_true["per_world"]["n_alive_mean"], ev_silent["per_world"]["n_alive_mean"], 2),
        "iter6_true_vs_scrambled_hunts":    paired_wilcoxon(ev_true["per_world"]["hunts_ok"], ev_scram["per_world"]["hunts_ok"], 3),
        "iter6_true_vs_scrambled_cic_sub":  paired_wilcoxon(ev_true["per_world"]["cic_l1_sub"], ev_scram["per_world"]["cic_l1_sub"], 4),
        "iter6_ref_probe_vs_chance":        paired_wilcoxon(ev_true["per_world"]["ref_probe_acc"], ev_true["per_world"]["ref_probe_chance"], 5),
    }
    if ev5_true is not None:
        tests["iter6_vs_iter5_survival"] = paired_wilcoxon(ev_true["per_world"]["n_alive_mean"], ev5_true["per_world"]["n_alive_mean"], 6)
        tests["iter6_vs_iter5_cic_sub"] = paired_wilcoxon(ev_true["per_world"]["cic_l1_sub"], ev5_true["per_world"]["cic_l1_sub"], 7)
        tests["iter6_vs_iter5_cic_zero"] = paired_wilcoxon(ev_true["per_world"]["cic_l1_zero"], ev5_true["per_world"]["cic_l1_zero"], 8)
        tests["iter6_vs_iter5_ref_acc"] = paired_wilcoxon(ev_true["per_world"]["ref_probe_acc"], ev5_true["per_world"]["ref_probe_acc"], 9)

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cum_decisions": cum_dec,
        "rounds": history,
        "eval_seeds": eval_seeds,
        "evals_summary": {
            "true": ev_true["summary"],
            "scrambled": ev_scram["summary"],
            "silent": ev_silent["summary"],
        },
        "tests": tests,
    }
    save_json(OUT_DIR / "summary_iter6.json", out)
    print("\n=== ITERATION 6 CONTENT-CONTRASTIVE LISTENING TESTS (N=20 unseen seeds) ===", flush=True)
    for k, v in tests.items():
        print(f"  {k:34s}: A={v['a_mean']:.4f} vs B={v['b_mean']:.4f} | diff={v['mean_diff']:+.4f} | W={v['wins']}/{v['n']} | p={v['p_wilcoxon']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
