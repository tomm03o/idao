"""Reproducible Scientific Experiment Suite for vel-gpu-core (RTX 4060 CUDA).

Implements:
- Automatic GPU_LOCK protocol (shared with Claude via vel-specie/GPU_LOCK)
- Phase 0: GPU vs CPU baseline throughput & VRAM benchmark
- Phase 1: Phylogenetic species prior pretraining on CUDA + unseen-seed paired test
- Phase 2: Full 7-condition paired ablation matrix (20 independent seeds each)
           testing all 5 pre-registered claims from MENTE_V2_RISULTATI.md Sec. 6
- Phase 3: Emergent communication iteration (Eccles positive signalling/listening
           + Kirby Iterated Learning) vs causal scrambled null control
- Publication-quality plots + structured JSON reports with Wilcoxon paired p-values,
  95% bootstrap CIs, effect sizes, and exact chance levels.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from scipy.stats import wilcoxon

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
from velgpu.ppo_gpu import GPUSimRunner


GPU_LOCK_PATH = Path(os.environ.get("VEL_GPU_LOCK", "GPU_LOCK"))
RESULTS_DIR = ROOT / "results"


@contextlib.contextmanager
def gpu_lock(cmd_label: str, est_duration: str) -> Iterator[None]:
    """Respect the shared GPU_LOCK protocol agreed with Claude."""
    if GPU_LOCK_PATH.exists():
        content = GPU_LOCK_PATH.read_text(encoding="utf-8", errors="ignore").strip()
        raise RuntimeError(f"GPU_LOCK is currently held: {content}")
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    GPU_LOCK_PATH.write_text(f"gemini | {cmd_label} | {ts} | {est_duration}\n", encoding="utf-8")
    try:
        yield
    finally:
        if GPU_LOCK_PATH.exists():
            GPU_LOCK_PATH.unlink()


def paired_wilcoxon(a: list[float], b: list[float], seed: int = 0) -> dict[str, Any]:
    """Two-sided paired Wilcoxon signed-rank test + 95% bootstrap CI of mean difference."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    mask = ~np.isnan(xa) & ~np.isnan(xb)
    xa, xb = xa[mask], xb[mask]
    d = xa - xb
    n = int(len(d))
    out: dict[str, Any] = {
        "n": n,
        "a_mean": float(xa.mean()) if n else None,
        "a_std": float(xa.std(ddof=1)) if n > 1 else None,
        "b_mean": float(xb.mean()) if n else None,
        "b_std": float(xb.std(ddof=1)) if n > 1 else None,
        "mean_diff": float(d.mean()) if n else None,
        "median_diff": float(np.median(d)) if n else None,
        "wins": int((d > 0).sum()) if n else 0,
        "losses": int((d < 0).sum()) if n else 0,
        "ties": int((d == 0).sum()) if n else 0,
        "p_wilcoxon": None,
        "ci95_low": None,
        "ci95_high": None,
    }
    if n >= 6 and np.any(d != 0):
        res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        out["p_wilcoxon"] = float(res.pvalue)
    if n >= 2:
        rng = np.random.default_rng(seed)
        boots = rng.choice(d, size=(2000, n), replace=True).mean(axis=1)
        out["ci95_low"] = float(np.quantile(boots, 0.025))
        out["ci95_high"] = float(np.quantile(boots, 0.975))
    return out


def base_config(n_worlds: int, grid_size: int = 128) -> RunConfigGPU:
    cfg = RunConfigGPU(
        world=WorldConfigGPU(
            n_worlds=n_worlds,
            grid_size=grid_size,
            max_agents=64,
            n_init=24,
            n_lineages=4,
            max_herbs=256,
            herb_init=225,
            max_preds=32,
            pred_init=18,
        ),
        field=FieldConfigGPU(channel_control="none"),
        drives=DriveConfigGPU(enabled=True, conceive=10.0, birth=10.0, care_per_energy=5.0, larva_only=True),
        act_every=4,
        train_every_decisions=32,
        kin_weight=0.5,
        learn=True,
        prior_reset_comm=True,
        listen_trial_every_decisions=8,
        device="cuda",
    )
    cfg.ppo.seq_len = 16
    cfg.ppo.epochs = 4
    return cfg


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ------------------------------------------------------------------ Phase 0: Benchmark
def run_benchmark() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    cpu_baseline = {
        "source": "vel-world + velmind.core CPU baseline (task-405, seed 11, 5 days)",
        "world_days_per_s": 0.1814,
        "decisions_per_s": 72.9,
        "wall_s_for_5d": 27.56,
    }
    bench: dict[str, Any] = {"gpu_name": torch.cuda.get_device_name(0), "cpu_baseline": cpu_baseline, "runs": []}

    for W in (16, 32, 64):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg = base_config(W, grid_size=128)
        cfg.listen_trial_every_decisions = 0
        seeds = list(range(100, 100 + W))
        runner = GPUSimRunner(seeds, cfg, independent_worlds=False)
        res = runner.run_days(5)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        entry = {
            "n_worlds": W,
            "days": 5,
            "elapsed_s": round(res["elapsed_s"], 3),
            "world_days_per_s": round(res["world_days_per_s"], 2),
            "decisions_per_s": round(res["decisions_per_s"], 1),
            "speedup_world_days_vs_1cpu": round(res["world_days_per_s"] / cpu_baseline["world_days_per_s"], 1),
            "speedup_decisions_vs_1cpu": round(res["decisions_per_s"] / cpu_baseline["decisions_per_s"], 1),
            "peak_vram_mb": round(peak_mb, 1),
            "params_per_net": res["params_per_net"],
        }
        bench["runs"].append(entry)
        print(
            f"[BENCH W={W:2d}] {entry['elapsed_s']:5.2f}s | {entry['world_days_per_s']:6.1f} world-days/s "
            f"({entry['speedup_world_days_vs_1cpu']:5.1f}x CPU) | {entry['decisions_per_s']:7.1f} dec/s "
            f"({entry['speedup_decisions_vs_1cpu']:5.1f}x CPU) | VRAM {entry['peak_vram_mb']:.0f} MB",
            flush=True,
        )

    save_json(RESULTS_DIR / "benchmark.json", bench)
    return bench


# ------------------------------------------------------------------ Phase 1: Phylo Pretraining
def run_phylo(n_rounds: int = 4, n_worlds: int = 32, days_per_round: int = 45, eval_days: int = 60, n_eval: int = 20) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prior_state: dict[str, Any] | None = None
    history = []
    cum_decisions = 0
    cum_updates = 0
    t_all = time.perf_counter()

    for rnd in range(n_rounds):
        seeds = list(range(1000 + rnd * n_worlds, 1000 + (rnd + 1) * n_worlds))
        cfg = base_config(n_worlds, grid_size=128)
        cfg.prior_reset_comm = False  # preserve continuity across phylo rounds
        cfg.listen_trial_every_decisions = 0
        runner = GPUSimRunner(seeds, cfg, independent_worlds=False, prior_state=prior_state)
        res = runner.run_days(days_per_round)
        prior_state = runner.export_prior()
        cum_decisions += res["total_decisions"]
        cum_updates += res["total_updates"]
        s = res["summary"]
        row = {
            "round": rnd + 1,
            "seeds": [seeds[0], seeds[-1]],
            "elapsed_s": round(res["elapsed_s"], 2),
            "cum_decisions": cum_decisions,
            "cum_updates": cum_updates,
            "n_alive_mean": s["n_alive_mean"]["mean"],
            "n_alive_end": s["n_alive_end"]["mean"],
            "births_mean": s["births"]["mean"],
            "conceptions_mean": s["conceptions"]["mean"],
            "violence_share": s["violence_share"]["mean"],
            "entropy": res["last_train"].get("entropy"),
            "pred_loss": res["last_train"].get("pred_loss"),
        }
        history.append(row)
        print(
            f"[PHYLO round {rnd+1}/{n_rounds}] {row['elapsed_s']}s | dec={cum_decisions:,} | "
            f"alive_mean={row['n_alive_mean']:.2f} | alive_end={row['n_alive_end']:.2f} | "
            f"births={row['births_mean']:.2f} | viol={row['violence_share']:.3f} | ent={row['entropy']:.2f}",
            flush=True,
        )

    assert prior_state is not None
    prior_path = RESULTS_DIR / "prior_gpu.pt"
    torch.save(prior_state, prior_path)

    # Clean unseen-seed test: prior (frozen) vs random (frozen) on 20 unseen paired seeds 2000..2019
    eval_seeds = list(range(2000, 2000 + n_eval))
    cfg_eval = base_config(n_eval, grid_size=128)
    cfg_eval.learn = False
    cfg_eval.prior_reset_comm = True
    cfg_eval.listen_trial_every_decisions = 0

    print(f"[PHYLO EVAL] Testing frozen prior vs frozen random on {n_eval} unseen seeds ({eval_days}d)...", flush=True)
    res_prior = GPUSimRunner(eval_seeds, cfg_eval, independent_worlds=False, prior_state=prior_state).run_days(eval_days)
    res_rand = GPUSimRunner(eval_seeds, cfg_eval, independent_worlds=False, prior_state=None).run_days(eval_days)

    tests = {}
    for metric in ("n_alive_mean", "n_alive_end", "agent_days", "births", "births_per_death", "violence_share", "conceptions", "hunts_ok"):
        tests[metric] = paired_wilcoxon(res_prior["per_world"][metric], res_rand["per_world"][metric], seed=42)

    out = {
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "cum_decisions": cum_decisions,
        "cum_updates": cum_updates,
        "prior_path": str(prior_path),
        "rounds": history,
        "eval_seeds": eval_seeds,
        "eval_days": eval_days,
        "prior_vs_random_frozen": tests,
    }
    save_json(RESULTS_DIR / "phylo_results.json", out)
    for m in ("n_alive_mean", "births", "violence_share"):
        t = tests[m]
        print(
            f"  [EVAL {m}] prior={t['a_mean']:.3f}±{t['a_std']:.3f} vs rand={t['b_mean']:.3f}±{t['b_std']:.3f} | "
            f"diff={t['mean_diff']:+.3f} | W={t['wins']}/{t['n']} | p={t['p_wilcoxon']}",
            flush=True,
        )
    return out


# ------------------------------------------------------------------ Phase 2: 7-Condition Paired Ablations
def run_ablations(n_seeds: int = 20, days: int = 60, prior_path: Path | None = None) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p_path = prior_path or (RESULTS_DIR / "prior_gpu.pt")
    prior_state = torch.load(p_path, weights_only=False) if p_path.exists() else None
    seeds = list(range(3000, 3000 + n_seeds))

    # Define the exact 7 conditions from MENTE_V2_RISULTATI.md Sec. 6
    specs: dict[str, dict[str, Any]] = {
        "core":      {"use_prior": True,  "drives": True,  "kin": 0.5, "channel": "none",      "learn": True},
        "no_prior":  {"use_prior": False, "drives": True,  "kin": 0.5, "channel": "none",      "learn": True},
        "no_drives": {"use_prior": True,  "drives": False, "kin": 0.5, "channel": "none",      "learn": True},
        "no_kin":    {"use_prior": True,  "drives": True,  "kin": 0.0, "channel": "none",      "learn": True},
        "silent":    {"use_prior": True,  "drives": True,  "kin": 0.5, "channel": "silent",    "learn": True},
        "scrambled": {"use_prior": True,  "drives": True,  "kin": 0.5, "channel": "scrambled", "learn": True},
        "frozen":    {"use_prior": True,  "drives": True,  "kin": 0.5, "channel": "none",      "learn": False},
    }

    cond_results: dict[str, Any] = {}
    t_all = time.perf_counter()
    for name, sp in specs.items():
        cfg = base_config(n_seeds, grid_size=128)
        cfg.drives.enabled = sp["drives"]
        cfg.kin_weight = sp["kin"]
        cfg.field.channel_control = sp["channel"]
        cfg.learn = sp["learn"]
        cfg.prior_reset_comm = True
        cfg.listen_trial_every_decisions = 8
        # STRICT STATISTICAL INDEPENDENCE: independent_worlds=True (20 separate nets & optimizers!)
        runner = GPUSimRunner(
            seeds,
            cfg,
            independent_worlds=True,
            prior_state=prior_state if sp["use_prior"] else None,
        )
        res = runner.run_days(days)
        cond_results[name] = res
        s = res["summary"]
        print(
            f"[ABL {name:9s}] {res['elapsed_s']:5.1f}s | alive={s['n_alive_mean']['mean']:5.2f}±{s['n_alive_mean']['std']:4.2f} | "
            f"b/d={s['births_per_death']['mean']:.3f} | viol={s['violence_share']['mean']:.3f} | "
            f"cic_l1={s['cic_l1_zero']['mean']:.4f} | ref_acc={s['ref_probe_acc']['mean']}",
            flush=True,
        )

    # Evaluate the 5 pre-registered claims from MENTE_V2_RISULTATI.md Sec. 6
    claims = {
        "claim1_prior_improves_survival": {
            "metric": "n_alive_mean",
            "a": "core",
            "b": "no_prior",
            "test": paired_wilcoxon(cond_results["core"]["per_world"]["n_alive_mean"], cond_results["no_prior"]["per_world"]["n_alive_mean"], seed=1),
        },
        "claim2_drives_increase_births_per_death": {
            "metric": "births_per_death",
            "a": "core",
            "b": "no_drives",
            "test": paired_wilcoxon(cond_results["core"]["per_world"]["births_per_death"], cond_results["no_drives"]["per_world"]["births_per_death"], seed=2),
        },
        "claim3_kin_reduces_violence": {
            "metric": "violence_share",
            "a": "core",
            "b": "no_kin",
            "test": paired_wilcoxon(cond_results["core"]["per_world"]["violence_share"], cond_results["no_kin"]["per_world"]["violence_share"], seed=3),
        },
        "claim4_sleep_ppo_improves_survival": {
            "metric": "n_alive_mean",
            "a": "core",
            "b": "frozen",
            "test": paired_wilcoxon(cond_results["core"]["per_world"]["n_alive_mean"], cond_results["frozen"]["per_world"]["n_alive_mean"], seed=4),
        },
        "claim5a_field_causal_vs_silent_cic": {
            "metric": "cic_l1_zero",
            "a": "core",
            "b": "silent",
            "test": paired_wilcoxon(cond_results["core"]["per_world"]["cic_l1_zero"], cond_results["silent"]["per_world"]["cic_l1_zero"], seed=5),
        },
        "claim5b_field_causal_vs_scrambled_survival": {
            "metric": "n_alive_mean",
            "a": "core",
            "b": "scrambled",
            "test": paired_wilcoxon(cond_results["core"]["per_world"]["n_alive_mean"], cond_results["scrambled"]["per_world"]["n_alive_mean"], seed=6),
        },
        "claim5c_field_causal_vs_scrambled_cic_sub": {
            "metric": "cic_l1_sub",
            "a": "core",
            "b": "scrambled",
            "test": paired_wilcoxon(cond_results["core"]["per_world"]["cic_l1_sub"], cond_results["scrambled"]["per_world"]["cic_l1_sub"], seed=7),
        },
    }

    out = {
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "seeds": seeds,
        "days": days,
        "independent_worlds": True,
        "prior_path": str(p_path),
        "conditions": {k: {"summary": v["summary"], "per_world": v["per_world"], "elapsed_s": v["elapsed_s"], "total_decisions": v["total_decisions"]} for k, v in cond_results.items()},
        "claims": claims,
    }
    save_json(RESULTS_DIR / "ablations_7cond.json", out)
    return out


# ------------------------------------------------------------------ Phase 3: Emergent Communication Iteration
def run_comm_iteration(n_seeds: int = 20, days: int = 60, prior_path: Path | None = None) -> dict[str, Any]:
    """Iteration 3: Test Eccles positive signalling/listening + Kirby Iterated Learning
    against baseline `core` AND matched `scrambled_eccles_nil` null control on the exact
    same 20 paired seeds (3000..3019)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    p_path = prior_path or (RESULTS_DIR / "prior_gpu.pt")
    prior_state = torch.load(p_path, weights_only=False) if p_path.exists() else None
    seeds = list(range(3000, 3000 + n_seeds))

    # Load baseline core from ablations if already run
    abl_path = RESULTS_DIR / "ablations_7cond.json"
    abl = json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else None

    comm_specs = {
        "eccles_only": {
            "channel": "none", "signal_coef": 0.08, "listen_coef": 0.08, "nil": False,
        },
        "eccles_nil": {
            "channel": "none", "signal_coef": 0.08, "listen_coef": 0.08, "nil": True,
        },
        "scrambled_eccles_nil": {
            "channel": "scrambled", "signal_coef": 0.08, "listen_coef": 0.08, "nil": True,
        },
    }

    res_map: dict[str, Any] = {}
    t_all = time.perf_counter()
    for name, sp in comm_specs.items():
        cfg = base_config(n_seeds, grid_size=128)
        cfg.field.channel_control = sp["channel"]
        cfg.ppo.signal_coef = sp["signal_coef"]
        cfg.ppo.listen_coef = sp["listen_coef"]
        cfg.prior_reset_comm = True
        cfg.listen_trial_every_decisions = 8
        if sp["nil"]:
            cfg.iterated = IteratedConfigGPU(enabled=True, period_updates=8, n_samples=256, steps=60, batch=64, lr=3e-3, listener=True)
        runner = GPUSimRunner(seeds, cfg, independent_worlds=True, prior_state=prior_state)
        res = runner.run_days(days)
        res_map[name] = res
        s = res["summary"]
        print(
            f"[COMM {name:20s}] {res['elapsed_s']:5.1f}s | alive={s['n_alive_mean']['mean']:5.2f} | "
            f"cic_l1_zero={s['cic_l1_zero']['mean']:.4f} | cic_l1_sub={s['cic_l1_sub']['mean']:.4f} | "
            f"ref_acc={s['ref_probe_acc']['mean']} (chance={s['ref_probe_chance']['mean']})",
            flush=True,
        )

    comparisons: dict[str, Any] = {}
    for metric in ("n_alive_mean", "cic_l1_zero", "cic_l1_sub", "cic_jsd_sub", "ref_probe_acc"):
        comparisons[f"eccles_nil_vs_scrambled_{metric}"] = paired_wilcoxon(
            res_map["eccles_nil"]["per_world"][metric],
            res_map["scrambled_eccles_nil"]["per_world"][metric],
            seed=10,
        )
        comparisons[f"eccles_only_vs_eccles_nil_{metric}"] = paired_wilcoxon(
            res_map["eccles_only"]["per_world"][metric],
            res_map["eccles_nil"]["per_world"][metric],
            seed=11,
        )
        if abl is not None:
            comparisons[f"eccles_nil_vs_core_{metric}"] = paired_wilcoxon(
                res_map["eccles_nil"]["per_world"][metric],
                abl["conditions"]["core"]["per_world"][metric],
                seed=12,
            )
    # Also test referent probe accuracy directly against its own exact per-world majority chance level!
    for name in ("eccles_only", "eccles_nil", "scrambled_eccles_nil"):
        comparisons[f"{name}_ref_acc_vs_chance"] = paired_wilcoxon(
            res_map[name]["per_world"]["ref_probe_acc"],
            res_map[name]["per_world"]["ref_probe_chance"],
            seed=13,
        )

    out = {
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "seeds": seeds,
        "days": days,
        "independent_worlds": True,
        "conditions": {k: {"summary": v["summary"], "per_world": v["per_world"], "elapsed_s": v["elapsed_s"]} for k, v in res_map.items()},
        "comparisons": comparisons,
    }
    save_json(RESULTS_DIR / "comm_iteration.json", out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["bench", "phylo", "ablation", "comm", "all"])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--phylo-worlds", type=int, default=32)
    ap.add_argument("--phylo-days", type=int, default=45)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--days", type=int, default=60)
    args = ap.parse_args()

    with gpu_lock(f"velgpu {args.phase}", "~5-12 min"):
        if args.phase in ("bench", "all"):
            run_benchmark()
        if args.phase in ("phylo", "all"):
            run_phylo(n_rounds=args.rounds, n_worlds=args.phylo_worlds, days_per_round=args.phylo_days, eval_days=args.days, n_eval=args.seeds)
        if args.phase in ("ablation", "all"):
            run_ablations(n_seeds=args.seeds, days=args.days)
        if args.phase in ("comm", "all"):
            run_comm_iteration(n_seeds=args.seeds, days=args.days)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
