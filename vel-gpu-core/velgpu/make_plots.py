"""Generate publication-grade scientific figures for vel-gpu-core (Kaggle 2xT4 + RTX 4060)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T4_SUM = ROOT / "kaggle_results" / "vel-gpu-t4" / "vel_t4_out" / "summary_t4.json"
BENCH_F = ROOT / "results" / "benchmark.json"
LOC_PHYLO = ROOT / "results" / "phylo_results.json"
OUT_DIR = ROOT / "results" / "plots"
ART_DIR = ROOT / "results" / "plots" / "copies"

OUT_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t4 = json.loads(T4_SUM.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_F.read_text(encoding="utf-8"))
    loc = json.loads(LOC_PHYLO.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#334155",
        "grid.alpha": 0.5,
        "font.size": 10,
    })

    # --- Figure 1: GPU Speedup + Phylogenetic Learning Curves (Kaggle 2xT4 & RTX 4060) ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # 1a: Speedup vs 1 CPU baseline
    ws = [r["n_worlds"] for r in bench["runs"]]
    wd_s = [r["world_days_per_s"] for r in bench["runs"]]
    spd = [r["speedup_world_days_vs_1cpu"] for r in bench["runs"]]
    labels_b = ["1 CPU\n(vel-world)"] + [f"RTX 4060\nW={w}" for w in ws]
    vals_b = [bench["cpu_baseline"]["world_days_per_s"]] + wd_s
    colors_b = ["#64748b", "#38bdf8", "#0ea5e9", "#22d3ee"]
    bars = axes[0].bar(labels_b, vals_b, color=colors_b, edgecolor="#e2e8f0", linewidth=0.6)
    axes[0].set_ylabel("World-days / second")
    axes[0].set_title("GPU Vectorization Speedup (CUDA vs CPU)")
    axes[0].grid(axis="y")
    for i, b in enumerate(bars):
        txt = "1.0x" if i == 0 else f"{spd[i-1]:.1f}x"
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, txt, ha="center", va="bottom", fontweight="bold", color="#f8fafc")

    # 1b: Phylogenetic survival & births curve (Kaggle 2xT4 6 rounds + RTX 4060 4 rounds)
    r_t4 = [r["round"] for r in t4["phylo"]["rounds"]]
    a_t4 = [r["n_alive_mean"] for r in t4["phylo"]["rounds"]]
    b_t4 = [r["births_mean"] for r in t4["phylo"]["rounds"]]
    r_loc = [r["round"] for r in loc["rounds"]]
    a_loc = [r["n_alive_mean"] for r in loc["rounds"]]
    axes[1].plot(r_t4, a_t4, "-o", color="#38bdf8", linewidth=2.2, label="Kaggle 2xT4: n_alive_mean")
    axes[1].plot(r_loc, a_loc, "--s", color="#a78bfa", linewidth=1.8, label="RTX 4060: n_alive_mean")
    axes[1].plot(r_t4, b_t4, "-^", color="#34d399", linewidth=2.0, label="Kaggle 2xT4: births/world")
    axes[1].set_xlabel("Phylogenetic Pretraining Round (32 worlds/round)")
    axes[1].set_ylabel("Mean per world")
    axes[1].set_title("Phylogenetic Pretraining Curve (kin=0.5, drives=On)")
    axes[1].grid(True)
    axes[1].legend(fontsize=8, facecolor="#0f172a", edgecolor="#475569")

    # 1c: Violence drop across rounds
    v_t4 = [r["violence_share"] * 100 for r in t4["phylo"]["rounds"]]
    v_loc = [r["violence_share"] * 100 for r in loc["rounds"]]
    axes[2].plot(r_t4, v_t4, "-o", color="#f43f5e", linewidth=2.2, label="Kaggle 2xT4 (6 rounds)")
    axes[2].plot(r_loc, v_loc, "--s", color="#fb923c", linewidth=1.8, label="RTX 4060 (4 rounds)")
    axes[2].axhline(t4["phylo"]["prior_vs_random_frozen"]["violence_share"]["b_mean"] * 100, color="#94a3b8", linestyle=":", label="Random frozen (38.0%)")
    axes[2].set_xlabel("Phylogenetic Round")
    axes[2].set_ylabel("Violence Share of Deaths (%)")
    axes[2].set_title("Conspecific Violence Under Hamilton kin=0.5")
    axes[2].grid(True)
    axes[2].legend(fontsize=8, facecolor="#0f172a", edgecolor="#475569")

    plt.tight_layout()
    p1 = OUT_DIR / "vel_gpu_phylo_speedup.png"
    fig.savefig(p1, dpi=160)
    shutil.copy2(p1, ART_DIR / p1.name)
    plt.close(fig)

    # --- Figure 2: Full 10-Condition Paired Ablation Matrix (Kaggle 2xT4, N=20 independent seeds x 60d) ---
    order = ["core", "frozen", "scrambled", "silent", "no_drives", "no_kin", "eccles_only", "eccles_nil", "scrambled_eccles_nil", "no_prior"]
    short = ["core", "frozen", "scram", "silent", "no_drv", "no_kin", "ecc", "ecc+NIL", "scr+NIL", "no_prior"]
    cs = t4["conditions_summary"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 2a: Survival n_alive_mean
    means = [cs[k]["n_alive_mean"]["mean"] for k in order]
    stds = [cs[k]["n_alive_mean"]["std"] / np.sqrt(20) for k in order]  # SEM
    cols = ["#38bdf8" if k == "core" else ("#ef4444" if k == "no_prior" else ("#a78bfa" if "ecc" in k else "#64748b")) for k in order]
    axes[0].bar(short, means, yerr=stds, capsize=3, color=cols, edgecolor="#e2e8f0", linewidth=0.5)
    axes[0].set_ylabel("Mean Alive Population (± SEM, n=20)")
    axes[0].set_title("Survival Across 10 Paired Conditions (60d)")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].grid(axis="y")

    # 2b: Violence share
    vm = [cs[k]["violence_share"]["mean"] * 100 for k in order]
    vs = [cs[k]["violence_share"]["std"] * 100 / np.sqrt(20) for k in order]
    axes[1].bar(short, vm, yerr=vs, capsize=3, color=cols, edgecolor="#e2e8f0", linewidth=0.5)
    axes[1].set_ylabel("Violence Share of Deaths % (± SEM)")
    axes[1].set_title("Conspecific Violence Share (n=20)")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].grid(axis="y")

    # 2c: Counterfactual CIC (L1 zeroed & L1 substituted) + Referent Probe vs Chance
    cm_z = [cs[k]["cic_l1_zero"]["mean"] for k in order]
    cm_s = [cs[k]["cic_l1_sub"]["mean"] for k in order]
    x_pos = np.arange(len(order))
    w = 0.38
    axes[2].bar(x_pos - w / 2, cm_z, width=w, color="#22d3ee", label="CIC L1 (factual vs zeroed)")
    axes[2].bar(x_pos + w / 2, cm_s, width=w, color="#f59e0b", label="CIC L1 (factual vs substituted)")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(short, rotation=35)
    axes[2].set_ylabel("Mean Action Policy L1 Shift")
    axes[2].set_title("Exact Counterfactual CIC (Lowe et al. 2019)")
    axes[2].grid(axis="y")
    axes[2].legend(fontsize=8, facecolor="#0f172a", edgecolor="#475569")

    plt.tight_layout()
    p2 = OUT_DIR / "vel_gpu_ablations_10cond.png"
    fig.savefig(p2, dpi=160)
    shutil.copy2(p2, ART_DIR / p2.name)
    plt.close(fig)
    print("Plots saved:", p1, p2)


if __name__ == "__main__":
    main()
