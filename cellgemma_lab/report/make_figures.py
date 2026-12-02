"""Figures for the CellGemma lab report (reads results/*.json, writes results/fig_*.png)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg.paths import RESULTS  # noqa: E402

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#2a6fdb", "#e07a1f", "#3a9d5d"


def fig_ple():
    z = np.load(RESULTS / "embedding_geometry_curves.npz")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    L = np.arange(42)
    ax[0].plot(L, z["ple_auroc"], color=C1, label="AUROC vs random pairs")
    ax[0].plot(L, z["ple_auroc_deg"], color=C2, ls="--", label="AUROC vs degree-matched null")
    ax[0].axvline(23.5, color="grey", lw=0.8)
    ax[0].text(24, ax[0].get_ylim()[0] + 0.005, "KV-shared layers →", fontsize=7, color="grey")
    ax[0].set(xlabel="decoder layer", ylabel="KG edge AUROC", title="Per-layer gene embeddings encode the functional network")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].plot(L, z["ple_pr"], color=C3)
    ax[1].axvline(23.5, color="grey", lw=0.8)
    ax[1].set(xlabel="decoder layer", ylabel="participation ratio", title="Effective dimensionality of PLE gene vectors")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_ple_layers.png")


def fig_probes():
    r = json.loads((RESULTS / "embedding_geometry.json").read_text())["probes"]
    names = [k for k in r if not k.startswith("abs_")]
    vals = [r[k]["main_embedding"]["r2"] for k in names]
    ctrl = [r[k]["shuffled_control"]["r2"] for k in names]
    o = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(np.arange(len(o)), np.array(vals)[o], color=C1, label="gene-token embedding")
    ax.barh(np.arange(len(o)), np.array(ctrl)[o], color="grey", label="shuffled labels")
    ax.set_yticks(np.arange(len(o)), [names[i].replace("mean_delta_", "generic response: ").replace("mean_log1p_expr_", "abundance: ")
                                      .replace("replogle_k562_knockdown_impact", "knockdown impact (K562)") for i in o], fontsize=7)
    ax.set(xlabel="cross-validated R² (linear probe)", title="What a single gene token 'knows' about the cell")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_probes.png")


def fig_weight_diff():
    f = RESULTS / "weight_diff.json"
    if not f.exists():
        return
    rows = [x for x in json.loads(f.read_text())["tensors"] if "r90" in x]
    mods = sorted({x["module"] for x in rows})
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    for m in mods:
        xs = sorted((x["layer"], x) for x in rows if x["module"] == m)
        L = [a for a, _ in xs]
        ax[0].plot(L, [b["norm_ratio_cell_over_base"] for _, b in xs], label=m, lw=1)
        ax[1].plot(L, [b["base_energy_frac"] for _, b in xs], lw=1)
        key = "gene_read" if xs[0][1].get("gene_read") is not None else "gene_write"
        ax[2].plot(L, [b.get(key, np.nan) for _, b in xs], lw=1)
    ax[0].set(xlabel="layer", ylabel="‖W_cell‖/‖W_base‖", title="Weight growth vs Gemma-4-E4B-it")
    ax[1].set(xlabel="layer", ylabel="fraction of ‖W_cell‖² along W_base", title="How much of the base model survives")
    ax[2].axhline(1, color="grey", lw=0.8)
    ax[2].set(xlabel="layer", ylabel="overlap with gene subspace / random", title="Update reads/writes gene directions")
    ax[0].legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_weight_diff.png")


def fig_head():
    fs = sorted(RESULTS.glob("gene_head_L*.json"))
    if not fs:
        return
    r = json.loads(fs[-1].read_text())
    keys = [k for k in r if not k.startswith("_")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for a, m in zip(ax, ["pearson_delta", "pearson_resid"]):
        v = [r[k][m][0] for k in keys]
        e = [r[k][m][1] for k in keys]
        a.barh(np.arange(len(keys)), v, xerr=e, color=[C2 if "mean_shift" in k else (C3 if "zero" in k else C1) for k in keys])
        a.set_yticks(np.arange(len(keys)), keys, fontsize=7)
        a.set(xlabel=m.replace("_", " "), title={"pearson_delta": "Pearson Δ (model-card metric)",
                                                  "pearson_resid": "Perturbation-specific residual Pearson"}[m])
    fig.suptitle(f"Held-out K562 knockdowns (K-fold over perturbations, n={r['_n_perturbations']})", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_gene_head.png")


def fig_rsa():
    f = RESULTS / "rsa_layers.json"
    if not f.exists():
        return
    r = json.loads(f.read_text())
    fig, ax = plt.subplots(figsize=(6, 3))
    L = np.arange(len(r["rsa_prompt"]))
    ax.plot(L, r["rsa_prompt"], color=C1, label="RSA, last prompt token")
    ax.plot(L, r["rsa_up"], color=C2, label="RSA, '+' position")
    ax.plot(L, r["ridge_r2_top16"], color=C3, label="ridge R² of true response PCs")
    ax.axhline(r["rsa_kg_control"], color="grey", ls="--", lw=0.8, label="KG-overlap control")
    ax.set(xlabel="layer", title="Where depth encodes the measured cell response")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_rsa_layers.png")


if __name__ == "__main__":
    for f in (fig_ple, fig_probes, fig_weight_diff, fig_head, fig_rsa):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # one missing input must not block the others
            print("skip", f.__name__, repr(e))


def fig_raw_depth():
    f = RESULTS / "raw_params_deep.json"
    if not f.exists():
        return
    r = json.loads(f.read_text())["layer_scalar"]
    L = np.arange(42)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    ax[0].plot(L, r["cell"], color=C1, marker="o", ms=3, label="CellGemma")
    if "base" in r:
        ax[0].plot(L, r["base"], color="grey", ls="--", label="Gemma-4-E4B-it")
    ax[0].set_yscale("log")
    ax[0].set(xlabel="layer", ylabel="layer_scalar", title="Learned residual gain per block")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].semilogy(L, r["cell_weight_of_layer_output_at_final"], color=C2, marker="o", ms=3)
    ax[1].axvline(23.5, color="grey", lw=0.8)
    ax[1].set(xlabel="layer", ylabel="weight in final residual", title="Who writes the vector the gene head reads")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_raw_depth.png")


def fig_cross_model():
    f = RESULTS / "cross_model.json"
    if not f.exists():
        return
    r = json.loads(f.read_text())
    names = list(r["models"])
    metrics = [("kg_auroc", "KG AUROC"), ("probe_r2_mean_generic_response", "generic-response R²")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    for a, (k, lab) in zip(ax[:2], metrics):
        a.bar(names, [r["models"][n][k] for n in names], color=[C1, "grey", C2])
        a.set(title=lab)
        a.tick_params(axis="x", labelsize=7)
    kc = r.get("knn_name_controlled", {})
    if kc:
        x = np.arange(len(names))
        ax[2].bar(x - 0.2, [kc[n]["all"] for n in names], 0.4, label="all neighbours", color="lightgrey")
        ax[2].bar(x + 0.2, [kc[n]["name_controlled"] for n in names], 0.4, label="excluding same-name-prefix", color=C1)
        ax[2].set_xticks(x, names, fontsize=7)
        ax[2].set(title="kNN functional enrichment (×)")
        ax[2].legend(frameon=False, fontsize=6)
    fig.suptitle("Static gene representations: CellGemma vs Gemma-4 base vs C2S-Scale-2B", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_cross_model.png")


if __name__ == "__main__":
    for f in (fig_raw_depth, fig_cross_model):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:
            print("skip", f.__name__, repr(e))


def fig_srl():
    import glob

    f = RESULTS / "srl" / "evidence_results_base.json"
    if not f.exists():
        return
    r = json.loads(f.read_text())
    tasks = [t for t in ("T1", "T1m", "T2") if t in r]
    methods = ["kg_neighbours", "string_knn[700]", "evidence_attention"]
    extra = {"mean": None, "linear_ahlmann_eltze": None}
    b = RESULTS / "srl" / "benchmark_no_cg_readout.json"
    if b.exists():
        bb = json.loads(b.read_text())["T1"]["methods"]
        extra = {"mean": bb["mean"]["test"], "linear_ahlmann_eltze": bb["linear_ahlmann_eltze"]["test"]}
    metrics = [("pearson_delta_de20", "Pearson Δ top-20 DE"), ("specific_de200", "perturbation-specific Pearson"),
               ("wr2", "noise-weighted R²")]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    cols = {"mean": "lightgrey", "linear_ahlmann_eltze": "grey", "kg_neighbours": C2, "string_knn[700]": "#c9a227",
            "evidence_attention": C1}
    for a, (k, lab) in zip(ax, metrics):
        x = np.arange(len(tasks))
        allm = ["mean", "linear_ahlmann_eltze"] + methods
        wdt = 0.8 / len(allm)
        for j, mname in enumerate(allm):
            vals = []
            for t in tasks:
                if mname in r[t]["methods"]:
                    vals.append(r[t]["methods"][mname]["test"][k])
                elif t == "T1" and extra.get(mname):
                    vals.append(extra[mname][k])
                else:
                    vals.append(np.nan)
            a.bar(x + (j - len(allm) / 2) * wdt + wdt / 2, vals, wdt, color=cols[mname], label=mname)
        a.set_xticks(x, tasks)
        a.set(title=lab)
    ax[0].legend(frameon=False, fontsize=6)
    fig.suptitle("Unseen-gene knockdown response in K562 (test genes never perturbed in any training screen)", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_srl_benchmark.png")


def fig_lab():
    f = RESULTS / "gyms" / "lab_gym_curves_start150.json"
    if not f.exists():
        return
    c = json.loads(f.read_text())
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for name, col in (("random", "grey"), ("uncertainty", C2), ("cg_diversity", C3), ("coverage", C1)):
        arr = np.array(c[name])
        ax.plot(arr[:, 0], arr[:, 1], color=col, label=name)
    ax.set(xlabel="experiments bought", ylabel="objective on target genes", title="Lab gym: which knockdowns to screen first")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_lab_gym.png")


if __name__ == "__main__":
    for f in (fig_srl, fig_lab):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:
            print("skip", f.__name__, repr(e))
