"""Does CellGemma know that the SAME perturbation acts differently in different cells?

Same CRISPRi knockdowns, two cell contexts measured by Replogle et al.: K562 (CML, erythroleukemic)
and RPE1 (retinal pigment epithelium, TP53-wt). Only the 'Source' cell (and the mean shift) differ in the
prompts. For genes measured in both, per perturbation p:
    true context effect   Dt_p = (X_K562[p]-ctrl_K562) - (X_RPE1[p]-ctrl_RPE1)
    model context effect  Dm_p = z_K562[p] - z_RPE1[p],  z = lp_up - lp_down  (dense read-out score)
Generic cell-type differences (shared by all perturbations) are removed by centring both across p, so
what remains is the perturbation x context interaction - the hard part of "how does THIS cell react".
Reported: mean Spearman(Dm_p, Dt_p) on the interaction, vs a permutation null (Dm of another p),
the cross-context conservation of true responses, and how much of the model's own prediction changes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import replogle as RP  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from cg.readout import gene_id_range  # noqa: E402
from cg.vocab import gene_tokens  # noqa: E402


def main():
    dk, dr = RP.load("k562"), RP.load("rpe1")
    fk = {f.stem: f for f in (RESULTS / "readouts_k562").glob("*.npz")}
    fr = {f.stem: f for f in (RESULTS / "readouts_rpe1").glob("*.npz")}
    perts = sorted(set(fk) & set(fr))
    genes = sorted(set(dk.genes) & set(dr.genes))
    ik = np.array([dk.genes.index(g) for g in genes])
    ir = np.array([dr.genes.index(g) for g in genes])
    lo, _ = gene_id_range()
    gt = gene_tokens()
    gidx = np.array([gt[g] - lo for g in genes])

    def z(f):
        a = np.load(f)
        return (a["lp_up"].astype(np.float32) - a["lp_down"].astype(np.float32))[gidx]

    Tk = np.stack([dk.X[dk.perts.index(p)][ik] - dk.ctrl[ik] for p in perts])
    Tr = np.stack([dr.X[dr.perts.index(p)][ir] - dr.ctrl[ir] for p in perts])
    Zk = np.stack([z(fk[p]) for p in perts])
    Zr = np.stack([z(fr[p]) for p in perts])
    Dt, Dm = Tk - Tr, Zk - Zr
    Dt_i, Dm_i = Dt - Dt.mean(0), Dm - Dm.mean(0)   # perturbation x context interaction
    # restrict to genes that respond in at least one context for this p (top 300 by |true| in either)
    rng = np.random.default_rng(0)
    real, null, conserv, model_conserv, raw = [], [], [], [], []
    for k in range(len(perts)):
        top = np.argsort(-np.maximum(np.abs(Tk[k]), np.abs(Tr[k])))[:300]
        real.append(spearmanr(Dm_i[k, top], Dt_i[k, top]).statistic)
        j = rng.choice([x for x in range(len(perts)) if x != k])
        null.append(spearmanr(Dm_i[j, top], Dt_i[k, top]).statistic)
        conserv.append(spearmanr(Tk[k, top], Tr[k, top]).statistic)
        model_conserv.append(spearmanr(Zk[k, top], Zr[k, top]).statistic)
        raw.append(spearmanr(Dm[k, top], Dt[k, top]).statistic)
    real, null = np.array(real), np.array(null)
    from scipy.stats import wilcoxon

    out = {
        "n_perturbations": len(perts), "n_genes": len(genes),
        "interaction_spearman_mean": float(np.nanmean(real)), "interaction_null_mean": float(np.nanmean(null)),
        "interaction_wilcoxon_p": float(wilcoxon(real, null).pvalue) if len(perts) > 5 else None,
        "frac_perts_interaction_positive": float((real > 0).mean()),
        "raw_context_diff_spearman_mean": float(np.nanmean(raw)),
        "true_response_conservation_K562_vs_RPE1": float(np.nanmean(conserv)),
        "model_prediction_conservation_K562_vs_RPE1": float(np.nanmean(model_conserv)),
        "per_perturbation": {p: {"interaction": float(a), "true_conservation": float(c), "model_conservation": float(m)}
                             for p, a, c, m in zip(perts, real, conserv, model_conserv)},
    }
    (RESULTS / "context_dependence.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_perturbation"}, indent=1))


if __name__ == "__main__":
    main()
