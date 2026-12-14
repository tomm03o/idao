"""Testa di rilevamento supervisionata addestrata sulle palestre, valutata su attacchi VERI mai visti.

Idea: le statistiche grezze (sorpresa, CUSUM, ...) hanno scale diverse in ogni dominio, quindi un
classificatore addestrato sulla palestra non si trasferisce. I loro p-value conformal, calcolati
contro i benigni di calibrazione DELLO STESSO dominio, invece sono tutti Uniform(0,1) sotto H0 in
ogni dominio. La testa impara solo quanto pesa ciascuna evidenza (-log p) e lo fa con pesi >= 0:
z = sum_k w_k (-log p_k), w >= 0. Così più evidenza non può mai abbassare lo score, e la soglia
nel dominio d'arrivo si fissa ancora con il quantile conformal dei suoi benigni (garanzia FPR intatta).

Valutazione:
  palestra: leave-families-out (2 fold sulle famiglie)  -> generalizza a tecniche mai viste?
  BETH, THEIA: testa addestrata su TUTTA la palestra     -> trasferisce agli attacchi veri?
Confronto: ACAT a pesi uguali sulle stesse evidenze (nessun addestramento) e ACAT di detect.py.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from research.detect import auroc, conformal_neglogp, conformal_p, conformal_threshold, folds, tpr_at_fpr

STATS = ["max_S", "mean_S", "top5_S", "max_excess", "zscore", "e_cusum", "neg_log_minp_bonf", "fieldwise_cusum",
         "cusum_event", "cusum_dt", "cusum_ret", "cusum_pdir", "cusum_pleaf", "cusum_net", "cusum_flags",
         "cusum_comm", "cusum_uid", "cusum_tgt", "first_seen"]


def evidence(Pt: pd.DataFrame, Pc: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """-log p conformal di ogni statistica: test contro tutta la calibrazione, calibrazione cross-fit."""
    Xt = np.zeros((len(Pt), len(STATS)))
    Xc = np.zeros((len(Pc), len(STATS)))
    g = folds(Pc.host, Pc.name)
    for j, s in enumerate(STATS):
        c = Pc[s].astype(float).fillna(0).values
        t = Pt[s].astype(float).fillna(0).values
        Xt[:, j] = conformal_neglogp(t, c)
        for h in np.unique(g):
            m = g == h
            Xc[m, j] = -np.log(conformal_p(c[m], c[~m], True))
    return Xt, Xc


def fit_nonneg_logreg(X, y, l2=1e-2):
    """Regressione logistica bilanciata per classe, pesi >= 0 (L-BFGS-B con vincoli)."""
    X = np.minimum(X, 30.0)
    w_pos = 0.5 / max(y.mean(), 1e-9)
    w_neg = 0.5 / max(1 - y.mean(), 1e-9)
    sw = np.where(y, w_pos, w_neg) / len(y)

    def f(theta):
        w, b = theta[:-1], theta[-1]
        z = X @ w + b
        p = 1 / (1 + np.exp(-z))
        loss = np.sum(sw * (np.logaddexp(0, z) - y * z)) + l2 * np.sum(w ** 2)
        g = sw * (p - y)
        return loss, np.append(X.T @ g + 2 * l2 * w, g.sum())

    th0 = np.append(np.full(X.shape[1], 0.1), -1.0)
    bnds = [(0, None)] * X.shape[1] + [(None, None)]
    r = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=bnds)
    return r.x[:-1]


def acat_equal(X):
    p = np.clip(np.exp(-np.minimum(X, 700)), 1e-300, 1 - 1e-12)
    t = np.tan((0.5 - p) * np.pi)
    t[p < 1e-15] = 1 / (p[p < 1e-15] * np.pi)
    return t.mean(1)


def report(name, s_te, y, s_cal, alpha=0.01):
    thr = conformal_threshold(s_cal, alpha)
    return {"metodo": name, "auroc": round(auroc(s_te, y), 3), "tpr@1%": round(tpr_at_fpr(s_te, y, 0.01), 3),
            "fpr_reale@soglia1%": round(float((s_te[~y] > thr).mean()), 4),
            "tpr@soglia1%": round(float((s_te[y] > thr).mean()), 3), "n_evil": int(y.sum()), "n": int(len(y))}


def load(d):
    d = Path(d)
    return pd.read_parquet(d / "test_proc_scores.parquet"), pd.read_parquet(d / "cal_proc_scores.parquet")


def main():
    np.seterr(divide="ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--gym", required=True, help="cartella detect della palestra")
    ap.add_argument("--gym-manifest", required=True)
    ap.add_argument("--target", nargs="*", default=[], help="nome=cartella detect (es. beth=..., theia=...)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.loads(Path(a.gym_manifest).read_text())
    Gt, Gc = load(a.gym)
    Xg, Xgc = evidence(Gt, Gc)
    yg = Gt.evil.astype(bool).values
    fam = np.array([f if isinstance(f, str) else None for f in Gt.host.map(lambda h: man.get(h, {}).get("family"))], dtype=object)
    fams = sorted({f for f in fam if f})
    rows, weights = [], {}

    # 1) palestra, leave-families-out: i benigni sono divisi per episodio, gli attacchi per famiglia
    fold_of = {f: zlib.crc32(f.encode()) % 2 for f in fams}
    ep_fold = Gt.host.map(lambda h: zlib.crc32(h.encode()) % 2).values
    f_fold = np.array([fold_of[f] if f else ep_fold[i] for i, f in enumerate(fam)])
    s_lfo = np.zeros(len(Gt))
    for k in (0, 1):
        tr, te = f_fold != k, f_fold == k
        w = fit_nonneg_logreg(Xg[tr], yg[tr])
        s_lfo[te] = Xg[te] @ w
        print(f"[gym] fold {k}: famiglie tenute fuori {[f for f in fams if fold_of[f] == k]}")
    w_all = fit_nonneg_logreg(Xg, yg)
    weights["gym_all"] = dict(zip(STATS, np.round(w_all, 3).tolist()))
    # soglia per la palestra: score dei benigni di calibrazione con i pesi addestrati su tutta la palestra
    rows.append({"dominio": "palestra (famiglie mai viste)", **report("testa nonneg", s_lfo, yg, Xgc @ w_all)})
    rows.append({"dominio": "palestra (famiglie mai viste)", **report("ACAT pesi uguali", acat_equal(Xg), yg, acat_equal(Xgc))})
    rows.append({"dominio": "palestra (famiglie mai viste)", **report("max_S", Gt.max_S.values, yg, Gc.max_S.values)})

    # 2) trasferimento ai dati veri
    for spec in a.target:
        nm, d = spec.split("=", 1)
        Tt, Tc = load(d)
        Xt, Xc = evidence(Tt, Tc)
        y = Tt.evil.astype(bool).values
        rows.append({"dominio": nm, **report("testa addestrata sulla palestra", Xt @ w_all, y, Xc @ w_all)})
        rows.append({"dominio": nm, **report("ACAT pesi uguali", acat_equal(Xt), y, acat_equal(Xc))})
        rows.append({"dominio": nm, **report("ACAT+id (detect.py)", Tt["acat+id"].values, y, Tc["acat+id"].values)})
        rows.append({"dominio": nm, **report("max_S", Tt.max_S.values, y, Tc.max_S.values)})
        # tetto: stessa testa addestrata sul dominio stesso (cross-fit 2 fold per processo): quanto lascia sul tavolo
        g = np.array([zlib.crc32(str(n).encode()) % 2 for n in Tt.name])
        s_in = np.zeros(len(Tt))
        for k in (0, 1):
            s_in[g == k] = Xt[g == k] @ fit_nonneg_logreg(Xt[g != k], y[g != k])
        rows.append({"dominio": nm, **report("testa addestrata in-dominio (tetto, cross-fit)", s_in, y,
                                             Xc @ fit_nonneg_logreg(Xt, y))})
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "transfer.csv", index=False)
    (out / "weights.json").write_text(json.dumps(weights, indent=1))
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print(json.dumps(weights, indent=1))


if __name__ == "__main__":
    main()
