"""Calibrazione per host sul passato dell'host stesso (conformal con burn-in), senza etichette.

Motivo: calibrando sulla flotta (host benigni diversi) la soglia all'1% dà 21-35% di falsi allarmi
sugli host di test: la scambiabilità fra host non regge. In produzione ogni agente può calibrarsi
sulla propria storia. Protocollo, per ogni host di test h con traccia [T0, T1]:
  * burn-in = processi che iniziano prima di T0 + beta (T1 - T0); nessuna etichetta usata;
  * referenza Mondrian degli eventi = eventi del burn-in dello stesso host (fallback: flotta);
  * soglia = quantile conformal (1 - alpha) della statistica sui processi del burn-in;
  * valutazione sui processi che iniziano dopo il burn-in: FPR sui benigni, TPR sugli evil.
Garanzia: se i processi benigni post burn-in sono scambiabili con quelli del burn-in dello stesso
host, P(falso allarme) <= alpha. Un attacco dentro il burn-in alza la soglia (meno sensibilità) ma
non rompe la validità sui benigni. L'host 217 è escluso: l'attacco inizia all'1% della sua traccia
di 6 minuti, non c'è un passato pulito su cui calibrare.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.detect import (MondrianRef, attach_tree, conformal_threshold, cusum, flatten, fleet_prevalence,
                             conformal_neglogp, log_e_mix)
from stpu.metrics import auroc


def quantile_tracking(scores: np.ndarray, alpha: float, q0: float, eta: float) -> np.ndarray:
    """Online quantile tracking (Angelopoulos, Candès, Tibshirani 2023; ACI di Gibbs-Candès 2021).

    q_{t+1} = q_t + eta (err_t - alpha), err_t = 1{s_t > q_t}. Per OGNI sequenza (anche avversaria,
    non stazionaria) vale |(1/T) sum_t err_t - alpha| <= (max|s - q0| + eta) / (eta T): il tasso di
    allarmi converge al budget alpha senza ipotesi di scambiabilità. Senza etichette tutti gli allarmi
    contano come errori, quindi è un controllo del BUDGET di allarmi (conservativo sui falsi allarmi).
    """
    q, err = q0, np.zeros(len(scores), bool)
    for t, s in enumerate(scores):
        err[t] = s > q
        q += eta * (float(err[t]) - alpha)
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--canon", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta", type=float, default=0.5)
    a = ap.parse_args()
    z = np.load(a.scores, allow_pickle=True)
    te, cal = flatten(z, "test"), flatten(z, "val")
    fleet_ref = MondrianRef(cal.excess.values, cal.etype.values)
    canon = pd.read_parquet(Path(a.canon) / "test.parquet", columns=["host", "pid", "ppid", "uid", "comm", "ts_ns"])
    prev = fleet_prevalence(Path(a.canon)).prev
    rep = {"beta": a.beta, "hosts": {}}
    for h in ("ip-10-100-1-105", "ip-10-100-1-4", "ip-10-100-1-95"):
        ev = te[te.host == h].copy()
        P = ev.groupby("seq", sort=False).agg(name=("name", "first"), host=("host", "first"),
                                              evil=("evil", "max"), n=("S", "size"), max_S=("S", "max"))
        P["evil"] = P.evil > 0
        P = attach_tree(P.reset_index(), canon[canon.host == h])
        T0, T1 = P.t0.min(), P.t1.max()
        cut = T0 + a.beta * (T1 - T0)
        burn = P.t0 < cut
        burn_seqs = set(P.seq[burn])
        bm = ev.seq.isin(burn_seqs).values
        # referenza propria: eventi del burn-in di questo host, fallback flotta per i tipi rari
        own = MondrianRef(ev.excess.values[bm], ev.etype.values[bm])
        p_own = own.pvalues(ev.excess.values, ev.etype.values)
        p_fleet = fleet_ref.pvalues(ev.excess.values, ev.etype.values)
        covered = np.isin(ev.etype.values, list(own.by))
        p = np.where(covered, p_own, p_fleet)
        P["e_cusum_host"] = P.seq.map(cusum(log_e_mix(p), ev.seq.values))
        P["e_cusum_fleetref"] = P.seq.map(cusum(log_e_mix(p_fleet), ev.seq.values))
        P["prev"] = P.name.map(prev).fillna(0).values
        res = {"burn_in_procs": int(burn.sum()), "eval_procs": int((~burn).sum()),
               "eval_evil": int(P.evil[~burn].sum()), "burn_in_evil": int(P.evil[burn].sum()),
               "span_h": float((T1 - T0) / 3.6e12), "methods": {}}
        B, E = P[burn], P[~burn]
        for c in ("max_S", "e_cusum_fleetref", "e_cusum_host"):
            for fuse in (False, True):
                if fuse:
                    sb = conformal_neglogp(B[c].values, B[c].values) + conformal_neglogp(B.prev.values, B.prev.values, False)
                    se = conformal_neglogp(E[c].values, B[c].values) + conformal_neglogp(E.prev.values, B.prev.values, False)
                    name = c + "+fleet"
                else:
                    sb, se, name = B[c].values, E[c].values, c
                r = {}
                y = E.evil.values
                for al in (0.01, 0.05):
                    thr = conformal_threshold(sb, al)
                    r[f"fpr@{al}"] = float((se[~y] > thr).mean())
                    r[f"tpr@{al}"] = float((se[y] > thr).mean()) if y.any() else None
                    r[f"false_alarms_per_h@{al}"] = float((se[~y] > thr).sum() / ((T1 - cut) / 3.6e12))
                r["auroc_eval"] = auroc(se, y) if y.any() else None
                # budget di allarmi garantito online: soglia adattiva su tutta la traccia, in ordine di fine processo
                order = np.argsort(np.r_[B.t1.values, E.t1.values], kind="stable")
                allsc = np.r_[sb, se][order]
                ally = np.r_[B.evil.values, E.evil.values][order]
                is_eval = np.r_[np.zeros(len(B), bool), np.ones(len(E), bool)][order]
                for al in (0.01, 0.05):
                    q0 = conformal_threshold(sb, al)
                    q0 = float(np.max(sb)) if not np.isfinite(q0) else q0
                    eta = 0.1 * float(np.std(sb) + 1e-6)
                    err = quantile_tracking(allsc, al, q0, eta)
                    m = is_eval
                    r[f"aci_alarm_rate@{al}"] = float(err[m].mean())
                    r[f"aci_fpr@{al}"] = float(err[m & ~ally].mean())
                    r[f"aci_tpr@{al}"] = float(err[m & ally].mean()) if (m & ally).any() else None
                    r[f"aci_alarms_per_h@{al}"] = float(err[m & ~ally].sum() / ((T1 - cut) / 3.6e12))
                res["methods"][name] = r
        rep["hosts"][h] = res
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "per_host.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for h, r in rep["hosts"].items():
        print(f"== {h}: burn-in {r['burn_in_procs']} proc ({r['burn_in_evil']} evil), eval {r['eval_procs']} proc ({r['eval_evil']} evil), traccia {r['span_h']:.1f} h")
        for m, v in r["methods"].items():
            print(f"   {m:24s} α=1%: FPR {v['fpr@0.01']:.3f} TPR {v['tpr@0.01']} allarmi/h {v['false_alarms_per_h@0.01']:.1f} | "
                  f"α=5%: FPR {v['fpr@0.05']:.3f} TPR {v['tpr@0.05']} | AUROC {v['auroc_eval']}")
            print(f"   {'':24s} ACI α=1%: FPR {v['aci_fpr@0.01']:.3f} TPR {v['aci_tpr@0.01']} allarmi/h {v['aci_alarms_per_h@0.01']:.1f}"
                  f" | ACI α=5%: FPR {v['aci_fpr@0.05']:.3f} TPR {v['aci_tpr@0.05']}")


if __name__ == "__main__":
    main()
