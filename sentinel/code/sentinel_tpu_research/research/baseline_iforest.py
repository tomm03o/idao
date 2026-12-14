"""Baseline pubblicata di BETH (Highnam et al. 2021): Isolation Forest sulle feature del paper.

Feature per evento come nel paper: processId e parentProcessId in {0,1,2} (processi di sistema),
userId < 1000, mountNamespace == 4026531840, eventId, argsNum, segno di returnValue.
Addestrato sugli host di train, valutato (a) per evento sull'host 217 (il test ufficiale del paper,
riferimento AUROC 0,850) e (b) per processo/sessione con lo stesso protocollo di research/detect.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from stpu.metrics import auroc, tpr_at_fpr
from research.detect import attach_tree, evaluate, propagate

INIT_NS = 4026531840


def feats(df: pd.DataFrame) -> np.ndarray:
    meta = df["meta_json"].map(json.loads)
    ev = meta.map(lambda m: m["eventId"]).astype(float).values
    an = meta.map(lambda m: m["argsNum"]).astype(float).values
    ret = df["return_value"].astype("Float64").fillna(0).astype(float).values
    ns = df["mnt_ns"].astype("Float64")
    return np.c_[df.pid.astype("Float64").fillna(-1).isin([0, 1, 2]).astype(float),
                 df.ppid.astype("Float64").fillna(-1).isin([0, 1, 2]).astype(float),
                 (df.uid.astype("Float64").fillna(0) < 1000).astype(float),
                 (ns.fillna(INIT_NS) == INIT_NS).astype(float),  # per-host senza ns: assunto init
                 ev, an, np.sign(ret)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canon", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = Path(a.canon)
    cols = ["host", "pid", "ppid", "uid", "mnt_ns", "comm", "ts_ns", "return_value", "meta_json", "label_evil", "label_sus"]
    tr, va, te = (pd.read_parquet(c / f"{s}.parquet", columns=cols) for s in ("train", "val", "test"))
    rng = np.random.default_rng(0)
    Xtr = feats(tr.iloc[rng.choice(len(tr), min(len(tr), 300_000), replace=False)])
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(Xtr)
    rep = {}
    for name, df in (("val", va), ("test", te)):
        df["score"] = -iso.score_samples(feats(df))
    m217 = te.host == "ip-10-100-1-217"
    rep["event_217_evil_auroc"] = auroc(te.score[m217].values, te.label_evil[m217].values == 1)
    rep["event_217_sus_auroc"] = auroc(te.score[m217].values, te.label_sus[m217].values == 1)
    rep["event_all_evil_auroc"] = auroc(te.score.values, te.label_evil.values == 1)

    def procs(df):
        df = df.assign(name=df.host.astype(str) + "|" + df.pid.astype("string"))
        P = df.groupby("name").agg(host=("host", "first"), evil=("label_evil", "max"), n=("score", "size"),
                                   if_max=("score", "max"), if_mean=("score", "mean")).reset_index()
        P["evil"] = P.evil.fillna(0) > 0
        P = attach_tree(P, df)
        for k in ("if_max", "if_mean"):
            P[k + "_sess"] = propagate(P, k)
        return P
    Pv, Pt = procs(va), procs(te)
    y = Pt.evil.values
    for k in ("if_max", "if_mean", "if_max_sess", "if_mean_sess"):
        rep[k] = {"all": evaluate(Pt[k].values, y, Pv[k].values),
                  "no217": evaluate(Pt[k].values[(Pt.host != "ip-10-100-1-217").values],
                                    y[(Pt.host != "ip-10-100-1-217").values], Pv[k].values)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Pt.to_parquet(Path(a.out) / "iforest_test_proc.parquet", index=False)
    (Path(a.out) / "iforest.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
