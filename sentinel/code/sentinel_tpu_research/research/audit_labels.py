"""Audit delle etichette BETH e tetto teorico del rilevamento per processo.

Domanda: quanto AUROC per processo è raggiungibile da QUALSIASI rilevatore che vede solo il
comportamento del processo (la sequenza di eventi tokenizzata, come il modello)?

Teorema usato (Neyman-Pearson per AUROC): fra tutte le funzioni di punteggio s(x) di una
rappresentazione x, l'AUROC massimo si ottiene ordinando per rapporto di verosimiglianza
P(x|evil)/P(x|benigno), equivalente (monotono) alla posteriore P(evil|x). Se x è discreta, la
posteriore empirica calcolata sugli stessi dati dà il tetto in-sample (ottimistico per costruzione):
processi con la STESSA x e etichette diverse restano pari merito per ogni rilevatore.

Rappresentazioni confrontate (dalla più povera alla più ricca):
  seq        sequenza esatta di token per campo (senza dt), cioè cosa vede il modello
  seq+dt     idem con i bucket di dt
  seq+ctx    seq + contesto di provenienza: comm del padre, uid della sessione, profondità
Output: JSON con tetti e con la classificazione degli evil "gemelli" di processi benigni.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stpu.metrics import auroc, tpr_at_fpr
from stpu.tokenizer import FIELDS, Tokenizer, sequence_keys, dt_bucket


def proc_table(df: pd.DataFrame, tok: Tokenizer) -> pd.DataFrame:
    df = df.copy()
    df["_seq"] = sequence_keys(df)
    df = df.sort_values(["_seq", "ts_ns"], kind="stable").reset_index(drop=True)
    ids = tok.encode_frame(df)
    ts = df["ts_ns"].values
    new = np.r_[True, df["_seq"].values[1:] != df["_seq"].values[:-1]]
    dti = FIELDS.index("dt")
    ids[:, dti] = [0 if n else dt_bucket(d) for n, d in zip(new, np.r_[0, np.diff(ts)])]
    nodt = np.delete(ids, dti, axis=1)
    h1 = [hashlib.blake2b(r.tobytes(), digest_size=8).digest() for r in nodt]
    h2 = [hashlib.blake2b(r.tobytes(), digest_size=8).digest() for r in ids]
    df["_h1"], df["_h2"] = h1, h2

    def fold(col):
        return lambda x: hashlib.blake2b(b"".join(x), digest_size=12).hexdigest()

    g = df.groupby("_seq", sort=False)
    P = g.agg(host=("host", "first"), pid=("pid", "first"), ppid=("ppid", "first"),
              comm=("comm", lambda x: "|".join(dict.fromkeys(x.astype(str)))),
              uid=("uid", "first"), n=("event_name", "size"), t0=("ts_ns", "min"),
              evil=("label_evil", "max"), sus=("label_sus", "max"),
              evil_frac=("label_evil", "mean"))
    P["sig_seq"] = g["_h1"].agg(fold("_h1"))
    # rappresentazioni più grossolane: solo il "cosa fa" del processo
    ev = df["event_name"].astype(str) + "@" + df["comm"].astype(str)
    df["_ev"] = ev
    P["sig_events"] = g["event_name"].agg(lambda x: hashlib.blake2b("|".join(x.astype(str)).encode(), digest_size=12).hexdigest())
    P["sig_bag"] = g["_ev"].agg(lambda x: hashlib.blake2b("|".join(sorted(set(x))).encode(), digest_size=12).hexdigest())
    P["sig_dt"] = g["_h2"].agg(fold("_h2"))
    return P.reset_index()


def add_context(P: pd.DataFrame) -> pd.DataFrame:
    """Contesto di provenienza ricavato solo da pid/ppid/comm/uid (niente etichette)."""
    key = dict(zip(zip(P.host, P.pid), P.index))
    par = [key.get((h, pp)) for h, pp in zip(P.host, P.ppid)]
    P["parent_comm"] = [P.comm[i].split("|")[0] if i is not None else "?" for i in par]
    # radice di sessione: risali finché il padre esiste ed è un discendente di sshd/systemd utente
    depth, root_uid = [], []
    for i in range(len(P)):
        d, j, seen = 0, i, set()
        while par[j] is not None and par[j] not in seen and d < 50:
            seen.add(j); j = par[j]; d += 1
        depth.append(min(d, 8)); root_uid.append(P.uid[j])
    P["depth"] = depth
    P["sig_ctx"] = (P.sig_seq + "|" + P.parent_comm + "|" + P.uid.astype(str) + "|" + P.depth.astype(str))
    return P


def ceiling(P: pd.DataFrame, sig: str, y: np.ndarray) -> dict:
    post = P.groupby(sig)["_y"].transform("mean").values
    return {"auroc_ceiling": auroc(post, y), "tpr@1%fpr_ceiling": tpr_at_fpr(post, y, 0.01),
            "n_signatures": int(P[sig].nunique()),
            "mixed_label_signatures": int((P.groupby(sig)["_y"].agg(lambda v: 0 < v.mean() < 1)).sum()),
            "evil_in_mixed": int(y[(post > 0) & (post < 1)].sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="cartella data/ del run (beth_canonical + tokenizer)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.data)
    tok = Tokenizer.load(next(d.glob("tokenizer_*.json")))
    test = pd.read_parquet(d / "beth_canonical/test.parquet")
    train = pd.read_parquet(d / "beth_canonical/train.parquet")
    P = add_context(proc_table(test, tok))
    T = proc_table(train, tok)
    y = (P.evil.fillna(0) > 0).values
    P["_y"] = y.astype(float)
    rep = {"n_proc": len(P), "evil_proc": int(y.sum()),
           "evil_proc_by_host": P[y].groupby("host").size().to_dict(),
           "benign_proc_by_host": P[~y].groupby("host").size().to_dict(),
           "evil_proc_with_partial_label": int(((P.evil_frac > 0) & (P.evil_frac < 1)).sum())}
    for s in ("sig_bag", "sig_events", "sig_seq", "sig_dt", "sig_ctx"):
        rep[s] = ceiling(P, s, y)
        # stesso tetto senza l'host 217 (flood) per vedere i due host "realistici"
        m = P.host != "ip-10-100-1-217"
        rep[s + "_no217"] = ceiling(P[m].copy(), s, y[m])
    train_sigs = set(T.sig_events)
    benign_test_sigs = set(P.sig_events[~y])
    P["twin_train"] = P.sig_events.isin(train_sigs)
    P["twin_benign_test"] = P.sig_events.isin(benign_test_sigs)
    E = P[y]
    rep["evil_twin_of_train_benign"] = int(E.twin_train.sum())
    rep["evil_twin_of_test_benign"] = int(E.twin_benign_test.sum())
    rep["evil_with_any_benign_twin"] = int((E.twin_train | E.twin_benign_test).sum())
    rep["evil_twin_comms"] = E[E.twin_train | E.twin_benign_test].comm.value_counts().head(25).to_dict()
    rep["evil_unique_comms"] = E[~(E.twin_train | E.twin_benign_test)].comm.value_counts().head(40).to_dict()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P.drop(columns=["_y"]).to_parquet(out / "test_processes.parquet", index=False)
    (out / "audit.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
