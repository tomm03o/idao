"""Valutazione di un checkpoint v3: scorer per host/sessione/novità + controlli host-only. Nessun addestramento.

    python evaluate.py --data DIR --params best_params_fp16.msgpack --preset full --out report.json

Per ogni sorgente: calibra su `cal_<src>`, valuta su `test_<src>`. Dove l'host ha una storia
(BETH: attacco su host con traffico precedente) il primo 30% dei suoi processi benigni è burn-in
(referenza per host e novità per host) e NON entra nella valutazione.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from flax import serialization
from jax.sharding import Mesh

from stpu.metrics import auroc, average_precision, tpr_at_fpr
from stpu.v3.corpus import Corpus, SOURCE_IDS
from stpu.v3.model import V3_WEIGHTS, SentinelStageAV3MoE
from stpu.v3.scoring import ScorerV3, flatten_events, host_controls, identities
from stpu.v3.train import build_cfg, score_corpus

BURNIN_SOURCES = {"beth"}
COLS = ["acat", "acat_sess", "e_cusum", "neg_log_minp_bonf", "fieldwise_cusum", "nov_g", "nov_h"]


def split_burnin(c: Corpus, ev, frac: float = 0.3):
    """Processi benigni più precoci di ogni host = burn-in. Ritorna (maschera burn-in per sequenza)."""
    S = len(c.seq_names)
    burn = np.zeros(S, bool)
    evil_seq = np.zeros(S, bool)
    evil_seq[ev.seq[ev.evil == 1]] = True
    for h in np.unique(c.seq_host):
        idx = np.flatnonzero((c.seq_host == h) & ~evil_seq)
        if len(idx) < 20:
            continue
        cut = np.quantile(c.seq_t0[idx], frac)
        burn[idx[c.seq_t0[idx] <= cut]] = True
    return burn


def evaluate_source(src: str, data: Path, params, model, mesh, train_all: Corpus, meta: dict, bs: int) -> dict:
    cal = Corpus.load(data / f"cal_{src}.npz")
    test = Corpus.load(data / f"test_{src}.npz")
    w = {f: float(v) for f, v in V3_WEIGHTS.items()}
    ev_c = flatten_events(cal, *score_corpus(params, model, cal, mesh, bs)[:2], w)
    ev_t = flatten_events(test, *score_corpus(params, model, test, mesh, bs)[:2], w)
    tr_src = train_all.take(np.flatnonzero(train_all.win_source == SOURCE_IDS[src]))
    scorer = ScorerV3.fit(cal, ev_c, identities(tr_src))
    burn = split_burnin(test, ev_t) if src in BURNIN_SOURCES else np.zeros(len(test.seq_names), bool)
    bsel = burn[ev_t.seq]
    burn_ev = None
    if burn.any():
        from stpu.v3.scoring import EventTable
        burn_ev = EventTable(*[getattr(ev_t, f)[bsel] for f in ("seq", "host", "etype", "x", "xf", "s2", "evil", "sus")])
    st = scorer.score(test, ev_t, np.flatnonzero(burn), burn_ev)
    keep = (~burn) & (st["n"].values > 0)
    y = st["evil"].values
    host = test.seq_host
    rep = {"n_proc": int(keep.sum()), "n_evil_proc": int(y[keep].sum()), "n_burnin_proc": int(burn.sum()),
           "n_hosts": int(len(np.unique(host[keep])))}
    for c in COLS:
        rep[c] = host_controls(st[c].values[keep], y[keep], host[keep])
    # unità sessione: positiva se contiene un processo evil
    sess = st.assign(keep=keep).query("keep").groupby("session").agg(s=("acat", "max"), y=("evil", "max"), h=("host", "first"))
    rep["session_acat"] = host_controls(sess.s.values, sess.y.values.astype(bool), sess.h.values)
    if src == "sgym" and "sgym_family" in meta:
        fam = np.array([meta["sgym_family"].get(test.hosts[h]) or "benign" for h in host])
        per = {}
        for f in sorted(set(fam) - {"benign"}):
            m = keep & ((fam == f) | ~y)
            per[f] = {"auroc": auroc(st["acat"].values[m], y[m]), "n_evil": int((y & (fam == f) & keep).sum())}
        rep["per_family_acat"] = per
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--preset", default="full"); ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--sources", nargs="*", default=None, help="sottoinsieme di sorgenti (default: tutte)")
    a = ap.parse_args()
    meta = json.loads((a.data / "meta.json").read_text())
    cfg = build_cfg(meta["vocab_sizes"], meta["ctx_vocab"], a.dtype, a.preset)
    model = SentinelStageAV3MoE(cfg)
    st = serialization.from_bytes({"params": None}, a.params.read_bytes()) if False else serialization.msgpack_restore(a.params.read_bytes())
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), st["params"])
    mesh = Mesh(np.array(jax.devices()), ("d",))
    train_all = Corpus.load(a.data / "train.npz")
    out = {src: evaluate_source(src, a.data, params, model, mesh, train_all, meta, a.batch_size)
           for src in (a.sources or meta["sources"])}
    a.out.write_text(json.dumps(out, indent=1, default=float))
    for src, r in out.items():
        g = r["acat_sess"]
        print(f"[{src}] proc={r['n_proc']} evil={r['n_evil_proc']} | acat_sess AUROC glob={g['auroc_global']} "
              f"within_host={g['auroc_within_host']} host_only={g['auroc_host_only']}")


if __name__ == "__main__":
    main()
