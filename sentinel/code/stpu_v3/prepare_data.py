"""Prepara il corpus v3 da cartelle canoniche (train/val/test.parquet) di BETH, sgym (+real4) e THEIA.

    python prepare_data.py --beth DIR --sgym DIR --theia DIR --out OUT [--max-theia-events 6000000]

Regole (tutte per evitare perdite di informazione fra split):
* Un solo tokenizer, ADDESTRATO SOLO sul benigno di train di tutte le sorgenti (vocabolari event/comm).
* Split per host/episodio/tempo come nelle cartelle di partenza; gli attacchi non entrano mai in train.
* train: finestre disgiunte; cal/test: finestre sovrapposte (stride L/2) con maschera di scoring.
* THEIA è campionato per processi interi (non per eventi) per stare nella RAM; tutti gli attacchi restano.
* DongTing NON è incluso: non ha tempi, argomenti né comm (campi dt/pdir/pleaf/comm vuoti), e la sua etichetta
  è "bug del kernel", non intrusione. Su 110 M syscall nude insegnerebbe soprattutto a ignorare quei campi.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from stpu.tokenizer import Tokenizer
from stpu.v3.corpus import Corpus, build_corpus_chunked, independence_report, registry_from_sgym
from stpu.v3.model import NET_FAM_SIZE, NET_PORT_SIZE, V3_WEIGHTS


def read(dirp: Path, split: str) -> pd.DataFrame:
    return pd.read_parquet(dirp / f"{split}.parquet")


def sample_seqs(df: pd.DataFrame, max_events: int, keep_evil: bool = True, seed: int = 0) -> pd.DataFrame:
    """Campiona processi interi fino a ~max_events eventi, tenendo tutti i processi con eventi evil."""
    if len(df) <= max_events:
        return df
    key = (df["host"].astype(str) + "|" + df["pid"].astype("string").fillna("?")).values
    codes, uniq = pd.factorize(key)
    cnt = np.bincount(codes)
    evil = np.zeros(len(uniq), bool)
    if keep_evil and "label_evil" in df:
        np.logical_or.at(evil, codes[(df["label_evil"] == 1).values], True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    keep = evil.copy()
    tot = cnt[evil].sum()
    for i in order:
        if keep[i]:
            continue
        if tot >= max_events:
            break
        keep[i] = True; tot += cnt[i]
    return df[keep[codes]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beth", type=Path); ap.add_argument("--sgym", type=Path); ap.add_argument("--theia", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--max-theia-events", type=int, default=6_000_000)
    ap.add_argument("--theia-benign-test-frac", type=float, default=0.25)
    ap.add_argument("--max-train-events", type=int, default=0, help="tetto per sorgente (0 = nessuno), per prove su CPU")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    L, half = a.L, a.L // 2

    src_dirs = {k: v for k, v in (("beth", a.beth), ("sgym", a.sgym), ("theia", a.theia)) if v}

    def load(s: str, sp: str) -> pd.DataFrame:
        df = read(src_dirs[s], sp)
        cap = a.max_theia_events if s == "theia" else 0
        if a.max_train_events and sp == "train":
            cap = a.max_train_events
        if cap:
            df = sample_seqs(df, cap if sp == "train" else max(cap // 3, 1), seed=zlib.crc32((s + sp).encode()))
        if s == "theia" and sp == "test":
            k = (df.host.astype(str) + "|" + df.pid.astype("string").fillna("?"))
            ev = df.groupby(k).label_evil.transform("max").fillna(0) > 0
            h = k.map(lambda x: zlib.crc32(x.encode()) % 100)
            df = df[ev.values | (h.values < int(100 * a.theia_benign_test_frac))]
        print(f"[read] {s}/{sp}: {len(df):,} eventi, {df.host.nunique()} host, evil {int((df.label_evil == 1).sum()):,}", flush=True)
        return df

    train_frames = {s: load(s, "train") for s in src_dirs}
    tok = Tokenizer().fit(pd.concat(list(train_frames.values()), ignore_index=True))
    tok.save(a.out / "tokenizer.json")
    vs = dict(tok.vocab_sizes); vs.pop("net"); vs["net_fam"] = NET_FAM_SIZE; vs["net_port"] = NET_PORT_SIZE
    print(f"[tok] event {vs['event']}, comm {vs['comm']}", flush=True)

    trains, summary = [], {}

    def describe(s, sp, c):
        summary[f"{s}/{sp}"] = {"windows": len(c), "events": int(c.valid.sum()), "hosts": len(c.hosts),
                                "evil_events": int((c.evil == 1).sum()),
                                "evil_seqs": int(np.unique(c.seq_index[(c.evil == 1).any(1)]).size)}
        print(f"[corpus] {s}/{sp}: {summary[f'{s}/{sp}']}", flush=True)

    for s in src_dirs:
        c = build_corpus_chunked(train_frames.pop(s), tok, s, L=L, stride=L)
        describe(s, "train", c); trains.append(c)
    Corpus.concat(trains).save(a.out / "train.npz")
    del trains
    for s in src_dirs:
        for sp, name in (("val", "cal"), ("test", "test")):
            df = load(s, sp)
            c = build_corpus_chunked(df, tok, s, L=L, stride=half)
            del df
            c.save(a.out / f"{name}_{s}.npz")
            describe(s, sp, c)

    meta = {"vocab_sizes": vs, "ctx_vocab": vs["comm"], "L": L, "weights": V3_WEIGHTS, "sources": list(src_dirs),
            "summary": summary}
    if a.sgym and (a.sgym / "manifest.json").exists():
        man = json.loads((a.sgym / "manifest.json").read_text())
        meta["sgym_family"] = {k: v.get("family") for k, v in man.items()}
        meta["independence"] = independence_report(registry_from_sgym([man]))
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    print("[done]", json.dumps(meta.get("independence", {})), flush=True)


if __name__ == "__main__":
    main()
