"""Episodi della palestra reale sgym -> cartella canonica stpu (train/val/test.parquet).

Split per episodio (host = episodio, sequenza = processo):
  train: 60% degli episodi solo-benigni (il modello impara solo il normale)
  val:   20% degli episodi solo-benigni (calibrazione conformal)
  test:  il resto dei benigni + tutti gli episodi d'attacco
La famiglia d'attacco di ogni episodio va in manifest.json, per tenere fuori famiglie intere
quando si addestra una testa supervisionata.
"""
from __future__ import annotations

import argparse
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from stpu.schema import read_jsonl, to_frame


def load_episode(d: str):
    d = Path(d)
    ev = d / "events.jsonl"
    if not ev.exists():
        return None
    df = to_frame(list(read_jsonl(ev)))
    meta = json.loads((d / "episode.json").read_text()) if (d / "episode.json").exists() else {}
    df["host"] = d.name
    df["seq_key"] = df["host"] + "|" + df["pid"].astype(str)
    df["label_evil"] = df["label_evil"].fillna(0).astype("Int64")
    return d.name, meta, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", required=True, help="cartelle di run (contengono e*/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    dirs = sorted(str(p) for r in a.episodes for p in Path(r).glob("e*") if p.is_dir())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = {"train": [], "val": [], "test": []}
    man = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(load_episode, dirs, chunksize=4):
            if r is None:
                continue
            name, meta, df = r
            evil = int(df.label_evil.sum()) > 0
            fam = meta.get("family") if evil else None
            if evil:
                split = "test"
            else:
                u = (zlib.crc32(name.encode()) % 100)
                split = "train" if u < 60 else ("val" if u < 80 else "test")
            parts[split].append(df)
            man[name] = {"split": split, "family": fam, "channel": meta.get("channel"), "evil": evil,
                         "n_events": len(df)}
    for s, l in parts.items():
        df = pd.concat(l, ignore_index=True).sort_values(["host", "ts_ns"], kind="stable")
        df.to_parquet(out / f"{s}.parquet", index=False)
        print(f"[gym] {s}: {len(l)} episodi, {len(df)} eventi, evil {int(df.label_evil.sum())}", flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
