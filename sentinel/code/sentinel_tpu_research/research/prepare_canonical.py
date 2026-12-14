"""Prepara finestre + tokenizzatore da una cartella canonica qualsiasi (train/val/test.parquet).

Scrive ``<out>/data/windows_L{L}_comm.done`` nello stesso formato di ``stpu.train.prepare``, così
``python -m stpu.train --out <out> ...`` salta la conversione BETH e addestra su questi dati.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from stpu.tokenizer import FIELDS, Tokenizer, Windows, build_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canon", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--max-train-events", type=int, default=0, help="0 = tutti; altrimenti prime N righe")
    a = ap.parse_args()
    data = Path(a.out) / "data"
    data.mkdir(parents=True, exist_ok=True)
    tag = f"L{a.seq_len}_comm"
    frames = {}
    for s in ("train", "val", "test"):
        df = pd.read_parquet(Path(a.canon) / f"{s}.parquet")
        if s == "train" and a.max_train_events and len(df) > a.max_train_events:
            df = df.sort_values("ts_ns", kind="stable").iloc[: a.max_train_events]
        frames[s] = df
        print(f"[prep] {s}: {len(df)} eventi, evil {int(df.label_evil.fillna(0).sum())}", flush=True)
    tok = Tokenizer(use_comm=True).fit(frames["train"])
    tok.save(data / f"tokenizer_{tag}.json")
    info = {"tag": tag, "manifest": json.loads((Path(a.canon) / "manifest.json").read_text())
            if (Path(a.canon) / "manifest.json").exists() else {}, "vocab_sizes": tok.vocab_sizes, "files": {}}
    for s, df in frames.items():
        w = build_windows(df, tok, a.seq_len)
        p = data / f"{s}_{tag}.npz"
        w.save(p)
        info["files"][s] = str(p)
        info[f"{s}_windows"] = len(w)
        info[f"{s}_events"] = int(w.valid.sum())
        print(f"[prep] {s}: {len(w)} finestre, {len(w.seq_names)} sequenze", flush=True)
    val = Windows.load(info["files"]["val"])
    info["val_unk_rate"] = {f: float((val.tokens[..., i][val.valid] == 3).mean()) for i, f in enumerate(FIELDS)}
    (data / f"windows_{tag}.done").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info["val_unk_rate"]))


if __name__ == "__main__":
    main()
