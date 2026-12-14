"""Unisce la cartella canonica della palestra locale con gli episodi parquet del batch 2 (real4).

real4 ha il background da server (sshd+PAM+motd, apt periodico, brute force SSH da internet):
i suoi benigni sono i negativi difficili. Stesso split per episodio di gym_canon; nel test
i processi benigni sono campionati al 25% (per crc32 del processo), quelli evil tutti.
"""
from __future__ import annotations
import argparse, json, zlib
from pathlib import Path
import pandas as pd
from stpu.schema import COLUMNS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="canon_full della palestra locale")
    ap.add_argument("--batch", required=True, help="cartella sgym_traces_batch2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, b, out = Path(a.base), Path(a.batch), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((base / "manifest.json").read_text())
    m2 = pd.read_csv(b / "manifest.csv")
    add = {"train": [], "val": [], "test": []}
    for r in m2.itertuples():
        df = pd.read_parquet(b / r.file)[list(COLUMNS)].astype(COLUMNS)
        df["host"] = r.campaign
        df["seq_key"] = df["host"] + "|" + df["pid"].astype(str)
        df["label_evil"] = df["label_evil"].fillna(0).astype("Int64")
        evil = int(df.label_evil.sum()) > 0
        u = zlib.crc32(r.campaign.encode()) % 100
        split = "test" if evil else ("train" if u < 60 else ("val" if u < 80 else "test"))
        add[split].append(df)
        man[r.campaign] = {"split": split, "family": r.family if evil else None, "channel": r.channel,
                           "evil": evil, "n_events": len(df), "run": "real4",
                           "internet_ssh_attempts": int(r.internet_ssh_attempts), "apt_period_min": int(r.apt_period_min)}
    for s in ("train", "val", "test"):
        df = pd.concat([pd.read_parquet(base / f"{s}.parquet")] + add[s], ignore_index=True)
        if s == "test":
            ev = df.groupby("seq_key").label_evil.transform("max") > 0
            df = df[ev | df.seq_key.map(lambda k: zlib.crc32(k.encode()) % 4 == 0)]
        df.sort_values(["host", "ts_ns"], kind="stable").to_parquet(out / f"{s}.parquet", index=False)
        print(f"[merge] {s}: +{len(add[s])} episodi real4, {len(df)} eventi, evil {int(df.label_evil.sum())}", flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
