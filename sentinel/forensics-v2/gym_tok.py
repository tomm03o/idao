import sys, json, os, time
from pathlib import Path
LAB = "/mnt/c/Users/deste/.gemini/antigravity/scratch/sentinel-stage-a-lab"
sys.path.insert(0, f"{LAB}/kaggle_v2/out/code")
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from stpu.tokenizer import Tokenizer, build_windows
RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
REV = Path(os.path.expanduser("~/stpu_runs/review"))
tok = Tokenizer.load(f"{RUN}/data/tokenizer_L256_comm.json")
rng = np.random.default_rng(0)
NE, NB_TEST, NB_TRAIN = 8, 20, 10
for tag, root in (("gym", "/mnt/c/Users/deste/data_sentinel/gym/canon"), ("gym2", "/mnt/c/Users/deste/data_sentinel/gym2/canon")):
    man = json.load(open(f"{root}/manifest.json")); eps = {k: v for k, v in man.items() if isinstance(v, dict) and "split" in v}
    sel = []
    fams = sorted({v["family"] for v in eps.values() if v["evil"]})
    for f in fams:
        c = [k for k, v in eps.items() if v["family"] == f and v["split"] == "test"]; sel += list(rng.choice(c, NE, replace=False))
    for sp, n in (("test", NB_TEST), ("train", NB_TRAIN)):
        c = [k for k, v in eps.items() if not v["evil"] and v["split"] == sp]; sel += list(rng.choice(c, min(n, len(c)), replace=False))
    parts = []
    for sp in ("test", "train"):
        want = [k for k in sel if eps[k]["split"] == sp]
        if not want: continue
        t0 = time.time(); d = pq.read_table(f"{root}/{sp}.parquet", filters=[("host", "in", want)]).to_pandas(); print(tag, sp, len(d), "rows", time.time() - t0, flush=True); parts.append(d)
    df = pd.concat(parts, ignore_index=True); print(tag, "events", len(df), flush=True)
    t0 = time.time(); w = build_windows(df, tok, 256); print(tag, "windows", len(w), time.time() - t0, flush=True)
    w.save(REV / f"{tag}_win.npz")
    fam = {k: (v["family"] or "benign") for k, v in eps.items()}
    json.dump({"fam": {k: fam[k] for k in sel}, "split": {k: eps[k]["split"] for k in sel}}, open(REV / f"{tag}_meta.json", "w"))
    ev = w.tokens[..., 0][w.valid]; cm = w.tokens[..., 7][w.valid]
    print(tag, "UNK rate event", float((ev == 3).mean()), "comm", float((cm == 3).mean()), flush=True)
