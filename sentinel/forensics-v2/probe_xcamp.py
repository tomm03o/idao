import os, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
REV = Path(os.path.expanduser("~/stpu_runs/review"))
te = np.load(f"{RUN}/data/test_L256_comm.npz", allow_pickle=True)
tok, valid, evil, sidx = te["tokens"], te["valid"], te["evil"], te["seq_index"]
names = list(te["seq_names"]); host = np.array([n.split("|")[0] for n in names])[sidx]
wev = (evil == 1).any(1)
cnt_ev = np.bincount(sidx, weights=(evil == 1).sum(1), minlength=len(names)); keep = ~(cnt_ev > 1000)[sidx]
def bag(col, V):
    o = np.zeros((len(tok), V))
    for w in range(len(tok)): o[w] = np.bincount(tok[w, valid[w], col], minlength=V)[:V] / max(valid[w].sum(), 1)
    return o
feats = {"bag_event+comm": np.concatenate([bag(0, 38), bag(7, 45)], 1)}
for m in ("v1", "v2"):
    h = np.load(REV / f"hid_{m}.npz")
    feats[f"{m}_blk3"] = h["mean"][:, 1]; feats[f"{m}_blk7"] = h["mean"][:, 2]
H = {"217": "ip-10-100-1-217", "105": "ip-10-100-1-105", "4": "ip-10-100-1-4"}
print("cross-campaign linear probe: train on one host's windows (flood procs removed), test on another host, AUROC (windows)")
for tr in H:
    for ts in H:
        if tr == ts: continue
        a = (host == H[tr]) & keep; b = (host == H[ts]) & keep
        if wev[b].sum() < 3: continue
        row = {}
        for k, X in feats.items():
            ss = StandardScaler().fit(X[a]); c = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced").fit(ss.transform(X[a]), wev[a])
            row[k] = round(roc_auc_score(wev[b], c.decision_function(ss.transform(X[b]))), 3)
        print(f"train {tr:>3s} (n_evil_win={int(wev[a].sum())}) -> test {ts:>3s} (n_evil_win={int(wev[b].sum())}):", row)
a = np.isin(host, [H["217"], H["105"]]) & keep; b = (host == H["4"]) & keep
row = {}
for k, X in feats.items():
    ss = StandardScaler().fit(X[a]); c = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced").fit(ss.transform(X[a]), wev[a])
    row[k] = round(roc_auc_score(wev[b], c.decision_function(ss.transform(X[b]))), 3)
print("train 217+105 -> test 4:", row, "(n evil windows host 4:", int(wev[b].sum()), ")")
