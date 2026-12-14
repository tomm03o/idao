import sys, json, os, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
REV = Path(os.path.expanduser("~/stpu_runs/review"))
te = np.load(f"{RUN}/data/test_L256_comm.npz", allow_pickle=True)
tok, valid, evil, sidx = te["tokens"], te["valid"], te["evil"], te["seq_index"]
names = list(te["seq_names"]); host = np.array([n.split("|")[0] for n in names])[sidx]
wev = (evil == 1).any(1); wlen = valid.sum(1)
# bag-of-tokens baseline: histogram of event (38) and comm (45) over valid positions, normalised
def bag(col, V):
    out = np.zeros((len(tok), V))
    for w in range(len(tok)): out[w] = np.bincount(tok[w, valid[w], col], minlength=V)[:V] / max(valid[w].sum(), 1)
    return out
BAG = np.concatenate([bag(0, 38), bag(7, 45)], 1)
feats = {"bag_event+comm": BAG}
for m in ("v1", "v2"):
    h = np.load(REV / f"hid_{m}.npz")
    for j, L in enumerate((0, 3, 7)): feats[f"{m}_blk{L}_mean"] = h["mean"][:, j]
    feats[f"{m}_blk7_last"] = h["last"]
def cv_auc(X, y, groups, multi=False, C=0.1):
    gk = GroupKFold(n_splits=5); sc = []
    pred = np.zeros(len(y)) if not multi else np.zeros(len(y), int)
    for a, b in gk.split(X, y, groups):
        ss = StandardScaler().fit(X[a]); clf = LogisticRegression(C=C, max_iter=300).fit(ss.transform(X[a]), y[a])
        if multi: pred[b] = clf.predict(ss.transform(X[b]))
        else: pred[b] = clf.decision_function(ss.transform(X[b]))
    return (pred == y).mean() if multi else roc_auc_score(y, pred)

cnt_ev = np.bincount(sidx, weights=(evil == 1).sum(1), minlength=len(names))
big = cnt_ev > 1000   # exclude connect-flood processes
print("excluded flood processes:", [names[i] for i in np.where(big)[0]])
keep = ~big[sidx]
for h in ("ip-10-100-1-217", "ip-10-100-1-105"):
    m = (host == h) & keep; y = wev[m]
    print(f"\n== P3 [{h[-3:]}] WITHOUT flood processes: {int(y.sum())} evil / {int((~y).sum())} benign windows; {len(np.unique(sidx[m&wev]))} evil procs")
    print(f"  length-only AUROC={roc_auc_score(y, -wlen[m]):.3f}")
    for k in ("bag_event+comm", "v1_blk3_mean", "v1_blk7_mean", "v2_blk0_mean", "v2_blk7_mean"):
        print(f"  {k:18s} AUROC={cv_auc(feats[k][m], y, sidx[m], C=0.05):.3f}")
