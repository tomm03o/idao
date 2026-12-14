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
print("== P1. can the representation tell WHICH HOST a (benign) window comes from? (4 test hosts, accuracy, group-CV by process; chance = majority)")
mb = ~wev; hy = np.unique(host[mb], return_inverse=True)[1]
print("majority baseline:", round(np.bincount(hy).max() / len(hy), 3))
for k, X in feats.items(): print(f"  {k:18s} acc={cv_auc(X[mb], hy, sidx[mb], multi=True):.3f}")
for h in ("ip-10-100-1-217", "ip-10-100-1-105"):
    m = host == h; y = wev[m]
    print(f"\n== P2 [{h[-3:]}]. evil-vs-benign window AUROC by linear probe (group-CV by process): {int(y.sum())} evil / {int((~y).sum())} benign windows")
    print(f"  length-only (valid events)   AUROC={roc_auc_score(y, -wlen[m]):.3f}")
    for k, X in feats.items(): print(f"  {k:18s} AUROC={cv_auc(X[m], y, sidx[m]):.3f}")
