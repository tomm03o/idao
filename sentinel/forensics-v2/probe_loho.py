import os, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
REV = Path(os.path.expanduser("~/stpu_runs/review"))
te = np.load(f"{RUN}/data/test_L256_comm.npz", allow_pickle=True)
tok, valid, sidx = te["tokens"], te["valid"], te["seq_index"]
ps = np.load(REV / "proc_scores.npz", allow_pickle=True); host, yp, ok, cnt = ps["host"], ps["yp"], ps["ok"], ps["cnt"]
dup = np.load(REV / "dup_mask.npy"); n = len(host); wl = valid.sum(1).astype(float)
def pool(X):  # length-weighted mean of window features -> process
    out = np.zeros((n, X.shape[1])); w = np.zeros(n); np.add.at(out, sidx, X * wl[:, None]); np.add.at(w, sidx, wl); return out / np.maximum(w, 1)[:, None]
def bag(col, V):
    o = np.zeros((len(tok), V))
    for w in range(len(tok)): o[w] = np.bincount(tok[w, valid[w], col], minlength=V)[:V] / max(valid[w].sum(), 1)
    return o
F = {"bag_event+comm": pool(np.concatenate([bag(0, 38), bag(7, 45)], 1))}
for m in ("v1", "v2"):
    h = np.load(REV / f"hid_{m}.npz"); F[f"{m}_blk3"] = pool(h["mean"][:, 1]); F[f"{m}_blk7"] = pool(h["mean"][:, 2])
F["length_only"] = np.log(np.maximum(cnt, 1))[:, None]
big = np.zeros(n, bool)
ev_cnt = np.bincount(sidx, weights=(te["evil"] == 1).sum(1), minlength=n); big = ev_cnt > 1000
H = {"217": "ip-10-100-1-217", "105": "ip-10-100-1-105", "4": "ip-10-100-1-4"}
rng = np.random.default_rng(5)
def auc(s, y): return roc_auc_score(y, s)
def ci(s, y, B=1000):
    pos, neg = np.where(y)[0], np.where(~y)[0]; r = []
    for _ in range(B):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); r.append(auc(s[i], y[i]))
    return np.percentile(r, [2.5, 97.5])
def tpr(s, y, f):
    neg = np.sort(s[~y]); k = int(np.floor(f * len(neg))); thr = neg[len(neg) - 1 - k]; return float((s[y] > thr).mean())
print("PROCESS-level leave-one-host-out linear probe (train on other hosts' processes incl. host 95 benign; test host = unseen host)")
for variant in ("all processes", "without flood processes", "without flood + exact-duplicates-of-benign"):
    print(f"\n#### {variant}")
    for t in H:
        tr = ok & (host != H[t]); te_ = ok & (host == H[t])
        if variant != "all processes": tr &= ~big; te_ &= ~big
        if variant.endswith("duplicates-of-benign"): tr &= ~(dup & yp); te_ &= ~(dup & yp)
        y = yp[te_]
        print(f"-- test host {t}: {int(y.sum())} evil / {int((~y).sum())} benign procs; train evil procs = {int(yp[tr].sum())}")
        for k, X in F.items():
            ss = StandardScaler().fit(X[tr]); c = LogisticRegression(C=0.05, max_iter=500, class_weight="balanced").fit(ss.transform(X[tr]), yp[tr])
            s = c.decision_function(ss.transform(X[te_])); a = auc(s, y); l, u = ci(s, y)
            print(f"   {k:16s} AUROC={a:.3f} [{l:.3f},{u:.3f}]  TPR@1%FPR={tpr(s, y, .01):.2f}  TPR@5%={tpr(s, y, .05):.2f}")
        for k in ("v2_eproc", "v1_raw_max"):
            s = ps[k][te_]; a = auc(s, y); l, u = ci(s, y); print(f"   [unsup] {k:9s} AUROC={a:.3f} [{l:.3f},{u:.3f}]  TPR@1%FPR={tpr(s, y, .01):.2f}  TPR@5%={tpr(s, y, .05):.2f}")
