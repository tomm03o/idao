import os, json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
REV = Path(os.path.expanduser("~/stpu_runs/review"))
KEYS = ["bag", "v1_blk3", "v1_blk7", "v2_blk3", "v2_blk7"]
def pool(X, sidx, wl, n):
    o = np.zeros((n, X.shape[1])); w = np.zeros(n); np.add.at(o, sidx, X * wl[:, None]); np.add.at(w, sidx, wl); return o / np.maximum(w, 1)[:, None]
def bag(tok, valid, col, V):
    o = np.zeros((len(tok), V))
    for w in range(len(tok)): o[w] = np.bincount(tok[w, valid[w], col], minlength=V)[:V] / max(valid[w].sum(), 1)
    return o
def build(tok, valid, evil, sidx, names, hidpref):
    n = len(names); wl = valid.sum(1).astype(float)
    F = {"bag": pool(np.concatenate([bag(tok, valid, 0, 38), bag(tok, valid, 7, 45)], 1), sidx, wl, n)}
    for m in ("v1", "v2"):
        h = np.load(REV / f"{hidpref}_{m}.npz"); F[f"{m}_blk3"] = pool(h["mean"][:, 1], sidx, wl, n); F[f"{m}_blk7"] = pool(h["mean"][:, 2], sidx, wl, n)
    y = np.zeros(n, bool); np.logical_or.at(y, sidx, (evil == 1).any(1)); cnt = np.bincount(sidx, weights=wl, minlength=n)
    return F, y, cnt
# BETH
te = np.load(f"{RUN}/data/test_L256_comm.npz", allow_pickle=True); bn = list(te["seq_names"])
BF, By, Bcnt = build(te["tokens"], te["valid"], te["evil"], te["seq_index"], bn, "hid")
Bhost = np.array([x.split("|")[0] for x in bn]); ps = np.load(REV / "proc_scores.npz", allow_pickle=True); Bok = ps["ok"]
ev_cnt = np.bincount(te["seq_index"], weights=(te["evil"] == 1).sum(1), minlength=len(bn)); Bbig = ev_cnt > 1000
# gym
G = {}
for tag in ("gym", "gym2"):
    z = np.load(REV / f"{tag}_win.npz", allow_pickle=True); nm = list(z["seq_names"]); meta = json.load(open(REV / f"{tag}_meta.json"))
    F, y, cnt = build(z["tokens"], z["valid"], z["evil"], z["seq_index"], nm, f"hid_{tag}")
    ep = np.array([x.split("|")[0] for x in nm]); fam = np.array([meta["fam"].get(e, "?") for e in ep])
    G[tag] = dict(F=F, y=y, cnt=cnt, ep=ep, fam=fam, ok=cnt > 1)
    print(tag, "processes", len(nm), "evil", int(y.sum()), "by family:", {f: int(y[fam == f].sum()) for f in sorted(set(fam)) if f != "benign"})
rng = np.random.default_rng(7)
def fit_score(Xtr, ytr, Xte, C=0.05):
    ss = StandardScaler().fit(Xtr); c = LogisticRegression(C=C, max_iter=500, class_weight="balanced").fit(ss.transform(Xtr), ytr); return c.decision_function(ss.transform(Xte))
def ci(s, y, B=500):
    pos, neg = np.where(y)[0], np.where(~y)[0]; r = []
    for _ in range(B):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]); r.append(roc_auc_score(y[i], s[i]))
    return np.percentile(r, [2.5, 97.5])
def rep(label, Xtr, ytr, Xte, yte, keys=KEYS):
    out = {}
    for k in keys:
        s = fit_score(Xtr[k], ytr, Xte[k]); a = roc_auc_score(yte, s); l, u = ci(s, yte, 300) if yte.sum() >= 3 else (np.nan, np.nan); out[k] = (a, l, u)
    print(f"{label:46s} n_te={int(yte.sum())}/{int((~yte).sum())} | " + "  ".join(f"{k}={v[0]:.2f}[{v[1]:.2f},{v[2]:.2f}]" for k, v in out.items()), flush=True)
    return out
sub = lambda F, m: {k: v[m] for k, v in F.items()}
print("\n== E1. leave-one-FAMILY-out inside gym (train on other families + benign episodes; test: all processes of held-out family episodes)")
g = G["gym"]; fams = sorted(set(g["fam"]) - {"benign"}); res = {}
for f in fams:
    te_m = g["ok"] & (g["fam"] == f); tr_m = g["ok"] & (g["fam"] != f)
    # benign-episode test processes: add held-out benign episodes of the test split for a fair negative pool
    res[f] = rep(f"gym held-out family {f}", sub(g["F"], tr_m), g["y"][tr_m], sub(g["F"], te_m), g["y"][te_m])
print("mean over families:", {k: round(float(np.mean([res[f][k][0] for f in fams])), 3) for k in KEYS})
print("\n== E2. train on gym (all), test on gym2 (different batch, with motd/apt/ssh-style benign); per family")
g2 = G["gym2"]
rep("gym -> gym2 ALL families", sub(g["F"], g["ok"]), g["y"][g["ok"]], sub(g2["F"], g2["ok"]), g2["y"][g2["ok"]])
for f in sorted(set(g2["fam"]) - {"benign"}):
    m = g2["ok"] & (g2["fam"] == f); rep(f"gym -> gym2 family {f}", sub(g["F"], g["ok"]), g["y"][g["ok"]], sub(g2["F"], m), g2["y"][m])
print("\n== E3. cross-domain: BETH -> gym, gym -> BETH hosts (BETH flood processes removed)")
bk = Bok & ~Bbig
rep("BETH(all hosts) -> gym2", sub(BF, bk), By[bk], sub(g2["F"], g2["ok"]), g2["y"][g2["ok"]])
for h in ("ip-10-100-1-217", "ip-10-100-1-105", "ip-10-100-1-4"):
    m = bk & (Bhost == h); rep(f"gym+gym2 -> BETH {h[-3:]}", {k: np.concatenate([g["F"][k][g["ok"]], g2["F"][k][g2["ok"]]]) for k in KEYS}, np.concatenate([g["y"][g["ok"]], g2["y"][g2["ok"]]]), sub(BF, m), By[m])
print("\n== E4. does adding gym data help BETH leave-one-host-out? (train = other BETH hosts [+ gym+gym2])")
for h in ("ip-10-100-1-217", "ip-10-100-1-105", "ip-10-100-1-4"):
    te_m = bk & (Bhost == h); tr_m = bk & (Bhost != h)
    rep(f"BETH LOHO {h[-3:]} BETH-only", sub(BF, tr_m), By[tr_m], sub(BF, te_m), By[te_m])
    Xtr = {k: np.concatenate([BF[k][tr_m], g["F"][k][g["ok"]], g2["F"][k][g2["ok"]]]) for k in KEYS}
    ytr = np.concatenate([By[tr_m], g["y"][g["ok"]], g2["y"][g2["ok"]]])
    rep(f"BETH LOHO {h[-3:]} + gym + gym2", Xtr, ytr, sub(BF, te_m), By[te_m])
