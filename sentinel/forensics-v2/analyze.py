import sys, json, os
from pathlib import Path
LAB = "/mnt/c/Users/deste/.gemini/antigravity/scratch/sentinel-stage-a-lab"
sys.path.insert(0, f"{LAB}/kaggle_v2/out/code")
import numpy as np
import train_and_eval_v2 as T
from stpu.metrics import auroc, tpr_at_fpr
from stpu.model import FIELD_WEIGHTS as V1W
RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
REV = Path(os.path.expanduser("~/stpu_runs/review"))
NONE, PAD = T.NONE, T.PAD
tokj = json.load(open(f"{RUN}/data/tokenizer_L256_comm.json"))
EVN = {v: k for k, v in tokj["event_vocab"].items()}; CMN = {v: k for k, v in tokj["comm_vocab"].items()}
V1F, V2F = T.V1_FIELDS, T.V2_FIELDS
te = np.load(f"{RUN}/data/test_L256_comm.npz", allow_pickle=True)
tok, valid, evil, sus, sidx, names = te["tokens"], te["valid"], te["evil"], te["sus"], te["seq_index"], list(te["seq_names"])
tw = valid[:, 1:] & valid[:, :-1]
lab = evil[:, 1:][tw]; slab = sus[:, 1:][tw]
sid_ev = np.repeat(sidx[:, None], tw.shape[1], 1)[tw]
nseq = len(names); host = np.array([n.split("|")[0] for n in names])
known = lab >= 0
sk = sid_ev[known]; y_ev = lab[known] == 1
cnt = np.bincount(sk, minlength=nseq).astype(float)
yp = np.zeros(nseq, bool); np.logical_or.at(yp, sk, y_ev); ok = cnt > 0
ysus = np.zeros(nseq, bool); np.logical_or.at(ysus, sid_ev[slab >= 0], slab[slab >= 0] == 1)
R = {}

def agg(s_ev):
    mx = np.full(nseq, -np.inf); np.maximum.at(mx, sk, s_ev)
    sm = np.zeros(nseq); np.add.at(sm, sk, s_ev)
    return mx, sm / np.maximum(cnt, 1), sm

def load(f): return {k: v for k, v in np.load(REV / f).items()}
def pvals_for(model):
    if model == "v1":
        fields, W, opt = V1F, V1W, ("flags", "net", "ns", "pdir", "pleaf", "tgt")
        vt = np.load(f"{RUN}/data/val_L256_comm.npz", allow_pickle=True)["tokens"]; tt = tok
        vn, tn = load("v1_val_next.npz"), load("v1_test_next.npz"); vr = tr = None
    else:
        fields, W, opt = V2F, T.V2_WEIGHTS, T.OPTIONAL_V2
        vt = load("tok2_val.npz")["tokens"]; tt = load("tok2_test.npz")["tokens"]
        vn, tn = load("v2_val_next.npz"), load("v2_test_next.npz"); vr, tr = load("v2_val_recon.npz"), load("v2_test_recon.npz")
    vtw = np.load(f"{RUN}/data/val_L256_comm.npz", allow_pickle=True)["valid"]; vm = vtw[:, 1:] & vtw[:, :-1]
    rng = np.random.default_rng(0); cal, calnone, calrec = {}, {}, {}
    for i, f in enumerate(fields):
        tk = vt[:, 1:, i][vm]; v = vn[f][vm]
        if f in opt:
            isn = tk == NONE; a, b = v[~isn], v[isn]
            cal[f] = np.sort(rng.choice(a, 200000, replace=False) if len(a) > 200000 else a)
            calnone[f] = np.sort(rng.choice(b, 200000, replace=False) if len(b) > 200000 else b)
        else:
            cal[f] = np.sort(rng.choice(v, 200000, replace=False) if len(v) > 200000 else v)
        if vr is not None and f in vr:
            rv = vr[f][vm]; rt = tk; rv = rv[(rt != NONE) & (rt != PAD)]
            calrec[f] = np.sort(rng.choice(rv, 200000, replace=False) if len(rv) > 200000 else rv)
    n = int(tw.sum()); P = np.full((n, len(fields)), 0.5)
    for i, f in enumerate(fields):
        tk = tt[:, 1:, i][tw]; v = tn[f][tw]
        if f in opt:
            isn = tk == NONE; pc = np.full(n, 0.5)
            if (~isn).any(): pc[~isn] = T.empirical_pvalues(v[~isn], cal[f])
            if isn.any(): pc[isn] = T.empirical_pvalues(v[isn], calnone[f])
            P[:, i] = pc
        else: P[:, i] = T.empirical_pvalues(v, cal[f])
    pn = T.acat_combine(P); pdual = pn; PR = None
    if tr is not None:
        rf = [f for f in fields if f in tr and f in calrec]
        PR = np.full((n, len(rf)), 0.5)
        for j, f in enumerate(rf):
            fi = fields.index(f); tk = tt[:, 1:, fi][tw]; ok_ = (tk != NONE) & (tk != PAD)
            PR[ok_, j] = T.empirical_pvalues(tr[f][tw][ok_], calrec[f])
        pdual = T.acat_combine(np.stack([pn, T.acat_combine(PR)], -1))
    wsum = sum(W[f] for f in fields); raw = sum(W[f] * tn[f] for f in fields)[tw] / wsum
    return dict(fields=fields, P=P, PR=PR, raw=raw, pn=pn, pd=pdual, tn=tn, tt=tt)

def tuples_key(tokens, valid, netcol):
    m = valid; c = tokens[..., 7][m].astype(np.int64); e = tokens[..., 0][m].astype(np.int64)
    p = tokens[..., 3][m].astype(np.int64); n = tokens[..., netcol][m].astype(np.int64)
    return (((c * 64 + e) * 4200 + p) * 70000 + n)
trw = np.load(f"{RUN}/data/train_L256_comm.npz", allow_pickle=True); vaw = np.load(f"{RUN}/data/val_L256_comm.npz", allow_pickle=True)
seen = np.unique(np.concatenate([tuples_key(trw["tokens"], trw["valid"], 5), tuples_key(vaw["tokens"], vaw["valid"], 5)]))
tk_te = (((tok[:, 1:, 7].astype(np.int64) * 64 + tok[:, 1:, 0]) * 4200 + tok[:, 1:, 3]) * 70000 + tok[:, 1:, 5])[tw]
nov_ev = (~np.isin(tk_te, seen)).astype(float)
nov = np.zeros(nseq); np.add.at(nov, sk, nov_ev[known]); nov_rate = nov / np.maximum(cnt, 1)

def eproc(pd):
    p = np.clip(pd, 1e-12, 0.995); e = np.minimum(0.5 * (0.3 * p ** -0.7 + 0.5 * p ** -0.5), 50.0)
    return np.log(0.75 + 0.25 * e)

S = {}  # per-process score vectors
M = {}
for mdl in ("v1", "v2"):
    M[mdl] = pvals_for(mdl); d = M[mdl]
    pd_k = d["pd"][known]
    mx, mn, _ = agg(d["raw"][known]); S[f"{mdl}_raw_max"], S[f"{mdl}_raw_mean"] = mx, mn
    a = -np.log(d["pn"][known]); mx, mn, _ = agg(a); S[f"{mdl}_acat_next_max"], S[f"{mdl}_acat_next_mean"] = mx, mn
    a = -np.log(pd_k); mx, mn, _ = agg(a); S[f"{mdl}_acat_dual_max"], S[f"{mdl}_acat_dual_mean"] = mx, mn
    _, _, es = agg(eproc(d["pd"])[known]); S[f"{mdl}_eproc"] = es
S["novelty_rate"] = nov_rate
S["neg_log_len"] = -np.log(np.maximum(cnt, 1))
S["host_is_217"] = (host == "ip-10-100-1-217").astype(float)
S["host_is_217_or_105"] = np.isin(host, ["ip-10-100-1-217", "ip-10-100-1-105"]).astype(float)
np.savez(REV / "proc_scores.npz", names=np.array(names), host=host, cnt=cnt, yp=yp, ysus=ysus, ok=ok, **S)

def rep(s, mask=None):
    m = ok if mask is None else (ok & mask)
    return auroc(s[m], yp[m]), tpr_at_fpr(s[m], yp[m], 0.01)
print("== A. replication on pooled test (AUROC, TPR@1%FPR) vs their json (v1 raw max .7666 / v2 eproc .8529)")
for k, s in S.items():
    a, t = rep(s); R.setdefault("pooled", {})[k] = (a, t); print(f"{k:24s} AUROC={a:.4f}  TPR1%={t:.4f}")

rng = np.random.default_rng(1)
def boot(s, m, B=2000):
    pos = np.where(m & yp)[0]; neg = np.where(m & ~yp)[0]
    if len(pos) < 2: return None
    r = []
    for _ in range(B):
        ps = rng.choice(pos, len(pos)); ns = rng.choice(neg, len(neg))
        r.append(auroc(np.concatenate([s[ps], s[ns]]), np.r_[np.ones(len(ps), bool), np.zeros(len(ns), bool)]))
    return np.percentile(r, [2.5, 97.5])
print("\n== B. within-host AUROC (processes of that host only) with 95% bootstrap CI over processes")
HOSTS = ["ip-10-100-1-217", "ip-10-100-1-105", "ip-10-100-1-4"]
keys = ["v1_raw_max", "v1_acat_dual_mean", "v1_eproc", "v2_raw_max", "v2_acat_dual_mean", "v2_eproc", "novelty_rate", "neg_log_len"]
for h in HOSTS:
    m = ok & (host == h); print(f"-- {h}: {int((m&yp).sum())} evil / {int((m&~yp).sum())} benign processes")
    for k in keys:
        a = auroc(S[k][m], yp[m]); ci = boot(S[k], m, 1000)
        t1 = tpr_at_fpr(S[k][m], yp[m], 0.01); t5 = tpr_at_fpr(S[k][m], yp[m], 0.05)
        R.setdefault("within", {}).setdefault(h, {})[k] = (a, None if ci is None else list(ci), t1, t5)
        print(f"   {k:20s} AUROC={a:.3f} [{ci[0]:.3f},{ci[1]:.3f}]  TPR@1%={t1:.3f}  TPR@5%={t5:.3f}")
print("\n== C. length confound: Spearman(score, len) and AUROC after rank-within-length-decile (pooled, host-agnostic)")
from scipy.stats import spearmanr
dec = np.digitize(cnt, np.quantile(cnt[ok], np.linspace(0, 1, 11)[1:-1]))
for k in ["v1_raw_max", "v1_eproc", "v2_raw_max", "v2_acat_dual_mean", "v2_eproc", "novelty_rate"]:
    rho = spearmanr(S[k][ok], cnt[ok]).correlation
    # within-decile AUROC averaged weighted by #pairs
    num = den = 0
    for dd in range(10):
        m = ok & (dec == dd); n1, n0 = (m & yp).sum(), (m & ~yp).sum()
        if n1 and n0: num += auroc(S[k][m], yp[m]) * n1 * n0; den += n1 * n0
    R.setdefault("length", {})[k] = (rho, num / den)
    print(f"{k:20s} rho_len={rho:+.3f}  within-length-decile AUROC={num/den:.3f}")
print("evil median len", np.median(cnt[ok & yp]), "benign median len", np.median(cnt[ok & ~yp]))

print("\n== D. un-detectability ceiling: evil processes whose (event,comm) sequence equals a benign process's")
seqhash = {}
order = np.argsort(sidx, kind="stable")
parts = {}
for w in order:
    n = int(sidx[w]); v = valid[w]; parts.setdefault(n, []).append(np.stack([tok[w, v, 0], tok[w, v, 7]], -1).ravel().tobytes())
hs = np.array([hash(b"".join(parts[i])) if i in parts else 0 for i in range(nseq)])
ben_h = set(hs[ok & ~yp & (hs != 0)].tolist())
dup = np.array([hs[i] in ben_h for i in range(nseq)]) & yp & ok
print("evil procs:", int((yp & ok).sum()), "identical to a benign proc:", int(dup.sum()), "by host:", {h: int((dup & (host == h)).sum()) for h in HOSTS})
nd = ok & ~(dup)
for k in ["v1_raw_max", "v1_eproc", "v2_raw_max", "v2_acat_dual_mean", "v2_eproc", "host_is_217", "novelty_rate"]:
    a = auroc(S[k][nd], yp[nd]); R.setdefault("nodup", {})[k] = a; print(f"  AUROC excluding exact-duplicate evil: {k:20s} {a:.3f}")
R["dup_total"] = int(dup.sum())
np.save(REV / "dup_mask.npy", dup)
for mdl in ("v1","v2"):
    d = M[mdl]; extra = {} if d["PR"] is None else {"PR": d["PR"].astype(np.float32)}
    np.savez(REV / f"events_{mdl}.npz", P=d["P"].astype(np.float32), pd=d["pd"].astype(np.float32), pn=d["pn"].astype(np.float32), raw=d["raw"].astype(np.float32), **extra)
np.savez(REV / "events_meta.npz", sid=sid_ev, lab=lab, slab=slab, known=known, nov=nov_ev, tw=tw)
json.dump(R, open(REV / "report1.json", "w"), indent=1, default=float)
print("saved")
