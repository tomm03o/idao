import sys, json, os
from pathlib import Path
LAB = "/mnt/c/Users/deste/.gemini/antigravity/scratch/sentinel-stage-a-lab"
sys.path.insert(0, f"{LAB}/kaggle_v2/out/code")
import numpy as np
from stpu.metrics import auroc, tpr_at_fpr
import train_and_eval_v2 as T
RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
REV = Path(os.path.expanduser("~/stpu_runs/review"))
tokj = json.load(open(f"{RUN}/data/tokenizer_L256_comm.json"))
EVN = {v: k for k, v in tokj["event_vocab"].items()}; CMN = {v: k for k, v in tokj["comm_vocab"].items()}
te = np.load(f"{RUN}/data/test_L256_comm.npz", allow_pickle=True)
tok, valid = te["tokens"], te["valid"]
ps = np.load(REV / "proc_scores.npz", allow_pickle=True)
host, cnt, yp, ok, ysus = ps["host"], ps["cnt"], ps["yp"], ps["ok"], ps["ysus"]
names = list(ps["names"]); nseq = len(names)
meta = np.load(REV / "events_meta.npz"); sid, lab, known, tw = meta["sid"], meta["lab"], meta["known"], meta["tw"]
dup = np.load(REV / "dup_mask.npy")
ev_tok = tok[:, 1:, 0][tw]; cm_tok = tok[:, 1:, 7][tw]
E = {m: np.load(REV / f"events_{m}.npz") for m in ("v1", "v2")}
FIELDS = {"v1": T.V1_FIELDS, "v2": T.V2_FIELDS}
def nm(d, k): return d.get(int(k), f"#{int(k)}")
# dominant comm per process
cc = np.bincount(sid[known] * 64 + cm_tok[known], minlength=nseq * 64).reshape(nseq, 64)
dom = cc.argmax(1)
ee = np.bincount(sid[known] * 64 + ev_tok[known], minlength=nseq * 64).reshape(nseq, 64)
def top_events(i, k=3):
    o = np.argsort(-ee[i])[:k]; return ", ".join(f"{nm(EVN,j)}x{ee[i,j]}" for j in o if ee[i, j])
H217, H105, H4 = "ip-10-100-1-217", "ip-10-100-1-105", "ip-10-100-1-4"

print("== 1. Which FIELDS carry the attack signal? (-log p, max over events) process-level AUROC; pooled / host217 / host105")
res = {}
for mdl in ("v1", "v2"):
    P = E[mdl]["P"][known]; sk = sid[known]; F = FIELDS[mdl]
    for j, f in enumerate(F):
        s = -np.log(np.clip(P[:, j], 1e-12, 1)); mx = np.full(nseq, -np.inf); np.maximum.at(mx, sk, s)
        row = [auroc(mx[m], yp[m]) for m in (ok, ok & (host == H217), ok & (host == H105))]
        res[(mdl, f)] = row
        print(f"{mdl} {f:9s} pooled={row[0]:.3f}  217={row[1]:.3f}  105={row[2]:.3f}")
print("\n== 2. field that triggers the max-ACAT event of each process (v2 dual). counts: top-8 evil | top-8 benign FP-ish")
a = -np.log(E["v2"]["pd"][known]); sk = sid[known]; Pk = E["v2"]["P"][known]
best = np.full(nseq, -1); mxs = np.full(nseq, -np.inf)
order = np.argsort(a); mxs_idx = {}
for idx in np.argsort(a):  # ascending so last write is argmax
    mxs_idx[sk[idx]] = idx
amax_f = np.array([np.argmin(Pk[mxs_idx[i]]) if i in mxs_idx else -1 for i in range(nseq)])
F2 = FIELDS["v2"]
for nm_, mask in (("evil", ok & yp), ("benign", ok & ~yp)):
    c = np.bincount(amax_f[mask], minlength=len(F2)); print(nm_, {F2[i]: int(c[i]) for i in np.argsort(-c)[:6] if c[i]})

print("\n== 3. contribution of each field to the raw v1 score (mean weighted NLL share), benign vs evil events")
from stpu.model import FIELD_WEIGHTS as V1W
tn = np.load(REV / "v1_test_next.npz")
yev = lab[known] == 1
for mdl, W, F, d in (("v1", V1W, T.V1_FIELDS, np.load(REV / "v1_test_next.npz")), ("v2", T.V2_WEIGHTS, T.V2_FIELDS, np.load(REV / "v2_test_next.npz"))):
    contrib = np.stack([W[f] * d[f][tw][known] for f in F], 1); tot = contrib.sum(1, keepdims=True)
    for nm_, m in (("benign", ~yev), ("evil", yev)):
        sh = contrib[m].sum(0) / contrib[m].sum(); print(mdl, nm_, {f: round(float(sh[i]), 3) for i, f in enumerate(F) if sh[i] > 0.02})

print("\n== 4. host effect on SCORE among BENIGN processes (eta^2 = share of variance explained by host)")
for k in ["v1_raw_max", "v1_acat_dual_mean", "v1_eproc", "v2_raw_max", "v2_acat_dual_mean", "v2_eproc"]:
    s = ps[k]; m = ok & ~yp & np.isfinite(s); hs = np.unique(host[m]); gm = s[m].mean()
    ssb = sum(((host == h) & m).sum() * (s[(host == h) & m].mean() - gm) ** 2 for h in hs); sst = ((s[m] - gm) ** 2).sum()
    print(f"{k:20s} eta2(host)={ssb/sst:.3f}   benign mean per host:", {h[-3:]: round(float(s[(host == h) & m].mean()), 2) for h in hs}, " evil mean:", round(float(s[ok & yp].mean()), 2))

print("\n== 5. cross-host exchangeability: global benign 1% threshold -> per-host FPR / TPR")
for k in ["v1_raw_max", "v1_eproc", "v2_raw_max", "v2_acat_dual_mean", "v2_eproc"]:
    s = ps[k]; thr = np.quantile(s[ok & ~yp], 0.99)
    out = {}
    for h in np.unique(host):
        mb = ok & ~yp & (host == h); me = ok & yp & (host == h)
        out[h[-3:]] = (round(float((s[mb] > thr).mean()), 3), round(float((s[me] > thr).mean()), 3) if me.any() else None)
    print(f"{k:20s} (FPR,TPR) per host:", out)

print("\n== 6. detection by dominant comm of EVIL processes (primary score v2_eproc; rank = share of benign procs scoring higher; <=0.05 means caught at 5% FPR)")
for sname in ("v2_eproc", "v2_acat_dual_mean", "v1_raw_max"):
    s = ps[sname]; ben = np.sort(s[ok & ~yp])
    rk = 1 - np.searchsorted(ben, s, side="right") / len(ben)
    print("--", sname, "overall evil median benign-tail rank:", round(float(np.median(rk[ok & yp])), 3), "caught@5%:", round(float((rk[ok & yp] <= 0.05).mean()), 3), "caught@1%:", round(float((rk[ok & yp] <= 0.01).mean()), 3))
    byc = {}
    for i in np.where(ok & yp)[0]: byc.setdefault((host[i][-3:], nm(CMN, dom[i])), []).append(rk[i])
    for k, v in sorted(byc.items(), key=lambda kv: -len(kv[1]))[:10]: print(f"   host {k[0]:>3s} comm={k[1]:16s} n={len(v):3d} median_rank={np.median(v):.3f} caught@5%={np.mean(np.array(v)<=0.05):.2f}")
    if sname == "v2_eproc":
        miss = np.where(ok & yp & (rk > 0.05))[0]
        print(f"   MISSED @5%: {len(miss)} of {int((ok&yp).sum())}; of those exact-duplicates of benign: {int(dup[miss].sum())}; short (<20 ev): {int((cnt[miss]<20).sum())}; median len {np.median(cnt[miss]):.0f} vs caught {np.median(cnt[ok&yp&(rk<=0.05)]):.0f}")
        for i in miss[np.argsort(-cnt[miss])][:8]: print(f"     {names[i]:24s} n={int(cnt[i]):4d} comm={nm(CMN,dom[i]):14s} rank={rk[i]:.2f} dup={bool(dup[i])} top={top_events(i)}")

print("\n== 7. top FALSE POSITIVES (benign, highest v2_eproc and v1_raw_max): what are they?")
for sname in ("v2_eproc", "v1_raw_max"):
    s = ps[sname]; idx = np.where(ok & ~yp)[0]; idx = idx[np.argsort(-s[idx])][:12]
    print("--", sname)
    for i in idx: print(f"   {names[i]:24s} n={int(cnt[i]):5d} comm={nm(CMN,dom[i]):16s} sus={bool(ysus[i])} score={s[i]:.2f} top={top_events(i)}")
    sc = ps[sname]; fp = np.where(ok & ~yp & (sc > np.quantile(sc[ok & ~yp], 0.99)))[0]
    c = {}
    for i in fp: c[nm(CMN, dom[i])] = c.get(nm(CMN, dom[i]), 0) + 1
    print("   comm of benign above own 1% threshold:", dict(sorted(c.items(), key=lambda kv: -kv[1])[:8]), "| of which sus-labelled:", int(ysus[fp].sum()), "/", len(fp))

print("\n== 8. event-level: where do evil events sit? mean field NLL evil vs benign events (v2 next), top fields by gap")
d = np.load(REV / "v2_test_next.npz"); gaps = []
for f in T.V2_FIELDS:
    v = d[f][tw][known]; gaps.append((f, float(v[yev].mean()), float(v[~yev].mean()), auroc(v[::7], yev[::7])))
for g in sorted(gaps, key=lambda x: -abs((x[3] or .5) - .5)): print(f"   {g[0]:9s} evil={g[1]:.3f} benign={g[2]:.3f} event-AUROC={g[3]:.3f}")
