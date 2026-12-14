import sys, json, os
from pathlib import Path
LAB = "/mnt/c/Users/deste/.gemini/antigravity/scratch/sentinel-stage-a-lab"
sys.path.insert(0, f"{LAB}/kaggle_v2/out/code")
import numpy as np
from stpu.metrics import auroc
RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
REV = Path(os.path.expanduser("~/stpu_runs/review"))
tokj = json.load(open(f"{RUN}/data/tokenizer_L256_comm.json"))
EVN = {v: k for k, v in tokj["event_vocab"].items()}; CMN = {v: k for k, v in tokj["comm_vocab"].items()}
te = np.load(f"{RUN}/data/test_L256_comm.npz", allow_pickle=True); tok = te["tokens"]
ps = np.load(REV / "proc_scores.npz", allow_pickle=True); host, cnt, yp, ok = ps["host"], ps["cnt"], ps["yp"], ps["ok"]; dup = np.load(REV / "dup_mask.npy")
meta = np.load(REV / "events_meta.npz"); sid, lab, known, tw = meta["sid"], meta["lab"], meta["known"], meta["tw"]
ev_tok = tok[:, 1:, 0][tw]; cm_tok = tok[:, 1:, 7][tw]
H = {"217": "ip-10-100-1-217", "105": "ip-10-100-1-105", "4": "ip-10-100-1-4", "95": "ip-10-100-1-95"}
print("== E1. composition of EVIL EVENTS (what the event-level AUROC is made of)")
hs = np.array([n.split("|")[0] for n in ps["names"]])[sid]
ye = lab == 1
for k, h in H.items():
    m = (hs == h) & known; print(f"host {k}: events={int(m.sum()):8d} evil events={int((m&ye).sum()):7d} ({100*(m&ye).sum()/max(ye.sum(),1):.1f}% of all evil events)")
m = ye & known
evc = np.bincount(ev_tok[m], minlength=64); print("evil events by type:", {EVN.get(i, i): int(evc[i]) for i in np.argsort(-evc)[:5]}, " (share top1 = %.2f)" % (evc.max() / evc.sum()))
procs = np.bincount(sid[m], minlength=len(hs)); top = np.argsort(-procs)[:5]
print("top evil processes by #events:", [(ps["names"][i], int(procs[i])) for i in top], "-> top1 share %.2f, top5 share %.2f" % (procs[top[0]] / procs.sum(), procs[top].sum() / procs.sum()))
print("\n== E2. EVENT-level AUROC per host (v2 acat_dual / raw) vs pooled")
import numpy as np
P = {m_: np.load(REV / f"events_{m_}.npz") for m_ in ("v1", "v2")}
for nm, s in (("v1 raw", P["v1"]["raw"]), ("v1 acat", -np.log(P["v1"]["pd"])), ("v2 raw", P["v2"]["raw"]), ("v2 acat_dual", -np.log(P["v2"]["pd"]))):
    s = s[known]; out = {"pooled": auroc(s[::3], ye[known][::3] if False else (lab[known] == 1)[::3])}
    for k, h in H.items():
        mm = (hs == h)[known]; y = (lab[known] == 1)
        if y[mm].any() and (~y[mm]).any(): out[k] = auroc(s[mm][::2], y[mm][::2])
    print(f"{nm:14s}", {a: round(b, 3) for a, b in out.items()})
print("\n== E3. paired bootstrap v2 - v1 (same resampled processes), AUROC difference with 95% CI; per host, same scorer")
rng = np.random.default_rng(3)
def paired(k1, k2, h, B=2000):
    m = ok & (host == h) if h else ok
    pos = np.where(m & yp)[0]; neg = np.where(m & ~yp)[0]; d = []
    for _ in range(B):
        ps_ = rng.choice(pos, len(pos)); ns_ = rng.choice(neg, len(neg)); idx = np.concatenate([ps_, ns_]); y = np.r_[np.ones(len(ps_), bool), np.zeros(len(ns_), bool)]
        d.append(auroc(ps["%s" % k2][idx], y) - auroc(ps["%s" % k1][idx], y))
    return np.mean(d), np.percentile(d, [2.5, 97.5])
for (a, b) in (("v1_raw_max", "v2_raw_max"), ("v1_acat_dual_mean", "v2_acat_dual_mean"), ("v1_eproc", "v2_eproc")):
    for k, h in H.items():
        if k == "95": continue
        mu, ci = paired(a, b, h); print(f"{a}->{b:18s} host {k:>3s}: dAUROC={mu:+.3f} CI[{ci[0]:+.3f},{ci[1]:+.3f}] {'(excludes 0)' if ci[0]>0 or ci[1]<0 else '(includes 0)'}")
print("\n== E4. host 217 without exact-duplicate evil (118... -> what's left), within-host AUROC")
m = ok & (host == H["217"]) & ~(dup & yp)
print("evil left:", int((m & yp).sum()), "benign:", int((m & ~yp).sum()))
for k in ["v1_raw_max", "v1_eproc", "v2_raw_max", "v2_acat_dual_mean", "v2_eproc", "novelty_rate"]: print(f"   {k:20s} {auroc(ps[k][m], yp[m]):.3f}")
print("\n== E5. what distinguishes host-217 evil from host-217 benign descriptively")
for nm, mm in (("evil", ok & yp & (host == H["217"])), ("benign", ok & ~yp & (host == H["217"]))):
    print(nm, "n=", int(mm.sum()), "median len", np.median(cnt[mm]), "share UNK comm", end=" ")
    cc = np.bincount(sid[known] * 64 + cm_tok[known], minlength=len(hs) * 64).reshape(len(hs), 64); dom = cc.argmax(1)
    print(round(float((dom[mm] == 3).mean()), 2), "novelty_rate mean", round(float(ps["novelty_rate"][mm].mean()), 3), "| top comms:", {CMN.get(int(i), int(i)): int(c) for i, c in zip(*np.unique(dom[mm], return_counts=True)) if c > 3})
