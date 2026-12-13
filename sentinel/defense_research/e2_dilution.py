"""E2: can a patient attacker dilute sequential evidence? Matched false-alarm budget.

Null: each action of a benign entity has a valid p-value ~ U(0,1) (conformal, per event type).
Attack: K necessary actions (K=14 = smallest goal footprint measured in E1 among verified
exfiltrations), each with p ~ LogUniform(1e-4, 1e-2) (a never-seen tuple against a calibration
set of 100..10,000), separated by m padding actions that are perfect benign mimicry (p ~ U(0,1)).
All detectors get the same budget: P(any alarm during a benign entity lifetime of L actions) <= alpha.

Detectors
  thr     single action p < alpha/L (Bonferroni)
  win     sliding window of w actions, Fisher sum -2 sum log p, threshold calibrated by Monte Carlo
  cusum   CUSUM on log e, e = Vovk-Wang mixture calibrator of p, threshold calibrated by Monte Carlo
  eproc   per-entity anytime-valid e-process: uniform mixture over lambda in a grid of products
          prod_t (1 + lambda (1{p_t <= theta}/theta - 1)); alarm when mixture >= 1/alpha (Ville).
          No calibration needed: validity is a theorem, checked empirically here.
"""
import numpy as np, json, sys

rng = np.random.default_rng(1)
L, ALPHA, K, W, THETA = 20000, 0.01, 14, 200, 0.01
LAMS = np.array([2.0 ** -k for k in range(0, 12)]) * 0.999
N_CAL = 1000
PADS = [0, 10, 100, 1000, 3000, 10000]

def calib(p):
    lp = np.log(p)
    return (1 - p + p * lp) / (p * lp ** 2)

def stats_stream(p):
    """Return per-step statistics for each detector on a (n, T) array of p-values."""
    n, T = p.shape
    lp = -2 * np.log(p)
    cs = np.cumsum(lp, axis=1)
    win = cs.copy()
    win[:, W:] = cs[:, W:] - cs[:, :-W]
    le = np.log(calib(p))
    cus = np.zeros_like(le)
    acc = np.zeros(n)
    for t in range(T):
        acc = np.maximum(0.0, acc + le[:, t])
        cus[:, t] = acc
    hit = (p <= THETA).astype(np.float64)
    inc = np.log1p(LAMS[None, None, :] * (hit[:, :, None] / THETA - 1.0))
    logM = np.cumsum(inc, axis=1)
    mx = logM.max(axis=2, keepdims=True)
    mix = (mx[..., 0] + np.log(np.exp(logM - mx).mean(axis=2)))
    return p, win, cus, mix

def run_max(p, chunk):
    out = {k: [] for k in ("thr", "win", "cusum", "eproc")}
    for s in range(0, p.shape[0], chunk):
        pp, win, cus, mix = stats_stream(p[s:s + chunk])
        out["thr"].append(-np.log(pp.min(axis=1)))
        out["win"].append(win.max(axis=1))
        out["cusum"].append(cus.max(axis=1))
        out["eproc"].append(mix.max(axis=1))
    return {k: np.concatenate(v) for k, v in out.items()}

# 1) calibrate on benign lifetimes
NB = 1000
nul = run_max(rng.uniform(size=(NB, L)), 25)
thr = {"thr": -np.log(ALPHA / L),
       "win": np.quantile(nul["win"], 1 - ALPHA),
       "cusum": np.quantile(nul["cusum"], 1 - ALPHA),
       "eproc": np.log(1 / ALPHA)}
fa = {k: float((nul[k] >= thr[k]).mean()) for k in thr}

# 2) attacks
NA = 400
res = {}
for m in PADS:
    T = K * (m + 1)
    p = rng.uniform(size=(NA, T))
    idx = np.arange(K) * (m + 1) + m
    p[:, idx] = 10 ** rng.uniform(-4, -2, size=(NA, K))
    mx = run_max(p, max(1, 200000 // T))
    res[m] = {k: float((mx[k] >= thr[k]).mean()) for k in thr}

out = {"setup": dict(L=L, alpha=ALPHA, K=K, window=W, theta=THETA, n_benign=NB, n_attack=NA),
       "false_alarm_rate_on_benign_lifetimes": fa, "detection_by_padding_per_action": res}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
