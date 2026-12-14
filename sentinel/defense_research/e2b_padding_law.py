"""E2b: padding law. Per-entity indicator e-process (Ville threshold, no calibration) with
theta matched to the attacker's per-action rarity. Claim tested: the attacker must insert about
1/theta perfect-mimicry actions per necessary action to suppress detection, so the dilution cost
grows with the size of the entity's benign history (theta ~ 1/(n_cal+1))."""
import numpy as np, json, sys
rng = np.random.default_rng(2)
ALPHA, K, NA = 0.01, 14, 300
LAMS = np.array([2.0 ** -k for k in range(0, 14)]) * 0.999
res = {}
for theta in (1e-2, 1e-3):
    res[theta] = {}
    for ratio in (0.1, 0.3, 1.0, 3.0):
        m = int(ratio / theta)
        hits_pad = rng.binomial(1, theta, size=(NA, K, m)) if m else np.zeros((NA, K, 0))
        det = 0
        for a in range(NA):
            seq = np.concatenate([np.concatenate([hits_pad[a, k], [1.0]]) for k in range(K)])
            inc = np.log1p(LAMS[None, :] * (seq[:, None] / theta - 1.0))
            logM = np.cumsum(inc, axis=0)
            mx = logM.max(axis=1, keepdims=True)
            mix = mx[:, 0] + np.log(np.exp(logM - mx).mean(axis=1))
            det += mix.max() >= np.log(1 / ALPHA)
        res[theta][f"m={m} (={ratio}/theta)"] = det / NA
json.dump({str(k): v for k, v in res.items()}, open(sys.argv[1], "w"), indent=1)
print(json.dumps({str(k): v for k, v in res.items()}, indent=1))
