#!/usr/bin/env python3
"""Bench-experiment design via Bayesian calibration on the FEM surrogate.

Synthetic experiments (truth E0 = 4 kPa, b = 8, 5 % multiplicative noise,
12 load points) indented to different maximum depths.  For each design the
posterior of (E0, b) is sampled; the 90 % interval widths tell how deep the
rig must indent to identify the nonlinearity.
"""
import json
from pathlib import Path

import numpy as np

from surgisim.uq.calibration import IndentationSurrogate, calibrate

study = json.loads(Path("results/fem/indentation_study.json").read_text())
sur = IndentationSurrogate.from_study(study)
a = sur.radius
truth = (4000.0, 8.0)
rows = []
for dmax in (0.1, 0.2, 0.4, 0.8):
    widths = []
    for rep in range(4):
        rng = np.random.default_rng(100 + rep)
        depth = np.linspace(dmax / 12, dmax, 12) * a
        obs = sur.force(depth, *truth) * np.exp(0.05 * rng.standard_normal(depth.size))
        res = calibrate(sur, depth, obs, E_prior=5e3, n_samples=12000, burn=3000, rng=np.random.default_rng(rep))
        s = res.summary()
        widths.append({"E0_rel_width90": (s["E0_pa"]["q95"] - s["E0_pa"]["q05"]) / truth[0],
                       "b_width90": s["b"]["q95"] - s["b"]["q05"],
                       "b_covered": s["b"]["q05"] <= truth[1] <= s["b"]["q95"],
                       "E0_covered": s["E0_pa"]["q05"] <= truth[0] <= s["E0_pa"]["q95"],
                       "corr_E0_b": s["corr_E0_b"]})
    row = {"max_depth_over_a": dmax, **{k: float(np.mean([w[k] for w in widths])) for k in widths[0]}}
    rows.append(row)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
Path("results/fem/calibration_design.json").write_text(json.dumps({"truth": truth, "noise": 0.05, "rows": rows}, indent=1))
