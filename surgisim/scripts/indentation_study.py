#!/usr/bin/env python3
"""Can strain stiffening + indentation depth explain the liver modulus gap?

Runs the bonded flat-punch FEM (quarter model) on Demiray tissue anchored at
a small-strain modulus E0, for a range of nonlinearity exponents b, and
reports the apparent modulus a linear (Sneddon) analysis would infer at each
depth, normalised by the same mesh's small-depth value (cancels the
discretisation bias measured in the verification).
"""
import argparse
import json
import time
from pathlib import Path

from surgisim.fem.hyperelastic import Material
from surgisim.fem.studies import PunchSetup, flat_punch, uniaxial_semi_analytic

ap = argparse.ArgumentParser()
ap.add_argument("--E0", type=float, default=3.5e3)
ap.add_argument("--nu", type=float, default=0.45)
ap.add_argument("--bs", default="0,2,5,10,20")
ap.add_argument("--max-depth-over-a", type=float, default=0.8)
ap.add_argument("--steps", type=int, default=16)
ap.add_argument("--out", default="results/fem/indentation_study.json")
a = ap.parse_args()

setup = PunchSetup()
rows = []
for b in [float(x) for x in a.bs.split(",")]:
    mat = Material.from_E_nu(a.E0, a.nu, b=b)
    t0 = time.time()
    ref = flat_punch(mat, 0.01 * setup.radius, setup, n_steps=1)[-1]["apparent_modulus_pa"]
    try:
        curve = flat_punch(mat, a.max_depth_over_a * setup.radius, setup, n_steps=a.steps)
        status = "ok"
    except RuntimeError as e:  # keep the converged part of the curve
        curve, status = [], f"failed: {e}"
    # uniaxial secant modulus at 25 % strain for the same material (link to the validation check)
    sec25 = (uniaxial_semi_analytic(mat, 1.25)) / 0.25
    for c in curve:
        c.update({"b": b, "apparent_over_small_depth_same_mesh": c["apparent_modulus_pa"] / ref})
    rows.append({"b": b, "status": status, "small_depth_apparent_pa": ref, "uniaxial_secant25_over_E0": sec25 / mat.E0,
                 "curve": curve, "wall_s": time.time() - t0})
    last = curve[-1] if curve else {}
    print(json.dumps({"b": b, "status": status, "max_depth_over_a": last.get("depth_over_radius"),
                      "E_app_ratio_at_max_depth": last.get("apparent_over_small_depth_same_mesh"),
                      "uniaxial_secant25_over_E0": round(sec25 / mat.E0, 2), "wall_s": round(time.time() - t0)}), flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({"E0": a.E0, "nu": a.nu, "setup": setup.__dict__, "results": rows}, indent=1))
