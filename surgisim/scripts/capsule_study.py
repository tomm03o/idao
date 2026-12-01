#!/usr/bin/env python3
"""Hypothesis test: does Glisson's capsule explain the indentation/elastography gap?

Parenchyma: Demiray, E0 = 3.5 kPa (quasi-static, from elastography), b = 5.
Capsule: neo-Hookean surface layer, thickness 70 um (healthy) or 232 um
(cirrhotic) as measured by Llewellyn et al. 2023 (doi:10.1016/j.jhepr.2023.100760);
capsule modulus unknown -> swept over 1-30 MPa (collagenous membranes).
Output: apparent (Sneddon) modulus normalised by the parenchyma E0, i.e. the
factor an indentation experiment would over-report.  Mesh caveat: the thin
layer uses fully integrated hexahedra with in-plane aspect ratio up to ~9,
which over-stiffens its bending; the factors are therefore upper bounds.
"""
import argparse
import json
import time
from pathlib import Path

from surgisim.fem.hyperelastic import Material
from surgisim.fem.studies import PunchSetup, flat_punch

ap = argparse.ArgumentParser()
ap.add_argument("--E0", type=float, default=3.5e3)
ap.add_argument("--b", type=float, default=5.0)
ap.add_argument("--capsule-E", default="1e6,1e7,3e7")
ap.add_argument("--thickness", default="70e-6,232e-6")
ap.add_argument("--depths", default="0.05,0.3")  # depth / punch radius
ap.add_argument("--out", default="results/fem/capsule_study.json")
a = ap.parse_args()

setup = PunchSetup()
paren = Material.from_E_nu(a.E0, 0.45, b=a.b)
rows = []
base = {}
for d in (float(x) for x in a.depths.split(",")):
    c = flat_punch(paren, d * setup.radius, setup, n_steps=max(1, int(d / 0.05)))[-1]
    base[d] = c["apparent_modulus_pa"]
for t in (float(x) for x in a.thickness.split(",")):
    for Ec in (float(x) for x in a.capsule_E.split(",")):
        cap = Material.from_E_nu(Ec, 0.45)
        for d in (float(x) for x in a.depths.split(",")):
            t0 = time.time()
            try:
                c = flat_punch(paren, d * setup.radius, setup, n_steps=max(2, int(d / 0.05)), capsule=cap, capsule_thickness=t)[-1]
                row = {"capsule_thickness_m": t, "capsule_E_pa": Ec, "depth_over_a": d,
                       "apparent_over_E0": c["apparent_modulus_pa"] / a.E0,
                       "apparent_over_no_capsule_same_mesh": c["apparent_modulus_pa"] / base[d], "status": "ok"}
            except RuntimeError as e:
                row = {"capsule_thickness_m": t, "capsule_E_pa": Ec, "depth_over_a": d, "status": f"failed: {e}"}
            row["wall_s"] = round(time.time() - t0, 1)
            rows.append(row)
            print(json.dumps(row), flush=True)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({"E0": a.E0, "b": a.b, "no_capsule_apparent_pa": base, "rows": rows}, indent=1))
