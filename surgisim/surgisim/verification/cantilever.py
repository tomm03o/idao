"""Verification of MuJoCo 2-D flex bending against plate/beam theory.

Benchmark: a clamped plate strip (cantilever) of free length L, width W,
thickness t, density rho, bending under its own weight.

Reference: the *elastica* with distributed self-weight (geometrically exact,
valid for large rotations, small strains):

    D_w * theta''(s) = -w (L - s) cos(theta(s)),   theta(0) = 0,  theta'(L) = 0
    deflection(L) = integral_0^L sin(theta) ds

with w = rho g t W (weight per unit length) and D_w = W E t^3 / (12 (1 - nu^2))
(plate bending stiffness, cylindrical bending of a wide strip).  For small
deflection this reduces to w L^4 / (8 D_w).

MuJoCo side: a flexcomp grid with the two rows at the root pinned (a single
pinned row is a hinge, not a clamp), released from flat and integrated with
damping to static equilibrium.

The study reports the deflection ratio MuJoCo / elastica as a function of
grid spacing (convergence) and stiffness (large- vs small-deflection regime).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.integrate import solve_bvp

G = 9.81


def elastica_tip_deflection(E: float, t: float, L: float, rho: float = 1050.0, nu: float = 0.4) -> float:
    """Tip deflection (m) of a self-weighted clamped strip, geometrically exact."""
    D = E * t**3 / (12.0 * (1.0 - nu**2))  # per unit width
    w = rho * G * t  # per unit width and length
    lam = w / D

    def f(s, y):
        theta, kappa = y
        return np.vstack([kappa, -lam * (L - s) * np.cos(theta)])

    def bc(ya, yb):
        return np.array([ya[0], yb[1]])

    s = np.linspace(0.0, L, 200)
    # small-deflection solution as initial guess
    th0 = lam / 6.0 * (L**3 - (L - s) ** 3)
    k0 = lam / 2.0 * (L - s) ** 2
    th0 = np.clip(th0, 0, np.pi / 2 * 0.99)
    sol = solve_bvp(f, bc, s, np.vstack([th0, k0]), tol=1e-8, max_nodes=100000)
    if not sol.success:
        raise RuntimeError(f"elastica BVP did not converge: {sol.message}")
    ss = np.linspace(0, L, 4001)
    theta = sol.sol(ss)[0]
    return float(np.trapezoid(np.sin(theta), ss))


def small_deflection_tip(E: float, t: float, L: float, rho: float = 1050.0, nu: float = 0.4) -> float:
    D = E * t**3 / (12.0 * (1.0 - nu**2))
    return rho * G * t * L**4 / (8.0 * D)


@dataclass(frozen=True)
class FlexCantileverResult:
    spacing: float
    tip_deflection: float
    residual_speed: float


def mujoco_flex_tip_deflection(
    E: float,
    t: float,
    L: float = 0.07,
    W: float = 0.06,
    spacing: float = 0.01,
    rho: float = 1050.0,
    nu: float = 0.4,
    settle_s: float = 8.0,
    dt: float = 0.001,
    damping: float = 0.05,
) -> FlexCantileverResult:
    ny_free = int(round(L / spacing))
    ny = ny_free + 2  # two clamped rows
    nx = int(round(W / spacing)) + 1
    total_len = (ny - 1) * spacing
    mass = rho * (nx - 1) * spacing * total_len * t
    pins = " ".join(str(ix * ny + iy) for ix in range(nx) for iy in (ny - 1, ny - 2))
    xml = f"""<mujoco><option timestep="{dt}" integrator="discrete" gravity="0 0 -{G}"/><worldbody>
    <body name="root" pos="0 0 1"><flexcomp name="f" type="grid" count="{nx} {ny} 1" spacing="{spacing} {spacing} {spacing}" dim="2"
      radius="{spacing / 20}" mass="{mass}">
      <elasticity young="{E}" poisson="{nu}" damping="{damping}" thickness="{t}" elastic2d="both"/>
      <contact contype="0" conaffinity="0"/><pin id="{pins}"/></flexcomp></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(int(settle_s / dt)):
        mujoco.mj_step(m, d)
    v = d.flexvert_xpos.reshape(nx, ny, 3)
    # free edge is iy = 0; clamp line is iy = ny-2
    tip = float(np.mean(v[:, ny - 2, 2] - v[:, 0, 2]))
    # note: the lumped-mass grid puts half-cell masses on the free edge, as a beam FE would
    return FlexCantileverResult(spacing, tip, float(np.abs(d.qvel).max()))


def convergence_study(E: float, t: float, spacings=(0.01, 0.007, 0.005, 0.0035), L: float = 0.07) -> list[dict]:
    ref = elastica_tip_deflection(E, t, L)
    rows = []
    for h in spacings:
        r = mujoco_flex_tip_deflection(E, t, L=L, spacing=h)
        rows.append(
            {
                "E_pa": E,
                "thickness_m": t,
                "spacing_m": h,
                "mujoco_tip_m": r.tip_deflection,
                "elastica_tip_m": ref,
                "small_deflection_tip_m": small_deflection_tip(E, t, L),
                "ratio_mujoco_over_elastica": r.tip_deflection / ref,
                "residual_speed_m_s": r.residual_speed,
            }
        )
    return rows


if __name__ == "__main__":
    import json
    from pathlib import Path

    rows = []
    for E, t in ((1e6, 0.008), (2e5, 0.004), (6e4, 0.008)):
        rows += convergence_study(E, t)
    out = Path("results/verification/flex_cantilever.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"E={r['E_pa']:.0f} t={r['thickness_m']} h={r['spacing_m']}: ratio {r['ratio_mujoco_over_elastica']:.3f}")
