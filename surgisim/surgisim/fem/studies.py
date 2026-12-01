"""Verification problems and the indentation study built on the FEM solver.

1. ``uniaxial_verification``: homogeneous uniaxial tension of a block with
   symmetry conditions vs an independent semi-analytical solution (lateral
   stretch found by root finding on the stress-free condition).
2. ``flat_punch``: quarter model of a rigid, bonded flat cylindrical punch
   indenting a block; at small depth compared with Sneddon's half-space
   solution F = 2 a E delta / (1 - nu^2) (the bonded correction is < 1 % for
   nu = 0.45, Mossakovskii).
3. ``indentation_apparent_modulus``: the modulus an experimenter would report
   from a linear (Sneddon) analysis of a deep indentation of a strain-
   stiffening (Demiray) tissue, as a function of depth and nonlinearity.
   This is the computational test of the hypothesis that strain stiffening
   plus indentation depth explains why indentation reports liver moduli
   ~2 orders of magnitude above elastography.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import brentq

from .hyperelastic import HexMesh, HyperelasticSolver, Material, graded


# --------------------------------------------------------------------------- #
def uniaxial_semi_analytic(mat: Material, stretch: float) -> float:
    """Nominal stress for homogeneous uniaxial tension (lateral faces free)."""

    def lateral_stress(s: float) -> float:
        F = torch.diag(torch.tensor([s, s, stretch], dtype=torch.float64)).requires_grad_(True)
        W = mat.energy_density(F)
        (P,) = torch.autograd.grad(W, F)
        return float(P[0, 0])

    s = brentq(lateral_stress, 0.3, 1.5, xtol=1e-14)
    F = torch.diag(torch.tensor([s, s, stretch], dtype=torch.float64)).requires_grad_(True)
    (P,) = torch.autograd.grad(mat.energy_density(F), F)
    return float(P[2, 2])


def uniaxial_verification(mat: Material, stretch: float = 1.3, n: int = 2) -> dict:
    L = 0.01
    xs = np.linspace(0, L, n + 1)
    mesh = HexMesh.structured(xs, xs, xs)
    X = mesh.nodes
    fixed, vals_end = [], []
    for i, x in enumerate(X):
        if x[0] < 1e-12:
            fixed.append(3 * i)
            vals_end.append(0.0)
        if x[1] < 1e-12:
            fixed.append(3 * i + 1)
            vals_end.append(0.0)
        if x[2] < 1e-12:
            fixed.append(3 * i + 2)
            vals_end.append(0.0)
        if abs(x[2] - L) < 1e-12:
            fixed.append(3 * i + 2)
            vals_end.append((stretch - 1.0) * L)
    fixed = np.asarray(fixed)
    vals_end = np.asarray(vals_end)
    solver = HyperelasticSolver(mesh, mat)
    u, stats = solver.solve(fixed, lambda lam: lam * vals_end, n_steps=6)
    r = solver.residual(u)
    top = [k for k, d in enumerate(fixed) if d % 3 == 2 and abs(X[d // 3][2] - L) < 1e-12]
    force = float(sum(r[fixed[k]] for k in top))
    fe = force / (L * L)
    ref = uniaxial_semi_analytic(mat, stretch)
    return {"stretch": stretch, "fe_nominal_stress_pa": fe, "reference_pa": ref, "rel_error": abs(fe - ref) / abs(ref),
            "newton_iterations": stats.newton_iterations}


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PunchSetup:
    radius: float = 2.5e-3
    domain_factor: float = 8.0  # half-width and depth of the block / punch radius
    n_in: int = 4  # elements across the punch radius
    n_out: int = 8  # graded elements from punch edge to the lateral boundary
    n_z: int = 12  # graded elements through the depth
    grading: float = 1.35


def punch_mesh(s: PunchSetup, capsule_thickness: float = 0.0, capsule_layers: int = 1) -> tuple[HexMesh, np.ndarray]:
    """Quarter-model mesh; optional surface layer (capsule) of given thickness.
    Returns the mesh and a per-element material index (1 = capsule)."""
    a, Lw = s.radius, s.domain_factor * s.radius
    inner = np.linspace(0.0, a, s.n_in + 1)
    outer = graded(a, Lw, s.n_out, s.grading)[1:]
    xy = np.concatenate([inner, outer])
    z = -graded(0.0, Lw, s.n_z, s.grading)[::-1]  # fine near the surface z = 0
    z = z - z.max()
    if capsule_thickness > 0:
        z = z - capsule_thickness  # parenchyma below, capsule on top up to z = 0
        cap = np.linspace(-capsule_thickness, 0.0, capsule_layers + 1)[1:]
        z = np.concatenate([z, cap])
    mesh = HexMesh.structured(xy, xy, z)
    zc = mesh.nodes[mesh.elems][:, :, 2].mean(axis=1)
    elem_mat = (zc > -capsule_thickness).astype(np.int64) if capsule_thickness > 0 else np.zeros(len(mesh.elems), np.int64)
    return mesh, elem_mat


def flat_punch(mat: Material, depth: float, setup: PunchSetup = PunchSetup(), n_steps: int = 8,
               capsule: Material | None = None, capsule_thickness: float = 0.0) -> list[dict]:
    """Force-depth curve of a bonded rigid flat punch (quarter model).

    With ``capsule`` a surface layer of that material and thickness covers the
    parenchyma (``mat``); apparent moduli are still normalised by ``mat``.
    """
    mesh, elem_mat = punch_mesh(setup, capsule_thickness if capsule is not None else 0.0)
    X = mesh.nodes
    a = setup.radius
    zmin = X[:, 2].min()
    fixed, unit = [], []
    punch_z_dofs = []
    for i, x in enumerate(X):
        on_sym_x = abs(x[0]) < 1e-12
        on_sym_y = abs(x[1]) < 1e-12
        bottom = abs(x[2] - zmin) < 1e-12
        top = abs(x[2]) < 1e-12
        r = np.hypot(x[0], x[1])
        in_punch = top and r <= a * (1 + 1e-9)
        if bottom:
            for d in range(3):
                fixed.append(3 * i + d)
                unit.append(0.0)
            continue
        if in_punch:
            fixed += [3 * i, 3 * i + 1, 3 * i + 2]
            unit += [0.0, 0.0, -1.0]
            punch_z_dofs.append(len(fixed) - 1)
            continue
        if on_sym_x:
            fixed.append(3 * i)
            unit.append(0.0)
        if on_sym_y:
            fixed.append(3 * i + 1)
            unit.append(0.0)
    fixed = np.asarray(fixed)
    unit = np.asarray(unit)
    solver = HyperelasticSolver(mesh, [mat, capsule] if capsule is not None else mat,
                                elem_material=elem_mat if capsule is not None else None)
    curve: list[dict] = []

    def record(lam, u, r):
        f_quarter = -float(sum(r[fixed[k]] for k in punch_z_dofs))
        F = 4.0 * f_quarter
        d = lam * depth
        nu = mat.nu0
        e_app = F * (1 - nu**2) / (2 * a * d)
        curve.append({"depth_m": d, "depth_over_radius": d / a, "force_n": F, "apparent_modulus_pa": e_app,
                      "apparent_over_E0": e_app / mat.E0})

    solver.solve(fixed, lambda lam: lam * depth * unit, n_steps=n_steps, on_step=record)
    return curve


def sneddon_force(E: float, nu: float, radius: float, depth: float) -> float:
    return 2.0 * radius * E * depth / (1.0 - nu**2)


def indentation_apparent_modulus(E0: float, nu: float, bs: list[float], max_depth_over_a: float = 0.6,
                                 setup: PunchSetup = PunchSetup(), n_steps: int = 12) -> list[dict]:
    rows = []
    for b in bs:
        mat = Material.from_E_nu(E0, nu, b=b)
        curve = flat_punch(mat, max_depth_over_a * setup.radius, setup, n_steps=n_steps)
        for c in curve:
            c["b"] = b
        rows += curve
    return rows
