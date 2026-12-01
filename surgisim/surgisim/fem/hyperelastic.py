"""Nonlinear finite elements for soft tissue (total Lagrangian, quasi-static).

Formulation
-----------
Energy minimisation  Pi(u) = sum_e sum_g W(F) |J0| w_g  -  f_ext . u
on 8-node trilinear hexahedra with 2x2x2 Gauss quadrature.  Element
residuals and tangents are obtained by automatic differentiation of the
element energy (torch.func: grad / hessian, vectorised over elements), so
any hyperelastic strain-energy function can be used without hand-deriving
consistent tangents.  Newton-Raphson with backtracking line search on the
energy, displacement-controlled load stepping, Dirichlet conditions by
elimination, sparse direct solve (SuperLU).

Materials (decoupled, compressible)
    neo-Hookean:  W = mu/2 (I1bar - 3)                    + U(J)
    Demiray/Fung: W = mu/(2 b) (exp(b (I1bar - 3)) - 1)  + U(J)
    U(J) = kappa/2 * ((J^2 - 1)/2 - ln J)
with mu the small-strain shear modulus and kappa the bulk modulus, so
E0 = 9 kappa mu / (3 kappa + mu) at small strain.  The Demiray form is the
isotropic exponential law used for liver in elastography inverse problems.

Limitations (stated, tested): full integration of trilinear hexahedra shows
volumetric locking as nu -> 0.5, so nu <= 0.45 is used; no contact
algorithm (punches are modelled as prescribed-displacement regions).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from torch.func import grad, hessian, vmap

_DT = torch.float64  # all FEM tensors are float64; no global torch default is changed

# hex8 reference nodes (natural coordinates)
_HEX_NODES = np.array(
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float
)
_GP = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], dtype=float) / np.sqrt(3.0)


def _shape_derivatives(xi: np.ndarray) -> np.ndarray:
    """dN_a/dxi_j at natural point xi, shape (8, 3)."""
    d = np.zeros((8, 3))
    for a, (p, q, r) in enumerate(_HEX_NODES):
        d[a, 0] = 0.125 * p * (1 + q * xi[1]) * (1 + r * xi[2])
        d[a, 1] = 0.125 * q * (1 + p * xi[0]) * (1 + r * xi[2])
        d[a, 2] = 0.125 * r * (1 + p * xi[0]) * (1 + q * xi[1])
    return d


_DN_DXI = np.stack([_shape_derivatives(g) for g in _GP])  # (8 gp, 8 nodes, 3)


# --------------------------------------------------------------------------- #
# Mesh
# --------------------------------------------------------------------------- #


@dataclass
class HexMesh:
    nodes: np.ndarray  # (N, 3)
    elems: np.ndarray  # (E, 8)
    shape: tuple[int, int, int]  # nodes per axis

    @classmethod
    def structured(cls, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> "HexMesh":
        nx, ny, nz = len(xs), len(ys), len(zs)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        nodes = np.stack([X.ravel(order="F"), Y.ravel(order="F"), Z.ravel(order="F")], axis=1)
        nid = lambda i, j, k: i + nx * (j + ny * k)  # noqa: E731
        elems = []
        for k in range(nz - 1):
            for j in range(ny - 1):
                for i in range(nx - 1):
                    elems.append(
                        [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                         nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                    )
        return cls(nodes=nodes, elems=np.asarray(elems, dtype=np.int64), shape=(nx, ny, nz))

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)


def graded(start: float, stop: float, n: int, ratio: float) -> np.ndarray:
    """n+1 coordinates from start to stop, successive sizes growing by ``ratio``."""
    if n < 1:
        raise ValueError("need at least one element")
    if abs(ratio - 1.0) < 1e-12:
        return np.linspace(start, stop, n + 1)
    h = (ratio - 1.0) / (ratio**n - 1.0)
    sizes = h * ratio ** np.arange(n)
    return start + (stop - start) * np.concatenate([[0.0], np.cumsum(sizes)])


# --------------------------------------------------------------------------- #
# Materials
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Material:
    mu: float  # small-strain shear modulus [Pa]
    kappa: float  # bulk modulus [Pa]
    b: float = 0.0  # Demiray exponent (0 = neo-Hookean)

    @classmethod
    def from_E_nu(cls, E: float, nu: float, b: float = 0.0) -> "Material":
        if not -1.0 < nu < 0.5:
            raise ValueError("nu must be in (-1, 0.5)")
        return cls(mu=E / (2 * (1 + nu)), kappa=E / (3 * (1 - 2 * nu)), b=b)

    @property
    def E0(self) -> float:
        return 9 * self.kappa * self.mu / (3 * self.kappa + self.mu)

    @property
    def nu0(self) -> float:
        return (3 * self.kappa - 2 * self.mu) / (2 * (3 * self.kappa + self.mu))

    def energy_density(self, F: torch.Tensor) -> torch.Tensor:
        return demiray_energy(F, torch.tensor(self.mu, dtype=_DT), torch.tensor(self.kappa, dtype=_DT),
                              torch.tensor(self.b, dtype=_DT))


def demiray_energy(F: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Decoupled Demiray energy; b = 0 gives neo-Hookean (handled without
    dividing by zero so it is safe under vmap/autograd)."""
    J = torch.linalg.det(F)
    C = F.transpose(-1, -2) @ F
    I1bar = J ** (-2.0 / 3.0) * torch.diagonal(C, dim1=-2, dim2=-1).sum(-1)
    x = I1bar - 3.0
    small = b < 1e-8
    b_safe = torch.where(small, torch.ones_like(b), b)
    iso = torch.where(small, 0.5 * mu * x, mu / (2 * b_safe) * torch.expm1(b_safe * x))
    vol = 0.5 * kappa * (0.5 * (J**2 - 1.0) - torch.log(J))
    return iso + vol


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #


@dataclass
class SolveStats:
    load_steps: int = 0
    newton_iterations: list[int] = field(default_factory=list)
    final_residual: float = 0.0


class HyperelasticSolver:
    def __init__(self, mesh: HexMesh, material: Material | list[Material], elem_material: np.ndarray | None = None) -> None:
        """``material`` may be a list with ``elem_material`` giving each
        element's index into it (layered / heterogeneous tissue)."""
        self.mesh = mesh
        mats = material if isinstance(material, list) else [material]
        idx = np.zeros(len(mesh.elems), dtype=np.int64) if elem_material is None else np.asarray(elem_material)
        if idx.shape != (len(mesh.elems),) or idx.min() < 0 or idx.max() >= len(mats):
            raise ValueError("elem_material must index the material list for every element")
        self.mat = mats[0]
        self.materials = mats
        self._mu = torch.as_tensor(np.array([mats[i].mu for i in idx]), dtype=_DT)
        self._kappa = torch.as_tensor(np.array([mats[i].kappa for i in idx]), dtype=_DT)
        self._b = torch.as_tensor(np.array([mats[i].b for i in idx]), dtype=_DT)
        Xe = mesh.nodes[mesh.elems]  # (E, 8, 3)
        J0 = np.einsum("gaj,eai->egij", _DN_DXI, Xe)  # dX_i/dxi_j  (E, G, 3, 3)
        detJ0 = np.linalg.det(J0)
        if np.any(detJ0 <= 0):
            raise ValueError("mesh has inverted elements")
        invJ0 = np.linalg.inv(J0)
        dNdX = np.einsum("gaj,egji->egai", _DN_DXI, invJ0)  # (E, G, 8, 3)
        self.dNdX = torch.as_tensor(dNdX)
        self.wdet = torch.as_tensor(detJ0)  # Gauss weights are 1 for 2-point rule
        self.ndof = 3 * mesh.n_nodes
        edofs = (mesh.elems[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(len(mesh.elems), 24)
        self.edofs = edofs
        self._rows = np.repeat(edofs, 24, axis=1).ravel()
        self._cols = np.tile(edofs, (1, 24)).ravel()
        def elem_energy(ue, dNdX_e, w_e, mu, kappa, b):
            u = ue.reshape(8, 3)
            F = torch.eye(3, dtype=_DT) + torch.einsum("ai,gaj->gij", u, dNdX_e)
            return (demiray_energy(F, mu, kappa, b) * w_e).sum()

        self._energy = vmap(elem_energy)
        self._grad = vmap(grad(elem_energy))
        self._hess = vmap(hessian(elem_energy))

    # ------------------------------------------------------------------ #
    def _ue(self, u: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(u[self.edofs])

    def energy(self, u: np.ndarray) -> float:
        e = self._energy(self._ue(u), self.dNdX, self.wdet, self._mu, self._kappa, self._b)
        val = float(e.sum())
        return val if np.isfinite(val) else np.inf

    def residual(self, u: np.ndarray) -> np.ndarray:
        g = self._grad(self._ue(u), self.dNdX, self.wdet, self._mu, self._kappa, self._b).numpy()
        r = np.zeros(self.ndof)
        np.add.at(r, self.edofs.ravel(), g.ravel())
        return r

    def tangent(self, u: np.ndarray) -> sp.csr_matrix:
        H = self._hess(self._ue(u), self.dNdX, self.wdet, self._mu, self._kappa, self._b).numpy()
        K = sp.coo_matrix((H.ravel(), (self._rows, self._cols)), shape=(self.ndof, self.ndof)).tocsr()
        K.sum_duplicates()
        return K

    def min_jacobian(self, u: np.ndarray) -> float:
        ue = self._ue(u).reshape(-1, 8, 3)
        F = torch.eye(3, dtype=_DT) + torch.einsum("eai,egaj->egij", ue, self.dNdX)
        return float(torch.linalg.det(F).min())

    # ------------------------------------------------------------------ #
    def solve(
        self,
        fixed_dofs: np.ndarray,
        prescribed: Callable[[float], np.ndarray],
        n_steps: int = 10,
        tol: float = 1e-8,
        max_newton: int = 25,
        u0: np.ndarray | None = None,
        on_step: Callable[[float, np.ndarray, np.ndarray], None] | None = None,
    ) -> tuple[np.ndarray, SolveStats]:
        """Displacement-controlled load stepping.

        ``prescribed(lam)`` returns the values of ``fixed_dofs`` at load
        factor lam in (0, 1].  ``on_step(lam, u, reaction)`` is called after
        each converged step with the full internal-force vector (reactions at
        the fixed dofs).
        """
        fixed_dofs = np.asarray(fixed_dofs, dtype=np.int64)
        free = np.setdiff1d(np.arange(self.ndof), fixed_dofs)
        u = np.zeros(self.ndof) if u0 is None else u0.copy()
        stats = SolveStats()
        for step in range(1, n_steps + 1):
            lam = step / n_steps
            u_prev = u.copy()
            target = prescribed(lam)
            # predictor: move prescribed dofs and solve the linear problem for the free ones
            K = self.tangent(u)
            du_p = target - u[fixed_dofs]
            Kfp = K[free][:, fixed_dofs]
            Kff = K[free][:, free]
            rhs = -self.residual(u)[free] - Kfp @ du_p
            du_f = spla.spsolve(Kff.tocsc(), rhs)
            u_try = u.copy()
            u_try[fixed_dofs] = target
            u_try[free] += du_f
            if not np.isfinite(self.energy(u_try)) or self.min_jacobian(u_try) <= 0:
                u_try = u.copy()
                u_try[fixed_dofs] = target  # fall back to a pure prescribed move
                if self.min_jacobian(u_try) <= 0:
                    raise RuntimeError(f"load step {step}: element inversion; use more steps")
            u = u_try
            r0 = None
            for it in range(1, max_newton + 1):
                r = self.residual(u)
                rf = r[free]
                nr = float(np.linalg.norm(rf))
                if r0 is None:
                    r0 = max(nr, 1e-30)
                scale = max(1.0, float(np.linalg.norm(r[fixed_dofs])))
                if nr <= tol * scale:
                    break
                K = self.tangent(u)
                du = spla.spsolve(K[free][:, free].tocsc(), -rf)
                # backtracking on the energy (keeps det F > 0)
                e0 = self.energy(u)
                alpha = 1.0
                while alpha > 1e-4:
                    cand = u.copy()
                    cand[free] += alpha * du
                    e1 = self.energy(cand)
                    if np.isfinite(e1) and e1 <= e0 + 1e-4 * alpha * float(rf @ du):
                        break
                    alpha *= 0.5
                u = cand
            else:
                raise RuntimeError(f"Newton did not converge at load step {step} (|R|={nr:.3e})")
            stats.newton_iterations.append(it)
            stats.final_residual = nr
            if on_step is not None:
                on_step(lam, u, self.residual(u))
            del u_prev
        stats.load_steps = n_steps
        return u, stats
