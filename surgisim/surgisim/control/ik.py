"""Damped-least-squares inverse kinematics for the SO-ARM100 grasp site.

Task: 3-D position of ``grasp_site`` plus a pointing constraint on the jaw
approach axis (the Fixed_Jaw frame's -y axis), which is what a laparoscopic
style top-down approach needs.  The arm has 5 joints, so position (3) +
pointing (2) is fully determined; roll about the approach axis is left to the
null space and regularised toward the current posture.

IK is solved on a scratch ``MjData`` so the physics state is never touched.
Only the arm joints are moved; flex and organ-base coordinates are copied in
so collisions/kinematics of everything else are consistent.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..sim.scene import SceneIndex


@dataclass
class IKResult:
    q: np.ndarray
    position_error: float
    pointing_error_rad: float
    iterations: int


class CartesianIK:
    def __init__(
        self,
        model: mujoco.MjModel,
        index: SceneIndex,
        damping: float = 0.02,
        pointing_weight: float = 0.15,
        max_iters: int = 12,
        tol: float = 5e-4,
        max_step: float = 0.15,
    ) -> None:
        self.m = model
        self.idx = index
        self.scratch = mujoco.MjData(model)
        self.damping = damping
        self.pointing_weight = pointing_weight
        self.max_iters = max_iters
        self.tol = tol
        self.max_step = max_step
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        jr = model.jnt_range[[self._jnt(i) for i in range(len(index.arm_qpos))]]
        self.q_low = jr[:, 0]
        self.q_high = jr[:, 1]

    def _jnt(self, k: int) -> int:
        adr = self.idx.arm_qpos[k]
        return int(np.where(self.m.jnt_qposadr == adr)[0][0])

    def approach_axis(self, data: mujoco.MjData) -> np.ndarray:
        R = data.xmat[self.idx.jaw_body].reshape(3, 3)
        return -R[:, 1]

    def solve(
        self,
        data: mujoco.MjData,
        target_pos: np.ndarray,
        target_axis: np.ndarray = np.array([0.0, 0.0, -1.0]),
        q_init: np.ndarray | None = None,
    ) -> IKResult:
        s = self.scratch
        s.qpos[:] = data.qpos
        qa = self.idx.arm_qpos
        if q_init is not None:
            s.qpos[qa] = q_init
        target_axis = np.asarray(target_axis, dtype=float)
        target_axis = target_axis / np.linalg.norm(target_axis)
        dofs = self.idx.arm_dof
        err_p = np.inf
        err_o = np.inf
        it = 0
        for it in range(1, self.max_iters + 1):
            mujoco.mj_kinematics(self.m, s)
            mujoco.mj_comPos(self.m, s)
            p = s.site_xpos[self.idx.grasp_site]
            a = self.approach_axis(s)
            e_p = target_pos - p
            e_o = np.cross(a, target_axis)  # rotation that brings a onto target_axis
            err_p = float(np.linalg.norm(e_p))
            err_o = float(np.arcsin(np.clip(np.linalg.norm(e_o), 0.0, 1.0)))
            if np.dot(a, target_axis) < 0:
                err_o = np.pi - err_o
            if err_p < self.tol and err_o < 0.02:
                break
            mujoco.mj_jacSite(self.m, s, self._jacp, self._jacr, self.idx.grasp_site)
            Jp = self._jacp[:, dofs]
            Jr = self._jacr[:, dofs]
            J = np.vstack([Jp, self.pointing_weight * Jr])
            e = np.concatenate([e_p, self.pointing_weight * e_o])
            JJt = J @ J.T + (self.damping**2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            n = np.linalg.norm(dq)
            if n > self.max_step:
                dq *= self.max_step / n
            s.qpos[qa] = np.clip(s.qpos[qa] + dq, self.q_low, self.q_high)
        return IKResult(q=s.qpos[qa].copy(), position_error=err_p, pointing_error_rad=err_o, iterations=it)
