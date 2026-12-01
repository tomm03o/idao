"""Parameterised surgical skills executed through the environment.

Every skill produces *actions* (the same 4-D action an RL policy produces),
so whatever runs a skill - a scripted controller, a learned policy, or a plan
written by the LLM planner - passes through the safety supervisor.  Skills
only use what a real system can sense (tracked keypoints, tension, flags).

Skills return a :class:`SkillResult` with a status the planner can reason on:
``success``, ``failed`` (with a reason), ``interrupted`` (an event the
planner must react to: slip, tear, injury, occlusion, motion event).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import numpy as np

from ..envs.retraction import MAX_GRIP_N, TissueRetractionEnv

Status = Literal["success", "failed", "interrupted"]

# Conservative prior on the jaw friction coefficient (lower bound of the
# population prior in parameters.yaml): used to choose a grip that holds.
MU_LOWER_BOUND = 0.25


def force_to_action(force_n: float) -> float:
    """Inverse of the environment's jaw mapping (closed, force F)."""
    return float(np.clip(-0.5 + 1.5 * force_n / MAX_GRIP_N, -0.49, 1.0))


@dataclass
class SkillResult:
    name: str
    status: Status
    reason: str = ""
    steps: int = 0
    telemetry: dict[str, Any] = field(default_factory=dict)


def friction_estimate(info: dict) -> float:
    """Friction to plan with: the conservative population bound, tightened by
    the upper bound identified online from observed slips (with margin)."""
    ub = info.get("friction_upper_bound")
    return MU_LOWER_BOUND if ub is None else min(MU_LOWER_BOUND, 0.8 * ub)


def grip_needed(tension_n: float, info: dict, safety_factor: float = 1.5) -> float:
    return safety_factor * tension_n / (2.0 * friction_estimate(info))


class SkillExecutor:
    def __init__(self, env: TissueRetractionEnv, on_step: Callable[[dict], None] | None = None) -> None:
        self.env = env
        self.on_step = on_step
        self.grip_force_n = 0.0
        self.done = False
        self.last_info: dict[str, Any] = {}
        self.total_reward = 0.0

    # -------------------------------------------------------------- utils
    def _site(self) -> np.ndarray:
        return self.env.data.site_xpos[self.env.idx.grasp_site].copy()

    def _tracked_vertex(self, vid: int) -> np.ndarray:
        """Camera estimate of a tissue point (noisy, as the policy sees it)."""
        env = self.env
        return env._vertex_pos(vid) + env.np_random.normal(0.0, env.cfg.keypoint_noise_m, 3)

    def _step(self, delta: np.ndarray, jaw: float) -> tuple[dict, str | None]:
        env = self.env
        act = np.concatenate([np.clip(delta / env.cfg.max_step_m, -1.0, 1.0), [jaw]]).astype(np.float32)
        _, r, term, trunc, info = env.step(act)
        self.total_reward += r
        self.last_info = info
        if self.on_step:
            self.on_step(info)
        if term or trunc:
            self.done = True
        n_events = len(info["events"])
        last = info["events"][-1] if n_events else ""
        interrupt = None
        if info["torn"]:
            interrupt = "tear"
        elif info["injury_damage"] >= 1.0 or "injury" in last:
            interrupt = "injury"
        elif last.startswith("slip") and last.endswith(f"@{env.step_count - 1}"):
            interrupt = "slip"
        elif info["needs_replan"]:
            interrupt = "occlusion"
        elif trunc:
            interrupt = "time_limit"
        if interrupt in ("slip", "tear"):
            # the bite is gone: open the jaws in our own state, otherwise the
            # next motion would re-close them on whatever tissue is nearby
            self.grip_force_n = 0.0
        return info, interrupt

    def _jaw(self) -> float:
        return force_to_action(self.grip_force_n) if self.grip_force_n > 0 else -1.0

    def _move_to(self, goal_fn: Callable[[], np.ndarray], tol: float, max_steps: int, name: str,
                 tension_block_steps: int = 20) -> SkillResult:
        blocked = 0
        for k in range(max_steps):
            if self.done:
                return SkillResult(name, "interrupted", "episode_over", k)
            d = goal_fn() - self._site()
            if np.linalg.norm(d) < tol:
                return SkillResult(name, "success", steps=k)
            _, intr = self._step(d, self._jaw())
            if intr:
                return SkillResult(name, "interrupted", intr, k + 1, self._telemetry())
            # the shield keeps replacing our motion with compliance: the move
            # needs more tension than the safety envelope allows
            blocked = blocked + 1 if self.env.last_decision_flags.get("tension_override") else 0
            if blocked >= tension_block_steps:
                return SkillResult(name, "failed", "tension_limit", k + 1, self._telemetry())
        return SkillResult(name, "failed", "did_not_converge", max_steps, self._telemetry())

    def _telemetry(self) -> dict[str, Any]:
        i = self.last_info
        return {
            k: i.get(k)
            for k in ("exposure", "grasped", "tension_n", "grip_force_n", "occlusion", "blood_loss_ml", "slips", "events",
                      "last_slip", "friction_upper_bound")
        }

    # ------------------------------------------------------------- skills
    def approach(self, height_m: float = 0.03, vertex: int | None = None) -> SkillResult:
        vid = self.env.layout.free_edge_center_id if vertex is None else vertex
        return self._move_to(lambda: self._tracked_vertex(vid) + np.array([0.0, 0.0, height_m]), 0.003, 120, "approach")

    def grasp(self, force_n: float, vertex: int | None = None) -> SkillResult:
        env = self.env
        vid = env.layout.free_edge_center_id if vertex is None else vertex
        self.grip_force_n = 0.0
        r = self._move_to(lambda: self._tracked_vertex(vid) + np.array([0.0, 0.0, 0.002]), 0.003, 80, "grasp_descend")
        if r.status == "interrupted":
            return r
        self.grip_force_n = float(force_n)
        info, intr = self._step(np.zeros(3), self._jaw())
        if intr:
            return SkillResult("grasp", "interrupted", intr, r.steps + 1, self._telemetry())
        if not info["grasped"]:
            self.grip_force_n = 0.0
            self._step(np.zeros(3), -1.0)
            return SkillResult("grasp", "failed", "no_tissue_in_jaws", r.steps + 2, self._telemetry())
        return SkillResult("grasp", "success", steps=r.steps + 1, telemetry=self._telemetry())

    def retract(self, lift_m: float = 0.05, fold_m: float = 0.07, max_steps: int = 160) -> SkillResult:
        """Lift the grasped edge and fold it back toward the attached edge.

        Waypoints are relative to the organ reference; the shield adds
        compliance to tension and motion events on top.
        """
        if not self.last_info.get("grasped", self.env.grasped_vid is not None):
            return SkillResult("retract", "failed", "not_grasping")
        ref = self.env.organ_ref + np.array([0.0, -self.env.layout.length_y / 2, 0.0])
        wps = [
            np.array([0.0, 0.0, 0.8 * lift_m]),
            np.array([0.0, 0.6 * fold_m, lift_m]),
            np.array([0.0, fold_m, 0.85 * lift_m]),
        ]
        steps = 0
        for wp in wps:
            r = self._move_to(lambda wp=wp: ref + wp, 0.004, max_steps, "retract")
            steps += r.steps
            if r.status != "success":
                r.steps = steps
                return r
        return SkillResult("retract", "success", steps=steps, telemetry=self._telemetry())

    def hold(self, duration_s: float, adapt_grip: bool = True, max_force_n: float = 12.0) -> SkillResult:
        """Hold the retraction.  Optionally raises grip when tension approaches
        the slip limit predicted with the conservative friction bound."""
        n = int(round(duration_s / self.env.cfg.control_dt))
        for k in range(n):
            if self.done:
                return SkillResult("hold", "interrupted", "episode_over", k, self._telemetry())
            if adapt_grip and self.grip_force_n > 0:
                needed = grip_needed(self.last_info.get("tension_n", 0.0), self.last_info)
                if needed > self.grip_force_n:
                    self.grip_force_n = float(min(max_force_n, needed))
            _, intr = self._step(np.zeros(3), self._jaw())
            if intr:
                return SkillResult("hold", "interrupted", intr, k + 1, self._telemetry())
        return SkillResult("hold", "success", steps=n, telemetry=self._telemetry())

    def release(self) -> SkillResult:
        self.grip_force_n = 0.0
        _, intr = self._step(np.zeros(3), -1.0)
        return SkillResult("release", "success" if not intr or intr == "slip" else "interrupted", intr or "", 1, self._telemetry())

    def retreat(self, height_m: float = 0.05) -> SkillResult:
        start = self._site()
        return self._move_to(lambda: start + np.array([0.0, 0.0, height_m]), 0.004, 60, "retreat")

    def suction(self, duration_s: float, level: float = 1.0) -> SkillResult:
        self.env.set_suction(level)
        n = int(round(duration_s / self.env.cfg.control_dt))
        try:
            for k in range(n):
                if self.done:
                    return SkillResult("suction", "interrupted", "episode_over", k, self._telemetry())
                info, intr = self._step(np.zeros(3), self._jaw())
                if intr in ("tear", "injury", "slip"):
                    return SkillResult("suction", "interrupted", intr, k + 1, self._telemetry())
                if info["occlusion"] < 0.1:
                    return SkillResult("suction", "success", steps=k + 1, telemetry=self._telemetry())
        finally:
            self.env.set_suction(0.0)
        return SkillResult("suction", "success" if self.last_info.get("occlusion", 1) < 0.6 else "failed",
                           "" if self.last_info.get("occlusion", 1) < 0.6 else "field_still_occluded", n, self._telemetry())

    def wait(self, duration_s: float) -> SkillResult:
        n = int(round(duration_s / self.env.cfg.control_dt))
        for k in range(n):
            if self.done:
                return SkillResult("wait", "interrupted", "episode_over", k, self._telemetry())
            _, intr = self._step(np.zeros(3), self._jaw())
            if intr in ("tear", "injury", "slip"):
                return SkillResult("wait", "interrupted", intr, k + 1, self._telemetry())
        return SkillResult("wait", "success", steps=n, telemetry=self._telemetry())

    def run_policy(self, policy: Callable[[np.ndarray], np.ndarray], duration_s: float) -> SkillResult:
        """Hand control to a learned policy (e.g. the SAC retraction policy)."""
        env = self.env
        obs = env._observe()
        n = int(round(duration_s / env.cfg.control_dt))
        for k in range(n):
            if self.done:
                return SkillResult("policy", "interrupted", "episode_over", k, self._telemetry())
            act = np.asarray(policy(obs), dtype=np.float32)
            obs, r, term, trunc, info = env.step(act)
            self.total_reward += r
            self.last_info = info
            if self.on_step:
                self.on_step(info)
            if term or trunc:
                self.done = True
                reason = "tear" if info["torn"] else ("injury" if info["injury_damage"] >= 1 else "time_limit")
                return SkillResult("policy", "interrupted", reason, k + 1, self._telemetry())
        self.grip_force_n = env.grip_force
        return SkillResult("policy", "success", steps=n, telemetry=self._telemetry())


def scripted_retraction(env: TissueRetractionEnv, grip_n: float = 6.0, hold_s: float | None = None) -> list[SkillResult]:
    """Reference expert: approach, grasp, retract, hold until the episode ends.

    Used to generate demonstrations and as the baseline the learned policy
    must beat.
    """
    ex = SkillExecutor(env)
    results = [ex.approach()]
    if results[-1].status != "success":
        return results
    results.append(ex.grasp(grip_n))
    if results[-1].status != "success":
        return results
    results.append(ex.retract())
    if results[-1].status != "success":
        return results
    remaining = (env.max_steps - env.step_count) * env.cfg.control_dt
    results.append(ex.hold(hold_s if hold_s is not None else remaining))
    return results
