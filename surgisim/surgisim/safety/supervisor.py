"""Safety supervisor ("shield") between any policy and the robot.

Design rules
------------
1. It uses only quantities a real system can measure: commanded grip force,
   time, grasp tension (instrumented jaw / wrist F/T sensor), tracked tissue
   keypoints and field occlusion from the camera.  It never reads simulator
   ground truth (true tear force, true friction, true injury parameters).
2. Its tissue limits come from the *nominal* patient model (population or
   diagnostics-conditioned), with margins, because the truth is unknown.
3. Overrides are deterministic and logged, so every intervention can be
   audited and used as a training signal.

Interventions
-------------
* workspace: Cartesian target clipped to a box around the surgical field.
* grip force: capped at the largest constant force that keeps the estimated
  grasp-injury damage below ``injury_margin`` for the remaining hold time.
* tension: above ``tension_limit_n`` the commanded motion is replaced by a
  compliant move along the measured tension (reduces pull on the tissue).
* motion events: if tracked tissue velocity exceeds what respiration can
  produce, the arm follows the tissue (no policy motion) until it settles.
* occlusion: above ``occlusion_halt`` the arm holds still and the supervisor
  raises ``needs_replan`` for the task planner / a human.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..tissue.damage import GraspInjuryAccumulator, GraspInjuryParams


@dataclass(frozen=True)
class SafetyLimits:
    workspace_low: np.ndarray
    workspace_high: np.ndarray
    max_step_m: float = 0.005
    max_grip_force_n: float = 40.0
    nominal_injury: GraspInjuryParams = field(default_factory=GraspInjuryParams)
    injury_margin: float = 0.7
    tension_limit_n: float = 2.4
    tension_comply_gain_m_per_n: float = 0.004
    motion_event_speed_m_s: float = 0.03
    motion_event_settle_s: float = 0.3
    occlusion_halt: float = 0.6


@dataclass
class ShieldDecision:
    delta_pos: np.ndarray
    grip_force_n: float
    jaws_closed: bool
    grip_capped: bool = False
    tension_override: bool = False
    motion_event: bool = False
    halted: bool = False
    needs_replan: bool = False
    workspace_clipped: bool = False

    def flags(self) -> dict[str, bool]:
        return {
            "grip_capped": self.grip_capped,
            "tension_override": self.tension_override,
            "motion_event": self.motion_event,
            "halted": self.halted,
            "needs_replan": self.needs_replan,
            "workspace_clipped": self.workspace_clipped,
        }


class SafetySupervisor:
    def __init__(self, limits: SafetyLimits, episode_horizon_s: float, enabled: bool = True) -> None:
        self.limits = limits
        self.horizon = episode_horizon_s
        self.enabled = enabled
        self.damage_estimate = GraspInjuryAccumulator(limits.nominal_injury)
        self._settle_timer = 0.0
        self.time_s = 0.0
        self.interventions: dict[str, int] = {}

    def reset(self) -> None:
        self.damage_estimate.reset()
        self._settle_timer = 0.0
        self.time_s = 0.0
        self.interventions = {}

    def _count(self, key: str) -> None:
        self.interventions[key] = self.interventions.get(key, 0) + 1

    def filter(
        self,
        target_pos: np.ndarray,
        delta_pos: np.ndarray,
        jaws_closed: bool,
        grip_force_n: float,
        grasped: bool,
        tension_vec: np.ndarray,
        tissue_velocity: np.ndarray,
        occlusion: float,
        dt: float,
    ) -> ShieldDecision:
        lim = self.limits
        dec = ShieldDecision(
            delta_pos=np.clip(np.asarray(delta_pos, float), -lim.max_step_m, lim.max_step_m),
            grip_force_n=float(np.clip(grip_force_n, 0.0, lim.max_grip_force_n)),
            jaws_closed=jaws_closed,
        )
        if not self.enabled:
            dec.delta_pos, dec.workspace_clipped = self._clip_workspace(target_pos, dec.delta_pos)
            return dec

        # -- occlusion: freeze and ask for a plan --------------------------
        if occlusion >= lim.occlusion_halt:
            dec.delta_pos = np.zeros(3)
            dec.halted = True
            dec.needs_replan = True
            self._count("halted")

        # -- sudden tissue motion: follow the tissue -------------------------
        speed = float(np.linalg.norm(tissue_velocity))
        if speed > lim.motion_event_speed_m_s:
            self._settle_timer = lim.motion_event_settle_s
        if self._settle_timer > 0.0:
            dec.delta_pos = np.clip(np.asarray(tissue_velocity) * dt, -lim.max_step_m, lim.max_step_m)
            dec.motion_event = True
            self._settle_timer = max(0.0, self._settle_timer - dt)
            self._count("motion_event")

        # -- tension: comply along the pull ----------------------------------
        t_mag = float(np.linalg.norm(tension_vec))
        if grasped and t_mag > lim.tension_limit_n:
            direction = np.asarray(tension_vec) / max(t_mag, 1e-9)
            comply = direction * min(lim.max_step_m, lim.tension_comply_gain_m_per_n * (t_mag - lim.tension_limit_n) + 0.001)
            dec.delta_pos = comply
            dec.tension_override = True
            self._count("tension_override")

        # -- grip force: injury budget ---------------------------------------
        if grasped and jaws_closed:
            remaining = max(self.horizon - self.time_s, dt)
            cap = self.damage_estimate.max_safe_force(remaining, margin=lim.injury_margin)
            if dec.grip_force_n > cap:
                dec.grip_force_n = cap
                dec.grip_capped = True
                self._count("grip_capped")

        dec.delta_pos, dec.workspace_clipped = self._clip_workspace(target_pos, dec.delta_pos)
        if dec.workspace_clipped:
            self._count("workspace_clipped")
        return dec

    def _clip_workspace(self, target_pos: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, bool]:
        new = np.clip(target_pos + delta, self.limits.workspace_low, self.limits.workspace_high)
        clipped = bool(np.any(np.abs(new - (target_pos + delta)) > 1e-12))
        return new - target_pos, clipped

    def observe_applied(self, grip_force_n: float, grasped: bool, dt: float) -> None:
        """Update the supervisor's own damage estimate with what was applied."""
        self.damage_estimate.update(grip_force_n if grasped else 0.0, dt)
        self.time_s += dt
