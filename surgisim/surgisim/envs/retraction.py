"""Tissue retraction environment (Gymnasium).

Task
----
A tissue flap lies on the organ bed, attached along the edge nearest the
robot.  A structure under the free half of the flap (the yellow target
region) must be exposed and kept exposed: grasp the free edge, fold the flap
back, and hold it through breathing, without crushing the tissue (grasp
injury), letting it slip, tearing it, or causing bleeding that blinds the
camera.  This mirrors fundus retraction in cholecystectomy or bowel
retraction in colorectal surgery, at phantom scale.

Every episode draws a new virtual patient from the diagnostics-conditioned
sampler (or uses the profile/case given), so the policy is trained across
tissue stiffness, viscosity, friction, injury thresholds, tear strength,
haemostasis, breathing pattern and cough events.

Action (4,) in [-1, 1]:
    [0:3]  Cartesian velocity command of the grasp site (scaled to 5 mm/step)
    [3]    jaw command: <= -0.5 open; > -0.5 closed with force
           F = F_max * (a + 0.5) / 1.5

Observation: see ``_observe``; only quantities a real system can sense
(proprioception, jaw force command, grasp tension, noisy and occludable
tissue keypoints, field occlusion, supervisor flags).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import gymnasium as gym
import mujoco
import numpy as np

from ..control.ik import CartesianIK
from ..patient.population import synthetic_profile
from ..patient.sampler import DiagnosticProfile, Organ, PatientCase, PatientSampler
from ..physiology.bleeding import BleedingState
from ..physiology.respiration import CoughEvent, OrganMotion
from ..safety.supervisor import SafetyLimits, SafetySupervisor
from ..sim.scene import FlapLayout, build_model
from ..tissue.damage import GraspInjuryAccumulator, GraspInjuryParams, TensionTearState

HOME_Q = np.array([0.0, -1.57, 1.57, 1.57, -1.57])
JAW_OPEN = 1.2
MAX_GRIP_N = 40.0  # parameters.yaml: robot.max_grip_force_n


@dataclass(frozen=True)
class RetractionConfig:
    organ: Organ = "colon"
    control_dt: float = 0.05
    physics_dt: float = 0.0025
    episode_s: float = 15.0
    max_step_m: float = 0.005
    capture_radius_m: float = 0.009
    keypoint_noise_m: float = 0.001
    success_exposure: float = 0.8
    shield: bool = True
    randomize_start: bool = True
    ventilated: bool = True
    # Reward shaping for shielded RL: without a cost on interventions the
    # agent learns to lean on the shield (e.g. requests maximal grip and lets
    # the injury-budget cap do the work).  Defaults reproduce the v1 reward.
    grip_cost_per_n: float = 0.0025
    shield_penalty: float = 0.0  # per grip-cap or tension-override intervention
    workspace_penalty: float = 0.0  # per workspace clip


class TissueRetractionEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        config: RetractionConfig = RetractionConfig(),
        profile: DiagnosticProfile | None = None,
        case: PatientCase | None = None,
        profile_fn: Callable[[np.random.Generator], DiagnosticProfile] | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config
        self.fixed_profile = profile
        self.fixed_case = case
        self.profile_fn = profile_fn
        self.render_mode = render_mode
        self.sampler = PatientSampler()
        self.layout = FlapLayout()
        self.n_sub = int(round(config.control_dt / config.physics_dt))
        if abs(self.n_sub * config.physics_dt - config.control_dt) > 1e-9:
            raise ValueError("control_dt must be a multiple of physics_dt")
        self.max_steps = int(round(config.episode_s / config.control_dt))
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.keypoint_ids = self._keypoint_ids()
        obs_dim = 3 + 3 + 2 + 4 + 2 + 3 * len(self.keypoint_ids) + len(self.keypoint_ids) + 3 + 3 + 3 + 4
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        # target sample points (organ-base frame) for exposure measurement
        tx = np.linspace(-0.012, 0.012, 5)
        ty = np.linspace(-0.032, -0.008, 4)
        self._target_pts = np.array([[x, y] for x in tx for y in ty])
        self._renderer: mujoco.Renderer | None = None
        self.model: mujoco.MjModel | None = None

    # ------------------------------------------------------------------ #
    def _keypoint_ids(self) -> list[int]:
        L = self.layout
        xs = (0, L.nx // 2, L.nx - 1)
        ys = (0, L.ny // 2, L.ny - 1)
        return [L.vertex_index(ix, iy) for iy in ys for ix in xs]

    def _vertex_pos(self, vid: int) -> np.ndarray:
        return self.data.flexvert_xpos[self.idx.flex_vert_adr + vid]

    def _all_vertices(self) -> np.ndarray:
        n = self.layout.nx * self.layout.ny
        a = self.idx.flex_vert_adr
        return self.data.flexvert_xpos[a : a + n]

    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}
        if "case" in options:
            case = options["case"]
        elif self.fixed_case is not None:
            case = self.fixed_case
        else:
            if "profile" in options:
                prof = options["profile"]
            elif self.fixed_profile is not None:
                prof = self.fixed_profile
            elif self.profile_fn is not None:
                prof = self.profile_fn(rng)
            else:
                prof = synthetic_profile(self.sampler.latent, rng, ventilated=self.cfg.ventilated)
            case = self.sampler.sample(prof, self.cfg.organ, rng)
        self.case = case

        self.model, self.idx, _ = build_model(case.tissue, self.layout, self.cfg.physics_dt)
        self.data = mujoco.MjData(self.model)
        self.ik = CartesianIK(self.model, self.idx)
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

        # arm start pose
        self.data.qpos[self.idx.arm_qpos] = HOME_Q
        self.data.qpos[self.idx.jaw_qpos] = JAW_OPEN
        mujoco.mj_forward(self.model, self.data)
        self.organ_ref = self.data.xpos[self.idx.organ_body].copy()
        c = self.organ_ref
        self.ws_low = c + np.array([-0.06, -0.07, -0.004])
        self.ws_high = c + np.array([0.06, 0.085, 0.12])
        start = self.data.site_xpos[self.idx.grasp_site].copy()
        if self.cfg.randomize_start:
            start = start + rng.uniform([-0.02, -0.02, -0.02], [0.02, 0.02, 0.01])
        sol = self.ik.solve(self.data, start)
        self.data.qpos[self.idx.arm_qpos] = sol.q
        self.data.ctrl[self.idx.arm_act] = sol.q
        self.data.ctrl[self.idx.jaw_act] = JAW_OPEN
        mujoco.mj_forward(self.model, self.data)
        self.target = self.data.site_xpos[self.idx.grasp_site].copy()

        # physiology
        self.motion = OrganMotion(case.respiration, case.cardiac, case.organ_motion_attenuation, rng)
        t = 0.0
        if case.cough_rate_per_min > 0:
            rate = case.cough_rate_per_min / 60.0
            while True:
                t += rng.exponential(1.0 / rate)
                if t > self.cfg.episode_s:
                    break
                direction = rng.normal(size=3)
                direction[2] = abs(direction[2])
                direction /= np.linalg.norm(direction)
                self.motion.add_event(CoughEvent(t, float(rng.uniform(0.3, 0.8)), direction * case.cough_displacement_m))
        self.bleeding = BleedingState(case.bleeding)
        self._spontaneous_bleed_t = (
            float(rng.uniform(1.0, self.cfg.episode_s - 1.0)) if rng.uniform() < case.spontaneous_bleed_probability else None
        )
        self.injury = GraspInjuryAccumulator(case.tissue.grasp_injury)
        self.tear = TensionTearState(case.tissue.tear)
        nominal = GraspInjuryParams(12.0, 165.0, case.tissue.grasp_injury.instantaneous_limit_n)
        self.shield = SafetySupervisor(
            SafetyLimits(
                workspace_low=self.ws_low,
                workspace_high=self.ws_high,
                max_step_m=self.cfg.max_step_m,
                nominal_injury=nominal,
            ),
            episode_horizon_s=self.cfg.episode_s,
            enabled=self.cfg.shield,
        )

        # bookkeeping
        self.step_count = 0
        self.grasped_vid: int | None = None
        self.jaws_closed = False
        self.grip_force = 0.0
        self.tension = np.zeros(3)
        self.ever_grasped = False
        self.slips = 0
        self.prev_action = np.zeros(4)
        self.last_decision_flags = {k: False for k in ("grip_capped", "tension_override", "motion_event", "halted")}
        self.events: list[str] = []
        self._kp_prev: np.ndarray | None = None
        self._edge_prev: np.ndarray | None = None
        self.exposure_hist: list[float] = []
        self.suction = 0.0  # assistant suction-irrigation (planner-controlled, not part of the RL action)
        self.last_slip: dict | None = None
        self.friction_upper_bound = float("inf")
        return self._observe(), self._info()

    # ------------------------------------------------------------------ #
    def _grasp_tension(self) -> np.ndarray:
        """Force the grasped tissue exerts on the jaw (world frame, N)."""
        if self.grasped_vid is None:
            return np.zeros(3)
        eq = self.idx.grasp_eq[self.grasped_vid]
        d = self.data
        rows = np.where((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eq))[0]
        if rows.size != 3:
            return np.zeros(3)
        # The connect rows are the world-frame components of the constraint
        # force applied to body1 (the jaw).  Verified in tests: lifting a
        # hanging flap yields a downward force on the jaw.
        return d.efc_force[rows].copy()

    def _try_grasp(self) -> bool:
        p = self.data.site_xpos[self.idx.grasp_site]
        best, best_d = None, self.cfg.capture_radius_m
        for vid in self.layout.graspable_ids:
            dist = float(np.linalg.norm(self._vertex_pos(vid) - p))
            if dist < best_d:
                best, best_d = vid, dist
        if best is None:
            return False
        eq = self.idx.grasp_eq[best]
        jaw = self.idx.jaw_body
        R = self.data.xmat[jaw].reshape(3, 3)
        anchor1 = R.T @ (self._vertex_pos(best) - self.data.xpos[jaw])
        self.model.eq_data[eq, 0:3] = anchor1
        self.model.eq_data[eq, 3:6] = 0.0
        self.data.eq_active[eq] = 1
        self.grasped_vid = best
        return True

    def _release(self) -> None:
        if self.grasped_vid is not None:
            self.data.eq_active[self.idx.grasp_eq[self.grasped_vid]] = 0
        self.grasped_vid = None

    def set_suction(self, level: float) -> None:
        """Assistant-port suction, 0 (off) to 1 (full rate)."""
        self.suction = float(np.clip(level, 0.0, 1.0))

    def exposure(self) -> float:
        verts = self._all_vertices()[:, :2]
        base = self.data.xpos[self.idx.organ_body][:2]
        pts = self._target_pts + base
        d = np.linalg.norm(pts[:, None, :] - verts[None, :, :], axis=2)
        covered = d.min(axis=1) < 0.75 * self.layout.spacing
        return float(1.0 - covered.mean())

    # ------------------------------------------------------------------ #
    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        dt = self.cfg.control_dt
        want_closed = a[3] > -0.5
        want_force = MAX_GRIP_N * (a[3] + 0.5) / 1.5 if want_closed else 0.0

        tissue_vel = self._edge_velocity_estimate()
        dec = self.shield.filter(
            target_pos=self.target,
            delta_pos=a[:3] * self.cfg.max_step_m,
            jaws_closed=want_closed,
            grip_force_n=want_force,
            grasped=self.grasped_vid is not None,
            tension_vec=self.tension,
            tissue_velocity=tissue_vel,
            occlusion=self.bleeding.occlusion,
            dt=dt,
        )
        self.last_decision_flags = dec.flags()
        self.target = self.target + dec.delta_pos

        reward = 0.0
        # jaw state transitions
        if dec.jaws_closed and not self.jaws_closed:
            if self.grasped_vid is None and self._try_grasp():
                self.events.append(f"grasp:{self.grasped_vid}@{self.step_count}")
                if not self.ever_grasped:
                    reward += 1.0
                self.ever_grasped = True
        if not dec.jaws_closed and self.jaws_closed:
            if self.grasped_vid is not None:
                self.events.append(f"release@{self.step_count}")
            self._release()
        self.jaws_closed = dec.jaws_closed
        self.grip_force = dec.grip_force_n if (self.jaws_closed and self.grasped_vid is not None) else 0.0

        sol = self.ik.solve(self.data, self.target, q_init=self.data.ctrl[self.idx.arm_act])
        self.data.ctrl[self.idx.arm_act] = sol.q
        self.data.ctrl[self.idx.jaw_act] = 0.0 if self.jaws_closed else JAW_OPEN

        damage_before = self.injury.damage
        tear_event = slip_event = False
        sub_dt = self.cfg.physics_dt
        max_tension = 0.0
        for _ in range(self.n_sub):
            disp = self.motion.advance(sub_dt)
            self.data.ctrl[self.idx.base_act] = disp
            mujoco.mj_step(self.model, self.data)
            if self._spontaneous_bleed_t is not None and self.motion.time >= self._spontaneous_bleed_t:
                self.bleeding.injure(radius_m=float(self.np_random.lognormal(np.log(1.5e-4), 0.5)), arterial=False)
                self.events.append(f"spontaneous_bleed@{self.step_count}")
                self._spontaneous_bleed_t = None
            self.bleeding.advance(sub_dt, suction=self.suction)
            if self.grasped_vid is None:
                continue
            self.tension = self._grasp_tension()
            t_mag = float(np.linalg.norm(self.tension))
            max_tension = max(max_tension, t_mag)
            self.injury.update(self.grip_force, sub_dt)
            if self.tear.update(t_mag, sub_dt):
                tear_event = True
                break
            if t_mag > 2.0 * self.case.tissue.jaw_friction * self.grip_force:
                slip_event = True
                break
        if self.grasped_vid is None:
            self.tension = np.zeros(3)
        self.shield.observe_applied(self.grip_force, self.grasped_vid is not None, dt)

        if not np.all(np.isfinite(self.data.qpos)):
            raise FloatingPointError("simulation diverged")

        if slip_event:
            # What a real system knows at the moment of slip: the tension it
            # measured and the grip it commanded.  Slip means T > 2 mu F, so
            # mu < T / (2F): an upper bound that tightens with every slip.
            t_slip = float(np.linalg.norm(self.tension))
            self.last_slip = {"tension_n": t_slip, "grip_n": float(self.grip_force)}
            if self.grip_force > 0:
                self.friction_upper_bound = min(self.friction_upper_bound, t_slip / (2.0 * self.grip_force))
            self.slips += 1
            self.events.append(f"slip@{self.step_count}")
            self._release()
            self.jaws_closed = False
            self.tension = np.zeros(3)
            reward -= 2.0
        if tear_event:
            self.events.append(f"tear@{self.step_count}")
            rng = self.np_random
            arterial = bool(rng.uniform() < self.case.arterial_probability)
            r = float(self.case.injury_vessel_radius_median_m * np.exp(0.7 * rng.standard_normal()))
            self.bleeding.injure(radius_m=r, arterial=arterial)
            self._release()
            self.tension = np.zeros(3)

        injured = self.injury.injured
        if injured and not any(e.startswith("injury") for e in self.events):
            self.events.append(f"injury@{self.step_count}")
            self.bleeding.injure(radius_m=1e-4, arterial=False)

        exposure = self.exposure()
        self.exposure_hist.append(exposure)
        occl = self.bleeding.occlusion

        # ---- reward ------------------------------------------------------ #
        reward += 2.0 * exposure
        if self.grasped_vid is None and not self.ever_grasped:
            d = np.linalg.norm(
                self.data.site_xpos[self.idx.grasp_site] - self._vertex_pos(self.layout.free_edge_center_id)
            )
            reward -= 3.0 * d
        thr = self.tear.model.effective_threshold(self.tear.time_above_endurance_s)
        reward -= 2.0 * max(0.0, max_tension / thr - 0.5) ** 2
        reward -= 50.0 * (self.injury.damage - damage_before)
        reward -= self.cfg.grip_cost_per_n * self.grip_force
        reward -= self.cfg.shield_penalty * (float(dec.grip_capped) + float(dec.tension_override))
        reward -= self.cfg.workspace_penalty * float(dec.workspace_clipped)
        reward -= 1.0 * occl
        reward -= 0.01 * float(np.sum((a - self.prev_action) ** 2))
        self.prev_action = a

        self.step_count += 1
        terminated = bool(tear_event or injured)
        if terminated:
            reward -= 20.0
        truncated = self.step_count >= self.max_steps
        return self._observe(), float(reward), terminated, truncated, self._info()

    # ------------------------------------------------------------------ #
    def _edge_velocity_estimate(self) -> np.ndarray:
        """Velocity of the attached edge from tracked keypoints.

        The camera tracks every point of the attached edge with independent
        noise; the mean is fed to an alpha-beta tracking filter, which is the
        minimal estimator that separates respiratory motion (<~1 cm/s) from
        sudden events (several cm/s) at 20 Hz without false alarms.
        """
        ids = self.layout.pinned_ids
        meas = np.mean([self._vertex_pos(v) for v in ids], axis=0)
        meas = meas + self.np_random.normal(0.0, self.cfg.keypoint_noise_m / np.sqrt(len(ids)), 3)
        dt = self.cfg.control_dt
        if self._edge_prev is None:
            self._edge_prev = meas
            self._edge_vel = np.zeros(3)
            return self._edge_vel
        alpha, beta = 0.5, 0.15
        pred = self._edge_prev + self._edge_vel * dt
        r = meas - pred
        self._edge_prev = pred + alpha * r
        self._edge_vel = self._edge_vel + (beta / dt) * r
        return self._edge_vel.copy()

    def _observe(self) -> np.ndarray:
        d = self.data
        rng = self.np_random
        site = d.site_xpos[self.idx.grasp_site].copy()
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_SITE, self.idx.grasp_site, vel, 0)
        lin_vel = vel[3:]
        occl = self.bleeding.occlusion
        kp, mask = [], []
        for vid in self.keypoint_ids:
            visible = rng.uniform() >= 0.8 * occl
            if visible:
                kp.append((self._vertex_pos(vid) + rng.normal(0, self.cfg.keypoint_noise_m, 3) - site) * 10.0)
            else:
                kp.append(np.zeros(3))
            mask.append(1.0 if visible else 0.0)
        target_world = d.site_xpos[self.idx.target_site]
        edge_center = self._vertex_pos(self.layout.free_edge_center_id)
        t_mag = float(np.linalg.norm(self.tension))
        obs = np.concatenate(
            [
                (site - self.organ_ref) * 10.0,
                lin_vel,
                [1.0 if self.jaws_closed else 0.0, 1.0 if self.grasped_vid is not None else 0.0],
                self.tension / 5.0,
                [t_mag / 5.0],
                [self.grip_force / 40.0, self.shield.damage_estimate.damage],
                np.concatenate(kp),
                mask,
                (target_world - site) * 10.0,
                (edge_center + rng.normal(0, self.cfg.keypoint_noise_m, 3) - site) * 10.0,
                [
                    float(np.clip(self.exposure() + rng.normal(0, 0.03), 0, 1)),
                    occl,
                    self.step_count / self.max_steps,
                ],
                [
                    float(self.last_decision_flags.get("grip_capped", False)),
                    float(self.last_decision_flags.get("tension_override", False)),
                    float(self.last_decision_flags.get("motion_event", False)),
                    float(self.last_decision_flags.get("halted", False)),
                ],
            ]
        )
        return obs.astype(np.float32)

    def _info(self) -> dict[str, Any]:
        return {
            "exposure": self.exposure(),
            "grasped": self.grasped_vid is not None,
            "tension_n": float(np.linalg.norm(self.tension)),
            "grip_force_n": self.grip_force,
            "injury_damage": self.injury.damage,
            "torn": self.tear.torn,
            "slips": self.slips,
            "blood_loss_ml": self.bleeding.total_loss_m3 * 1e6,
            "occlusion": self.bleeding.occlusion,
            "shield_interventions": dict(self.shield.interventions),
            "events": list(self.events),
            "needs_replan": bool(self.last_decision_flags.get("needs_replan", False)),
            "last_slip": self.last_slip,
            "friction_upper_bound": self.friction_upper_bound if np.isfinite(self.friction_upper_bound) else None,
        }

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera="endoscope")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
