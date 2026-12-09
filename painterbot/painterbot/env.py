"""Gymnasium environments around the virtual painting machine.

``PaintEnv(action_mode="stroke")``  continuous Box action -> one Stroke (+ optional reload)
``PaintEnv(action_mode="gcode")``   Text action: raw G-code program (what the VLM / real printer consume)
``PaintEnv(action_mode="strokes_json")`` Text action: JSON list of strokes (the VLM action language)

Reward = decrease of the image objective (normalised by its value on the blank sheet) minus
penalties for physical faults (crashes, broken lead, ferrule hits, firmware errors, bed stains)
and for machine time. At the end of an episode the sheet is dried and the change of the
objective caused by drying is added to the last reward, so policies learn that wet paint
dries lighter.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import AxisDynamics, SimConfig
from .machine import ExecReport, PaintingMachine
import string

from .optics import srgb_to_linear, to_uint8
from .rewards import BlankCanvasPenalty, ImageObjective, LabPyramidLoss, resize_linear
from .strokes import Reload, Stroke, StrokeCompiler, strokes_from_json


@dataclass
class PenaltyWeights:
    crash: float = 0.25
    ferrule: float = 0.10
    lead_break: float = 0.30
    gcode_error: float = 0.05
    endstop: float = 0.05
    bed_stain: float = 0.05
    per_second: float = 2e-4
    invalid_action: float = 0.10


def randomize_config(cfg: SimConfig, rng: np.random.Generator, scale: float = 1.0) -> SimConfig:
    """Domain randomisation around the calibrated values (sim-to-real robustness)."""
    if scale <= 0:
        return cfg

    def j(v, rel):
        return float(v * (1.0 + scale * rel * rng.uniform(-1, 1)))

    m = cfg.machine
    m = replace(m,
                dynamics_x=AxisDynamics(j(m.dynamics_x.natural_freq_hz, 0.15), j(m.dynamics_x.damping_ratio, 0.4)),
                dynamics_y=AxisDynamics(j(m.dynamics_y.natural_freq_hz, 0.15), j(m.dynamics_y.damping_ratio, 0.4)),
                bed_warp_pv=j(m.bed_warp_pv, 0.5))
    hold = replace(cfg.holder, stiffness=j(cfg.holder.stiffness, 0.15), preload=j(cfg.holder.preload, 0.3))
    tools = []
    for t in cfg.tools:
        c = t.config
        if t.kind == "brush":
            c = replace(c, capacity_ul=j(c.capacity_ul, 0.15), stiffness=j(c.stiffness, 0.25),
                        transfer_rate=j(c.transfer_rate, 0.2), bend_gain=j(c.bend_gain, 0.2))
        elif t.kind == "pencil":
            c = replace(c, deposit_rate=j(c.deposit_rate, 0.2))
        elif t.kind == "pen":
            c = replace(c, flow_ul_per_s=j(c.flow_ul_per_s, 0.25))
        tools.append(replace(t, config=c, length_offset=float(scale * rng.normal(0.0, 0.08))))
    med = cfg.medium
    med = replace(med, paper=replace(med.paper, absorbency=j(med.paper.absorbency, 0.3)),
                  fluid=replace(med.fluid, mobility=j(med.fluid.mobility, 0.3),
                                evaporation=j(med.fluid.evaporation, 0.3)),
                  pan_saturation=j(med.pan_saturation, 0.15))
    return replace(cfg, machine=m, holder=hold, tools=tuple(tools), medium=med)


# Layout of the continuous stroke action (all in [-1, 1])
STROKE_FIELDS = ["x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3", "p0", "p1", "p2", "speed", "dip", "blot"]


class PaintEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(self, cfg: Optional[SimConfig] = None,
                 target_fn: Optional[Callable[[np.random.Generator], np.ndarray]] = None,
                 objective_fn: Optional[Callable[[np.ndarray], ImageObjective]] = None,
                 action_mode: str = "stroke", obs_size: int = 96, max_steps: int = 30,
                 domain_randomization: float = 1.0, penalties: PenaltyWeights = PenaltyWeights(),
                 tools_allowed: Optional[List[int]] = None, dry_at_end: bool = True,
                 render_mode: Optional[str] = "rgb_array"):
        super().__init__()
        self.base_cfg = cfg or SimConfig()
        self.target_fn = target_fn
        self.objective_fn = objective_fn or (lambda tgt: LabPyramidLoss(tgt, size=min(128, obs_size * 2)))
        self.action_mode = action_mode
        self.obs_size = obs_size
        self.max_steps = max_steps
        self.dr = domain_randomization
        self.pen = penalties
        self.dry_at_end = dry_at_end
        self.render_mode = render_mode
        self.n_tools = len(self.base_cfg.tools)
        self.tools_allowed = tools_allowed if tools_allowed is not None else list(range(self.n_tools))
        self.n_wells = sum(1 for s in self.base_cfg.layout.stations if s.kind == "well")
        n_pig = self.n_wells + 3
        self.state_dim = 4 + n_pig + self.n_tools + 3
        img = spaces.Box(0, 255, (obs_size, obs_size, 3), np.uint8)
        self.observation_space = spaces.Dict({
            "canvas": img, "target": img,
            "state": spaces.Box(-np.inf, np.inf, (self.state_dim,), np.float32),
        })
        if action_mode == "stroke":
            self.action_space = spaces.Box(-1.0, 1.0, (len(STROKE_FIELDS) + len(self.tools_allowed) + self.n_wells + 1,),
                                           np.float32)
        else:
            self.action_space = spaces.Text(max_length=200_000, charset=string.printable)
        self.machine: Optional[PaintingMachine] = None

    # ------------------------------------------------------------------ helpers
    def _canvas_img(self) -> np.ndarray:
        lin = self.machine.canvas.render_linear()[::-1]
        return lin

    def _obs(self, lin: np.ndarray) -> Dict[str, np.ndarray]:
        small = to_uint8(resize_linear(lin, self.obs_size))
        return {"canvas": small, "target": self._target_small, "state": self._state_vec()}

    def _state_vec(self) -> np.ndarray:
        m = self.machine
        v = np.zeros(self.state_dim, np.float32)
        tool = m.tool
        slot = m.cfg.tools[tool]
        if slot.kind == "brush":
            b = m.brush[tool]
            v[0] = b.water / slot.config.capacity_ul
            v[1] = np.linalg.norm(b.tip)
            v[4:4 + len(b.conc)] = np.minimum(b.conc / max(m.cfg.medium.pan_saturation, 1e-6), 2.0)
        elif slot.kind == "pencil":
            v[2] = m.pencil[tool].radius
            v[3] = float(m.pencil[tool].broken)
        o = 4 + len(m.pigments)
        v[o + tool] = 1.0
        o += self.n_tools
        v[o] = self.steps / self.max_steps
        v[o + 1] = float(m.canvas.wet.mean())
        v[o + 2] = min(m.time / 3600.0, 4.0)
        return v

    def decode_stroke(self, a: np.ndarray) -> Stroke:
        a = np.clip(np.asarray(a, np.float64), -1, 1)
        nF = len(STROKE_FIELDS)
        f = dict(zip(STROKE_FIELDS, a[:nF]))
        tl = a[nF:nF + len(self.tools_allowed)]
        wl = a[nF + len(self.tools_allowed):nF + len(self.tools_allowed) + self.n_wells]
        rinse = a[-1] > 0
        tool = self.tools_allowed[int(np.argmax(tl))]
        pw, ph = self.machine.cfg.layout.paper_size
        u = lambda v: 0.5 * (v + 1.0)
        path = [(u(f[f"x{i}"]) * pw, u(f[f"y{i}"]) * ph) for i in range(4)]
        pressure = [u(f["p0"]), u(f["p1"]), u(f["p2"])]
        speed = 5.0 + u(f["speed"]) * 115.0
        reload = None
        if self.machine.cfg.tools[tool].kind == "brush":
            dip = u(f["dip"]) * 2.5
            blot = max(u(f["blot"]) * 3.0 - 0.5, 0.0)
            if dip >= 0.25 or rinse:
                reload = Reload(rinse=bool(rinse), wells=[(int(np.argmax(wl)), float(dip))] if dip >= 0.25 else [],
                                blot=float(blot))
        return Stroke(tool, path, pressure, speed, reload)

    def _penalty(self, rep: ExecReport) -> float:
        p = self.pen
        return (p.crash * rep.crashes + p.ferrule * rep.ferrule_hits + p.lead_break * rep.lead_breaks +
                p.gcode_error * len(rep.errors) + p.endstop * rep.endstop_clamps +
                p.bed_stain * rep.off_paper_marks + p.per_second * rep.duration)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        rng = self.np_random
        cfg = randomize_config(self.base_cfg, rng, self.dr)
        self.machine = PaintingMachine(cfg, np.random.default_rng(int(rng.integers(2 ** 63))))
        # The compiler uses the probed mesh (G29) and nominal tool parameters, never the hidden
        # randomised ones: exactly the information available on the real machine.
        self.compiler = StrokeCompiler(self.base_cfg, bed_mesh=self.machine.bed_mesh())
        self.compiler.current_tool = self.machine.tool
        target = None
        if options and options.get("target") is not None:
            target = np.asarray(options["target"], np.uint8)
        elif self.target_fn is not None:
            target = self.target_fn(rng)
        self.target = target
        if target is not None:
            self.objective = self.objective_fn(target)
            self._target_small = to_uint8(resize_linear(
                srgb_to_linear(target.astype(np.float64) / 255.0), self.obs_size))
        else:
            self.objective = BlankCanvasPenalty(self.machine.canvas.paper_rgb)
            self._target_small = np.zeros((self.obs_size, self.obs_size, 3), np.uint8)
        self.steps = 0
        lin = self._canvas_img()
        self.loss0 = max(float(self.objective(lin)), 1e-6)
        self.loss = self.loss0
        return self._obs(lin), {"loss": self.loss}

    def step(self, action):
        assert self.machine is not None, "call reset() first"
        self.steps += 1
        invalid = 0
        info: Dict = {}
        try:
            if isinstance(action, Stroke) or (isinstance(action, (list, tuple)) and action and
                                               all(isinstance(a, Stroke) for a in action)):
                strokes = [action] if isinstance(action, Stroke) else list(action)
                self.compiler.current_tool = self.machine.tool
                program = self.compiler.compile(strokes)
            elif self.action_mode == "stroke":
                program = self.compiler.compile([self.decode_stroke(action)])
            elif self.action_mode == "strokes_json":
                strokes = strokes_from_json(action) if isinstance(action, str) else list(action)
                self.compiler.current_tool = self.machine.tool
                program = self.compiler.compile(strokes)
                info["n_strokes"] = len(strokes)
            elif self.action_mode == "gcode":
                program = str(action)
            else:
                raise ValueError(self.action_mode)
        except (ValueError, KeyError, TypeError, IndexError) as e:
            invalid = 1
            program = ""
            info["invalid_action"] = str(e)
        rep = self.machine.run_gcode(program) if program else ExecReport()
        self.compiler.current_tool = self.machine.tool
        lin = self._canvas_img()
        new_loss = float(self.objective(lin))
        reward = (self.loss - new_loss) / self.loss0 - self._penalty(rep) - self.pen.invalid_action * invalid
        self.loss = new_loss
        truncated = self.steps >= self.max_steps
        if truncated and self.dry_at_end:
            self.machine.idle(900.0)
            lin = self._canvas_img()
            dried = float(self.objective(lin))
            reward += (self.loss - dried) / self.loss0
            self.loss = dried
        info.update({"loss": self.loss, "loss0": self.loss0, "report": rep, "machine_time": self.machine.time})
        return self._obs(lin), float(reward), False, truncated, info

    def step_stroke(self, stroke: Stroke):
        return self.step(stroke)

    def render(self):
        return to_uint8(self._canvas_img())

    # ------------------------------------------------------------------ state cloning (search / GRPO)
    def get_state(self) -> dict:
        return {"machine": self.machine.state_dict(), "steps": self.steps, "loss": self.loss,
                "compiler_tool": self.compiler.current_tool}

    def snapshot(self) -> dict:
        """Everything needed to rebuild this exact episode state in another process (GRPO workers)."""
        m = self.machine
        return {"base_cfg": self.base_cfg, "cfg": m.cfg, "state": self.get_state(),
                "tooth": m.canvas.tooth, "tooth_flow": m.canvas.tooth_flow,
                "warp": (m._warp_coef, m._warp_scale, m._warp_offset),
                "target": self.target, "loss0": self.loss0, "max_steps": self.max_steps,
                "obs_size": self.obs_size, "tools_allowed": self.tools_allowed}

    @classmethod
    def from_snapshot(cls, snap: dict, **kw) -> "PaintEnv":
        env = cls(snap["base_cfg"], obs_size=snap["obs_size"], max_steps=snap["max_steps"],
                  tools_allowed=snap["tools_allowed"], domain_randomization=0.0, **kw)
        env.machine = PaintingMachine(snap["cfg"], np.random.default_rng(0))
        m = env.machine
        m._warp_coef, m._warp_scale, m._warp_offset = snap["warp"]
        m.canvas.tooth = snap["tooth"].copy()
        m.canvas.tooth_flow = snap["tooth_flow"].copy()
        env.compiler = StrokeCompiler(snap["base_cfg"], bed_mesh=m.bed_mesh())
        env.target = snap["target"]
        if env.target is not None:
            env.objective = env.objective_fn(env.target)
            env._target_small = to_uint8(resize_linear(srgb_to_linear(env.target.astype(np.float64) / 255.0),
                                                       env.obs_size))
        else:
            env.objective = BlankCanvasPenalty(m.canvas.paper_rgb)
            env._target_small = np.zeros((env.obs_size, env.obs_size, 3), np.uint8)
        env.loss0 = snap["loss0"]
        env.set_state(snap["state"])
        return env

    def set_state(self, st: dict) -> None:
        self.machine.load_state(st["machine"])
        self.steps = st["steps"]
        self.loss = st["loss"]
        self.compiler.current_tool = st["compiler_tool"]
