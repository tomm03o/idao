"""Stroke-level action language and its compiler to Ender 3 G-code.

The compiler is deterministic and is used unchanged for the simulator and for
the real printer, so every policy (RL agent, VLM) acts through exactly the same
interface on both.

Coordinates of strokes are in millimetres in the paper frame (origin at the
lower-left corner of the paper, x to the right, y away from the operator).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from .config import BrushConfig, PENCIL_GRADES, PenConfig, PencilConfig, SimConfig


@dataclass
class Reload:
    rinse: bool = False                              # swish in the water cup first
    wells: List[Tuple[int, float]] = field(default_factory=list)  # (well index, seconds) dips in order
    blot: float = 0.0                                # seconds of dabbing on the towel
    water: bool = False                              # dip in clean water without agitation (re-wet)


@dataclass
class Stroke:
    tool: int
    path: List[Tuple[float, float]]                  # >= 2 points, paper mm; smoothed by Catmull-Rom
    pressure: List[float]                            # per point in [0,1], interpolated along the path
    speed: float = 40.0                              # mm/s along the path
    reload: Optional[Reload] = None

    def to_json(self) -> dict:
        d = asdict(self)
        if self.reload is None:
            d.pop("reload")
        return d

    @staticmethod
    def from_json(d: dict) -> "Stroke":
        rl = d.get("reload")
        reload = None
        if rl is not None:
            reload = Reload(rinse=bool(rl.get("rinse", False)),
                            wells=[(int(w[0]), float(w[1])) for w in rl.get("wells", [])],
                            blot=float(rl.get("blot", 0.0)), water=bool(rl.get("water", False)))
        path = [(float(p[0]), float(p[1])) for p in d["path"]]
        pr = d.get("pressure", [0.5])
        if isinstance(pr, (int, float)):
            pr = [float(pr)]
        return Stroke(tool=int(d.get("tool", 0)), path=path, pressure=[float(v) for v in pr],
                      speed=float(d.get("speed", 40.0)), reload=reload)


def catmull_rom(points: np.ndarray, step: float) -> np.ndarray:
    """Centripetal-free uniform Catmull-Rom through the points, resampled every ~step mm."""
    if len(points) == 2:
        L = float(np.linalg.norm(points[1] - points[0]))
        n = max(int(np.ceil(L / step)), 1)
        u = np.linspace(0, 1, n + 1)[:, None]
        return points[0] * (1 - u) + points[1] * u
    P = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    out = [points[0]]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        L = float(np.linalg.norm(p2 - p1))
        n = max(int(np.ceil(L / step)), 1)
        for u in np.linspace(0, 1, n + 1)[1:]:
            u2, u3 = u * u, u * u * u
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
                              (-p0 + 3 * p1 - 3 * p2 + p3) * u3))
    return np.array(out)


class StrokeCompiler:
    def __init__(self, cfg: SimConfig, bed_mesh: Optional[np.ndarray] = None, hop: float = 1.5,
                 segment_mm: float = 1.0):
        self.cfg = cfg
        self.hop = hop
        self.seg = segment_mm
        self.ox, self.oy = cfg.layout.paper_origin
        self.pw, self.ph = cfg.layout.paper_size
        self.wells = [s for s in cfg.layout.stations if s.kind == "well"]
        self.water = next(s for s in cfg.layout.stations if s.kind == "water")
        self.towel = next(s for s in cfg.layout.stations if s.kind == "towel")
        self._mesh = None
        if bed_mesh is not None:
            pts = bed_mesh[..., :2].reshape(-1, 2)
            self._mesh = LinearNDInterpolator(pts, bed_mesh[..., 2].reshape(-1), fill_value=float(np.mean(bed_mesh[..., 2])))
        self.current_tool: Optional[int] = None
        self.zf = cfg.machine.max_feedrate[2]

    # ------------------------------------------------------------------ helpers
    def bed_z(self, x, y) -> np.ndarray:
        if self._mesh is None:
            return np.zeros(np.shape(x))
        return self._mesh(np.asarray(x), np.asarray(y))

    def paper_z(self, x, y):
        return self.bed_z(x, y) + self.cfg.layout.paper_thickness

    def compression_for(self, tool: int, p: np.ndarray) -> np.ndarray:
        """Map normalized pressure [0,1] to Z compression below the touching height."""
        slot = self.cfg.tools[tool]
        p = np.clip(p, 0.0, 1.0)
        hold = self.cfg.holder
        if slot.kind == "brush":
            bc: BrushConfig = slot.config
            # 0 -> the tip barely kisses the paper, 1 -> belly fully pressed (+20%)
            return 0.15 + p * 1.2 * bc.full_spread_compression
        if slot.kind == "pencil":
            pc: PencilConfig = slot.config
            fmax = 0.8 * min(PENCIL_GRADES[pc.grade][2], pc.break_force)
            F = 0.15 + p * (fmax - 0.15)
            return np.clip((F - hold.preload) / hold.stiffness, 0.05, 0.9 * hold.travel)
        if slot.kind == "pen":
            pn: PenConfig = slot.config
            F = pn.min_force + 0.05 + p * 0.5
            return np.clip((F - hold.preload) / hold.stiffness, 0.05, 0.9 * hold.travel)
        raise ValueError(slot.kind)

    @staticmethod
    def _g1(x=None, y=None, z=None, f=None) -> str:
        parts = ["G1"]
        if x is not None:
            parts.append(f"X{x:.3f}")
        if y is not None:
            parts.append(f"Y{y:.3f}")
        if z is not None:
            parts.append(f"Z{z:.3f}")
        if f is not None:
            parts.append(f"F{f * 60.0:.0f}")
        return " ".join(parts)

    def _circle(self, cx, cy, z, r, loops, speed) -> List[str]:
        out = []
        n = 12
        for k in range(int(max(loops, 1) * n) + 1):
            a = 2 * np.pi * k / n
            out.append(self._g1(cx + r * np.cos(a), cy + r * np.sin(a), z, speed))
        return out

    # ------------------------------------------------------------------ sequences
    def reload_gcode(self, rl: Reload) -> List[str]:
        safe = self.cfg.machine.safe_z
        g: List[str] = [f"G0 Z{safe:.3f} F{self.cfg.machine.max_feedrate[2] * 60:.0f}"]
        if rl.rinse or rl.water:
            w = self.water
            g.append(f"G0 X{w.center[0]:.3f} Y{w.center[1]:.3f} F9000")
            z = w.surface_z + 0.6
            g.append(self._g1(z=z, f=self.zf))
            if rl.rinse:
                g += self._circle(w.center[0], w.center[1], z, 6.0, 3, 60.0)
            else:
                g.append("G4 P400")
            g.append(self._g1(z=safe, f=self.zf))
        for wi, secs in rl.wells:
            if not 0 <= wi < len(self.wells):
                raise ValueError(f"well {wi} does not exist")
            wl = self.wells[wi]
            g.append(f"G0 X{wl.center[0]:.3f} Y{wl.center[1]:.3f} F9000")
            z = wl.surface_z - 1.8
            g.append(self._g1(z=z, f=self.zf))
            loops = max(secs / (2 * np.pi * 3.0 / 20.0), 1.0)
            g += self._circle(wl.center[0], wl.center[1], z, 3.0, loops, 20.0)
            g.append(self._g1(z=safe, f=self.zf))
        if rl.blot > 0:
            t = self.towel
            g.append(f"G0 X{t.center[0] - 6:.3f} Y{t.center[1]:.3f} F9000")
            g.append(self._g1(z=t.surface_z - 1.5, f=self.zf))
            n = max(int(rl.blot / 0.5), 1)
            for k in range(n):
                g.append(self._g1(t.center[0] + (6 if k % 2 == 0 else -6), t.center[1] + 0.8 * k, None, 25.0))
            g.append(self._g1(z=safe, f=self.zf))
        return g

    def stroke_gcode(self, s: Stroke) -> List[str]:
        if s.tool < 0 or s.tool >= len(self.cfg.tools):
            raise ValueError(f"tool {s.tool} does not exist")
        if len(s.path) < 2:
            raise ValueError("a stroke needs at least 2 points")
        g: List[str] = []
        if self.current_tool != s.tool:
            g.append(f"M6 T{s.tool}")
            self.current_tool = s.tool
        if s.reload is not None:
            if self.cfg.tools[s.tool].kind != "brush":
                raise ValueError("reload is only meaningful for brushes")
            g += self.reload_gcode(s.reload)
        pts = np.clip(np.asarray(s.path, float), [0.0, 0.0], [self.pw, self.ph])
        curve = catmull_rom(pts, self.seg)
        # pressure interpolated over normalised arc length
        seglen = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        u = seglen / max(seglen[-1], 1e-9)
        pr = np.asarray(s.pressure, float)
        if len(pr) == 1:
            pcurve = np.full(len(curve), pr[0])
        else:
            pcurve = np.interp(u, np.linspace(0, 1, len(pr)), pr)
        comp = self.compression_for(s.tool, pcurve)
        X = curve[:, 0] + self.ox
        Y = curve[:, 1] + self.oy
        Z = self.paper_z(X, Y) - comp
        zhop = float(self.paper_z(X[0], Y[0])) + self.hop
        speed = float(np.clip(s.speed, 2.0, 250.0))
        # travel at the current height (hop over paper, or safe Z coming from a station), then plunge
        g.append(f"G0 X{X[0]:.3f} Y{Y[0]:.3f} F9000")
        g.append(f"G0 Z{max(zhop, float(Z[0]) + 0.5):.3f} F{self.cfg.machine.max_feedrate[2] * 60:.0f}")
        g.append(self._g1(z=float(Z[0]), f=self.zf))
        for i in range(1, len(curve)):
            g.append(self._g1(float(X[i]), float(Y[i]), float(Z[i]), speed))
        zend = float(self.paper_z(X[-1], Y[-1])) + self.hop
        g.append(self._g1(z=zend, f=self.zf))
        return g

    def compile(self, strokes: Sequence[Stroke]) -> str:
        lines = ["G90", "G21"]
        for s in strokes:
            lines += self.stroke_gcode(s)
        return "\n".join(lines) + "\n"


def strokes_from_json(text: str) -> List[Stroke]:
    """Parse the VLM output. Accepts a JSON list or an object with key 'strokes'; tolerates
    surrounding prose / markdown fences by extracting the outermost JSON value."""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        cand = [p[4:] if p.startswith("json") else p for p in parts[1::2]]
        t = cand[0] if cand else t
    start = min([i for i in (t.find("["), t.find("{")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON found")
    end = max(t.rfind("]"), t.rfind("}"))
    obj = json.loads(t[start:end + 1])
    if isinstance(obj, dict):
        obj = obj.get("strokes", [])
    return [Stroke.from_json(d) for d in obj]
