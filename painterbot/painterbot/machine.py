"""The virtual modified Ender 3: G-code in, physically simulated paper out.

Couples   gcode.GCodeInterpreter -> motion.MotionSystem (planner + compliance)
       -> tool contact mechanics (spring-loaded holder in series with the tool)
       -> brush / pencil / pen media models (canvas.py)
       -> stations: pigment pans, rinse cup, towel, tool rack.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from numba import njit

from .canvas import Canvas, brush_stamp, graphite_stamp, ink_stamp
from .config import (PENCIL_GRADES, BrushConfig, PenConfig, PencilConfig, SimConfig, Station)
from .gcode import GCodeInterpreter
from .motion import MotionSystem, Trajectory
from .optics import PigmentSet

CRASH_FORCE = 40.0  # N transmitted when the holder bottoms out (Z stepper stall region)


# ======================================================================================
# tool states
# ======================================================================================
@dataclass
class BrushState:
    water: float = 0.0                      # mm^3 in the tuft
    conc: np.ndarray = None                 # (P,) pigment amount per mm^3
    tip: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def copy(self) -> "BrushState":
        return BrushState(self.water, self.conc.copy(), self.tip.copy())


@dataclass
class PencilState:
    radius: float
    broken: bool = False
    worn: float = 0.0

    def copy(self) -> "PencilState":
        return PencilState(self.radius, self.broken, self.worn)


@dataclass
class ExecReport:
    duration: float = 0.0
    errors: List[str] = field(default_factory=list)
    endstop_clamps: int = 0
    crashes: int = 0                 # holder bottomed out / tool driven into a rim
    ferrule_hits: int = 0            # brush pressed beyond its hair length
    lead_breaks: int = 0
    paper_contact_time: float = 0.0
    water_to_paper: float = 0.0      # mm^3
    stations_visited: List[str] = field(default_factory=list)
    off_paper_marks: int = 0         # contact on the bed outside the paper (stains the bed)


# ======================================================================================
# numba helpers
# ======================================================================================
@njit(cache=True)
def _brush_dynamics(x, y, comp, dt, bend_gain, hair_len, tau, tip0x, tip0y):
    """Tip drag: in contact the bristle tip sticks to the paper (Coulomb friction) until the
    tuft is fully bent (|offset| = contact length), then slides. Out of contact it springs back."""
    n = x.shape[0]
    tx = np.empty(n)
    ty = np.empty(n)
    ox, oy = tip0x, tip0y
    decay = np.exp(-dt / tau)
    for i in range(n):
        if i > 0:
            vx = x[i] - x[i - 1]
            vy = y[i] - y[i - 1]
        else:
            vx = 0.0
            vy = 0.0
        c = comp[i]
        if c > 0.0:
            ox -= vx
            oy -= vy
            lmax = min(bend_gain * c, 0.9 * hair_len)
            m = np.sqrt(ox * ox + oy * oy)
            if m > lmax and m > 0.0:
                ox *= lmax / m
                oy *= lmax / m
        else:
            ox *= decay
            oy *= decay
        tx[i] = ox
        ty[i] = oy
    return tx, ty


@njit(cache=True)
def _stamp_schedule(ax, ay, bx, by, contact, t, min_move, max_dt):
    """Indices at which a footprint stamp is applied: whenever root or tip moved more than
    ``min_move`` or ``max_dt`` elapsed in contact. Returns (indices, dt_since_last, sliding_dist)."""
    n = ax.shape[0]
    idx = np.empty(n, np.int64)
    dts = np.empty(n)
    dss = np.empty(n)
    k = 0
    last = -1
    acc_s = 0.0
    for i in range(n):
        if contact[i] == 0:
            last = -1
            acc_s = 0.0
            continue
        if last < 0:
            idx[k] = i; dts[k] = t[1] - t[0] if n > 1 else 1e-3; dss[k] = 0.0; k += 1
            last = i
            continue
        acc_s += np.sqrt((ax[i] - ax[i - 1]) ** 2 + (ay[i] - ay[i - 1]) ** 2)
        mv = max(np.sqrt((ax[i] - ax[last]) ** 2 + (ay[i] - ay[last]) ** 2),
                 np.sqrt((bx[i] - bx[last]) ** 2 + (by[i] - by[last]) ** 2))
        if mv >= min_move or t[i] - t[last] >= max_dt:
            idx[k] = i; dts[k] = t[i] - t[last]; dss[k] = acc_s; k += 1
            last = i
            acc_s = 0.0
    return idx[:k], dts[:k], dss[:k]


# ======================================================================================
# machine
# ======================================================================================
class PaintingMachine:
    def __init__(self, cfg: SimConfig, rng: Optional[np.random.Generator] = None):
        self.cfg = cfg
        self.rng = rng if rng is not None else np.random.default_rng()
        lay = cfg.layout
        wells = [s for s in lay.stations if s.kind == "well"]
        extra = ["graphite"]
        if any(t.kind == "pen" for t in cfg.tools):
            extra += sorted({t.config.ink_pigment for t in cfg.tools if t.kind == "pen"})
        if cfg.medium.kind == "gouache":
            extra.append("titanium_white")
        self.pigments = PigmentSet([s.pigment for s in wells] + extra)
        self.stations: List[Station] = list(lay.stations)
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self, randomize: bool = False) -> None:
        cfg = self.cfg
        self.canvas = Canvas(cfg.layout.paper_size, cfg.px_per_mm, self.pigments, cfg.medium, self.rng)
        self.motion = MotionSystem(cfg.machine)
        self.interp = GCodeInterpreter(cfg.machine, len(cfg.tools))
        self.tool = 0
        P = len(self.pigments)
        self.brush: Dict[int, BrushState] = {}
        self.pencil: Dict[int, PencilState] = {}
        for i, slot in enumerate(cfg.tools):
            if slot.kind == "brush":
                self.brush[i] = BrushState(0.0, np.zeros(P))
            elif slot.kind == "pencil":
                self.pencil[i] = PencilState(slot.config.tip_radius0)
        self.cup_volume = 30000.0           # mm^3 of rinse water
        self.cup_pigment = np.zeros(P)      # amount dissolved in the cup
        self.time = 0.0
        # bed warp: low-order surface with the configured peak-to-valley
        pv = cfg.machine.bed_warp_pv
        c = self.rng.normal(size=6)
        self._warp_coef = c
        self._warp_scale = 1.0
        xs = np.linspace(0, 1, 9)
        X, Y = np.meshgrid(xs, xs)
        z = self._warp_raw(X, Y)
        span = z.max() - z.min()
        self._warp_scale = pv / span if span > 1e-9 else 0.0
        self._warp_offset = -z.min() * self._warp_scale
        self.stain_bed = 0

    def _warp_raw(self, u, v):
        c = self._warp_coef
        return c[0] * u + c[1] * v + c[2] * u * v + c[3] * u * u + c[4] * v * v + c[5] * u * u * v * v

    def bed_height(self, x, y):
        bx, by = self.cfg.machine.bed_size
        return self._warp_raw(np.asarray(x) / bx, np.asarray(y) / by) * self._warp_scale + self._warp_offset

    def bed_mesh(self, n: int = 5) -> np.ndarray:
        """What a G29 probe would measure (used by the compiler for mesh compensation)."""
        bx, by = self.cfg.machine.bed_size
        xs = np.linspace(15, bx - 15, n)
        ys = np.linspace(15, by - 15, n)
        X, Y = np.meshgrid(xs, ys)
        return np.stack([X, Y, self.bed_height(X, Y)], -1)

    def state_dict(self) -> dict:
        return {
            "canvas": self.canvas.snapshot(),
            "motion": (self.motion.cmd_pos.copy(), self.motion.state.copy(), self.motion.z_act,
                       self.motion.accel, self.motion.jd),
            "interp": self.interp.snapshot(),
            "tool": self.tool,
            "brush": {k: v.copy() for k, v in self.brush.items()},
            "pencil": {k: v.copy() for k, v in self.pencil.items()},
            "cup": (self.cup_volume, self.cup_pigment.copy()),
            "time": self.time,
        }

    def load_state(self, st: dict) -> None:
        self.canvas.restore(st["canvas"])
        cp, ms, za, acc, jd = st["motion"]
        self.motion.cmd_pos, self.motion.state, self.motion.z_act = cp.copy(), ms.copy(), za
        self.motion.accel, self.motion.jd = acc, jd
        self.interp.restore(st["interp"])
        self.tool = st["tool"]
        self.brush = {k: v.copy() for k, v in st["brush"].items()}
        self.pencil = {k: v.copy() for k, v in st["pencil"].items()}
        self.cup_volume, self.cup_pigment = st["cup"][0], st["cup"][1].copy()
        self.time = st["time"]

    # ------------------------------------------------------------------ geometry
    def _surfaces(self, x: np.ndarray, y: np.ndarray):
        """Surface height under each sample + region id (-1 bed, -2 paper, k station k)."""
        lay = self.cfg.layout
        z = self.bed_height(x, y)
        region = np.full(x.shape, -1, np.int64)
        ox, oy = lay.paper_origin
        pw, ph = lay.paper_size
        on_paper = (x >= ox) & (x <= ox + pw) & (y >= oy) & (y <= oy + ph)
        z = np.where(on_paper, z + lay.paper_thickness, z)
        region[on_paper] = -2
        rim_hit = np.zeros(x.shape, bool)
        rim_top = np.zeros(x.shape)
        for k, st in enumerate(self.stations):
            d = np.hypot(x - st.center[0], y - st.center[1])
            inside = d <= st.radius
            z = np.where(inside, st.surface_z, z)
            region[inside] = k
            ring = (d > st.radius) & (d <= st.radius + 2.0)
            rim_hit |= ring
            rim_top = np.where(ring, st.rim_z, rim_top)
        return z, region, rim_hit, rim_top

    # ------------------------------------------------------------------ execution
    def run_gcode(self, program: str) -> ExecReport:
        rep = ExecReport()
        parsed = self.interp.parse(program)
        rep.errors.extend(parsed.errors)
        rep.endstop_clamps = parsed.endstop_clamps
        traj, new_tool = self.motion.execute(parsed.ops, self.tool, self.cfg.layout.tool_rack_x,
                                             self.cfg.layout.tool_rack_y)
        if len(traj.t):
            self._simulate(traj, rep)
        self.tool = new_tool
        rep.duration = traj.duration
        self.time += traj.duration
        return rep

    def idle(self, seconds: float) -> None:
        """Let the painting dry without moving (equivalent to G4 at safe Z, but fast)."""
        self.canvas.fast_forward(seconds)
        self.time += seconds

    def _simulate(self, traj: Trajectory, rep: ExecReport) -> None:
        cfg = self.cfg
        x, y = traj.pos[:, 0], traj.pos[:, 1]
        offs = np.array([s.length_offset for s in cfg.tools] + [0.0])
        zt = traj.pos[:, 2] + offs[traj.tool]  # tool -1 (changing) maps to the trailing 0.0
        surf, region, rim_hit, rim_top = self._surfaces(x, y)
        delta = surf - zt                       # >0: tool tip would be below the surface
        hold = cfg.holder
        # rim collisions (tool moving through a container wall)
        rim_crash = rim_hit & (zt < rim_top)
        if rim_crash.any():
            rep.crashes += int(np.count_nonzero(np.diff(np.concatenate([[0], rim_crash.astype(np.int8)])) == 1))

        # process the trajectory in segments of constant tool
        tools = traj.tool
        bounds = np.flatnonzero(np.diff(tools)) + 1
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(tools)]])
        t_cursor = traj.t[0]
        for s0, s1 in zip(starts, ends):
            ti = int(tools[s0])
            if ti < 0:  # tool change in progress: only time passes
                self.canvas.advance(traj.t[s1 - 1] - t_cursor + cfg.machine.sim_dt)
                t_cursor = traj.t[s1 - 1] + cfg.machine.sim_dt
                if ti < 0 and s1 < len(tools):
                    nt = int(tools[s1])
                    if nt in self.pencil:  # the macro re-sharpens / replaces the pencil
                        pc = cfg.tools[nt].config
                        self.pencil[nt] = PencilState(pc.tip_radius0)
                continue
            slot = cfg.tools[ti]
            sl = slice(s0, s1)
            t_cursor = self._run_tool_segment(slot.kind, slot.config, ti, traj, sl, delta[sl], region[sl],
                                              t_cursor, rep)
        # remaining time after the last stamp
        self.canvas.advance(traj.t[-1] + cfg.machine.sim_dt - t_cursor)

    # ------------------------------------------------------------------ tools
    def _series_compression(self, delta: np.ndarray, k_tool: float):
        """Tool (stiffness k_tool) in series with the preloaded holder spring.
        Returns (tool deflection, force, holder bottomed-out mask)."""
        h = self.cfg.holder
        d = np.maximum(delta, 0.0)
        if np.isinf(k_tool):
            dt_ = np.zeros_like(d)
            dh = d
            F = np.where(d > 0, h.preload + h.stiffness * d, 0.0)
        else:
            below = k_tool * d <= h.preload
            dt_ = np.where(below, d, (h.stiffness * d + h.preload) / (k_tool + h.stiffness))
            dh = d - dt_
            F = k_tool * dt_
        crash = dh > h.travel
        F = np.where(crash, CRASH_FORCE, F)
        return dt_, F, crash

    def _count_events(self, mask: np.ndarray) -> int:
        if not mask.any():
            return 0
        return int(np.count_nonzero(np.diff(np.concatenate([[0], mask.astype(np.int8)])) == 1))

    def _run_tool_segment(self, kind, tc, ti, traj, sl, delta, region, t_cursor, rep) -> float:
        lay = self.cfg.layout
        ox, oy = lay.paper_origin
        t = traj.t[sl]
        x = traj.pos[sl, 0]
        y = traj.pos[sl, 1]
        dt = self.cfg.machine.sim_dt
        speed = np.hypot(traj.vel[sl, 0], traj.vel[sl, 1])
        h = self.canvas.h

        if kind == "brush":
            bc: BrushConfig = tc
            st = self.brush[ti]
            comp, F, crash = self._series_compression(delta, bc.stiffness)
            ferrule = comp > 0.95 * bc.hair_length
            rep.crashes += self._count_events(crash)
            rep.ferrule_hits += self._count_events(ferrule)
            tx, ty = _brush_dynamics(x, y, comp, dt, bc.bend_gain, bc.hair_length, bc.tip_relax_tau,
                                     st.tip[0], st.tip[1])
            st.tip = np.array([tx[-1], ty[-1]])
            contact_paper = (comp > 0) & (region == -2)
            rep.off_paper_marks += self._count_events((comp > 0) & (region == -1) & (st.water > 1.0))
            rep.paper_contact_time += float(np.count_nonzero(contact_paper)) * dt
            ra = np.clip(bc.belly_radius * np.sqrt(np.clip(comp / bc.full_spread_compression, 0, 1)),
                         bc.tip_radius, bc.belly_radius)
            # station interactions (wells / rinse cup / towel) are integrated in closed form over
            # runs of consecutive samples spent in one station, interleaved in time with the stamps
            runs = self._station_runs(region, comp, traj.pos[sl, 2] + self.cfg.tools[ti].length_offset)
            idx, dts, _ = _stamp_schedule(x - ox, y - oy, x - ox + tx, y - oy + ty,
                                          contact_paper.astype(np.int64), t, 0.35 * h, 0.02)
            lane_w = 2.0 * bc.belly_radius / np.sqrt(bc.bristle_count)
            seed = int(ti * 7919 + 13)
            mc = self.cfg.medium.paper
            events = [(int(r[0]), 0, r) for r in runs] + [(int(i), 1, k) for k, i in enumerate(idx)]
            events.sort(key=lambda e: (e[0], e[1]))
            for i, typ, payload in events:
                self.canvas.advance(t[i] - t_cursor)
                t_cursor = t[i]
                if typ == 0:
                    r0, r1, k_st = payload
                    m = slice(r0, r1)
                    self._station_brush(st, bc, k_st, comp[m], speed[m], (r1 - r0) * dt, rep)
                    continue
                k = payload
                if st.water <= 1e-6:
                    continue
                press = float(np.sqrt(max(F[i], 1e-4) / 0.1))
                w_before = st.water
                st.water = brush_stamp(self.canvas.w, self.canvas.wet, self.canvas.s, self.canvas.g,
                                       self.canvas.dep, self.canvas.top, self.canvas.tooth, h,
                                       self.cfg.medium.max_layers,
                                       x[i] - ox, y[i] - oy, float(ra[i]),
                                       x[i] - ox + tx[i], y[i] - oy + ty[i], bc.tip_radius,
                                       float(dts[k]), press, float(speed[i]),
                                       st.water, bc.capacity_ul, st.conc,
                                       bc.transfer_rate, bc.pickup_rate, 0.15, bc.scrub, mc.capacity,
                                       self.pigments.staining, lane_w, seed)
                rep.water_to_paper += max(w_before - st.water, 0.0)
            return t_cursor

        if kind == "pencil":
            pc: PencilConfig = tc
            st = self.pencil[ti]
            gdep, gcomp, gbreak = PENCIL_GRADES[pc.grade]
            comp, F, crash = self._series_compression(delta, np.inf)
            rep.crashes += self._count_events(crash)
            breaks = (F > min(gbreak, pc.break_force)) & (region == -2)
            if breaks.any() and not st.broken:
                rep.lead_breaks += 1
                st.broken = True
                st.radius = pc.max_tip_radius
            contact = (delta > 0) & (region == -2)   # rigid lead: the holder spring takes the compression
            rep.paper_contact_time += float(np.count_nonzero(contact)) * dt
            idx, dts, dss = _stamp_schedule(x - ox, y - oy, x - ox, y - oy, contact.astype(np.int64), t,
                                            0.3 * h, 0.05)
            gi = self.pigments.index["graphite"]
            for k, i in enumerate(idx):
                self.canvas.advance(t[i] - t_cursor)
                t_cursor = t[i]
                if dss[k] <= 0:
                    continue
                vol = graphite_stamp(self.canvas.dep, self.canvas.top, self.canvas.tooth, self.canvas.wet, h,
                                     x[i] - ox, y[i] - oy, st.radius, float(dss[k]), float(F[i]),
                                     gdep, gcomp, pc.deposit_rate, gi, 2.2)
                st.worn += vol
                st.radius = min(pc.tip_radius0 + pc.wear_rate * st.worn, pc.max_tip_radius)
            return t_cursor

        if kind == "pen":
            pn: PenConfig = tc
            comp, F, crash = self._series_compression(delta, np.inf)
            rep.crashes += self._count_events(crash)
            contact = (F >= pn.min_force) & (region == -2)
            rep.paper_contact_time += float(np.count_nonzero(contact)) * dt
            idx, dts, _ = _stamp_schedule(x - ox, y - oy, x - ox, y - oy, contact.astype(np.int64), t,
                                          0.3 * h, 0.02)
            pi = self.pigments.index[pn.ink_pigment]
            for k, i in enumerate(idx):
                self.canvas.advance(t[i] - t_cursor)
                t_cursor = t[i]
                vol = pn.flow_ul_per_s * float(dts[k])
                ink_stamp(self.canvas.w, self.canvas.wet, self.canvas.g, h, x[i] - ox, y[i] - oy,
                          pn.nib_radius, vol, pi, pn.ink_concentration)
                rep.water_to_paper += vol
            return t_cursor
        raise ValueError(kind)

    def _station_runs(self, region, comp, z_tip):
        """Runs [r0, r1) of consecutive samples during which the tuft is active in one station."""
        active = np.full(region.shape, -1, np.int64)
        for k, station in enumerate(self.stations):
            if station.kind == "water":
                m = (region == k) & (z_tip < station.liquid_z)
            else:
                m = (region == k) & (comp > 0)
            active[m] = k
        runs = []
        n = len(active)
        i = 0
        while i < n:
            if active[i] < 0:
                i += 1
                continue
            j = i
            while j < n and active[j] == active[i]:
                j += 1
            runs.append((i, j, int(active[i])))
            i = j
        return runs

    def _station_brush(self, st: BrushState, bc: BrushConfig, k: int, comp, speed, T: float, rep):
        med = self.cfg.medium
        station = self.stations[k]
        if station.name not in rep.stations_visited:
            rep.stations_visited.append(station.name)
        agit = float(np.mean(0.3 + np.minimum(speed / 20.0, 1.0)))
        if station.kind == "water":
            # tuft fills with water; pigment equilibrates with the (slowly dirtier) cup
            fill = 1.0 - np.exp(-T / 0.15)
            st.water += (bc.capacity_ul - st.water) * fill
            cup_c = self.cup_pigment / self.cup_volume
            mix = 1.0 - np.exp(-T * agit / med.rinse_tau)
            released = (st.conc - cup_c) * mix * st.water
            st.conc = st.conc - (st.conc - cup_c) * mix
            self.cup_pigment = np.maximum(self.cup_pigment + released, 0.0)
        elif station.kind == "towel":
            press = float(np.mean(np.sqrt(np.maximum(comp, 1e-3))))
            res = min(st.water, med.blot_residual * bc.capacity_ul)
            st.water = res + (st.water - res) * np.exp(-med.blot_rate * T * press)
        elif station.kind == "well":
            if st.water < 0.05 * bc.capacity_ul:
                return  # a dry tuft does not dissolve pan paint
            p = self.pigments.index[station.pigment]
            wet_frac = min(st.water / bc.capacity_ul, 1.0)
            rate = med.pan_load_rate * agit * wet_frac
            st.conc[p] += (med.pan_saturation - st.conc[p]) * (1.0 - np.exp(-rate * T))
            st.water *= np.exp(-0.05 * T)  # the pan wicks a little water out of the tuft
