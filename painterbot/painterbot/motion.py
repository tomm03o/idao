"""Marlin-style motion planner + structural dynamics of the Ender 3.

Pipeline:  G-code ops  ->  look-ahead planner (junction deviation, trapezoids)
           ->  commanded stepper position sampled at ``sim_dt``
           ->  per-axis 2nd-order belt/frame compliance (X, Y) and Z backlash
           ->  actual tool-tip position relative to the bed.

The planner reproduces Marlin 2.x ``Planner::_buffer_steps`` / ``recalculate``:
per-block nominal speed and acceleration limited axis-wise, junction speed from
junction deviation, reverse + forward passes, trapezoid generation. The buffer
is assumed to drain fully at the end of each submitted program and at every
dwell / tool change (Marlin waits for the queue there too).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from numba import njit
from scipy.linalg import expm

from .config import AxisDynamics, MachineConfig
from .gcode import Dwell, Home, Move, Op, SetAccel, SetJunction, ToolChange


@dataclass
class Trajectory:
    t: np.ndarray            # (N,) seconds from the start of the program
    cmd: np.ndarray          # (N,3) commanded (stepper) position
    pos: np.ndarray          # (N,3) actual tool-tip position after compliance
    vel: np.ndarray          # (N,3) actual velocity
    tool: np.ndarray         # (N,) active tool index (-1 while the tool is being changed)
    duration: float


@dataclass
class _Block:
    p0: np.ndarray
    p1: np.ndarray
    length: float
    unit: np.ndarray
    v_nom: float
    accel: float
    v_entry_max: float = 0.0
    v_entry: float = 0.0
    v_exit: float = 0.0


def _axis_limited(unit: np.ndarray, limits: Sequence[float], requested: float) -> float:
    v = requested
    for i in range(3):
        a = abs(unit[i])
        if a > 1e-9:
            v = min(v, limits[i] / a)
    return v


def plan_blocks(moves: List[Move], start: np.ndarray, m: MachineConfig, accel: float, jd: float) -> List[_Block]:
    blocks: List[_Block] = []
    prev = start.astype(float).copy()
    for mv in moves:
        d = mv.target - prev
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            continue
        u = d / L
        feed = max(mv.feed, m.min_planner_speed)
        if mv.rapid:
            feed = max(feed, 0.0)
        v_nom = _axis_limited(u, m.max_feedrate, feed)
        a = _axis_limited(u, m.max_accel, accel)
        blocks.append(_Block(prev.copy(), mv.target.copy(), L, u, v_nom, a))
        prev = mv.target.copy()

    vmin = m.min_planner_speed
    for i, b in enumerate(blocks):
        if i == 0:
            b.v_entry_max = vmin
            continue
        pu = blocks[i - 1].unit
        cos_theta = -float(np.dot(pu, b.unit))
        if cos_theta > 0.999999:
            vj = vmin
        elif cos_theta < -0.999999:
            vj = np.inf
        else:
            sin_half = np.sqrt(max(0.5 * (1.0 - cos_theta), 0.0))
            # Marlin limits the junction acceleration by the axes of the junction unit vector
            ju = b.unit - pu
            nj = np.linalg.norm(ju)
            aj = _axis_limited(ju / nj, m.max_accel, accel) if nj > 1e-9 else b.accel
            vj = np.sqrt(aj * jd * sin_half / (1.0 - sin_half))
        b.v_entry_max = max(vmin, min(vj, b.v_nom, blocks[i - 1].v_nom))

    # reverse pass
    n = len(blocks)
    next_entry = vmin
    for i in range(n - 1, -1, -1):
        b = blocks[i]
        b.v_exit = next_entry
        b.v_entry = min(b.v_entry_max, np.sqrt(b.v_exit ** 2 + 2.0 * b.accel * b.length))
        next_entry = b.v_entry
    # forward pass
    for i in range(n):
        b = blocks[i]
        if i == 0:
            b.v_entry = min(b.v_entry, vmin)
        else:
            b.v_entry = min(b.v_entry, blocks[i - 1].v_exit)
        reach = np.sqrt(b.v_entry ** 2 + 2.0 * b.accel * b.length)
        b.v_exit = min(b.v_exit, reach)
        if i + 1 < n:
            blocks[i + 1].v_entry = min(blocks[i + 1].v_entry, b.v_exit)
    return blocks


def _trapezoid(b: _Block):
    """Returns (t_acc, t_cruise, t_dec, v_peak)."""
    v0, v1, a, L = b.v_entry, b.v_exit, b.accel, b.length
    vc = b.v_nom
    da = max(vc * vc - v0 * v0, 0.0) / (2 * a)
    dd = max(vc * vc - v1 * v1, 0.0) / (2 * a)
    if da + dd > L:
        vp2 = (2 * a * L + v0 * v0 + v1 * v1) / 2.0
        vc = np.sqrt(max(vp2, max(v0, v1) ** 2))
        da = max(vc * vc - v0 * v0, 0.0) / (2 * a)
        dd = max(L - da, 0.0)
        tc = 0.0
    else:
        tc = (L - da - dd) / vc
    ta = max(vc - v0, 0.0) / a
    td = max(vc - v1, 0.0) / a
    return ta, tc, td, vc


def sample_blocks(blocks: List[_Block], dt: float, t0: float):
    """Exact sampling of the piecewise trapezoidal profile on a global time grid."""
    if not blocks:
        return np.zeros(0), np.zeros((0, 3))
    segs = []
    T = t0
    for b in blocks:
        ta, tc, td, vc = _trapezoid(b)
        segs.append((T, ta, tc, td, vc, b))
        T += ta + tc + td
    t_grid = np.arange(np.ceil(t0 / dt) * dt, T + 1e-12, dt)
    out = np.empty((len(t_grid), 3))
    k = 0
    for (Ts, ta, tc, td, vc, b) in segs:
        Te = Ts + ta + tc + td
        j = k
        while j < len(t_grid) and t_grid[j] <= Te + 1e-12:
            j += 1
        tt = t_grid[k:j] - Ts
        a = b.accel
        v0, v1 = b.v_entry, b.v_exit
        s = np.where(
            tt < ta, v0 * tt + 0.5 * a * tt * tt,
            np.where(tt < ta + tc, v0 * ta + 0.5 * a * ta * ta + vc * (tt - ta),
                     v0 * ta + 0.5 * a * ta * ta + vc * tc + vc * (tt - ta - tc) - 0.5 * a * (tt - ta - tc) ** 2))
        s = np.clip(s, 0.0, b.length)
        out[k:j] = b.p0[None, :] + s[:, None] * b.unit[None, :]
        k = j
    if k < len(t_grid):
        out[k:] = blocks[-1].p1
    return t_grid, out


def _discretize(dyn: AxisDynamics, dt: float):
    w = 2 * np.pi * dyn.natural_freq_hz
    z = dyn.damping_ratio
    A = np.array([[0.0, 1.0], [-w * w, -2 * z * w]])
    B = np.array([[0.0], [w * w]])
    M = np.zeros((3, 3))
    M[:2, :2] = A * dt
    M[:2, 2:] = B * dt
    E = expm(M)
    return E[:2, :2].copy(), E[:2, 2].copy()


@njit(cache=True)
def _filter_axis(cmd, Ad, Bd, x0, v0):
    n = cmd.shape[0]
    pos = np.empty(n)
    vel = np.empty(n)
    x, v = x0, v0
    for i in range(n):
        u = cmd[i]
        xn = Ad[0, 0] * x + Ad[0, 1] * v + Bd[0] * u
        vn = Ad[1, 0] * x + Ad[1, 1] * v + Bd[1] * u
        x, v = xn, vn
        pos[i] = x
        vel[i] = v
    return pos, vel


@njit(cache=True)
def _backlash(cmd, z0, half_gap):
    n = cmd.shape[0]
    out = np.empty(n)
    z = z0
    for i in range(n):
        c = cmd[i]
        if c - z > half_gap:
            z = c - half_gap
        elif z - c > half_gap:
            z = c + half_gap
        out[i] = z
    return out


class MotionSystem:
    """Holds the persistent physical state of the gantry between programs."""

    def __init__(self, m: MachineConfig, z_backlash: float = 0.04):
        self.m = m
        self.accel = m.default_accel
        self.jd = m.junction_deviation
        self.z_half_gap = 0.5 * z_backlash
        self.set_dynamics(m.dynamics_x, m.dynamics_y)
        self.reset(np.array([0.0, 0.0, m.safe_z]))

    def set_dynamics(self, dx: AxisDynamics, dy: AxisDynamics) -> None:
        self._dx = _discretize(dx, self.m.sim_dt)
        self._dy = _discretize(dy, self.m.sim_dt)

    def reset(self, pos: np.ndarray) -> None:
        self.cmd_pos = pos.astype(float).copy()
        self.state = np.array([[pos[0], 0.0], [pos[1], 0.0]])
        self.z_act = float(pos[2])

    def execute(self, ops: List[Op], tool: int, rack_xy: Optional[Sequence] = None, layout_rack_y: float = 228.0):
        """Run a list of ops. Returns (Trajectory, final_tool)."""
        dt = self.m.sim_dt
        ts, cmds, tools = [], [], []
        t = 0.0
        pending: List[Move] = []
        cur_tool = tool

        def flush():
            nonlocal t, pending
            if not pending:
                return
            blocks = plan_blocks(pending, self.cmd_pos, self.m, self.accel, self.jd)
            tg, cp = sample_blocks(blocks, dt, t)
            if len(tg):
                ts.append(tg); cmds.append(cp); tools.append(np.full(len(tg), cur_tool))
                t = float(tg[-1]) + dt
            self.cmd_pos = pending[-1].target.copy()
            pending = []

        def hold(seconds: float, tool_idx: int):
            nonlocal t
            n = int(round(seconds / dt))
            if n <= 0:
                return
            tg = t + dt * np.arange(n)
            ts.append(tg); cmds.append(np.repeat(self.cmd_pos[None, :], n, 0)); tools.append(np.full(n, tool_idx))
            t = float(tg[-1]) + dt

        for op in ops:
            if isinstance(op, Move):
                pending.append(op)
            elif isinstance(op, Dwell):
                flush(); hold(op.seconds, cur_tool)
            elif isinstance(op, SetAccel):
                flush(); self.accel = op.accel
            elif isinstance(op, SetJunction):
                flush(); self.jd = op.jd
            elif isinstance(op, Home):
                flush()
                pending = [Move(np.array([self.cmd_pos[0], self.cmd_pos[1], self.m.safe_z]), self.m.max_feedrate[2]),
                           Move(np.array([0.0, 0.0, self.m.safe_z]), 80.0)]
                flush()
            elif isinstance(op, ToolChange):
                flush()
                # macro: lift, go to the rack, swap (time), come back to the lift point
                lift = np.array([self.cmd_pos[0], self.cmd_pos[1], self.m.safe_z])
                back = lift.copy()
                seq = [Move(lift, self.m.max_feedrate[2])]
                if rack_xy is not None:
                    rx = rack_xy[min(op.tool, len(rack_xy) - 1)]
                    seq.append(Move(np.array([rx, layout_rack_y, self.m.safe_z]), 150.0))
                pending = seq; flush()
                hold(self.m.tool_change_time, -1)
                cur_tool = op.tool
                pending = [Move(back, 150.0)]; flush()
        flush()

        if not ts:
            empty = np.zeros((0, 3))
            return Trajectory(np.zeros(0), empty, empty, empty, np.zeros(0, int), 0.0), cur_tool
        t_all = np.concatenate(ts)
        cmd = np.concatenate(cmds)
        tool_arr = np.concatenate(tools).astype(np.int64)
        pos = np.empty_like(cmd)
        vel = np.empty_like(cmd)
        for ax, (Ad, Bd) in enumerate((self._dx, self._dy)):
            p, v = _filter_axis(cmd[:, ax].copy(), Ad, Bd, self.state[ax, 0], self.state[ax, 1])
            pos[:, ax], vel[:, ax] = p, v
            self.state[ax] = (p[-1], v[-1])
        pos[:, 2] = _backlash(cmd[:, 2].copy(), self.z_act, self.z_half_gap)
        vel[:, 2] = np.gradient(pos[:, 2], dt) if len(pos) > 1 else 0.0
        self.z_act = float(pos[-1, 2])
        return Trajectory(t_all, cmd, pos, vel, tool_arr, float(t_all[-1] + dt)), cur_tool
