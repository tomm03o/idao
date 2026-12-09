"""Strict G-code interpreter for the painting Ender 3 (Marlin dialect subset).

The same G-code is sent to the real printer, so this parser accepts exactly the
commands the firmware macros on the real machine implement (see
``docs/HARDWARE.md``) and reports everything else as an error instead of
silently ignoring it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import numpy as np

from .config import MachineConfig

_WORD = re.compile(r"([A-Za-z])\s*([-+]?(?:\d+\.?\d*|\.\d+))")


@dataclass
class Move:
    target: np.ndarray          # (3,) absolute mm, after soft-endstop clamping
    feed: float                 # requested mm/s
    rapid: bool = False         # G0


@dataclass
class Dwell:
    seconds: float


@dataclass
class ToolChange:
    tool: int


@dataclass
class SetAccel:
    accel: float


@dataclass
class SetJunction:
    jd: float


@dataclass
class Home:
    pass


Op = Union[Move, Dwell, ToolChange, SetAccel, SetJunction, Home]


@dataclass
class ParseResult:
    ops: List[Op] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    endstop_clamps: int = 0
    final_pos: Optional[np.ndarray] = None
    final_feed: float = 0.0


class GCodeInterpreter:
    """Stateful (modal) interpreter. Keeps position, units, positioning mode and
    feedrate across calls, like the firmware does across a serial session."""

    def __init__(self, machine: MachineConfig, n_tools: int):
        self.m = machine
        self.n_tools = n_tools
        self.pos = np.array([0.0, 0.0, machine.safe_z])
        self.absolute = True
        self.feed = 50.0  # mm/s
        self.homed = True

    def snapshot(self) -> Tuple[np.ndarray, bool, float]:
        return self.pos.copy(), self.absolute, self.feed

    def restore(self, snap: Tuple[np.ndarray, bool, float]) -> None:
        self.pos, self.absolute, self.feed = snap[0].copy(), snap[1], snap[2]

    def parse(self, program: str) -> ParseResult:
        res = ParseResult()
        lo = np.array([0.0, 0.0, self.m.z_min])
        hi = np.array(self.m.travel_max, dtype=float)
        for lineno, raw in enumerate(program.splitlines(), 1):
            line = raw.split(";", 1)[0]
            line = re.sub(r"\(.*?\)", "", line).strip()
            if not line:
                continue
            words = _WORD.findall(line)
            if not words:
                res.errors.append(f"line {lineno}: unparsable '{raw.strip()}'")
                continue
            letter, num = words[0][0].upper(), words[0][1]
            params = {w[0].upper(): float(w[1]) for w in words[1:]}
            code = f"{letter}{int(float(num))}" if letter in "GMT" else letter
            if letter == "N":  # line number prefix
                if len(words) < 2:
                    continue
                letter, num = words[1][0].upper(), words[1][1]
                code = f"{letter}{int(float(num))}"
                params = {w[0].upper(): float(w[1]) for w in words[2:]}
            try:
                self._exec(code, params, res, lo, hi)
            except ValueError as e:
                res.errors.append(f"line {lineno}: {e}")
        res.final_pos = self.pos.copy()
        res.final_feed = self.feed
        return res

    def _exec(self, code: str, p: dict, res: ParseResult, lo: np.ndarray, hi: np.ndarray) -> None:
        if code in ("G0", "G1"):
            if "F" in p:
                if p["F"] <= 0:
                    raise ValueError("non-positive feedrate")
                self.feed = p["F"] / 60.0
            tgt = self.pos.copy()
            for i, ax in enumerate("XYZ"):
                if ax in p:
                    tgt[i] = p[ax] if self.absolute else tgt[i] + p[ax]
            if "E" in p:
                raise ValueError("E axis is not connected on the painting machine")
            clamped = np.clip(tgt, lo, hi)
            if not np.allclose(clamped, tgt):
                res.endstop_clamps += 1
            if not np.allclose(clamped, self.pos):
                res.ops.append(Move(clamped, self.feed, rapid=(code == "G0")))
            self.pos = clamped
        elif code == "G4":
            secs = p.get("S", 0.0) + p.get("P", 0.0) / 1000.0
            if secs < 0:
                raise ValueError("negative dwell")
            res.ops.append(Dwell(secs))
        elif code == "G28":
            res.ops.append(Home())
            self.pos = np.array([0.0, 0.0, self.m.safe_z])
        elif code == "G90":
            self.absolute = True
        elif code == "G91":
            self.absolute = False
        elif code == "G21":
            pass  # millimetres: the only supported unit
        elif code == "G20":
            raise ValueError("inch units not supported")
        elif code == "G92":
            raise ValueError("G92 is disabled: the work coordinate system is fixed by calibration")
        elif code == "M6":
            t = int(p.get("T", -1))
            if not 0 <= t < self.n_tools:
                raise ValueError(f"tool T{t} does not exist")
            res.ops.append(ToolChange(t))
            self.pos = self.pos.copy()
            self.pos[2] = self.m.safe_z
        elif code.startswith("T"):
            raise ValueError("use 'M6 T<n>' for tool changes")
        elif code == "M204":
            a = p.get("P", p.get("S", None))
            if a is None or a <= 0:
                raise ValueError("M204 needs a positive P or S")
            res.ops.append(SetAccel(min(a, max(self.m.max_accel[:2]))))
        elif code == "M205":
            if "J" not in p or p["J"] <= 0:
                raise ValueError("M205 needs a positive J (junction deviation)")
            res.ops.append(SetJunction(min(p["J"], 0.3)))
        elif code in ("M400", "M117", "M84", "M18", "M17", "M82", "M83"):
            pass  # synchronisation / display / steppers: no effect on the simulation
        else:
            raise ValueError(f"unsupported command {code}")
