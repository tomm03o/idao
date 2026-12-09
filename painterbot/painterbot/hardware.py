"""Stream painter G-code to the real Ender 3 (Marlin) over USB serial.

* line numbers + XOR checksums (``N<n> <cmd>*<cs>``) with Resend handling, ``ok`` flow control;
* ``M6 T<n>`` is expanded on the host (stock Marlin has no tool changer): lift to safe Z, park at
  the tool rack position, ``M0`` pause with a prompt for the operator (or a magnetic swap), resume;
* refuses commands the simulator does not model, so what runs on paper is what was trained on.

  python -m painterbot.hardware --port /dev/ttyUSB0 --file calib.gcode [--dry-run]
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from typing import Iterable, Iterator, List, Optional

from .config import SimConfig
from .gcode import GCodeInterpreter


def checksum(line: str) -> int:
    cs = 0
    for ch in line:
        cs ^= ord(ch)
    return cs & 0xFF


def expand_program(program: str, cfg: SimConfig) -> List[str]:
    """Validate with the simulator's interpreter, then expand host-side macros."""
    gi = GCodeInterpreter(cfg.machine, len(cfg.tools))
    res = gi.parse(program)
    if res.errors:
        raise ValueError("program rejected by the simulator's interpreter:\n  " + "\n  ".join(res.errors[:20]))
    out: List[str] = ["G21", "G90", f"M204 P{cfg.machine.default_accel:.0f} T{cfg.machine.default_accel:.0f}",
                      f"M205 J{cfg.machine.junction_deviation:.3f}"]
    zf = cfg.machine.max_feedrate[2] * 60
    for raw in program.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^M0*6\s+T(\d+)$", line, re.I)
        if m:
            t = int(m.group(1))
            rx = cfg.layout.tool_rack_x[min(t, len(cfg.layout.tool_rack_x) - 1)]
            out += ["M400", f"G0 Z{cfg.machine.safe_z:.3f} F{zf:.0f}",
                    f"G0 X{rx:.3f} Y{cfg.layout.tool_rack_y:.3f} F9000", "M400",
                    f"M117 Mount tool {t} ({cfg.tools[t].config.name})", f"M0 Mount tool {t}, then click"]
            continue
        out.append(line)
    out.append("M400")
    return out


class MarlinLink:
    def __init__(self, port: str, baud: int = 115200, timeout: float = 30.0):
        import serial  # pyserial
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.timeout = timeout
        self.n = 0
        self.sent: dict = {}
        time.sleep(2.0)  # the Ender's board resets when the port opens
        self._drain()
        body = "N0 M110 N0"  # reset the firmware line counter
        self.ser.write(f"{body}*{checksum(body)}\n".encode("ascii"))
        self._wait_ok()

    def _drain(self) -> None:
        t = time.time()
        while time.time() - t < 3.0:
            if not self.ser.readline():
                break

    def _send_raw(self, cmd: str) -> None:
        self.n += 1
        body = f"N{self.n} {cmd}"
        self.sent[self.n] = cmd
        self.ser.write(f"{body}*{checksum(body)}\n".encode("ascii"))
        self._wait_ok()

    def _wait_ok(self) -> None:
        t = time.time()
        while True:
            resp = self.ser.readline().decode("ascii", "replace").strip()
            if not resp:
                # busy: processing / M0 pause keeps the link alive with "busy:" lines
                if time.time() - t > self.timeout:
                    raise TimeoutError("no 'ok' from the printer")
                continue
            t = time.time()
            if resp.startswith("ok"):
                return
            if resp.lower().startswith(("resend", "rs")):
                n = int(re.findall(r"\d+", resp)[0])
                for k in range(n, self.n + 1):
                    body = f"N{k} {self.sent[k]}"
                    self.ser.write(f"{body}*{checksum(body)}\n".encode("ascii"))
                continue
            if resp.startswith("Error") or "!!" in resp:
                raise RuntimeError(f"printer error: {resp}")
            if resp.startswith("echo:busy") or resp.startswith("busy"):
                continue
            print(f"< {resp}", file=sys.stderr)

    def send(self, lines: Iterable[str]) -> None:
        for i, l in enumerate(lines):
            self._send_raw(l)
            if i % 50 == 0:
                print(f"> {i} {l}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--file", required=True)
    ap.add_argument("--dry-run", action="store_true", help="validate + expand, print, do not open the port")
    a = ap.parse_args(argv)
    cfg = SimConfig()
    lines = expand_program(open(a.file).read(), cfg)
    if a.dry_run:
        print("\n".join(lines))
        return
    MarlinLink(a.port, a.baud).send(lines)


if __name__ == "__main__":
    main()
