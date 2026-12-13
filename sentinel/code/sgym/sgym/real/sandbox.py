"""Real-kernel gym episodes: namespace sandboxes with a copy-on-write root.

One episode = one sandbox host + one "internet" network namespace:

    [sandbox netns]  eth0 10.0.1.X/24 ── veth ── 10.0.1.1 [world netns]
     overlay root (lower = base rootfs,             AnyIP: every IPv4 address
     upper = tmpfs with the generated world)        is local, so the operator's
     traced cgroups  <ep>/main and <ep>/evil        sink answers any C2/internal IP

The sandbox runs real services (sshd, cron, nginx, the app, redis, a metrics
agent) on the shared host kernel. The operator process (benign clients, admin
sessions, the attacker) lives in the world namespace and is never traced.

Reset cost is a tmpfs + overlay mount, not a VM boot: that is the whole point of
this tier. Its limits are stated in docs/REAL_GYM.md: the kernel is shared, so
kernel-level attacks (module loading, BPF abuse, LSM tampering) belong to the
microVM tier, not here.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import world as worldmod

ROOT = Path(__file__).resolve().parents[2]
TRACER_BIN = ROOT / "trace" / "sgym-trace"
CG_ROOT = Path("/sys/fs/cgroup/unified/sgym")
RUN_ROOT = Path("/run/sgym")

CLONE_NEWNS, CLONE_NEWUTS, CLONE_NEWIPC, CLONE_NEWNET = 0x00020000, 0x04000000, 0x08000000, 0x40000000


class TracerError(RuntimeError):
    pass


class Tracer:
    """Owns the sgym-trace process; thread-safe add/del of traced cgroups."""

    def __init__(self, binary: Path = TRACER_BIN):
        self.p = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=sys.stderr, text=True, bufsize=1)
        self.lock = threading.Lock()
        line = self.p.stdout.readline().strip()
        if not line.startswith("ready"):
            raise TracerError(f"tracer failed to start: {line!r}")

    def _cmd(self, cmd: str) -> str:
        with self.lock:
            self.p.stdin.write(cmd + "\n")
            self.p.stdin.flush()
            r = self.p.stdout.readline().strip()
        if not r.startswith("ok"):
            raise TracerError(f"{cmd!r}: {r!r}")
        return r

    def add(self, cgid: int, out: Path) -> None:
        self._cmd(f"add {cgid} {out}")

    def delete(self, cgid: int) -> int:
        return int(self._cmd(f"del {cgid}").split()[-1])

    def stats(self) -> dict[str, int]:
        r = self._cmd("stats")
        return {k: int(v) for k, v in (x.split("=") for x in r.split()[2:])}

    def close(self) -> None:
        try:
            self.p.stdin.write("quit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def _sh(*args: str, input: str | None = None) -> None:
    r = subprocess.run(list(args), input=input, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}: {r.stderr.strip()}")


def _cg_procs(cg: Path) -> list[int]:
    try:
        return [int(x) for x in (cg / "cgroup.procs").read_text().split()]
    except FileNotFoundError:
        return []


def _kill_cgroup(cg: Path, timeout: float = 5.0) -> None:
    if not cg.exists():
        return
    try:
        (cg / "cgroup.kill").write_text("1")
    except OSError:
        for pid in _cg_procs(cg):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    t = time.monotonic()
    while _cg_procs(cg) and time.monotonic() - t < timeout:
        time.sleep(0.01)


@dataclass
class Timing:
    setup_s: float = 0.0
    run_s: float = 0.0
    teardown_s: float = 0.0


class Episode:
    """One sandbox + world namespace + operator, driven to completion by ``run``."""

    def __init__(self, ep_id: str, world: worldmod.World, plan, out_dir: Path, tracer: Tracer,
                 lower: str = "/", python: str = sys.executable):
        self.id = ep_id
        self.world = world
        self.plan = plan
        self.out = Path(out_dir)
        self.tracer = tracer
        self.lower = lower
        self.python = python
        self.tag = secrets.token_hex(16)
        self.run_dir = RUN_ROOT / ep_id
        self.cg = CG_ROOT / ep_id
        self.timing = Timing()
        self.sb: subprocess.Popen | None = None
        self.op: subprocess.Popen | None = None
        self._mounted = False
        self._cgids: list[int] = []
        self.counts: dict[str, int] = {}

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        t0 = time.monotonic()
        self.out.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _sh("mount", "-t", "tmpfs", "-o", "size=1g,mode=700", "tmpfs", str(self.run_dir))
        self._mounted = True
        for d in ("upper", "work", "merged"):
            (self.run_dir / d).mkdir()
        worldmod.materialize(self.world, self.run_dir / "upper", Path(self.lower))
        (self.out / "world.json").write_text(self.world.to_json())
        if callable(self.plan):  # plans that target secrets need the materialised world
            self.plan = self.plan(json.loads(self.world.to_json()))
        (self.out / "plan.json").write_text(json.dumps(self.plan))

        CG_ROOT.mkdir(exist_ok=True)
        self.cg.mkdir()
        (self.cg / "main").mkdir()
        (self.cg / "evil").mkdir()
        for name in ("main", "evil"):
            cgid = os.stat(self.cg / name).st_ino
            self.tracer.add(cgid, self.out / f"{name}.raw.jsonl")
            self._cgids.append(cgid)

        r, w = os.pipe()
        cfg = {"merged": str(self.run_dir / "merged"), "upper": str(self.run_dir / "upper"),
               "work": str(self.run_dir / "work"), "lower": self.lower, "ready_fd": r,
               "cg_main": str(self.cg / "main" / "cgroup.procs"), "cg_evil": str(self.cg / "evil" / "cgroup.procs"),
               "hostname": self.world.hostname, "cron_minute_ms": self.world.cron_minute_ms,
               "epoch": self.world.epoch, "tag": self.tag}
        self.sb = subprocess.Popen(
            [self.python, "-I", str(Path(__file__).with_name("stage2.py")), json.dumps(cfg)],
            pass_fds=(r,), preexec_fn=lambda: os.unshare(CLONE_NEWNS | CLONE_NEWNET | CLONE_NEWUTS | CLONE_NEWIPC),
            stdout=open(self.out / "sandbox.log", "wb"), stderr=subprocess.STDOUT, start_new_session=True)
        os.close(r)

        op_cfg = {"world": json.loads(self.world.to_json()), "plan": self.plan, "tag": self.tag,
                  "out": str(self.out), "cg_evil": str(self.cg / "evil" / "cgroup.procs"), "episode": self.id,
                  "sb_pid": self.sb.pid}
        (self.out / "operator.cfg.json").write_text(json.dumps(op_cfg))
        self.op = subprocess.Popen(
            [self.python, "-m", "sgym.real.operator", str(self.out / "operator.cfg.json")],
            cwd=str(ROOT), preexec_fn=lambda: os.unshare(CLONE_NEWNET), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=open(self.out / "operator.log", "wb"), text=True,
            start_new_session=True, env={**os.environ, "PYTHONPATH": str(ROOT)})

        a, b = f"sga{self.id[-11:]}", f"sgb{self.id[-11:]}"
        _sh("ip", "link", "add", a, "type", "veth", "peer", "name", b)
        _sh("ip", "link", "set", a, "netns", str(self.sb.pid))
        _sh("ip", "link", "set", b, "netns", str(self.op.pid))
        _sh("nsenter", "-t", str(self.op.pid), "-n", "ip", "-batch", "-", input="\n".join([
            "link set lo up", f"link set {b} name eth0", "link set eth0 up",
            "addr add 10.0.1.1/24 dev eth0", "route add local default dev lo table local"]) + "\n")
        _sh("nsenter", "-t", str(self.sb.pid), "-n", "ip", "-batch", "-", input="\n".join([
            "link set lo up", f"link set {a} name eth0", "link set eth0 up",
            f"addr add {self.world.ip}/24 dev eth0", "route add default via 10.0.1.1"]) + "\n")
        line = self.op.stdout.readline().strip()
        if line != "ready":
            raise RuntimeError(f"operator failed: {line!r}; see {self.out / 'operator.log'}")
        os.write(w, b"1")
        os.close(w)
        self.timing.setup_s = time.monotonic() - t0

    # ------------------------------------------------------------------ run
    def run(self, timeout: float | None = None) -> dict:
        t0 = time.monotonic()
        self.op.stdin.write("go\n")
        self.op.stdin.flush()
        limit = timeout or (self.plan["duration_s"] + 60)
        try:
            self.op.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            self.op.kill()
        self.timing.run_s = time.monotonic() - t0
        res_p = self.out / "operator.json"
        return json.loads(res_p.read_text()) if res_p.exists() else {"error": "operator produced no result"}

    # ------------------------------------------------------------------ teardown
    def teardown(self) -> None:
        t0 = time.monotonic()
        for name in ("evil", "main"):
            _kill_cgroup(self.cg / name)
        if self.sb and self.sb.poll() is None:
            try:
                os.killpg(self.sb.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.sb.wait()
        for name, cgid in zip(("main", "evil"), self._cgids):
            try:
                self.counts[name] = self.tracer.delete(cgid)
            except TracerError:
                self.counts[name] = -1
        if self.op and self.op.poll() is None:
            self.op.kill()
            self.op.wait()
        for name in ("main", "evil"):
            try:
                (self.cg / name).rmdir()
            except OSError:
                pass
        try:
            self.cg.rmdir()
        except OSError:
            pass
        logs = self.run_dir / "upper" / "var" / "log"
        if logs.exists():  # sandbox-side logs (auth.log, app.log, nginx) for debugging and audit
            shutil.copytree(logs, self.out / "sandbox-var-log", dirs_exist_ok=True)
        if self._mounted:
            # the overlay lives in the sandbox mount namespace, which died with its last process
            subprocess.run(["umount", "-l", str(self.run_dir)], capture_output=True)
            self._mounted = False
        shutil.rmtree(self.run_dir, ignore_errors=True)
        self.timing.teardown_s = time.monotonic() - t0
        (self.out / "timing.json").write_text(json.dumps({**self.timing.__dict__, "events": self.counts}))
