"""Stato della macchina: CPU/RAM/disco (psutil), GPU (nvidia-smi), processi dei job, file GPU_LOCK."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Any

from .config import Settings
from .util import read_text, scrub

try:  # psutil e' opzionale: senza, la pagina mostra solo cio' che si puo' leggere in altro modo
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore

DEFAULT_PATTERNS = ["emergence", "velmind", "vel.cli", "vel_kaggle", "kaggle_run", "kaggle ", "phylo", "habitat",
                    "vllm", "veldash", "vel-specie", "vel_specie", "antigravity", "claude-work", "run_all", "ablation"]
GPU_FIELDS = ["index", "name", "utilization.gpu", "utilization.memory", "memory.used", "memory.total",
              "temperature.gpu", "power.draw", "power.limit", "clocks.sm", "fan.speed"]
HISTORY = 1800  # campioni (1 h a 2 s)


def _num(x: str) -> float | None:
    x = x.strip()
    if not x or x.startswith("[") or x.lower() in ("n/a", "not supported"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


class MachineSampler:
    def __init__(self, s: Settings) -> None:
        self.s = s
        self.lock = threading.RLock()
        self.hist: deque[dict[str, Any]] = deque(maxlen=HISTORY)
        self.latest: dict[str, Any] = {}
        self.procs: list[dict[str, Any]] = []
        self.gpu_ok: bool | None = None
        self.gpu_err: str | None = None
        self._gpu_retry = 0.0
        self._pobjs: dict[int, Any] = {}
        self._last_proc = 0.0
        self.patterns = [p.lower() for p in (DEFAULT_PATTERNS + list(s.proc_patterns))]
        self.stop = threading.Event()
        self.nvsmi = shutil.which("nvidia-smi")
        if psutil:
            psutil.cpu_percent(None)

    def start(self) -> None:
        threading.Thread(target=self._loop, name="veldash-machine", daemon=True).start()

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception as e:  # noqa: BLE001
                with self.lock:
                    self.latest["error"] = f"{type(e).__name__}: {e}"
            self.stop.wait(self.s.machine_interval)

    # ---------------------------------------------------------------- campionamento
    def _gpus(self) -> list[dict[str, Any]]:
        if not self.nvsmi:
            self.gpu_ok, self.gpu_err = False, "nvidia-smi non trovato nel PATH"
            return []
        if self.gpu_ok is False and time.time() < self._gpu_retry:
            return []
        try:
            r = subprocess.run([self.nvsmi, f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=8)
        except (OSError, subprocess.TimeoutExpired) as e:
            self.gpu_ok, self.gpu_err, self._gpu_retry = False, f"{type(e).__name__}: {e}", time.time() + 30
            return []
        if r.returncode != 0:
            self.gpu_ok, self.gpu_err = False, scrub((r.stderr or r.stdout).strip()[:300])
            self._gpu_retry = time.time() + 30
            return []
        self.gpu_ok, self.gpu_err = True, None
        out = []
        for line in r.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < len(GPU_FIELDS):
                continue
            v = [_num(x) for x in parts]
            out.append({"index": int(v[0] or 0), "name": parts[1], "util": v[2], "mem_util": v[3], "mem_used_mb": v[4],
                        "mem_total_mb": v[5], "temp_c": v[6], "power_w": v[7], "power_limit_w": v[8], "clock_mhz": v[9],
                        "fan": v[10]})
        return out

    def _gpu_apps(self) -> dict[int, float]:
        if not self.nvsmi or not self.gpu_ok:
            return {}
        try:
            r = subprocess.run([self.nvsmi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=8)
        except (OSError, subprocess.TimeoutExpired):
            return {}
        out: dict[int, float] = {}
        for line in r.stdout.strip().splitlines():
            a = [x.strip() for x in line.split(",")]
            if len(a) >= 2 and a[0].isdigit():
                m = _num(a[1])
                out[int(a[0])] = m if m is not None else -1.0
        return out

    def _processes(self) -> list[dict[str, Any]]:
        if not psutil:
            return []
        gpu_mem = self._gpu_apps()
        keep: list[dict[str, Any]] = []
        seen: set[int] = set()
        for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
            try:
                info = p.info
                cmd = " ".join(info.get("cmdline") or [])
                name = (info.get("name") or "").lower()
                low = (name + " " + cmd).lower()
                is_py = "python" in name or name in ("py.exe", "uv.exe", "kaggle.exe", "kaggle")
                is_job = is_py and any(pt in low for pt in self.patterns)
                if not (is_job or (self.s.all_gpu_procs and info["pid"] in gpu_mem)):
                    continue
                pid = info["pid"]
                seen.add(pid)
                po = self._pobjs.get(pid)
                if po is None or po.create_time() != info.get("create_time"):
                    po = self._pobjs[pid] = p
                    po.cpu_percent(None)
                cpu = po.cpu_percent(None)
                mem = po.memory_info().rss
                keep.append({"pid": pid, "name": info.get("name"), "cmd": scrub(cmd)[:400], "cpu": cpu,
                             "rss_mb": mem / 1e6, "threads": po.num_threads(), "since": info.get("create_time"),
                             "gpu_mem_mb": gpu_mem.get(pid)})
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                continue
        for pid in list(self._pobjs):
            if pid not in seen:
                del self._pobjs[pid]
        keep.sort(key=lambda x: -(x["cpu"] or 0))
        return keep[:40]

    def sample(self) -> None:
        now = time.time()
        snap: dict[str, Any] = {"t": now, "psutil": psutil is not None}
        if psutil:
            vm = psutil.virtual_memory()
            snap["cpu"] = psutil.cpu_percent(None)
            snap["cpu_cores"] = psutil.cpu_percent(None, percpu=True)
            snap["cpu_count"] = psutil.cpu_count(logical=True)
            snap["cpu_phys"] = psutil.cpu_count(logical=False)
            snap["mem"] = {"used_gb": (vm.total - vm.available) / 1e9, "total_gb": vm.total / 1e9, "percent": vm.percent}
            try:
                sw = psutil.swap_memory()
                snap["swap"] = {"used_gb": sw.used / 1e9, "total_gb": sw.total / 1e9, "percent": sw.percent}
            except OSError:
                pass
            try:
                la = psutil.getloadavg()
                snap["load"] = list(la)
            except (AttributeError, OSError):
                pass
            disks = []
            seen_d: set[str] = set()
            for src in self.s.sources():
                try:
                    anchor = src.path if src.path.exists() else src.path.parent
                    u = shutil.disk_usage(anchor)
                except OSError:
                    continue
                key = str(anchor.drive or anchor.anchor or anchor)
                if key in seen_d:
                    continue
                seen_d.add(key)
                disks.append({"path": key, "free_gb": u.free / 1e9, "total_gb": u.total / 1e9})
            snap["disks"] = disks
            try:
                bt = psutil.boot_time()
                snap["uptime_s"] = now - bt
            except OSError:
                pass
        snap["gpus"] = self._gpus()
        if now - self._last_proc >= 5.0:
            procs = self._processes()
            self._last_proc = now
            with self.lock:
                self.procs = procs
        with self.lock:
            self.latest = snap
            self.hist.append({"t": now, "cpu": snap.get("cpu"), "mem": (snap.get("mem") or {}).get("percent"),
                              "gpu": [{"util": g["util"], "mem": (100 * g["mem_used_mb"] / g["mem_total_mb"]) if g["mem_used_mb"] is not None and g["mem_total_mb"] else None,
                                       "temp": g["temp_c"], "power": g["power_w"]} for g in snap["gpus"]]})

    # ---------------------------------------------------------------- GPU_LOCK
    def gpu_lock(self) -> dict[str, Any]:
        out: list[dict[str, Any]] = []
        cands = self.s.lock_candidates()
        for p in cands:
            try:
                st = p.stat()
            except OSError:
                continue
            try:
                raw = read_text(p, 2000) if p.is_file() else ""
            except OSError:
                raw = ""
            raw = scrub(raw)
            holder_pid: int | None = None
            try:
                d = json.loads(raw)
                if isinstance(d, dict):
                    for k in ("pid", "PID", "process", "holder_pid"):
                        if isinstance(d.get(k), int):
                            holder_pid = d[k]
                            break
            except ValueError:
                m = re.search(r"\bpid\W{0,3}(\d{2,})\b", raw, re.I) or re.match(r"\s*(\d{2,})\s*$", raw)
                if m:
                    holder_pid = int(m.group(1))
            alive = None
            if holder_pid is not None and psutil:
                alive = psutil.pid_exists(holder_pid)
            out.append({"path": str(p), "age_s": max(0.0, time.time() - st.st_mtime), "content": raw.strip()[:1000],
                        "holder_pid": holder_pid, "holder_alive": alive,
                        "stale": (alive is False)})
        explicit = [str(p) for p in self.s.gpu_lock]
        return {"locks": out, "held": any(not x["stale"] for x in out), "explicit": explicit,
                "searched": [str(p) for p in cands][:6]}

    # ---------------------------------------------------------------- lettura
    def snapshot(self, points: int = 300) -> dict[str, Any]:
        with self.lock:
            hist = list(self.hist)
            latest = dict(self.latest)
            procs = list(self.procs)
        if len(hist) > points:
            step = len(hist) / points
            hist = [hist[int(i * step)] for i in range(points)]
        return {"latest": latest, "procs": procs, "history": hist, "gpu_ok": self.gpu_ok, "gpu_error": self.gpu_err,
                "nvidia_smi": self.nvsmi, "psutil": psutil is not None, "lock": self.gpu_lock(),
                "interval_s": self.s.machine_interval}
