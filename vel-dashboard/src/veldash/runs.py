"""Registro dei run: scoperta su disco, indicizzazione incrementale, esperimenti e metriche.

Principi:
  * sola lettura: nessun file dei run viene mai scritto (la cache dell'indice sta in `cache_dir`);
  * un run in corso e' seguito a ogni giro (solo i byte nuovi); uno finito si indicizza una volta e
    la sintesi va in cache su disco, legata a (nome, dimensione, mtime) degli shard;
  * priorita' di indicizzazione: run vivi > run aperti dall'utente > il resto (in coda, a basso costo).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from .aggregate import RunAggregator
from .config import Settings
from .tail import EventStream
from .util import atomic_write_json, clean, read_json, read_text, short_id

FINAL = {"complete", "stopped", "failed", "invalid"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", "site-packages", ".venv", "venv", "arrays", "events", "plots",
             ".idea", ".vscode", "$RECYCLE.BIN", "System Volume Information"}
MAX_DIRS = 30_000


def dig(d: Any, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def planned_ticks(m: dict) -> int | None:
    tpd = dig(m, "config", "time", "ticks_per_day")
    days = dig(m, "spec", "days") or dig(m, "spec", "params", "days")
    if isinstance(tpd, (int, float)) and isinstance(days, (int, float)) and tpd > 0 and days > 0:
        return int(tpd * days)
    p = dig(m, "spec", "params") or dig(m, "spec") or {}
    g, tg = p.get("generations"), p.get("ticks_per_gen")
    if isinstance(g, (int, float)) and isinstance(tg, (int, float)) and g > 0 and tg > 0:
        return int(g * tg)
    return None


class RunHandle:
    def __init__(self, path: Path, source_id: str, stale_s: float) -> None:
        self.path = path
        self.source_id = source_id
        self.id = short_id(str(path.resolve()))
        self.stale_s = stale_s
        self.lock = threading.RLock()
        self.manifest: dict[str, Any] = {}
        self._man_sig: tuple | None = None
        self.stream = EventStream(path)
        self.agg: RunAggregator | None = None
        self.final_snap: dict[str, Any] | None = None
        self.final_sig: tuple | None = None
        self.wanted_until = 0.0
        self.first_seen = time.time()
        self.indexed_events = 0
        self.rate_events_s = 0.0
        self._rate_t = time.time()
        self._rate_n = 0
        self.last_error: str | None = None
        self._snap_cache: tuple[float, dict[str, Any]] | None = None
        self.refresh_manifest()

    # ---------------------------------------------------------------- manifest e stato
    def refresh_manifest(self) -> bool:
        mp = self.path / "manifest.json"
        try:
            st = mp.stat()
        except OSError:
            return False
        sig = (st.st_size, int(st.st_mtime_ns))
        if sig == self._man_sig:
            return False
        try:
            m = json.loads(read_text(mp))
        except (OSError, ValueError):
            return False  # scrittura a meta': si riprova al giro dopo
        if not isinstance(m, dict):
            return False
        with self.lock:
            old_created = self.manifest.get("created_unix")
            self.manifest = m
            self._man_sig = sig
            if old_created is not None and m.get("created_unix") != old_created:
                self._reset()
        return True

    def _reset(self) -> None:
        self.stream = EventStream(self.path)
        self.agg = None
        self.final_snap = None
        self.final_sig = None
        self.indexed_events = 0
        self._snap_cache = None

    @property
    def condition(self) -> str | None:
        c = self.manifest.get("condition")
        return None if c is None else str(c)

    @property
    def seed_index(self) -> int | None:
        v = self.manifest.get("seed_index")
        return v if isinstance(v, int) else None

    def effective_status(self) -> str:
        st = str(self.manifest.get("status") or "")
        age = self.stream.last_write_age()
        if st == "running":
            return "stale" if (age is not None and age > self.stale_s) else "running"
        if st in FINAL:
            return st
        if st:
            return st
        # manifest senza status (writer del simulatore): inferenza dall'attivita' dei file
        if age is None:
            return "unknown"
        return "running" if age < 120 else "idle"

    @property
    def exp_path(self) -> Path:
        c = self.condition
        if c is not None and self.manifest.get("experiment") and self.path.parent.name == c:
            return self.path.parent.parent
        return self.path.parent

    @property
    def exp_id(self) -> str:
        return short_id(str(self.exp_path.resolve()))

    def is_final(self) -> bool:
        """Run concluso: stato finale nel manifest, oppure (writer senza status) nessuna scrittura da 10 minuti."""
        st = self.manifest.get("status")
        if st in FINAL:
            return True
        if not st:
            age = self.stream.last_write_age()
            return age is not None and age > 600
        return False

    def touch(self, seconds: float = 120.0) -> None:
        self.wanted_until = time.time() + seconds

    def priority(self) -> int:
        s = self.effective_status()
        if s == "running":
            return 0
        if time.time() < self.wanted_until:
            return 1
        return 2

    def needs_work(self) -> bool:
        if self.final_snap is not None and self.final_sig == self.stream.signature():
            return False
        return True

    # ---------------------------------------------------------------- indicizzazione
    def _new_agg(self) -> RunAggregator:
        size = dig(self.manifest, "config", "terrain", "size")
        tpd = dig(self.manifest, "config", "time", "ticks_per_day")
        return RunAggregator(world_size=size if isinstance(size, int) else None,
                             ticks_per_day=tpd if isinstance(tpd, int) else None)

    def advance(self, budget_s: float, cache_dir: Path | None) -> int:
        """Legge eventi nuovi per al piu' `budget_s` secondi. Ritorna gli eventi consumati."""
        self.refresh_manifest()
        with self.lock:
            sig = self.stream.signature()
            if self.final_snap is not None and self.final_sig == sig:
                return 0
            if self.agg is None and cache_dir is not None and self.is_final():
                if self._load_cache(cache_dir, sig):
                    return 0
            if self.stream.reset_needed():
                self._reset()
                sig = self.stream.signature()
            if self.agg is None:
                self.agg = self._new_agg()
            t_end = time.time() + budget_s
            n = 0
            try:
                while time.time() < t_end:
                    got = self.agg.feed(self.stream.poll(max_events=20_000))
                    n += got
                    if got == 0:
                        break
            except Exception as e:  # noqa: BLE001
                self.last_error = f"{type(e).__name__}: {e}"
            self.indexed_events += n
            if n:
                self._snap_cache = None
                now = time.time()
                dt = now - self._rate_t
                if dt >= 2.0:
                    self.rate_events_s = (self.indexed_events - self._rate_n) / dt
                    self._rate_t, self._rate_n = now, self.indexed_events
            sig2 = self.stream.signature()
            if not self.stream.backlog and self.is_final() and sig2 == sig:
                self.final_snap = self.agg.snapshot()
                self.final_sig = sig2
                if cache_dir is not None:
                    self._save_cache(cache_dir, sig2)
                self.agg = None  # libera memoria: la sintesi basta
            return n

    def _cache_path(self, cache_dir: Path) -> Path:
        return cache_dir / "runs" / f"{self.id}.json"

    def _load_cache(self, cache_dir: Path, sig: tuple) -> bool:
        d = read_json(self._cache_path(cache_dir))
        if not isinstance(d, dict) or d.get("v") != 1 or d.get("sig") != [list(s) for s in sig]:
            return False
        self.final_snap, self.final_sig = d["snapshot"], sig
        self.indexed_events = int(d["snapshot"].get("n_events", 0))
        return True

    def _save_cache(self, cache_dir: Path, sig: tuple) -> None:
        try:
            atomic_write_json(self._cache_path(cache_dir), {"v": 1, "sig": [list(s) for s in sig],
                                                           "snapshot": self.final_snap})
        except OSError:
            pass  # la cache e' solo un'ottimizzazione

    def snapshot(self, with_map: bool = True) -> dict[str, Any] | None:
        with self.lock:
            if self.final_snap is not None:
                return self.final_snap
            if self.agg is None:
                return None
            c = self._snap_cache
            if c is not None and time.time() - c[0] < 1.0:
                return c[1]
            s = self.agg.snapshot(with_map)
            self._snap_cache = (time.time(), s)
            return s

    # ---------------------------------------------------------------- vista
    def summary(self) -> dict[str, Any]:
        m = self.manifest
        status = self.effective_status()
        planned = planned_ticks(m)
        snap_t = None
        with self.lock:
            if self.final_snap is not None:
                snap_t = self.final_snap.get("t_max")
            elif self.agg is not None:
                snap_t = self.agg.t_max
        last_t = m.get("last_t") if isinstance(m.get("last_t"), int) else snap_t
        total = self.stream.total_bytes()
        age = self.stream.last_write_age()
        return {
            "id": self.id, "exp_id": self.exp_id, "path": str(self.path), "source": self.source_id, "name": self.path.name,
            "experiment": m.get("experiment"), "condition": m.get("condition"), "seed": m.get("seed"),
            "seed_index": m.get("seed_index"), "status": status, "manifest_status": m.get("status"),
            "wall_s": m.get("wall_s"), "created_unix": m.get("created_unix"), "finished_unix": m.get("finished_unix"),
            "n_events": m.get("n_events") or self.indexed_events, "last_t": last_t, "planned_ticks": planned,
            "progress": (min(1.0, last_t / planned) if planned and last_t is not None else None),
            "events_bytes": total, "write_age_s": age, "rate_events_s": self.rate_events_s if status == "running" else 0.0,
            "indexed": self.final_snap is not None or self.agg is not None,
            "index_done": self.final_snap is not None, "indexed_events": self.indexed_events,
            "has_metrics": (self.path / "metrics.json").exists(),
            "validation_errors": dig(m, "validation", "n_errors"), "error": m.get("error"),
            "stop": m.get("stop"), "stop_violation": m.get("stop_violation"),
            "git_sha": m.get("git_sha"), "config_hash": m.get("config_hash"),
            "schema_version": m.get("schema_version") or m.get("schema"),
            "bad_lines": self.stream.bad_lines, "stream_errors": self.stream.errors or None,
        }


class Registry:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.sources = settings.sources()
        self.handles: dict[str, RunHandle] = {}
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self._metrics_cache: dict[str, tuple[tuple, dict]] = {}
        self.last_scan = 0.0
        self.scan_s = 0.0
        self._threads: list[threading.Thread] = []

    # ---------------------------------------------------------------- scansione
    def scan(self) -> None:
        t0 = time.time()
        found: dict[str, tuple[Path, str]] = {}
        n_dirs = 0
        for src in self.sources:
            if src.kind not in ("runs", "kaggle", "external"):
                continue
            stack: list[tuple[Path, int]] = [(src.path, 0)]
            while stack and n_dirs < MAX_DIRS:
                d, depth = stack.pop()
                n_dirs += 1
                try:
                    it = list(os.scandir(d))
                except OSError:
                    continue
                names = {e.name for e in it}
                if "manifest.json" in names and ("events" in names or "events.jsonl" in names or "events.jsonl.gz" in names):
                    found[str(d.resolve())] = (d, src.id)
                    continue  # un run non contiene altri run
                if depth >= self.s.scan_depth:
                    continue
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False) and e.name not in SKIP_DIRS and not e.name.startswith("."):
                            stack.append((Path(e.path), depth + 1))
                    except OSError:
                        pass
        with self.lock:
            for key, (p, sid) in found.items():
                h = RunHandle(p, sid, self.s.stale_s)
                if h.id not in self.handles:
                    self.handles[h.id] = h
            gone = [i for i, h in self.handles.items() if not h.path.exists()]
            for i in gone:
                del self.handles[i]
        self.last_scan = time.time()
        self.scan_s = self.last_scan - t0

    # ---------------------------------------------------------------- thread
    def start(self) -> None:
        self.scan()
        for target, name in ((self._scan_loop, "veldash-scan"), (self._index_loop, "veldash-index")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def _scan_loop(self) -> None:
        while not self.stop.wait(self.s.scan_interval):
            try:
                self.scan()
            except Exception:  # noqa: BLE001
                pass

    def _index_loop(self) -> None:
        while not self.stop.is_set():
            worked = False
            with self.lock:
                hs = sorted(self.handles.values(), key=lambda h: (h.priority(), h.stream.last_write_age() or 1e12))
            for h in hs:
                if self.stop.is_set():
                    return
                p = h.priority()
                if p == 2 and not self.s.index_all:
                    continue
                if not h.needs_work() and p == 2:
                    continue
                try:
                    n = h.advance(0.5 if p < 2 else 0.25, self.s.cache_dir)
                except Exception:  # noqa: BLE001
                    n = 0
                worked |= n > 0
                if p == 0:
                    continue
                if worked and p == 1:
                    break
            self.stop.wait(0.2 if worked else 1.0)

    # ---------------------------------------------------------------- accesso
    def get(self, rid: str) -> RunHandle | None:
        with self.lock:
            return self.handles.get(rid)

    def runs(self) -> list[RunHandle]:
        with self.lock:
            return list(self.handles.values())

    # ---------------------------------------------------------------- esperimenti
    @staticmethod
    def exp_dir(h: RunHandle) -> Path:
        return h.exp_path

    def experiments(self) -> dict[str, dict[str, Any]]:
        groups: dict[str, dict[str, Any]] = {}
        for h in self.runs():
            d = self.exp_dir(h)
            gid = short_id(str(d.resolve()))
            g = groups.get(gid)
            if g is None:
                g = groups[gid] = {"id": gid, "path": d, "name": h.manifest.get("experiment") or d.name,
                                   "kind": "experiment" if h.manifest.get("experiment") else "folder", "runs": []}
            g["runs"].append(h)
        return groups

    def experiment_summary(self, g: dict[str, Any]) -> dict[str, Any]:
        runs: list[RunHandle] = g["runs"]
        sums = [h.summary() for h in runs]
        by_status: dict[str, int] = {}
        for s in sums:
            by_status[s["status"]] = by_status.get(s["status"], 0) + 1
        conds = sorted({s["condition"] for s in sums if s["condition"] is not None}, key=str)
        seeds = sorted({s["seed_index"] for s in sums if s["seed_index"] is not None})
        d: Path = g["path"]
        mtimes = [m for m in (self._mtime(d / n) for n in ("report.md", "analysis.json")) if m]
        ends = [s["finished_unix"] for s in sums if s["finished_unix"]]
        live = [s for s in sums if s["status"] == "running"]
        prog = [s["progress"] for s in sums if s["progress"] is not None]
        done = by_status.get("complete", 0) + by_status.get("stopped", 0)
        return {
            "id": g["id"], "name": g["name"], "kind": g["kind"], "path": str(d), "n_runs": len(sums),
            "by_status": by_status, "conditions": conds, "seeds": seeds, "n_done": done,
            "n_live": len(live), "has_report": (d / "report.md").exists(), "has_analysis": (d / "analysis.json").exists(),
            "report_unix": max(mtimes) if mtimes else None,
            "last_finished_unix": max(ends) if ends else None,
            "events_total": sum(s["n_events"] or 0 for s in sums),
            "wall_s_total": sum(s["wall_s"] or 0 for s in sums),
            "progress": (sum(prog) / len(prog)) if prog else None,
            "last_activity_unix": max([time.time() - s["write_age_s"] for s in sums if s["write_age_s"] is not None], default=None),
        }

    @staticmethod
    def _mtime(p: Path) -> float | None:
        try:
            return p.stat().st_mtime
        except OSError:
            return None

    def experiment_detail(self, gid: str) -> dict[str, Any] | None:
        g = self.experiments().get(gid)
        if g is None:
            return None
        d: Path = g["path"]
        out = self.experiment_summary(g)
        out["runs"] = sorted((h.summary() for h in g["runs"]), key=lambda s: (str(s["condition"]), s["seed_index"] if s["seed_index"] is not None else -1, s["name"]))
        out["analysis"] = read_json(d / "analysis.json")
        out["run_summary"] = read_json(d / "run_summary.json")
        rep = d / "report.md"
        try:
            out["report"] = read_text(rep, 400_000) if rep.exists() else None
        except OSError:
            out["report"] = None
        plots = d / "plots"
        out["plots"] = sorted(p.name for p in plots.glob("*.png"))[:200] if plots.is_dir() else []
        return out

    # ---------------------------------------------------------------- metriche tra run
    def _metrics_of(self, h: RunHandle) -> dict | None:
        p = h.path / "metrics.json"
        try:
            st = p.stat()
        except OSError:
            return None
        key = (st.st_size, int(st.st_mtime_ns))
        c = self._metrics_cache.get(h.id)
        if c and c[0] == key:
            return c[1]
        d = read_json(p)
        if not isinstance(d, dict):
            return None
        self._metrics_cache[h.id] = (key, d)
        return d

    def metrics_table(self, gid: str) -> dict[str, Any] | None:
        g = self.experiments().get(gid)
        if g is None:
            return None
        metrics: dict[str, dict[str, list[dict[str, Any]]]] = {}
        notes: dict[str, str] = {}
        statuses: dict[str, dict[str, int]] = {}
        n_with = 0
        for h in g["runs"]:
            d = self._metrics_of(h)
            if not d:
                continue
            n_with += 1
            cond = str(d.get("condition", h.condition))
            si = d.get("seed_index", h.seed_index)
            for name, v in (d.get("metrics") or {}).items():
                if not isinstance(v, dict):
                    continue
                stt = statuses.setdefault(name, {})
                stt[v.get("status", "?")] = stt.get(v.get("status", "?"), 0) + 1
                if v.get("note") and name not in notes:
                    notes[name] = v["note"]
                if v.get("status") != "ok" or v.get("value") is None:
                    continue
                metrics.setdefault(name, {}).setdefault(cond, []).append({
                    "seed_index": si, "seed": d.get("seed"), "value": v.get("value"), "null_mean": v.get("null_mean"),
                    "null_sd": v.get("null_sd"), "z": v.get("z"), "p": v.get("p"), "n": v.get("n"),
                    "run": h.id})
        out = []
        for name in sorted(metrics):
            conds = {}
            for c, pts in metrics[name].items():
                vals = [p["value"] for p in pts]
                nulls = [p["null_mean"] for p in pts if p["null_mean"] is not None]
                n = len(vals)
                mean = sum(vals) / n
                sd = (sum((x - mean) ** 2 for x in vals) / (n - 1)) ** 0.5 if n > 1 else None
                pts.sort(key=lambda p: (p["seed_index"] is None, p["seed_index"]))
                conds[c] = {"n": n, "mean": mean, "sd": sd, "null_mean": (sum(nulls) / len(nulls)) if nulls else None,
                            "frac_p05": (sum(1 for p in pts if p["p"] is not None and p["p"] < 0.05) / n) if any(p["p"] is not None for p in pts) else None,
                            "points": pts}
            out.append({"name": name, "family": name.split(".")[0], "note": notes.get(name), "status": statuses.get(name),
                        "conditions": conds})
        return {"experiment": gid, "runs_with_metrics": n_with, "n_runs": len(g["runs"]), "metrics": out}

    def condition_series(self, gid: str, name: str, points: int = 120) -> dict[str, Any] | None:
        """Una serie temporale (media per bin) per condizione: media e min/max tra i seed, su griglia comune."""
        g = self.experiments().get(gid)
        if g is None:
            return None
        per_cond: dict[str, list[tuple[RunHandle, list[tuple[float, float]]]]] = {}
        pending = 0
        tmax = 0
        for h in g["runs"]:
            snap = h.snapshot(with_map=False)
            if snap is None:
                h.touch(60)
                pending += 1
                continue
            b = snap["bins"]
            s = b["series"].get(name)
            if not s:
                continue
            pts = [(b["t0"] + (i + 0.5) * b["w"], s["sum"][i] / s["n"][i]) for i in range(b["len"]) if s["n"][i]]
            if not pts:
                continue
            tmax = max(tmax, pts[-1][0])
            per_cond.setdefault(str(h.condition), []).append((h, pts))
        grid = [tmax * k / (points - 1) for k in range(points)] if tmax > 0 and points > 1 else []
        out: dict[str, Any] = {}
        for c, lst in per_cond.items():
            cols = []
            for _, pts in lst:
                col: list[float | None] = []
                j = 0
                for x in grid:
                    while j + 1 < len(pts) and abs(pts[j + 1][0] - x) <= abs(pts[j][0] - x):
                        j += 1
                    col.append(pts[j][1] if x <= pts[-1][0] * 1.0001 else None)
                cols.append(col)
            mean, lo, hi, n = [], [], [], []
            for k in range(len(grid)):
                v = [col[k] for col in cols if col[k] is not None]
                n.append(len(v))
                mean.append(sum(v) / len(v) if v else None)
                lo.append(min(v) if v else None)
                hi.append(max(v) if v else None)
            out[c] = {"mean": mean, "min": lo, "max": hi, "n": n, "seeds": len(cols)}
        return clean({"name": name, "t": grid, "conditions": out, "pending_runs": pending})

    def available_series(self, gid: str) -> list[str]:
        g = self.experiments().get(gid)
        names: set[str] = set()
        if g:
            for h in g["runs"]:
                s = h.snapshot(with_map=False)
                if s:
                    names |= set(s["bins"]["series"])
        return sorted(names)

    def counters(self) -> dict[str, Any]:
        hs = self.runs()
        by: dict[str, int] = {}
        for h in hs:
            s = h.effective_status()
            by[s] = by.get(s, 0) + 1
        return {"n_runs": len(hs), "by_status": by, "last_scan": self.last_scan, "scan_s": self.scan_s,
                "indexed": sum(1 for h in hs if h.final_snap is not None or h.agg is not None),
                "index_done": sum(1 for h in hs if h.final_snap is not None)}
