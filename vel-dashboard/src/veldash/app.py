"""Logica delle API: ogni funzione ritorna JSON (o un file); nessuna scrive niente sulle sorgenti."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from . import __version__
from .config import Settings
from .files import FileError, Files
from .kaggle import KagglePoller
from .machine import MachineSampler
from .runs import Registry
from .util import dumps


class HttpError(Exception):
    def __init__(self, status: int, msg: str) -> None:
        super().__init__(msg)
        self.status = status
        self.msg = msg


class App:
    def __init__(self, s: Settings) -> None:
        self.s = s
        self.started = time.time()
        self.reg = Registry(s)
        self.files = Files(s)
        self.machine = MachineSampler(s)
        self.kaggle = KagglePoller(s)

    def start(self) -> None:
        self.reg.start()
        self.machine.start()
        self.kaggle.start()

    def close(self) -> None:
        self.reg.stop.set()
        self.machine.stop.set()
        self.kaggle.stop.set()
        self.kaggle.wake.set()

    # ---------------------------------------------------------------- routing
    def handle(self, target: str) -> tuple[int, str, bytes | Path]:
        """Ritorna (status, content-type, corpo). Il corpo e' un Path per i file grezzi."""
        u = urlsplit(target)
        q = {k: v[-1] for k, v in parse_qs(u.query, keep_blank_values=True).items()}
        parts = [unquote(x) for x in u.path.strip("/").split("/") if x]
        try:
            if not parts or parts[0] != "api":
                raise HttpError(404, "non trovato")
            res = self.api(parts[1:], q)
            if isinstance(res, tuple):
                return 200, res[1], res[0]
            return 200, "application/json; charset=utf-8", dumps(res)
        except HttpError as e:
            return e.status, "application/json; charset=utf-8", dumps({"error": e.msg})
        except FileError as e:
            return e.status, "application/json; charset=utf-8", dumps({"error": e.msg})

    def api(self, p: list[str], q: dict[str, str]) -> Any:
        if not p:
            raise HttpError(404, "api")
        head, rest = p[0], p[1:]
        if head == "meta":
            return self.meta()
        if head == "overview":
            return self.overview()
        if head == "experiments":
            return self.experiments(rest, q)
        if head == "runs":
            return self.runs(rest, q)
        if head == "machine":
            return self.machine.snapshot(points=int(q.get("points", 300)))
        if head == "kaggle":
            if q.get("refresh"):
                self.kaggle.poll_now()
            return self.kaggle.snapshot()
        if head == "files":
            return self.file_api(rest, q)
        if head == "logs":
            return {"logs": self.files.logs(force=bool(q.get("refresh")))}
        if head == "curves":
            return {"curves": self.files.find("curve*.jsonl") + self.files.find("*_curve.jsonl")}
        raise HttpError(404, "endpoint sconosciuto")

    # ---------------------------------------------------------------- meta
    def meta(self) -> dict[str, Any]:
        return {"version": __version__, "started": self.started, "now": time.time(), "read_only": True,
                "sources": [x.to_dict() for x in self.s.sources()], "host": self.s.host, "port": self.s.port,
                "psutil": self.machine.snapshot(1)["psutil"], "kaggle_enabled": self.s.kaggle,
                "intervals": {"machine": self.s.machine_interval, "kaggle": self.s.kaggle_interval,
                              "scan": self.s.scan_interval}, "stale_s": self.s.stale_s}

    # ---------------------------------------------------------------- esperimenti e run
    def experiments(self, rest: list[str], q: dict[str, str]) -> Any:
        if not rest:
            groups = self.reg.experiments()
            lst = [self.reg.experiment_summary(g) for g in groups.values()]
            lst.sort(key=lambda e: -(e["last_activity_unix"] or 0))
            return {"experiments": lst, "counters": self.reg.counters()}
        gid = rest[0]
        sub = rest[1] if len(rest) > 1 else ""
        if sub == "":
            d = self.reg.experiment_detail(gid)
        elif sub == "metrics":
            d = self.reg.metrics_table(gid)
        elif sub == "series":
            if "name" not in q:
                return {"names": self.reg.available_series(gid)}
            d = self.reg.condition_series(gid, q["name"], int(q.get("points", 120)))
        elif sub == "plot":
            g = self.reg.experiments().get(gid)
            if g is None:
                raise HttpError(404, "esperimento sconosciuto")
            name = Path(q.get("name", "")).name
            f = g["path"] / "plots" / name
            if not name.lower().endswith(".png") or not f.is_file():
                raise HttpError(404, "grafico non trovato")
            return f, "image/png"
        else:
            raise HttpError(404, "endpoint sconosciuto")
        if d is None:
            raise HttpError(404, "esperimento sconosciuto")
        return d

    def runs(self, rest: list[str], q: dict[str, str]) -> Any:
        if not rest:
            return {"runs": [h.summary() for h in self.reg.runs()], "counters": self.reg.counters()}
        h = self.reg.get(rest[0])
        if h is None:
            raise HttpError(404, "run sconosciuto")
        h.touch(120)
        sub = rest[1] if len(rest) > 1 else ""
        if sub == "":
            snap = h.snapshot(with_map=True)
            d = {"summary": h.summary(), "manifest": h.manifest, "snapshot": snap}
            return d
        if sub == "files":
            return {"files": [{"name": f.name, "size": f.stat().st_size, "mtime": f.stat().st_mtime}
                              for f in sorted(h.path.rglob("*")) if f.is_file() and "arrays" not in f.parts][:200]}
        raise HttpError(404, "endpoint sconosciuto")

    # ---------------------------------------------------------------- file
    def file_api(self, rest: list[str], q: dict[str, str]) -> Any:
        sub = rest[0] if rest else ""
        if sub == "sources":
            return {"sources": [x.to_dict() for x in self.s.sources()]}
        sid, rel = q.get("s", ""), q.get("p", "")
        if sub == "info":
            _, p = self.files.resolve(sid, rel)
            return {"dir": p.is_dir()}
        if sub == "list":
            return self.files.list_dir(sid, rel)
        if sub == "read":
            return self.files.read(sid, rel, tail=int(q.get("tail", 65536)), head=q.get("head") == "1")
        if sub == "raw":
            p, ct = self.files.raw(sid, rel)
            return p, ct
        raise HttpError(404, "endpoint sconosciuto")

    # ---------------------------------------------------------------- panoramica e avvisi
    def overview(self) -> dict[str, Any]:
        runs = self.reg.runs()
        sums = [h.summary() for h in runs]
        live = [s for s in sums if s["status"] == "running"]
        recent = sorted((s for s in sums if s["finished_unix"]), key=lambda s: -s["finished_unix"])[:8]
        groups = self.reg.experiments()
        exps = [self.reg.experiment_summary(g) for g in groups.values()]
        exps.sort(key=lambda e: -(e["last_activity_unix"] or 0))
        m = self.machine.snapshot(points=120)
        k = self.kaggle.snapshot()
        return {
            "now": time.time(), "counters": self.reg.counters(), "live": live, "recent": recent, "experiments": exps[:12],
            "machine": {"latest": m["latest"], "history": m["history"], "procs": m["procs"][:8], "lock": m["lock"],
                        "gpu_ok": m["gpu_ok"], "psutil": m["psutil"]},
            "kaggle": {k2: k[k2] for k2 in ("enabled", "cli", "kernels", "last_poll", "last_error", "polling", "pulling")}
            | {"outputs": [{"dir": o["dir"], "target": o["target"], "mtime": o["mtime"],
                            "ok": ((o["summary"] or {}).get("selfcheck") or {}).get("ok")} for o in k["outputs"]]},
            "alerts": self.alerts(sums, m, k),
        }

    def alerts(self, sums: list[dict[str, Any]], m: dict[str, Any], k: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []

        def add(level: str, title: str, detail: str, link: str | None = None) -> None:
            out.append({"level": level, "title": title, "detail": detail, "link": link})

        for s in sums:
            nm = f"{s['experiment'] or s['name']}/{s['condition'] or ''} seed {s['seed_index'] if s['seed_index'] is not None else s['seed']}"
            link = f"run/{s['id']}"
            if s["status"] == "stale":
                add("warn", "Run fermo", f"{nm}: manifest 'running' ma nessuna scrittura da {int((s['write_age_s'] or 0) / 60)} min (processo morto?)", link)
            elif s["status"] == "failed":
                add("crit", "Run fallito", f"{nm}: {s['error'] or 'senza messaggio'}", link)
            elif s["status"] == "invalid":
                add("crit", "Run non valido", f"{nm}: {s['validation_errors']} errori di schema", link)
            if s["stop"] or s["stop_violation"]:
                add("crit", "Criterio di arresto scattato", f"{nm}: {s['stop'] or s['stop_violation']}", link)
        lat = m["latest"]
        for g in lat.get("gpus") or []:
            if g.get("temp_c") and g["temp_c"] >= 84:
                add("warn", f"GPU {g['index']} calda", f"{g['temp_c']:.0f} °C")
            if g.get("mem_used_mb") and g.get("mem_total_mb") and g["mem_used_mb"] / g["mem_total_mb"] > 0.95:
                add("warn", f"VRAM GPU {g['index']} quasi piena", f"{g['mem_used_mb']:.0f}/{g['mem_total_mb']:.0f} MB")
        mem = lat.get("mem")
        if mem and mem["percent"] > 92:
            add("warn", "RAM quasi piena", f"{mem['percent']:.0f}% usata")
        for d in lat.get("disks") or []:
            if d["free_gb"] < 5:
                add("warn", "Poco spazio su disco", f"{d['path']}: {d['free_gb']:.1f} GB liberi")
        for lk in (m["lock"] or {}).get("locks", []):
            if lk["stale"]:
                add("warn", "GPU_LOCK orfano", f"{lk['path']}: il processo {lk['holder_pid']} non esiste piu'")
        if k["enabled"]:
            if not k["cli"]:
                add("info", "CLI kaggle non trovata", "pip install kaggle; senza, lo stato dei kernel non e' disponibile")
            elif k["last_error"]:
                add("warn", "Kaggle non raggiungibile", k["last_error"])
            for kn in k["kernels"]:
                if kn["status"] in ("error", "errore", "cancelacknowledged", "cancelrequested"):
                    add("crit", f"Kernel {kn['ref']}: {kn['status']}", kn.get("failure") or kn.get("error") or "", "kaggle")
        order = {"crit": 0, "warn": 1, "info": 2}
        out.sort(key=lambda a: order[a["level"]])
        return out
