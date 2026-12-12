"""Esecuzione degli esperimenti: piano -> run (riprendibili, in parallelo) -> metriche per run.

Due modi di collegare un simulatore:
  * adapter python  `modulo:funzione`  con firma  run(spec: dict, writer: RunWriter) -> dict | None.
    Il writer e' anche un sink richiamabile: writer(event_dict). Gli errori di schema e i
    criteri di arresto (ethics.StopRun) vengono sollevati DENTRO la chiamata del simulatore:
    non vanno inghiottiti da try/except larghi.
  * comando esterno  [argv...]  con segnaposto {run_dir} {seed} {spec_path} {condition}.
    Il processo scrive il run con RunWriter (o gli stessi file); il runner controlla exit code,
    manifest e validazione. Il processo esterno non e' interrompibile da qui: deve applicare
    lui stesso emergence.ethics.StopMonitor (stessa configurazione `stop`). A fine run il runner
    RIPRODUCE il log nel monitor e, se un criterio sarebbe scattato, scrive `stop_violation` nel
    manifest: la violazione resta visibile nel report invece di passare inosservata.
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Mapping

from . import __version__
from .config import Experiment
from .ethics import StopMonitor, StopRun
from .runlog import (
    FINAL_STATUSES, MANIFEST, STATUS_COMPLETE, STATUS_FAILED, STATUS_STOPPED, RunReader, RunWriter,
    _atomic_write_json,
)
from .validate import validate_run

STATUS_INVALID = "invalid"


def _versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0], "emergence": __version__}
    for m in ("numpy", "scipy", "sklearn", "networkx"):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = "n/a"
    return out


def _git_sha(cwd: Path | None = None) -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=cwd, timeout=10)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def resolve_adapter(path: str) -> Callable[[dict, RunWriter], Any]:
    mod, _, fn = path.partition(":")
    return getattr(importlib.import_module(mod), fn)


def patch_manifest(run_dir: Path, **kv: Any) -> dict[str, Any]:
    p = run_dir / MANIFEST
    m = json.loads(p.read_text()) if p.exists() else {}
    m.update(kv)
    _atomic_write_json(p, m)
    return m


def is_done(run_dir: Path, config_hash: str) -> bool:
    p = run_dir / MANIFEST
    if not p.exists():
        return False
    try:
        m = json.loads(p.read_text())
    except json.JSONDecodeError:
        return False
    return m.get("config_hash") == config_hash and m.get("status") in FINAL_STATUSES


class MonitoredWriter(RunWriter):
    """RunWriter che alimenta il monitor etico a ogni evento valido."""

    def __init__(self, *a: Any, monitor: StopMonitor | None = None, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.monitor = monitor
        self.last_gen = 0

    def emit(self, type: str, t: int, gen: int, **payload: Any) -> None:  # noqa: A002
        super().emit(type, t, gen, **payload)
        self.last_gen = max(self.last_gen, int(gen))
        if self.monitor is not None:
            self.monitor.observe({"type": type, "t": int(t), "gen": int(gen), **payload})


def _run_python(job: Mapping[str, Any], base_manifest: dict[str, Any]) -> dict[str, Any]:
    run_dir = Path(job["run_dir"])
    monitor = StopMonitor(job.get("stop"))
    adapter = resolve_adapter(job["adapter"])
    w = MonitoredWriter(
        run_dir, base_manifest, strict=bool(job.get("strict_schema", True)),
        overwrite=True, monitor=monitor,
    )
    status, extra = STATUS_COMPLETE, {}
    try:
        res = adapter(dict(job["spec"]), w)
        if isinstance(res, Mapping):
            extra["adapter_result"] = json.loads(json.dumps(res, default=str))
    except StopRun as s:
        status = STATUS_STOPPED
        w.emit("run_stop", t=max(w.last_t, 0), gen=w.last_gen, reason=s.reason, detail=s.detail)
        extra["stop"] = {"reason": s.reason, "detail": s.detail}
    except BaseException as e:  # noqa: BLE001 - il run va chiuso e annotato comunque
        w.close(STATUS_FAILED, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:],
                monitor_stats=monitor.stats)
        raise
    w.close(status, monitor_stats=monitor.stats, **extra)
    return {"status": status, **extra}


def _run_command(job: Mapping[str, Any], base_manifest: dict[str, Any]) -> dict[str, Any]:
    run_dir = Path(job["run_dir"])
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    spec_path = run_dir.parent / f"{run_dir.name}.spec.json"
    spec_path.write_text(json.dumps({"manifest": base_manifest, "spec": job["spec"]}, default=str, indent=2))
    fmt = {"run_dir": str(run_dir), "seed": str(job["spec"]["seed"]), "spec_path": str(spec_path),
           "condition": job["condition"]}
    argv = []
    for a in job["command"]:   # sostituzione esplicita: str.format romperebbe argomenti con graffe (JSON, script -c)
        for k, v in fmt.items():
            a = a.replace("{" + k + "}", v)
        argv.append(a)
    t0 = time.time()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=job.get("timeout_s"))
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"timeout dopo {job.get('timeout_s')}s: {argv}") from e
    (run_dir.parent / f"{run_dir.name}.log").write_text((proc.stdout or "") + "\n--- stderr ---\n" + (proc.stderr or ""))
    if proc.returncode != 0:
        raise RuntimeError(f"exit code {proc.returncode}: {(proc.stderr or '')[-800:]}")
    if not (run_dir / MANIFEST).exists():
        raise RuntimeError("il comando non ha scritto manifest.json nel run_dir")
    m = patch_manifest(run_dir, **base_manifest)
    status = m.get("status")
    if status in (None, "running"):
        status = STATUS_COMPLETE
    patch_manifest(run_dir, status=status, wall_s=round(time.time() - t0, 2))
    viol = replay_stop(run_dir, job.get("stop"))
    if viol:
        patch_manifest(run_dir, stop_violation=viol)
    return {"status": status, **({"stop_violation": viol} if viol else {})}


def replay_stop(run_dir: Path, stop: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Ripassa il log nel monitor etico. Ritorna {reason, detail} del primo criterio violato."""
    if not stop:
        return None
    mon = StopMonitor(stop)
    try:
        for ev in RunReader(run_dir).iter_events():
            mon.observe(ev)
    except StopRun as s:
        return {"reason": s.reason, "detail": s.detail}
    return None


def execute_run(job: Mapping[str, Any]) -> dict[str, Any]:
    """Esegue UN run. Funzione top-level (picklabile) usata anche dai worker."""
    run_dir = Path(job["run_dir"])
    t0 = time.time()
    base_manifest = {
        "experiment": job["experiment"], "condition": job["condition"],
        "seed_index": job["seed_index"], "seed": job["spec"]["seed"],
        "config_hash": job["config_hash"], "spec": job["spec"],
        "env": _versions(), "git_sha": _git_sha(),
    }
    out: dict[str, Any] = {"condition": job["condition"], "seed_index": job["seed_index"], "run_dir": str(run_dir)}
    try:
        res = _run_command(job, base_manifest) if job.get("command") else _run_python(job, base_manifest)
        out.update(res)
    except Exception as e:  # noqa: BLE001
        out.update(status=STATUS_FAILED, error=f"{type(e).__name__}: {e}")
        if (run_dir / MANIFEST).exists():
            patch_manifest(run_dir, status=STATUS_FAILED, error=out["error"])
        out["wall_s"] = round(time.time() - t0, 2)
        return out
    if job.get("validate", True):
        rep = validate_run(run_dir)
        patch_manifest(run_dir, validation={"errors": rep.errors[:20], "warnings": rep.warnings[:20],
                                            "n_errors": len(rep.errors)}, config_hash=job["config_hash"])
        out["validation_errors"] = len(rep.errors)
        if rep.errors:
            patch_manifest(run_dir, status=STATUS_INVALID)
            out["status"] = STATUS_INVALID
            out["error"] = rep.errors[0]
    patch_manifest(run_dir, wall_s=round(time.time() - t0, 2))
    out["wall_s"] = round(time.time() - t0, 2)
    return out


def _init_worker() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def _jobs(exp: Experiment, only: list[str] | None) -> list[dict[str, Any]]:
    w = exp.cfg["world"]
    ex = exp.cfg.get("execution") or {}
    jobs = []
    for rs in exp.plan(only):
        jobs.append({
            "experiment": rs.experiment, "condition": rs.condition, "seed_index": rs.seed_index,
            "run_dir": str(rs.run_dir), "spec": rs.spec, "config_hash": rs.config_hash,
            "adapter": w.get("adapter"), "command": w.get("command"),
            "stop": exp.cfg.get("stop"), "strict_schema": exp.strict_schema,
            "validate": bool(ex.get("validate", True)), "timeout_s": exp.timeout_s,
        })
    return jobs


def run_experiment(
    exp: Experiment,
    only: list[str] | None = None,
    workers: int | None = None,
    progress: Callable[[str], None] | None = print,
    fail_fast: bool = False,
) -> list[dict[str, Any]]:
    """Esegue (o salta, se gia' fatti con lo stesso hash) tutti i run del piano."""
    exp.root.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(exp, only)
    results: list[dict[str, Any]] = []
    todo = []
    for j in jobs:
        if exp.resume and is_done(Path(j["run_dir"]), j["config_hash"]):
            results.append({"condition": j["condition"], "seed_index": j["seed_index"],
                            "run_dir": j["run_dir"], "status": "skipped_done"})
        else:
            todo.append(j)
    nw = max(1, int(workers if workers is not None else exp.workers))
    if progress:
        progress(f"[{exp.name}] {len(jobs)} run, {len(todo)} da eseguire, {nw} worker")

    def note(r: Mapping[str, Any]) -> None:
        if progress:
            progress(f"  {r['condition']}/seed_{r['seed_index']:03d}: {r['status']}"
                     + (f" ({r['error']})" if r.get("error") else "") + f" {r.get('wall_s', '')}s")

    if nw == 1 or len(todo) <= 1:
        for j in todo:
            r = execute_run(j)
            results.append(r)
            note(r)
            if fail_fast and r["status"] in (STATUS_FAILED, STATUS_INVALID):
                break
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker) as pool:
            futs = [pool.submit(execute_run, j) for j in todo]
            for f in as_completed(futs):
                r = f.result()
                results.append(r)
                note(r)
    results.sort(key=lambda r: (r["condition"], r["seed_index"]))
    _atomic_write_json(exp.root / "run_summary.json", {"results": results, "experiment": exp.name})
    return results


# ---------------------------------------------------------------- metriche per run

def compute_run_metrics_job(job: Mapping[str, Any]) -> dict[str, Any]:
    from .metrics import run_metrics  # import tardivo: registra le famiglie nel worker

    run_dir = Path(job["run_dir"])
    run = RunReader(run_dir)
    cached = run.read_metrics()
    key = {"metrics_hash": job["metrics_hash"], "run_finished": run.manifest.get("finished_unix")}
    if cached and not job.get("force") and all(cached.get(k) == v for k, v in key.items()):
        return {"run_dir": str(run_dir), "status": "cached"}
    t0 = time.time()
    res = run_metrics(run, job["families"], job["params"], seed=int(run.manifest["seed"]))
    run.write_metrics({
        **key, "seed": run.manifest["seed"], "condition": run.manifest.get("condition"),
        "seed_index": run.manifest.get("seed_index"), "run_status": run.status,
        "metrics": {k: v.to_dict() for k, v in res.items()},
        "wall_s": round(time.time() - t0, 2),
    })
    n_err = sum(1 for v in res.values() if v.status == "error")
    return {"run_dir": str(run_dir), "status": "computed", "n_metrics": len(res), "n_error": n_err,
            "wall_s": round(time.time() - t0, 2)}


def compute_metrics(
    exp: Experiment, only: list[str] | None = None, workers: int | None = None,
    force: bool = False, allow_invalid: bool = False,
    progress: Callable[[str], None] | None = print,
) -> list[dict[str, Any]]:
    jobs = []
    for rs in exp.plan(only):
        p = rs.run_dir / MANIFEST
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        if m.get("status") not in FINAL_STATUSES and not (allow_invalid and m.get("status") == STATUS_INVALID):
            continue
        jobs.append({
            "run_dir": str(rs.run_dir), "families": exp.metric_families(), "params": exp.metric_params(),
            "metrics_hash": exp.metrics_hash(), "force": force,
        })
    nw = max(1, int(workers if workers is not None else exp.workers))
    out: list[dict[str, Any]] = []
    if nw == 1 or len(jobs) <= 1:
        for j in jobs:
            out.append(compute_run_metrics_job(j))
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker) as pool:
            for f in as_completed([pool.submit(compute_run_metrics_job, j) for j in jobs]):
                out.append(f.result())
    if progress:
        c = sum(1 for o in out if o["status"] == "computed")
        e = sum(o.get("n_error", 0) for o in out)
        progress(f"[{exp.name}] metriche: {c} calcolate, {len(out) - c} da cache, {e} famiglie in errore")
    return out
