"""Scrittura e lettura dei log di un run.

Layout su disco di un run:

    <run_dir>/
      manifest.json            metadati e stato (running|complete|stopped|failed)
      events/000000.jsonl.gz   eventi in ordine di emissione, un JSON per riga
      arrays/<nome>/000000.npy righe float32 (rows_per_shard x d) per frame, vettori, attivazioni
      metrics.json             scritto dal calcolo metriche

Solo libreria standard + numpy: il simulatore puo' scrivere questi file anche
da un altro linguaggio seguendo docs/EVENT_SCHEMA.md.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np

from .schema import SCHEMA_VERSION, validate_event

MANIFEST = "manifest.json"
EVENTS_DIR = "events"
ARRAYS_DIR = "arrays"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_STOPPED = "stopped"
STATUS_FAILED = "failed"
FINAL_STATUSES = (STATUS_COMPLETE, STATUS_STOPPED)


class SchemaError(ValueError):
    """Evento non conforme allo schema (in modalita' strict)."""


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"non serializzabile: {type(o)}")


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=_json_default, separators=(",", ":"), allow_nan=False)


def _atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, default=_json_default, indent=2, allow_nan=False))
    os.replace(tmp, path)


class ArrayStore:
    """Array 2D per nome, a shard di `rows_per_shard` righe. Scrittura append-only."""

    def __init__(self, root: Path, rows_per_shard: int = 65536) -> None:
        self.root = root
        self.rows_per_shard = int(rows_per_shard)
        self._buf: dict[str, list[np.ndarray]] = defaultdict(list)
        self._buf_rows: dict[str, int] = defaultdict(int)
        self._next_row: dict[str, int] = defaultdict(int)
        self._next_shard: dict[str, int] = defaultdict(int)
        self._dim: dict[str, int] = {}

    def append(self, name: str, rows: np.ndarray) -> dict[str, Any]:
        a = np.asarray(rows, dtype=np.float32)
        if a.ndim == 1:
            a = a[None, :]
        if a.ndim != 2 or a.shape[0] < 1:
            raise ValueError(f"array '{name}': attesa forma (n>=1, d), ricevuta {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"array '{name}': valori non finiti")
        d = self._dim.setdefault(name, a.shape[1])
        if a.shape[1] != d:
            raise ValueError(f"array '{name}': dimensione {a.shape[1]} != {d}")
        ref = {"arr": name, "row": self._next_row[name], "n": int(a.shape[0])}
        self._next_row[name] += a.shape[0]
        self._buf[name].append(a)
        self._buf_rows[name] += a.shape[0]
        while self._buf_rows[name] >= self.rows_per_shard:
            self._flush(name, full_only=True)
        return ref

    def _flush(self, name: str, full_only: bool) -> None:
        if not self._buf[name]:
            return
        data = np.concatenate(self._buf[name], axis=0)
        rps = self.rows_per_shard
        while data.shape[0] >= rps or (not full_only and data.shape[0] > 0):
            chunk, data = data[:rps], data[rps:]
            d = self.root / name
            d.mkdir(parents=True, exist_ok=True)
            k = self._next_shard[name]
            np.save(d / f"{k:06d}.npy", chunk)
            self._next_shard[name] = k + 1
        self._buf[name] = [data] if data.shape[0] else []
        self._buf_rows[name] = int(data.shape[0])

    def close(self) -> None:
        for name in list(self._buf):
            self._flush(name, full_only=False)

    def dims(self) -> dict[str, int]:
        return dict(self._dim)


class RunWriter:
    """Scrive un run. Uso:

        with RunWriter(run_dir, manifest) as w:
            ref = w.add_array("frames", frames)          # (n, 32)
            w.emit("utterance", t=10, gen=0, id=1, speaker=3, listeners=[4],
                   frames=ref, cost=0.2)

    Se `strict` (default) un evento non valido solleva SchemaError subito.
    """

    def __init__(
        self,
        run_dir: str | os.PathLike,
        manifest: Mapping[str, Any] | None = None,
        strict: bool = True,
        events_per_shard: int = 200_000,
        rows_per_shard: int = 65536,
        overwrite: bool = False,
    ) -> None:
        self.dir = Path(run_dir)
        if self.dir.exists() and any(self.dir.iterdir()):
            if not overwrite:
                raise FileExistsError(f"{self.dir} esiste e non e' vuota")
            shutil.rmtree(self.dir)
        (self.dir / EVENTS_DIR).mkdir(parents=True, exist_ok=True)
        (self.dir / ARRAYS_DIR).mkdir(parents=True, exist_ok=True)
        self.strict = strict
        self.events_per_shard = int(events_per_shard)
        self.arrays = ArrayStore(self.dir / ARRAYS_DIR, rows_per_shard)
        self.manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": STATUS_RUNNING,
            "created_unix": time.time(),
            "rows_per_shard": int(rows_per_shard),
            "action_vocab": [],
        }
        self.manifest.update(dict(manifest or {}))
        self.manifest["status"] = STATUS_RUNNING
        self._fh: gzip.GzipFile | None = None
        self._shard = 0
        self._in_shard = 0
        self.n_events = 0
        self.last_t = -1
        self.counts: dict[str, int] = defaultdict(int)
        self._closed = False
        _atomic_write_json(self.dir / MANIFEST, self.manifest)

    # -- scrittura -----------------------------------------------------
    def add_array(self, name: str, rows: np.ndarray) -> dict[str, Any]:
        return self.arrays.append(name, rows)

    def emit(self, type: str, t: int, gen: int, **payload: Any) -> None:
        if self._closed:
            raise RuntimeError("RunWriter chiuso")
        ev = {"type": type, "t": int(t), "gen": int(gen), **payload}
        if self.strict:
            errs = validate_event(json.loads(dumps(ev)))
            if errs:
                raise SchemaError("; ".join(errs))
        line = dumps(ev)
        if self._fh is None or self._in_shard >= self.events_per_shard:
            self._open_shard()
        assert self._fh is not None
        self._fh.write(line.encode() + b"\n")
        self._in_shard += 1
        self.n_events += 1
        self.counts[type] += 1
        self.last_t = max(self.last_t, int(t))

    def __call__(self, event: Mapping[str, Any]) -> None:
        """Sink compatibile con simulatori che emettono dict gia' formati: sink(event)."""
        ev = dict(event)
        try:
            t, gen, typ = ev.pop("t"), ev.pop("gen"), ev.pop("type")
        except KeyError as e:
            raise SchemaError(f"evento senza campo comune {e}") from None
        self.emit(typ, t, gen, **ev)

    def _open_shard(self) -> None:
        if self._fh is not None:
            self._fh.close()
        path = self.dir / EVENTS_DIR / f"{self._shard:06d}.jsonl.gz"
        self._fh = gzip.GzipFile(path, "wb", mtime=0)
        self._shard += 1
        self._in_shard = 0

    # -- chiusura ------------------------------------------------------
    def close(self, status: str = STATUS_COMPLETE, **extra: Any) -> None:
        if self._closed:
            return
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self.arrays.close()
        self.manifest.update(extra)
        self.manifest["status"] = status
        self.manifest["n_events"] = self.n_events
        self.manifest["event_counts"] = dict(self.counts)
        self.manifest["array_dims"] = self.arrays.dims()
        self.manifest["last_t"] = self.last_t
        self.manifest["finished_unix"] = time.time()
        _atomic_write_json(self.dir / MANIFEST, self.manifest)
        self._closed = True

    def __enter__(self) -> "RunWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(STATUS_COMPLETE if exc_type is None else STATUS_FAILED)


class RunReader:
    """Legge un run. Gli eventi sono caricati al primo accesso e indicizzati per tipo."""

    def __init__(self, run_dir: str | os.PathLike) -> None:
        self.dir = Path(run_dir)
        mp = self.dir / MANIFEST
        if not mp.exists():
            raise FileNotFoundError(f"manifest assente in {self.dir}")
        self.manifest: dict[str, Any] = json.loads(mp.read_text())
        self._by_type: dict[str, list[dict[str, Any]]] | None = None
        self._arr_cache: dict[tuple[str, int], np.ndarray] = {}
        self._rps = int(self.manifest.get("rows_per_shard", 65536))

    # -- eventi --------------------------------------------------------
    def _load(self) -> dict[str, list[dict[str, Any]]]:
        if self._by_type is None:
            by: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for ev in self.iter_events():
                by[ev["type"]].append(ev)
            for lst in by.values():
                lst.sort(key=lambda e: e["t"])  # stabile: conserva l'ordine d'emissione a parita' di t
            self._by_type = dict(by)
        return self._by_type

    def iter_events(self) -> Iterator[dict[str, Any]]:
        d = self.dir / EVENTS_DIR
        for p in sorted(d.glob("*.jsonl.gz")):
            with gzip.open(p, "rt") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
        flat = self.dir / "events.jsonl"  # simulatori che scrivono un unico file non compresso
        if flat.exists():
            with open(flat, "rt") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        yield json.loads(line)

    def events(self, type: str) -> list[dict[str, Any]]:
        return self._load().get(type, [])

    def count(self, type: str) -> int:
        return len(self.events(type))

    def types_present(self) -> set[str]:
        return set(self._load())

    def generations(self) -> list[int]:
        return sorted({e["gen"] for lst in self._load().values() for e in lst})

    def by_gen(self, type: str) -> dict[int, list[dict[str, Any]]]:
        out: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for e in self.events(type):
            out[e["gen"]].append(e)
        return dict(out)

    # -- array ---------------------------------------------------------
    def _shard(self, name: str, k: int) -> np.ndarray:
        key = (name, k)
        if key not in self._arr_cache:
            self._arr_cache[key] = np.load(self.dir / ARRAYS_DIR / name / f"{k:06d}.npy")
            if len(self._arr_cache) > 64:  # cache limitata
                self._arr_cache.pop(next(iter(self._arr_cache)))
        return self._arr_cache[key]

    def array(self, ref: Mapping[str, Any]) -> np.ndarray:
        name, row, n = ref["arr"], int(ref["row"]), int(ref["n"])
        parts: list[np.ndarray] = []
        k0, k1 = row // self._rps, (row + n - 1) // self._rps
        for k in range(k0, k1 + 1):
            sh = self._shard(name, k)
            lo = max(row, k * self._rps) - k * self._rps
            hi = min(row + n, (k + 1) * self._rps) - k * self._rps
            parts.append(sh[lo:hi])
        out = np.concatenate(parts, axis=0)
        if out.shape[0] != n:
            raise IndexError(f"riferimento {ref} fuori dai dati ({out.shape[0]} righe lette)")
        return out

    def stack(self, refs: Iterable[Mapping[str, Any]]) -> list[np.ndarray]:
        return [self.array(r) for r in refs]

    # -- stato ---------------------------------------------------------
    @property
    def status(self) -> str:
        return str(self.manifest.get("status", "unknown"))

    @property
    def is_final(self) -> bool:
        return self.status in FINAL_STATUSES

    def write_metrics(self, obj: Mapping[str, Any]) -> None:
        _atomic_write_json(self.dir / "metrics.json", dict(obj))

    def read_metrics(self) -> dict[str, Any] | None:
        p = self.dir / "metrics.json"
        return json.loads(p.read_text()) if p.exists() else None
