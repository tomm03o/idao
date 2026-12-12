"""Sink di eventi per il log del run.

Il contratto di log dello studio di emergenza (thread R&D, ``emergence_lab``,
schema v1.0) è soddisfatto strutturalmente da ``emergence.runlog.RunWriter``:
espone ``emit(type, t, gen, **payload)`` e ``add_array(name, rows) -> ref``.
Questo modulo definisce solo il Protocol minimo, così velmind non dipende da
quel pacchetto, più due sink per test e per run senza log.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class EventSink(Protocol):
    def emit(self, type: str, t: int, gen: int, **payload: Any) -> None: ...

    def add_array(self, name: str, rows: np.ndarray) -> dict[str, Any]: ...


class NullSink:
    def emit(self, type: str, t: int, gen: int, **payload: Any) -> None:
        return None

    def add_array(self, name: str, rows: np.ndarray) -> dict[str, Any]:
        a = np.atleast_2d(np.asarray(rows, dtype=np.float32))
        return {"arr": name, "row": 0, "n": int(a.shape[0])}


class MemorySink:
    """Raccoglie tutto in memoria (test, notebook)."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.arrays: dict[str, list[np.ndarray]] = {}
        self._rows: dict[str, int] = {}

    def emit(self, type: str, t: int, gen: int, **payload: Any) -> None:
        self.events.append({"type": type, "t": int(t), "gen": int(gen), **payload})

    def add_array(self, name: str, rows: np.ndarray) -> dict[str, Any]:
        a = np.atleast_2d(np.asarray(rows, dtype=np.float32))
        row = self._rows.get(name, 0)
        self._rows[name] = row + a.shape[0]
        self.arrays.setdefault(name, []).append(a)
        return {"arr": name, "row": row, "n": int(a.shape[0])}

    def of(self, type: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["type"] == type]

    def array(self, ref: dict[str, Any]) -> np.ndarray:
        full = np.concatenate(self.arrays[ref["arr"]], axis=0)
        return full[ref["row"] : ref["row"] + ref["n"]]
