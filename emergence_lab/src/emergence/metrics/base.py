"""Cornice delle metriche: valore tipizzato, registro, esecuzione tollerante.

Una *famiglia* di metriche e' una funzione registrata con @metric. Riceve il
RunReader, un Generator numpy deterministico e i parametri da config, e
ritorna una lista di MetricValue. Regole di progetto:

  * Ogni valore che non sia banalmente definito rispetto al mondo (MI, cluster,
    topsim, DOL, ...) porta un NULL (null_mean/null_sd/z/p): senza null un
    numero non e' una misura.
  * Se mancano i dati richiesti la famiglia e' 'skipped', non fallisce.
  * Se i dati ci sono ma la misura non e' interpretabile (pochi campioni,
    varianza nulla) il valore e' 'degenerate' con la ragione in `note`.
  * `series` ({gen: valore}) permette il test di trend per seed.
"""
from __future__ import annotations

import traceback
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from ..runlog import RunReader

OK, SKIPPED, DEGENERATE, ERROR = "ok", "skipped", "degenerate", "error"


@dataclass
class MetricValue:
    name: str
    value: float | None
    n: int = 0
    null_mean: float | None = None
    null_sd: float | None = None
    z: float | None = None
    p: float | None = None
    series: dict[int, float] | None = None
    status: str = OK
    note: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def f(x: Any) -> Any:
            if x is None:
                return None
            x = float(x)
            return x if np.isfinite(x) else None

        return {
            "name": self.name,
            "value": f(self.value),
            "n": int(self.n),
            "null_mean": f(self.null_mean),
            "null_sd": f(self.null_sd),
            "z": f(self.z),
            "p": f(self.p),
            "series": None if self.series is None else {str(k): f(v) for k, v in self.series.items()},
            "status": self.status,
            "note": self.note,
            "meta": _clean(self.meta),
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "MetricValue":
        s = d.get("series")
        return MetricValue(
            name=d["name"], value=d.get("value"), n=d.get("n", 0),
            null_mean=d.get("null_mean"), null_sd=d.get("null_sd"), z=d.get("z"), p=d.get("p"),
            series=None if s is None else {int(k): v for k, v in s.items()},
            status=d.get("status", OK), note=d.get("note", ""), meta=dict(d.get("meta", {})),
        )

    @property
    def excess(self) -> float | None:
        """valore meno la media del null (None se non c'e' null)."""
        if self.value is None or self.null_mean is None:
            return None
        return float(self.value - self.null_mean)


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def degenerate(name: str, note: str, n: int = 0, **meta: Any) -> MetricValue:
    return MetricValue(name=name, value=None, n=n, status=DEGENERATE, note=note, meta=meta)


@dataclass(frozen=True)
class MetricSpec:
    family: str
    fn: Callable[..., list[MetricValue]]
    requires: tuple[str, ...]
    doc: str


METRICS: dict[str, MetricSpec] = {}


def metric(family: str, requires: tuple[str, ...] = ()) -> Callable:
    """Registra una famiglia. `requires` = tipi di evento che devono esistere nel run."""

    def deco(fn: Callable[..., list[MetricValue]]) -> Callable[..., list[MetricValue]]:
        if family in METRICS:
            raise ValueError(f"famiglia gia' registrata: {family}")
        METRICS[family] = MetricSpec(family, fn, tuple(requires), (fn.__doc__ or "").strip())
        return fn

    return deco


def family_rng(seed: int, family: str) -> np.random.Generator:
    """Generator deterministico per (seed del run, famiglia): aggiungere una famiglia
    non cambia i numeri casuali delle altre."""
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(family.encode())])


def run_family(
    run: RunReader, family: str, params: Mapping[str, Any] | None = None, seed: int = 0,
    fail_fast: bool = False,
) -> list[MetricValue]:
    spec = METRICS[family]
    present = run.types_present()
    missing = [t for t in spec.requires if t not in present]
    if missing:
        return [MetricValue(name=family, value=None, status=SKIPPED,
                            note=f"eventi mancanti: {', '.join(missing)}")]
    try:
        return spec.fn(run, family_rng(seed, family), **dict(params or {}))
    except Exception as e:  # noqa: BLE001 - una famiglia rotta non deve perdere le altre
        if fail_fast:
            raise
        return [MetricValue(name=family, value=None, status=ERROR,
                            note=f"{type(e).__name__}: {e}", meta={"trace": traceback.format_exc()[-1500:]})]


def run_metrics(
    run: RunReader,
    families: list[str] | None = None,
    params: Mapping[str, Mapping[str, Any]] | None = None,
    seed: int = 0,
    fail_fast: bool = False,
) -> dict[str, MetricValue]:
    """Esegue le famiglie richieste e ritorna {nome_metrica: MetricValue}."""
    fams = families if families is not None else sorted(METRICS)
    out: dict[str, MetricValue] = {}
    for fam in fams:
        if fam not in METRICS:
            raise KeyError(f"famiglia sconosciuta: {fam} (disponibili: {sorted(METRICS)})")
        for mv in run_family(run, fam, (params or {}).get(fam), seed, fail_fast):
            out[mv.name] = mv
    return out
