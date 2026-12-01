"""Loader and sampler for the parameter database (``data/parameters.yaml``)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

VALID_STATUS = {"literature", "clinical", "derived", "assumption"}
VALID_DIST = {"lognormal", "normal", "uniform", "fixed"}


@dataclass(frozen=True)
class Distribution:
    kind: str
    args: Mapping[str, float]

    def sample(self, rng: np.random.Generator) -> float:
        a = self.args
        if self.kind == "fixed":
            return float(a["value"])
        if self.kind == "uniform":
            return float(rng.uniform(a["low"], a["high"]))
        if self.kind == "lognormal":
            return float(a["median"] * np.exp(np.log(a["gsd"]) * rng.standard_normal()))
        if self.kind == "normal":
            low = a.get("low", -np.inf)
            high = a.get("high", np.inf)
            for _ in range(1000):
                x = a["mean"] + a["sd"] * rng.standard_normal()
                if low <= x <= high:
                    return float(x)
            return float(np.clip(a["mean"], low, high))
        raise ValueError(f"unknown distribution {self.kind}")

    def quantile_from_z(self, z: float) -> float:
        """Map a standard-normal score to this distribution (Gaussian copula)."""
        from scipy.stats import norm

        a = self.args
        if self.kind == "fixed":
            return float(a["value"])
        if self.kind == "lognormal":
            return float(a["median"] * np.exp(np.log(a["gsd"]) * z))
        u = float(norm.cdf(z))
        if self.kind == "uniform":
            return float(a["low"] + u * (a["high"] - a["low"]))
        if self.kind == "normal":
            low = a.get("low", -np.inf)
            high = a.get("high", np.inf)
            lo_u = norm.cdf((low - a["mean"]) / a["sd"]) if np.isfinite(low) else 0.0
            hi_u = norm.cdf((high - a["mean"]) / a["sd"]) if np.isfinite(high) else 1.0
            uu = lo_u + u * (hi_u - lo_u)
            uu = min(max(uu, 1e-12), 1 - 1e-12)
            return float(a["mean"] + a["sd"] * norm.ppf(uu))
        raise ValueError(f"unknown distribution {self.kind}")

    def bounds(self) -> tuple[float, float]:
        a = self.args
        if self.kind == "fixed":
            return float(a["value"]), float(a["value"])
        if self.kind == "uniform":
            return float(a["low"]), float(a["high"])
        if self.kind == "normal":
            return float(a.get("low", -np.inf)), float(a.get("high", np.inf))
        return 0.0, float("inf")


@dataclass(frozen=True)
class ParameterEntry:
    key: str
    status: str
    dist: Distribution
    source: str | None
    notes: str


@dataclass(frozen=True)
class ParameterDatabase:
    entries: Mapping[str, ParameterEntry]
    sources: Mapping[str, Mapping[str, Any]]

    def __getitem__(self, key: str) -> ParameterEntry:
        try:
            return self.entries[key]
        except KeyError as exc:
            raise KeyError(f"parameter '{key}' is not in the database") from exc

    def sample(self, key: str, rng: np.random.Generator) -> float:
        return self[key].dist.sample(rng)

    def by_status(self, status: str) -> list[str]:
        return sorted(k for k, e in self.entries.items() if e.status == status)

    def citation(self, key: str) -> str | None:
        src = self[key].source
        if src is None:
            return None
        s = self.sources[src]
        doi = s.get("doi")
        return f"{s['citation']}" + (f" doi:{doi}" if doi else " (DOI to be verified)")


def _parse(raw: Mapping[str, Any]) -> ParameterDatabase:
    sources = raw.get("sources", {}) or {}
    entries: dict[str, ParameterEntry] = {}
    for key, e in (raw.get("parameters") or {}).items():
        status = e.get("status")
        if status not in VALID_STATUS:
            raise ValueError(f"{key}: invalid status {status!r}")
        d = dict(e["dist"])
        kind = d.pop("dist")
        if kind not in VALID_DIST:
            raise ValueError(f"{key}: invalid distribution {kind!r}")
        src = e.get("source")
        if src is not None and src not in sources:
            raise ValueError(f"{key}: unknown source {src!r}")
        entries[key] = ParameterEntry(
            key=key,
            status=status,
            dist=Distribution(kind, {k: float(v) for k, v in d.items()}),
            source=src,
            notes=str(e.get("notes", "")),
        )
    return ParameterDatabase(entries=entries, sources=sources)


@lru_cache(maxsize=4)
def load_database(path: str | None = None) -> ParameterDatabase:
    if path is None:
        text = resources.files("surgisim").joinpath("data/parameters.yaml").read_text()
    else:
        text = Path(path).read_text()
    return _parse(yaml.safe_load(text))
