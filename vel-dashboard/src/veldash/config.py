"""Impostazioni della dashboard e radici navigabili (sola lettura)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .util import short_id


@dataclass
class Source:
    id: str
    label: str
    path: Path
    kind: str  # runs | kaggle | external | logs

    def to_dict(self) -> dict:
        return {"id": self.id, "label": self.label, "path": str(self.path), "kind": self.kind,
                "exists": self.path.exists()}


@dataclass
class Settings:
    roots: list[Path] = field(default_factory=list)          # cartelle con run/esperimenti (scansione ricorsiva)
    kaggle_out: list[Path] = field(default_factory=list)     # dove kaggle_run.py scarica gli output
    external: list[tuple[str, Path]] = field(default_factory=list)  # (etichetta, cartella) di altri progetti, sola lettura
    logs: list[Path] = field(default_factory=list)           # file o cartelle di log extra
    gpu_lock: list[Path] = field(default_factory=list)
    host: str = "127.0.0.1"
    port: int = 8765
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".veldash" / "cache")
    scan_interval: float = 10.0
    scan_depth: int = 7
    stale_s: float = 900.0
    index_all: bool = True
    kaggle: bool = True
    kaggle_interval: float = 120.0
    kaggle_pull: str = "auto"                                # auto | off
    kaggle_filter: str = "vel-"
    kaggle_refs: list[str] = field(default_factory=list)
    machine_interval: float = 2.0
    proc_patterns: list[str] = field(default_factory=list)
    allow_remote: bool = False
    all_gpu_procs: bool = False

    def sources(self) -> list[Source]:
        out: list[Source] = []
        seen: set[str] = set()

        def add(label: str, p: Path, kind: str) -> None:
            try:
                rp = str(p.resolve())
            except OSError:
                rp = str(p)
            if rp in seen:
                return
            seen.add(rp)
            out.append(Source(f"s{len(out)}", label, p, kind))

        for p in self.roots:
            add(p.name or str(p), p, "runs")
        for p in self.kaggle_out:
            add("kaggle: " + (p.name or str(p)), p, "kaggle")
        for label, p in self.external:
            add(label, p, "external")
        for p in self.logs:
            add("log: " + (p.name or str(p)), p, "logs")
        return out

    def lock_candidates(self) -> list[Path]:
        cands = list(self.gpu_lock)
        env = os.environ.get("VEL_GPU_LOCK")
        if env:
            cands.append(Path(env))
        for base in [*self.roots, *[p for _, p in self.external], Path.cwd()]:
            cands.append(base / "GPU_LOCK")
            cands.append(base.parent / "GPU_LOCK")
        uniq: list[Path] = []
        for c in cands:
            if c not in uniq:
                uniq.append(c)
        return uniq

    def signature(self) -> str:
        return short_id("|".join(str(p) for p in self.roots))
