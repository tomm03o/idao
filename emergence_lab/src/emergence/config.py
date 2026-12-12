"""Configurazione degli esperimenti: YAML -> piano di run (condizioni x seed appaiati).

Disegno appaiato: l'indice di seed i produce lo stesso seed numerico in ogni
condizione, quindi se il simulatore deriva TUTTO il mondo dal seed (terreno,
chimica, fondatori) le condizioni differiscono solo per l'ablazione, e i confronti
usano la differenza appaiata (varianza molto minore).

Struttura del file (tutte le chiavi sconosciute sono errore, per evitare refusi silenziosi):

    experiment: nome_senza_spazi
    phase: 3
    description: testo libero
    world:
      adapter: "vel.cli:run"        # callable python run(spec, writer) -> dict | None
      command: null                 # in alternativa: lista argv con {run_dir} {seed} {spec_path}
      params: {days: 120, policy: scripted, config: {}}
    seeds: {base: 20261212, n: 10}
    conditions:
      core: {}
      inert: {params: {config: {"culture.artifacts_readable": false}}}
    control: core                   # condizione di riferimento per i contrasti
    metrics:
      families: all                 # oppure lista
      params: {lang.structure: {n_boot: 99}}
    stop: {...}                     # criteri etici/di viabilita' online (vedi ethics.py)
    claims: [...]                   # verdetti (vedi verdict.py)
    exit_criteria: [...]            # gate di fase (vedi gates.py)
    execution: {workers: 2, resume: true, timeout_s: null, strict_schema: true}
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .ethics import validate_stop

TOP_KEYS = {
    "experiment", "phase", "description", "world", "seeds", "conditions", "control",
    "metrics", "stop", "claims", "exit_criteria", "execution",
}
WORLD_KEYS = {"adapter", "command", "params"}
SEED_KEYS = {"base", "n", "confirmatory_offset"}
EXEC_KEYS = {"workers", "resume", "timeout_s", "strict_schema", "validate", "root"}
CONDITION_KEYS = {"params", "description"}


class ConfigError(ValueError):
    pass


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def derive_seeds(base: int, n: int, offset: int = 0) -> list[int]:
    """Seed deterministici e indipendenti: il seed i non cambia se n cresce.
    `offset` sposta l'indice di partenza (seed confirmatori disgiunti da quelli esplorativi)."""
    ss = np.random.SeedSequence(int(base))
    kids = ss.spawn(offset + n)[offset:]
    return [int(k.generate_state(1, dtype=np.uint32)[0]) for k in kids]


def validate_config(cfg: Mapping[str, Any]) -> list[str]:
    errs: list[str] = []
    for k in cfg:
        if k not in TOP_KEYS:
            errs.append(f"chiave sconosciuta: {k}")
    if not isinstance(cfg.get("experiment"), str) or not cfg.get("experiment", "").replace("_", "").replace("-", "").isalnum():
        errs.append("experiment: stringa alfanumerica (con - e _) obbligatoria")
    w = cfg.get("world")
    if not isinstance(w, Mapping):
        errs.append("world obbligatorio")
    else:
        for k in w:
            if k not in WORLD_KEYS:
                errs.append(f"world.{k} sconosciuta")
        if bool(w.get("adapter")) == bool(w.get("command")):
            errs.append("world: specificare esattamente uno tra adapter e command")
        if w.get("adapter") and ":" not in str(w["adapter"]):
            errs.append("world.adapter deve essere 'modulo:funzione'")
        if w.get("command") and not (isinstance(w["command"], list) and all(isinstance(x, str) for x in w["command"])):
            errs.append("world.command deve essere una lista di stringhe")
    s = cfg.get("seeds")
    if not isinstance(s, Mapping) or not isinstance(s.get("base"), int) or not isinstance(s.get("n"), int) or s["n"] < 1:
        errs.append("seeds: {base:int, n:int>=1} obbligatorio")
    else:
        for k in s:
            if k not in SEED_KEYS:
                errs.append(f"seeds.{k} sconosciuta")
    conds = cfg.get("conditions")
    if not isinstance(conds, Mapping) or not conds:
        errs.append("conditions: almeno una condizione")
    else:
        for name, c in conds.items():
            if not isinstance(name, str):
                errs.append(f"nome condizione non stringa: {name!r} (attenzione: null/yes/no/on/off sono tipi in YAML)")
                continue
            if not str(name).replace("_", "").replace("-", "").isalnum():
                errs.append(f"nome condizione non valido: {name}")
            if c is not None and not isinstance(c, Mapping):
                errs.append(f"condizione {name}: deve essere un mapping")
            elif c:
                for k in c:
                    if k not in CONDITION_KEYS:
                        errs.append(f"condizione {name}: chiave sconosciuta {k}")
    ctl = cfg.get("control")
    if ctl is not None and isinstance(conds, Mapping) and ctl not in conds:
        errs.append(f"control '{ctl}' non e' tra le condizioni")
    errs += validate_stop(cfg.get("stop"))
    for key in ("claims", "exit_criteria"):
        if cfg.get(key) is not None and not isinstance(cfg[key], list):
            errs.append(f"{key} deve essere una lista")
    ex = cfg.get("execution") or {}
    for k in ex:
        if k not in EXEC_KEYS:
            errs.append(f"execution.{k} sconosciuta")
    return errs


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    condition: str
    seed_index: int
    seed: int
    run_dir: Path
    spec: dict[str, Any]          # cio' che riceve il simulatore: {"seed", **params}
    config_hash: str              # hash della sola parte che determina il run

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment, "condition": self.condition,
            "seed_index": self.seed_index, "seed": self.seed,
            "run_dir": str(self.run_dir), "spec": self.spec, "config_hash": self.config_hash,
        }


class Experiment:
    """Configurazione validata + piano dei run."""

    def __init__(self, cfg: Mapping[str, Any], root: str | Path | None = None, source: str | None = None) -> None:
        errs = validate_config(cfg)
        if errs:
            raise ConfigError("; ".join(errs))
        self.cfg: dict[str, Any] = copy.deepcopy(dict(cfg))
        self.source = source
        ex = self.cfg.get("execution") or {}
        self.root = Path(root or ex.get("root") or "runs") / self.cfg["experiment"]
        self.control: str = self.cfg.get("control") or next(iter(self.cfg["conditions"]))
        self.workers = int(ex.get("workers", 1))
        self.resume = bool(ex.get("resume", True))
        self.timeout_s = ex.get("timeout_s")
        self.strict_schema = bool(ex.get("strict_schema", True))

    @classmethod
    def from_file(cls, path: str | Path, root: str | Path | None = None) -> "Experiment":
        p = Path(path)
        cfg = yaml.safe_load(p.read_text())
        if not isinstance(cfg, dict):
            raise ConfigError(f"{p}: radice YAML non e' un mapping")
        return cls(cfg, root=root, source=str(p))

    @property
    def name(self) -> str:
        return str(self.cfg["experiment"])

    @property
    def conditions(self) -> list[str]:
        return [str(c) for c in self.cfg["conditions"]]

    def seeds(self) -> list[int]:
        s = self.cfg["seeds"]
        return derive_seeds(s["base"], s["n"], s.get("confirmatory_offset", 0))

    def condition_params(self, cond: str) -> dict[str, Any]:
        base = (self.cfg["world"].get("params") or {})
        over = ((self.cfg["conditions"][cond] or {}).get("params")) or {}
        return deep_merge(base, over)

    def plan(self, only: list[str] | None = None) -> list[RunSpec]:
        out: list[RunSpec] = []
        seeds = self.seeds()
        for cond in self.conditions:
            if only and cond not in only:
                continue
            params = self.condition_params(cond)
            for i, sd in enumerate(seeds):
                spec = {"seed": sd, **params}
                h = canonical_hash({
                    "world": {k: self.cfg["world"].get(k) for k in ("adapter", "command")},
                    "spec": spec,
                })
                out.append(RunSpec(self.name, cond, i, sd, self.root / cond / f"seed_{i:03d}", spec, h))
        return out

    def metric_families(self) -> list[str] | None:
        fam = (self.cfg.get("metrics") or {}).get("families", "all")
        return None if fam == "all" else list(fam)

    def metric_params(self) -> dict[str, dict[str, Any]]:
        return dict((self.cfg.get("metrics") or {}).get("params") or {})

    def metrics_hash(self) -> str:
        return canonical_hash({"f": self.metric_families(), "p": self.metric_params()})
