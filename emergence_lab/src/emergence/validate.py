"""Controllo di integrita' di un run: schema + coerenza referenziale + riferimenti ad array.

Un log che passa la validazione dello schema puo' comunque essere incoerente
(id duplicati, agenti che parlano prima di nascere, riferimenti ad array fuori
intervallo): le metriche darebbero numeri sbagliati senza avvisare. Qui si
trasforma ogni incoerenza in un errore o un avviso esplicito.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .runlog import ARRAYS_DIR, RunReader
from .schema import validate_event


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        return f"{len(self.errors)} errori, {len(self.warnings)} avvisi, {sum(self.counts.values())} eventi"


def array_rows(run_dir: Path, name: str) -> int:
    d = run_dir / ARRAYS_DIR / name
    total = 0
    for p in sorted(d.glob("*.npy")):
        total += int(np.load(p, mmap_mode="r").shape[0])
    return total


def validate_run(path: str | Path, max_errors: int = 50) -> ValidationReport:
    run = RunReader(path)
    rep = ValidationReport()

    def err(msg: str) -> None:
        if len(rep.errors) < max_errors:
            rep.errors.append(msg)

    counts: Counter[str] = Counter()
    last_t = -1
    last_gen = -1
    t_regress = gen_regress = 0
    born: dict[int, int] = {}
    died: set[int] = set()
    ids: dict[str, set[int]] = {"utterance": set(), "item": set(), "task": set()}
    before_birth = 0
    parents_seen: list[tuple[int, int]] = []
    vocab_n = len(run.manifest.get("action_vocab") or [])
    pa_len: int | None = None
    refs: list[tuple[str, dict[str, Any]]] = []
    actor_fields = {
        "state": ("agent",), "action": ("agent",), "utterance": ("speaker",),
        "interaction": ("src", "dst"), "item": ("creator",), "item_use": ("agent",),
        "harm": ("agent",), "self_prediction": ("agent",), "activation_snapshot": ("agent",),
        "law_opportunity": ("agent",), "death": ("agent",), "listen_trial": ("listener",),
    }
    n_events = 0
    for ev in run.iter_events():
        n_events += 1
        e = validate_event(ev)
        if e:
            err(f"evento #{n_events} ({ev.get('type')}): " + "; ".join(e))
            continue
        typ, t, gen = ev["type"], ev["t"], ev["gen"]
        counts[typ] += 1
        if t < last_t:
            t_regress += 1
        last_t = max(last_t, t)
        if gen < last_gen:
            gen_regress += 1
        last_gen = max(last_gen, gen)
        if typ == "birth":
            a = ev["agent"]
            if a in born:
                err(f"birth duplicata per agente {a}")
            born[a] = t
        elif typ == "death":
            if ev["agent"] in died:
                err(f"death duplicata per agente {ev['agent']}")
            died.add(ev["agent"])
        for k in actor_fields.get(typ, ()):
            a = ev[k]
            if a not in born:
                before_birth += 1
            elif t < born[a]:
                before_birth += 1
        if typ in ids:
            i = ev["id"]
            if i in ids[typ]:
                err(f"{typ}.id duplicato: {i}")
            ids[typ].add(i)
        if typ == "item":
            for p in ev["parents"]:
                parents_seen.append((ev["id"], p))
            if ev.get("vec"):
                refs.append(("item_vec", ev["vec"]))
        elif typ == "utterance":
            refs.append(("frames", ev["frames"]))
        elif typ == "activation_snapshot":
            refs.append(("act", ev["vec"]))
        elif typ == "listen_trial":
            n = len(ev["p_action"])
            if pa_len is None:
                pa_len = n
            if n != pa_len:
                err(f"listen_trial.p_action lunghezza {n} != {pa_len}")
            if vocab_n and n != vocab_n:
                err(f"listen_trial.p_action lunghezza {n} != action_vocab ({vocab_n})")
    rep.counts = dict(counts)
    if t_regress:
        rep.warnings.append(f"{t_regress} eventi con t decrescente (ordine di emissione non monotono)")
    if gen_regress:
        rep.warnings.append(f"{gen_regress} eventi con gen decrescente")
    if before_birth:
        rep.warnings.append(f"{before_birth} riferimenti ad agenti non ancora nati / senza birth")
    dangling = [(c, p) for c, p in parents_seen if p not in ids["item"]]
    if dangling:
        rep.warnings.append(f"{len(dangling)} genitori di item inesistenti (es. {dangling[0]})")
    sizes: dict[str, int] = {}
    for name, ref in refs:
        if name not in sizes:
            sizes[name] = array_rows(run.dir, name) if (run.dir / ARRAYS_DIR / name).exists() else 0
        if ref["arr"] != name:
            err(f"riferimento ad array '{ref['arr']}' dove ci si aspetta '{name}'")
        elif ref["row"] + ref["n"] > sizes[name]:
            err(f"riferimento {ref} oltre le {sizes[name]} righe di '{name}'")
    if run.status == "running":
        rep.warnings.append("manifest ancora in stato 'running' (run interrotto o non chiuso)")
    declared = run.manifest.get("event_counts")
    if declared is not None and dict(declared) != dict(counts) and run.is_final and not rep.errors:
        rep.warnings.append("event_counts del manifest != eventi letti")
    return rep
