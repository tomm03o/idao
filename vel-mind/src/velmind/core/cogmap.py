"""Mappa cognitiva: integrazione del percorso più memoria dei luoghi.

Perché esiste (audit, primo principio): nel mondo dei Vel la sopravvivenza
dipende da risorse **lontane e intermittenti** (il sale a 10-15 celle che si
esaurisce, l'acqua sicura, il cibo stagionale). La baseline scriptata muore in
circa 2,5 anni proprio perché "non ritrova il sale"; l'oracolo sopravvive 10 anni
perché conosce le mappe. Una rete ricorrente addestrata con BPTT a 32-64 tick non
ricorda un luogo visto tre giorni prima. Gli animali risolvono il problema con un
organo dedicato (integrazione del percorso e cellule di luogo): qui è un bias
induttivo esplicito, ablabile (``CoreConfig.cogmap=False``), che NON sceglie
azioni: fornisce soltanto token "c'era X in quella direzione, a quella
distanza, visto tanto tempo fa, con questa confidenza".

Cosa NON fa: non legge posizioni dal mondo. La posa è stimata dal solo corpo:

* direzione assoluta dalla bussola (percetto ``compass_kind``: il suo bearing è
  il nord relativo al corpo, quindi ``phi = pi/2 - bearing``; le anomalie
  magnetiche del mondo diventano errore di stima, come per un animale vero);
* spostamento dalla propriocezione, in due modelli di moto:
  ``"result"`` un passo su griglia a 8 vicini quando l'ultimo esito di
  ``intent/move`` riporta ``moved=1`` (vel-world: passo di Chebyshev, sqrt(2) in
  diagonale); ``"velocity"`` velocità costante nella direzione comandata
  mentre l'intento di moto è attivo (mondo di coordinamento).

Il ricordo è privato: non si eredita (la cultura deve passare dal campo).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..schema import Action, Observation


@dataclass
class CogMapConfig:
    motion: str = "result"  # "result" | "velocity" | "none"
    compass_kind: str | None = "orient/north"
    move_intent: str = "intent/move"
    move_param: str = "dir"
    n_dirs: int = 8
    speed: float = 0.5  # solo motion="velocity": celle/tick
    dir_relative: bool = False  # velocity: dir relativo al corpo (True) o assoluto (False)
    track_prefixes: tuple[str, ...] = ("resource/", "terrain/water", "substance/", "entity/predator", "entity/food")
    per_kind: int = 3
    merge_radius: float = 1.5
    negative_radius: float = 1.0  # entro questo raggio un sito non più percepito perde confidenza
    negative_factor: float = 0.3
    conf_decay: float = 0.9995  # per tick (emivita ~1400 tick = 22 giorni)
    min_conf: float = 0.05
    age_scale: float = 640.0  # tick per età normalizzata 1 (10 giorni)
    max_tokens: int = 12

    def __post_init__(self) -> None:
        if self.motion not in ("result", "velocity", "none"):
            raise ValueError("motion deve essere 'result', 'velocity' o 'none'")


@dataclass
class Site:
    kind: str
    x: float
    y: float
    mag: float
    t_seen: int
    conf: float = 1.0


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class CogMap:
    """Posa stimata e luoghi ricordati di un individuo."""

    def __init__(self, cfg: CogMapConfig | None = None):
        self.cfg = cfg or CogMapConfig()
        self.x = 0.0
        self.y = 0.0
        self.phi = 0.0
        self.sites: dict[str, list[Site]] = {}
        self._cmd: Action | None = None
        self._last_t: int | None = None

    # ------------------------------------------------------------------ posa
    def _heading_from(self, obs: Observation) -> float | None:
        ck = self.cfg.compass_kind
        if ck is None:
            return None
        for p in obs.percepts:
            if p.kind == ck and p.bearing is not None:
                return _wrap(math.pi / 2 - float(p.bearing))
        return None

    def commanded(self, action: Action | None) -> None:
        """Ultimo intento emesso (per il modello ``velocity``: persiste finché non cambia)."""
        if action is not None:
            self._cmd = action

    def update_pose(self, obs: Observation) -> None:
        c = self.cfg
        ph = self._heading_from(obs)
        if c.motion == "result":
            lr = obs.last_result
            if ph is not None:
                self.phi = ph
            if lr is not None and lr.intent == c.move_intent and lr.success and int(lr.detail.get("moved", 0) or 0) == 1:
                step = 1.0 / max(abs(math.cos(self.phi)), abs(math.sin(self.phi)), 1e-6)
                step = min(step, math.sqrt(2.0))
                self.x += step * math.cos(self.phi)
                self.y += step * math.sin(self.phi)
        elif c.motion == "velocity":
            if ph is not None:
                self.phi = ph
            a = self._cmd
            if a is not None and a.intent == c.move_intent:
                k = int(a.args.get(c.move_param, 0)) % c.n_dirs
                ang = 2 * math.pi * k / c.n_dirs + (self.phi if c.dir_relative else 0.0)
                self.x += c.speed * math.cos(ang)
                self.y += c.speed * math.sin(ang)

    # ---------------------------------------------------------------- luoghi
    def _tracked(self, kind: str) -> bool:
        return any(kind.startswith(p) for p in self.cfg.track_prefixes)

    def observe(self, obs: Observation) -> None:
        """Aggiorna posa e luoghi con l'osservazione del tick ``obs.tick``."""
        c = self.cfg
        t = int(obs.tick)
        dt = 1 if self._last_t is None else max(0, t - self._last_t)
        self._last_t = t
        self.update_pose(obs)
        if dt:
            f = c.conf_decay ** dt
            for lst in self.sites.values():
                for s in lst:
                    s.conf *= f
        seen: dict[str, list[tuple[float, float]]] = {}
        for p in obs.percepts:
            if p.distance is None or not self._tracked(p.kind):
                continue
            d = float(p.distance)
            ang = self.phi + (float(p.bearing) if p.bearing is not None else 0.0)
            px, py = self.x + d * math.cos(ang), self.y + d * math.sin(ang)
            seen.setdefault(p.kind, []).append((px, py))
            self._insert(p.kind, px, py, float(p.magnitude), t)
        # evidenza negativa: siti vicini alla posa che non sono più percepiti
        for kind, lst in self.sites.items():
            here = seen.get(kind, ())
            for s in lst:
                if math.hypot(s.x - self.x, s.y - self.y) <= c.negative_radius and not any(
                    math.hypot(s.x - qx, s.y - qy) <= c.merge_radius for qx, qy in here
                ):
                    s.conf *= c.negative_factor
            lst[:] = [s for s in lst if s.conf >= c.min_conf]

    def _insert(self, kind: str, x: float, y: float, mag: float, t: int) -> None:
        c = self.cfg
        lst = self.sites.setdefault(kind, [])
        best, bd = None, c.merge_radius
        for s in lst:
            d = math.hypot(s.x - x, s.y - y)
            if d <= bd:
                best, bd = s, d
        if best is not None:
            best.x = 0.5 * (best.x + x)
            best.y = 0.5 * (best.y + y)
            best.mag, best.t_seen, best.conf = mag, t, 1.0
            return
        lst.append(Site(kind, x, y, mag, t, 1.0))
        if len(lst) > c.per_kind:
            lst.sort(key=lambda s: (s.conf, s.t_seen))
            del lst[0]

    # ----------------------------------------------------------------- query
    def tokens(self, t: int) -> list[tuple[str, float, float, float, float]]:
        """(kind, bearing relativo al corpo, distanza, età normalizzata, confidenza)."""
        c = self.cfg
        out: list[tuple[float, tuple[str, float, float, float, float]]] = []
        for kind in sorted(self.sites):
            for s in self.sites[kind]:
                dx, dy = s.x - self.x, s.y - self.y
                d = math.hypot(dx, dy)
                bear = _wrap(math.atan2(dy, dx) - self.phi) if d > 1e-9 else 0.0
                age = (t - s.t_seen) / c.age_scale
                score = s.conf / (1.0 + d / 8.0)
                out.append((score, (kind, bear, d, age, s.conf)))
        out.sort(key=lambda z: (-z[0], z[1][0], z[1][2]))
        return [tok for _, tok in out[: c.max_tokens]]

    def n_sites(self) -> int:
        return sum(len(v) for v in self.sites.values())
