"""Da ``Observation`` a righe di testo nella lingua inventata.

Una riga per evento sensoriale, sintassi stabile e compatta. Tutte le parole
vengono dal ``Lexicon``; la struttura usa solo simboli non linguistici
(``# - : .``) e parole meta del lessico. Nessun id di concetto grezzo e nessun
numero arabo compare mai nell'uscita: le quantità sono numeri-parola.

Sintassi delle righe (``W(x)`` = parola di x, ``N(k)`` = numero-parola):

* percetto:   ``[#N(i)|-] W(sense) W(kind) [dir] [dist] W(livello) [W(attr) val]*``
* interocez.: ``W(intero/x) W(livello)`` (solo se fuori dalla banda di equilibrio)
* dolore:     ``W(meta/pain) N(1..4)``  piacere: ``W(meta/pleasure) N(1..4)``
* cielo:      ``W(meta/sky) [W(sky/x) N(fase)]*`` (solo se cambia)
* inventario: ``W(meta/inventory) W(c)*``;  cella: ``W(meta/cell) [W(cell/x) val]*``
* esito:      ``W(meta/result) W(intento) W(meta/success|fail)``
* campo:      ``W(meta/heard) W(via) N(i) [dir] W(livello) W(meta/band) N(b)* [W(meta/say) w*]``

``importance`` (0..1) è un noisy-OR di componenti indipendenti:

``1 - Π(1 - c_k)`` con
  c_pain = min(1, pain), c_pleasure = 0.6·min(1, pleasure),
  c_homeo = 0.8·clip((max|v-0.5| - 0.15)/0.35, 0, 1),
  c_novel = 0.5·min(1, n_concetti_mai_visti/novelty_saturation),
  c_social = 0.3 se c'è un individuo percepito, 0.4 se c'è un segnale ascoltato,
  c_fail = 0.4 se l'ultima azione è fallita.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .lexicon import Lexicon
from .schema import (
    ActionSpace,
    HeardSignal,
    N_BANDS,
    Observation,
    Percept,
    SENSES,
    Scalar,
)

_SECTORS = {
    4: (("meta/ahead",), ("meta/left",), ("meta/behind",), ("meta/right",)),
    8: (
        ("meta/ahead",),
        ("meta/ahead", "meta/left"),
        ("meta/left",),
        ("meta/behind", "meta/left"),
        ("meta/behind",),
        ("meta/behind", "meta/right"),
        ("meta/right",),
        ("meta/ahead", "meta/right"),
    ),
}


@dataclass
class RenderConfig:
    max_lines: int = 16  # righe di percetti rese (le prime max_refs sono indirizzabili)
    distance_levels: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    bearing_sectors: int = 8
    intero_ok_band: float = 0.15  # |v-0.5| entro cui la variabile è "ok" e non si rende
    always_intero: bool = False
    pain_threshold: float = 0.05
    outcome_threshold: float = 0.3  # pain/pleasure sopra cui l'osservazione ha l'esito meta/pain|pleasure
    sky_steps: int = 8
    magnitude_levels: tuple[float, float] = (0.34, 0.67)
    heard_levels: tuple[float, float] = (0.05, 0.5)
    seen_cap: int = 4096
    novelty_saturation: int = 3
    auto_add: bool = True  # concetti sconosciuti vengono aggiunti al lessico (nuove parole, vecchie invariate)

    def __post_init__(self) -> None:
        if self.bearing_sectors not in _SECTORS:
            raise ValueError("bearing_sectors deve essere 4 o 8")
        if list(self.distance_levels) != sorted(set(self.distance_levels)):
            raise ValueError("distance_levels deve essere crescente")


@dataclass
class RenderedObs:
    lines: list[str]
    refs: list[Percept]
    importance: float
    tags: frozenset[str]
    outcomes: frozenset[str] = frozenset()
    heard_tokens: list[list[str]] = field(default_factory=list)


class Renderer:
    """Renderer per popolazione; tiene stato per agente (concetti visti, alias)."""

    def __init__(
        self,
        lexicon: Lexicon,
        action_space: ActionSpace,
        cfg: RenderConfig | None = None,
        heard_decoder: Callable[[HeardSignal], Sequence[str] | None] | None = None,
    ):
        self.lex = lexicon
        self.space = action_space
        self.cfg = cfg or RenderConfig()
        self.heard_decoder = heard_decoder
        self._seen: dict[int, set[str]] = {}
        self._alias: dict[int, dict[int, int]] = {}
        self._last_sky: dict[int, tuple] = {}
        for it in action_space.intents:
            self._w(it.name)
            for p in it.params:
                for o in p.options:
                    self._w(o)

    # ------------------------------------------------------------------ utils
    def _w(self, concept: str) -> str:
        if self.cfg.auto_add:
            return self.lex.ensure(concept)
        return self.lex.word(concept)

    def _num(self, n: int) -> str:
        return self.lex.number_word(max(0, int(n)))

    def _level(self, x: float, lo: float, hi: float) -> str:
        return self._w("meta/level_low" if x < lo else "meta/level_high" if x >= hi else "meta/level_ok")

    def _dir_words(self, bearing: float) -> list[str]:
        n = self.cfg.bearing_sectors
        k = int(round((bearing % (2 * math.pi)) / (2 * math.pi / n))) % n
        return [self._w(c) for c in _SECTORS[n][k]]

    def _dist_words(self, d: float) -> list[str]:
        levels = self.cfg.distance_levels
        q = min(levels, key=lambda L: (abs(L - d), L))
        if q <= 1:
            return [self._w("meta/near")]
        if q >= levels[-1]:
            return [self._w("meta/far")]
        return [self._num(q)]

    def forget(self, agent_id: int) -> None:
        """Dimentica lo stato dell'agente (morte)."""
        self._seen.pop(agent_id, None)
        self._alias.pop(agent_id, None)
        self._last_sky.pop(agent_id, None)

    def _alias_of(self, agent_id: int, entity_id: int) -> int:
        m = self._alias.setdefault(agent_id, {})
        if entity_id not in m:
            m[entity_id] = len(m)
        return m[entity_id]

    def _value(self, agent_id: int, key: str, v: Scalar) -> list[str]:
        if key == "entity_id" and isinstance(v, int) and not isinstance(v, bool):
            return [self._w("meta/other"), self._num(self._alias_of(agent_id, v))]
        if isinstance(v, bool):
            return [self._w("meta/level_high" if v else "meta/level_low")]
        if isinstance(v, str):
            return [self._w(v)]
        if isinstance(v, (int, float)):
            return [self._num(int(round(max(0.0, v))))]
        raise TypeError(f"valore non rendibile: {type(v)}")

    # --------------------------------------------------------------- relevance
    @staticmethod
    def _relevance(p: Percept) -> float:
        d = 0.0 if p.distance is None else max(0.0, p.distance)
        social = 0.5 if ("entity_id" in p.attrs or p.kind.startswith("entity/")) else 0.0
        return p.magnitude / (1.0 + d) + social

    def _rank(self, percepts: Sequence[Percept]) -> list[Percept]:
        def key(p: Percept):
            return (-self._relevance(p), SENSES.index(p.sense), p.kind, 0.0 if p.bearing is None else p.bearing)

        return sorted(percepts, key=key)

    # ------------------------------------------------------------------ main
    def render_observation(self, obs: Observation) -> RenderedObs:
        cfg = self.cfg
        aid = obs.agent_id
        ranked = self._rank(obs.percepts)[: cfg.max_lines]
        refs = ranked[: self.space.max_refs]
        ref_index = {id(p): i for i, p in enumerate(refs)}
        width = self.lex.number_width(max(0, self.space.max_refs - 1))

        lines: list[str] = []
        outcomes: set[str] = set()
        tags: set[str] = set(obs.concepts())

        # cielo (solo se cambia, quantizzato)
        if obs.sky:
            q = tuple((k, int(math.floor((v % 1.0) * cfg.sky_steps))) for k, v in sorted(obs.sky.items()))
            if self._last_sky.get(aid) != q:
                self._last_sky[aid] = q
                parts = [self._w("meta/sky")]
                for k, s in q:
                    parts += [self._w(k if "/" in k else f"sky/{k}"), self._num(s)]
                lines.append(" ".join(parts))

        # interocezione
        max_dev = 0.0
        for k in sorted(obs.intero):
            v = float(obs.intero[k])
            dev = abs(v - 0.5)
            max_dev = max(max_dev, dev)
            concept = k if "/" in k else f"intero/{k}"
            if dev > cfg.intero_ok_band or cfg.always_intero:
                lvl = self._level(v, 0.5 - cfg.intero_ok_band, 0.5 + cfg.intero_ok_band)
                lines.append(f"{self._w(concept)} {lvl}")
                if dev > cfg.intero_ok_band:
                    tags.add(f"{concept}:{'low' if v < 0.5 else 'high'}")
        if obs.pain >= cfg.pain_threshold:
            lines.append(f"{self._w('meta/pain')} {self._num(min(4, max(1, math.ceil(obs.pain * 4))))}")
        if obs.pleasure >= cfg.pain_threshold:
            lines.append(f"{self._w('meta/pleasure')} {self._num(min(4, max(1, math.ceil(obs.pleasure * 4))))}")
        if obs.pain >= cfg.outcome_threshold:
            outcomes.add("meta/pain")
        if obs.pleasure >= cfg.outcome_threshold:
            outcomes.add("meta/pleasure")

        if obs.inventory:
            lines.append(" ".join([self._w("meta/inventory")] + [self._w(c) for c in sorted(obs.inventory)]))
        if obs.cell:
            parts = [self._w("meta/cell")]
            for k in sorted(obs.cell):
                parts.append(self._w(k if "/" in k else f"cell/{k}"))
                parts += self._value(aid, k, obs.cell[k])
            lines.append(" ".join(parts))
        if obs.last_result is not None:
            r = obs.last_result
            lines.append(
                f"{self._w('meta/result')} {self._w(r.intent)} {self._w('meta/success' if r.success else 'meta/fail')}"
            )
            if not r.success:
                outcomes.add("meta/fail")

        # percetti in ordine stabile (senso, tipo, settore); l'indice è la rilevanza
        order = sorted(
            ranked,
            key=lambda p: (SENSES.index(p.sense), p.kind, 0.0 if p.bearing is None else round(p.bearing, 3)),
        )
        social = False
        for p in order:
            idx = ref_index.get(id(p))
            marker = "-" if idx is None else "#" + self.lex.number_word(idx, width=width).replace(" ", ".")
            parts = [marker, self._w(f"sense/{p.sense}"), self._w(p.kind)]
            if p.bearing is not None:
                parts += self._dir_words(p.bearing)
            if p.distance is not None:
                parts += self._dist_words(p.distance)
            parts.append(self._level(p.magnitude, *cfg.magnitude_levels))
            for k in sorted(p.attrs):
                parts.append(self._w(k if "/" in k else f"attr/{k}"))
                parts += self._value(aid, k, p.attrs[k])
            if "entity_id" in p.attrs or p.kind.startswith("entity/"):
                social = True
            lines.append(" ".join(parts))

        # campo ascoltato
        heard_tokens: list[list[str]] = []
        heard_sorted = sorted(enumerate(obs.heard), key=lambda t: -t[1].power)
        for rank, (_, h) in enumerate(heard_sorted):
            via = self._w(f"meta/via_{h.via}")
            parts = [self._w("meta/heard"), via, self._num(rank)]
            if h.source_hint is not None:
                parts += self._dir_words(h.source_hint)
            parts.append(self._level(h.power, *cfg.heard_levels))
            band_energy = (h.frames.astype("float64") ** 2).sum(axis=(0, 2))
            if band_energy.sum() > 0:
                top = sorted(range(N_BANDS), key=lambda b: (-band_energy[b], b))[:2]
                parts.append(self._w("meta/band"))
                parts += [self._num(b) for b in sorted(top)]
            toks: Sequence[str] | None = self.heard_decoder(h) if self.heard_decoder else None
            if toks:
                heard_tokens.append(list(toks))
                parts.append(self._w("meta/say"))
                parts += list(toks)
            else:
                heard_tokens.append([])
            lines.append(" ".join(parts))

        # novità e importanza
        seen = self._seen.setdefault(aid, set())
        new = {c for c in obs.concepts() if c not in seen}
        if len(seen) + len(new) > cfg.seen_cap:
            seen.clear()
        seen |= new
        c_pain = min(1.0, max(0.0, obs.pain))
        c_pleasure = 0.6 * min(1.0, max(0.0, obs.pleasure))
        c_homeo = 0.8 * min(1.0, max(0.0, (max_dev - cfg.intero_ok_band) / 0.35))
        c_novel = 0.5 * min(1.0, len(new) / cfg.novelty_saturation)
        c_social = 0.4 if obs.heard else (0.3 if social else 0.0)
        c_fail = 0.4 if (obs.last_result is not None and not obs.last_result.success) else 0.0
        keep = 1.0
        for c in (c_pain, c_pleasure, c_homeo, c_novel, c_social, c_fail):
            keep *= 1.0 - c
        return RenderedObs(
            lines=lines,
            refs=list(refs),
            importance=float(min(1.0, max(0.0, 1.0 - keep))),
            tags=frozenset(tags),
            outcomes=frozenset(outcomes),
            heard_tokens=heard_tokens,
        )
