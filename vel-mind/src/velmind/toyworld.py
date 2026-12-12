"""Mondo di coordinamento minimo per esercitare l'intero livello cognitivo.

Non è il simulatore dei Vel (quello è del thread "mondo"): è un ambiente vero ma
piccolo che implementa il protocollo ``schema.World`` e il gioco del documento
(fase 2, passo 5): *uno sa dove si trova il cibo, l'altro deve arrivarci*.
Serve a (a) testare il ciclo di popolazione end-to-end, (b) misurare costi e
throughput, (c) condurre esperimenti sulla comunicazione con verità nota.

Regole
------
* Griglia ``size×size`` toroidale. Gli individui sono in coppie. In ogni coppia
  c'è una sola sorgente di cibo, visibile **solo** al "vedente" (raggio grande);
  il "cieco" ha raggio di vista corto e deve fidarsi di ciò che sente sul campo.
* Intenti: ``move`` (8 direzioni, persiste finché non cambia), ``eat`` (solo il
  cieco ha "la bocca": se è nella cella del cibo, il pasto è condiviso con il
  compagno e il cibo rinasce altrove), ``rest``. Il vedente non può mangiare:
  la cooperazione è necessaria e il canale è l'unico modo di coordinarsi.
* Omeostasi: energia in [0,1], decade per tick e per movimento; ``pain`` cresce
  sotto 0.35, ``pleasure`` è l'aumento di energia. Energia 0 → morte e nascita di
  un sostituto con la memoria dei genitori (la coppia sopravvissuta).
* ``ground_truth().per_agent[id]["referent"]`` = direzione vera del cibo per il
  cieco della coppia, come id di concetto ``dir/k`` (k = settore 0..7): è il
  contenuto che il messaggio dovrebbe portare.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .schema import (
    ActionResult,
    ActionSpace,
    AgentState,
    GroundTruth,
    IntentSpec,
    MindOutput,
    Observation,
    ParamSpec,
    Percept,
    StepResult,
)

N_DIRS = 8
DIR_CONCEPTS = tuple(f"dir/{k}" for k in range(N_DIRS))
INTENT_MOVE, INTENT_EAT, INTENT_REST = "intent/move", "intent/eat", "intent/rest"


@dataclass
class ToyConfig:
    size: int = 24
    n_pairs: int = 4
    vision_seer: float = 16.0
    vision_blind: float = 3.0
    metabolism: float = 0.002
    move_cost: float = 0.001
    speed: float = 0.5  # celle per tick: il pensiero e il campo hanno latenza, il mondo non deve fuggire
    food_energy: float = 0.5
    pain_below: float = 0.35
    start_energy: float = 0.8
    eat_radius: float = 1.5
    seed: int = 0
    max_ticks: int = 10_000
    # Il ruolo (vedente / cieco) è un tratto del corpo esposto in ``AgentState.traits``
    # ("trait/seer"): i due corpi sono diversi (occhi lunghi contro bocca). Senza, una
    # politica condivisa non può sapere chi deve mangiare.
    role_trait: bool = False


@dataclass
class _Ag:
    id: int
    pair: int
    seer: bool
    x: float
    y: float
    energy: float
    lineage: int
    born: int
    move_dir: int | None = None
    eating: bool = False
    last: ActionResult | None = None
    prev_energy: float = 0.0


class UniformMedium:
    """Mezzo uniforme: assorbimento costante per banda (aria)."""

    def __init__(self, absorption: Sequence[float] | None = None):
        self.a = np.asarray(absorption if absorption is not None else [0.0] * 8, dtype=np.float64)

    def band_absorption(self, x: float, y: float) -> np.ndarray:
        return self.a

    def band_absorption_many(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.a, (len(xs), 8)).copy()


class CoordinationWorld:
    def __init__(self, cfg: ToyConfig | None = None, medium: UniformMedium | None = None):
        self.cfg = cfg or ToyConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.tick = 0
        self._medium = medium or UniformMedium()
        self._agents: dict[int, _Ag] = {}
        self._next_id = 0
        self._food: dict[int, tuple[float, float]] = {}
        self.eaten = 0
        self.deaths_total = 0
        for p in range(self.cfg.n_pairs):
            self._food[p] = self._new_food(p)
            for seer in (True, False):
                self._spawn(p, seer, lineage=p)

    # ------------------------------------------------------------ utilità
    def _wrap(self, v: float) -> float:
        return v % self.cfg.size

    def _delta(self, a: float, b: float) -> float:
        d = (b - a + self.cfg.size / 2) % self.cfg.size - self.cfg.size / 2
        return d

    def _new_food(self, pair: int) -> tuple[float, float]:
        return (float(self.rng.integers(self.cfg.size)), float(self.rng.integers(self.cfg.size)))

    def _spawn(self, pair: int, seer: bool, lineage: int) -> int:
        i = self._next_id
        self._next_id += 1
        self._agents[i] = _Ag(
            i, pair, seer,
            float(self.rng.integers(self.cfg.size)), float(self.rng.integers(self.cfg.size)),
            self.cfg.start_energy, lineage, self.tick, prev_energy=self.cfg.start_energy,
        )
        return i

    def _sector(self, dx: float, dy: float) -> int:
        ang = math.atan2(dy, dx) % (2 * math.pi)
        return int(round(ang / (2 * math.pi / N_DIRS))) % N_DIRS

    # ----------------------------------------------------------- protocollo
    def action_space(self) -> ActionSpace:
        return ActionSpace(
            intents=(
                IntentSpec(INTENT_MOVE, (ParamSpec("dir", "choice", n=N_DIRS),), energy_cost=self.cfg.move_cost),
                IntentSpec(INTENT_EAT),
                IntentSpec(INTENT_REST),
            ),
            max_refs=4,
        )

    def concepts(self) -> Sequence[str]:
        base = [INTENT_MOVE, INTENT_EAT, INTENT_REST, "entity/food", "entity/vel", "stage/adult", "stage/larva", "stage/elder"]
        base += list(DIR_CONCEPTS) + ["intero/energy", "sky/sun", "trait/size"]
        if self.cfg.role_trait:
            base.append("trait/seer")
        return base

    def agent_states(self) -> Mapping[int, AgentState]:
        return {
            i: AgentState(i, a.x, a.y, 0.0, True, a.lineage, "adult",
                          traits={"trait/size": 0.5, **({"trait/seer": 1.0 if a.seer else 0.0} if self.cfg.role_trait else {})})
            for i, a in self._agents.items()
        }

    def terrain(self):
        return self._medium

    def observe(self) -> Mapping[int, Observation]:
        c = self.cfg
        out: dict[int, Observation] = {}
        for i, a in self._agents.items():
            pr: list[Percept] = []
            fx, fy = self._food[a.pair]
            dx, dy = self._delta(a.x, fx), self._delta(a.y, fy)
            d = math.hypot(dx, dy)
            rng_v = c.vision_seer if a.seer else c.vision_blind
            if d <= rng_v:
                pr.append(Percept("light", "entity/food", magnitude=1.0, bearing=math.atan2(dy, dx), distance=d))
            for j, b in self._agents.items():
                if j != i and b.pair == a.pair:
                    ox, oy = self._delta(a.x, b.x), self._delta(a.y, b.y)
                    od = math.hypot(ox, oy)
                    if od <= max(c.vision_blind * 3, 6.0):
                        pr.append(Percept("light", "entity/vel", magnitude=0.8, bearing=math.atan2(oy, ox), distance=od, attrs={"entity_id": j}))
            e = a.energy
            pain = max(0.0, c.pain_below - e) / c.pain_below
            pleasure = max(0.0, e - a.prev_energy)
            out[i] = Observation(
                agent_id=i, tick=self.tick, intero={"intero/energy": float(e)}, pain=float(pain), pleasure=float(min(1.0, pleasure * 2)),
                percepts=pr, sky={"sky/sun": (self.tick % 64) / 64.0}, last_result=a.last,
            )
        return out

    def ground_truth(self) -> GroundTruth:
        per: dict[int, dict] = {}
        facts: list[tuple[str, str, str]] = []
        for i, a in self._agents.items():
            fx, fy = self._food[a.pair]
            sec = self._sector(self._delta(a.x, fx), self._delta(a.y, fy))
            if not a.seer:
                per[i] = {"referent": DIR_CONCEPTS[sec]}
            facts.append((f"agent/{i}", "food_dir", DIR_CONCEPTS[sec]))
        return GroundTruth(self.tick, facts=facts, variables={"eaten": self.eaten}, per_agent=per)

    def step(self, outputs: Mapping[int, MindOutput], thinking_cost: Mapping[int, float]) -> StepResult:
        c = self.cfg
        births: list[int] = []
        deaths: list[int] = []
        info_parents: dict[int, list[int]] = {}
        for i, o in outputs.items():
            a = self._agents.get(i)
            if a is None or o.action is None:
                continue
            if o.action.intent == INTENT_MOVE:
                a.move_dir, a.eating = int(o.action.args.get("dir", 0)) % N_DIRS, False
            elif o.action.intent == INTENT_REST:
                a.move_dir, a.eating = None, False
            elif o.action.intent == INTENT_EAT:
                a.move_dir, a.eating = None, True
        for i, a in self._agents.items():
            if a.eating:  # "mangiare" è uno stato persistente finché non si cambia intento
                fx, fy = self._food[a.pair]
                ok = (not a.seer) and math.hypot(self._delta(a.x, fx), self._delta(a.y, fy)) <= c.eat_radius
                a.last = ActionResult(INTENT_EAT, ok)
                if ok:
                    for b in self._agents.values():  # il pasto è condiviso nella coppia
                        if b.pair == a.pair:
                            b.energy = min(1.0, b.energy + c.food_energy)
                    self._food[a.pair] = self._new_food(a.pair)
                    self.eaten += 1
                    a.eating = False
        for i, a in list(self._agents.items()):
            a.prev_energy = a.energy
            a.energy -= c.metabolism + thinking_cost.get(i, 0.0)
            if a.move_dir is not None:
                ang = 2 * math.pi * a.move_dir / N_DIRS
                a.x = self._wrap(a.x + c.speed * math.cos(ang))
                a.y = self._wrap(a.y + c.speed * math.sin(ang))
                a.energy -= c.move_cost
            a.energy = min(1.0, a.energy)
            if a.energy <= 0.0:
                deaths.append(i)
        for i in deaths:
            dead = self._agents.pop(i)
            self.deaths_total += 1
            mates = [j for j, b in self._agents.items() if b.pair == dead.pair]
            nid = self._spawn(dead.pair, dead.seer, dead.lineage)
            births.append(nid)
            if mates:
                info_parents[nid] = mates[:2]
        self.tick += 1
        return StepResult(self.tick, births, deaths, done=self.tick >= c.max_ticks, info={"parents": info_parents})
