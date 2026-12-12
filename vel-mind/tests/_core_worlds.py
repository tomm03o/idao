"""Mondi minimi e deterministici per i test del nucleo (nessun mock: implementano schema.World)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from velmind.schema import (
    ActionResult,
    ActionSpace,
    AgentState,
    GroundTruth,
    IntentSpec,
    Observation,
    ParamSpec,
    Percept,
    StepResult,
)


class ChoiceWorld:
    """Bandito contestuale: un indizio ``cue/a`` o ``cue/b``; l'intento giusto dà piacere,
    quello sbagliato dolore. Nessuno muore."""

    def __init__(self, n: int = 8, seed: int = 0):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.tick = 0
        self.cue = {i: int(self.rng.integers(2)) for i in range(n)}
        self.r = {i: (0.0, 0.0) for i in range(n)}
        self.correct = 0
        self.total = 0

    def action_space(self):
        return ActionSpace((IntentSpec("intent/left"), IntentSpec("intent/right")), max_refs=2)

    def concepts(self):
        return ["cue/a", "cue/b", "intent/left", "intent/right"]

    def agent_states(self):
        return {i: AgentState(i, float(i), 0.0, lineage=0) for i in range(self.n)}

    def terrain(self):
        return None

    def observe(self):
        return {
            i: Observation(i, self.tick, intero={"energy": 0.5}, pain=self.r[i][0], pleasure=self.r[i][1],
                           percepts=[Percept("chem", "cue/a" if self.cue[i] == 0 else "cue/b", 1.0, 0.0, 1.0)])
            for i in range(self.n)
        }

    def step(self, outputs, thinking_cost):
        for i in range(self.n):
            o = outputs.get(i)
            ok = o is not None and o.action is not None and o.action.intent == ("intent/left" if self.cue[i] == 0 else "intent/right")
            self.correct += int(ok)
            self.total += 1
            self.r[i] = (0.0, 1.0) if ok else (0.5, 0.0)
            self.cue[i] = int(self.rng.integers(2))
        self.tick += 1
        return StepResult(self.tick)

    def ground_truth(self):
        return GroundTruth(self.tick)


class DeathWorld:
    """Vivere costa dolore costante (0,2/tick, nessun piacere); ``intent/die`` uccide
    subito, senza dolore. Ogni morto è sostituito. Con il ritorno troncato alla morte
    (vecchio sonno) morire "conviene"; con la morte come stato assorbente no."""

    def __init__(self, n: int = 8, seed: int = 0):
        self.n = n
        self.tick = 0
        self.alive_ids = list(range(n))
        self.next_id = n
        self.deaths = 0
        self.die_choices = 0
        self.choices = 0

    def action_space(self):
        return ActionSpace((IntentSpec("intent/wait"), IntentSpec("intent/die")), max_refs=1)

    def concepts(self):
        return ["intent/wait", "intent/die", "thing/x"]

    def agent_states(self):
        return {i: AgentState(i, float(k), 0.0, lineage=0) for k, i in enumerate(self.alive_ids)}

    def terrain(self):
        return None

    def observe(self):
        return {i: Observation(i, self.tick, intero={"energy": 0.5}, pain=0.2, pleasure=0.0,
                               percepts=[Percept("chem", "thing/x", 1.0, 0.0, 1.0)]) for i in self.alive_ids}

    def step(self, outputs, thinking_cost):
        deaths, births = [], []
        for i in list(self.alive_ids):
            o = outputs.get(i)
            self.choices += 1
            if o is not None and o.action is not None and o.action.intent == "intent/die":
                self.die_choices += 1
                deaths.append(i)
        for i in deaths:
            self.alive_ids.remove(i)
            self.alive_ids.append(self.next_id)
            births.append(self.next_id)
            self.next_id += 1
            self.deaths += 1
        self.tick += 1
        return StepResult(self.tick, births=births, deaths=deaths)

    def ground_truth(self):
        return GroundTruth(self.tick)


class PairWorld:
    """Due individui fermi a distanza ``d``; serve a verificare i tempi del campo."""

    def __init__(self, d: float = 1.0):
        self.tick = 0
        self.d = d

    def action_space(self):
        return ActionSpace((IntentSpec("intent/rest"), IntentSpec("intent/move", (ParamSpec("dir", "choice", n=8),))), max_refs=2)

    def concepts(self):
        return ["intent/rest", "intent/move", "entity/vel"]

    def agent_states(self):
        return {0: AgentState(0, 5.0, 5.0, lineage=0), 1: AgentState(1, 5.0 + self.d, 5.0, lineage=0)}

    def terrain(self):
        return None

    def observe(self):
        return {i: Observation(i, self.tick, intero={"energy": 0.5},
                               percepts=[Percept("vib", "entity/vel", 1.0, 0.0, self.d, {"entity_id": 1 - i})]) for i in (0, 1)}

    def step(self, outputs, thinking_cost):
        self.tick += 1
        return StepResult(self.tick)

    def ground_truth(self):
        return GroundTruth(self.tick, per_agent={0: {"referent": "dir/0"}, 1: {"referent": "dir/4"}})
