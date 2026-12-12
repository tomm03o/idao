"""Politiche di baseline nello stesso mondo, scriptate o casuali.

`ScriptedPolicy` legge solo l'Observation (nessuna verità nascosta) e guida i
bisogni omeostatici con regole fisse: non scopre nulla, non cambia e non
comunica. Serve come baseline per le metriche e come test di sopravvivenza
del mondo ("agenti scriptati che restano coerenti per 10 anni").
"""
from __future__ import annotations

import numpy as np

from . import api


def _dir_to(bearing: float | None, rng: np.random.Generator) -> int:
    if bearing is None:
        return int(rng.integers(8))
    return int(round(bearing / (np.pi / 4))) % 8


class RandomPolicy:
    """Azioni casuali tra gli intenti disponibili: baseline nulla."""

    def __init__(self, space: api.ActionSpace, seed: int = 0):
        self.space = space
        self.rng = np.random.default_rng(seed)

    def act(self, obs: api.Observation) -> api.Action:
        it = self.space.intents[int(self.rng.integers(len(self.space.intents)))]
        args: dict = {}
        for p in it.params:
            if p.kind == "choice":
                args[p.name] = int(self.rng.integers(p.n))
            elif p.kind == "percept":
                args[p.name] = int(self.rng.integers(max(1, len(obs.percepts))))
            else:
                args[p.name] = p.options[int(self.rng.integers(len(p.options)))]
        return api.Action(it.name, args)


class ScriptedPolicy:
    def __init__(self, space: api.ActionSpace, seed: int = 0):
        self.space = space
        self.rng = np.random.default_rng(seed)
        self.cold_threshold = 0.38

    def _nearest(self, obs: api.Observation, kind: str):
        best = None
        for i, p in enumerate(obs.percepts):
            if p.kind == kind and p.distance is not None and (best is None or p.distance < best[1].distance):
                best = (i, p)
        return best

    def _go(self, obs, kind, on_cell_intent: str, args=None):
        near = self._nearest(obs, kind)
        if near is None:
            return None
        i, p = near
        if p.distance < 0.5:
            return api.Action(on_cell_intent, args or {})
        return api.Action("intent/move", {"dir": _dir_to(p.bearing, self.rng)})

    def act(self, obs: api.Observation) -> api.Action:
        r = self.rng
        e, s, integ, temp = (obs.intero["energy"], obs.intero["salt"], obs.intero["integrity"],
                             obs.intero["temp"])
        # 1. fuga dai predatori vicini
        for p in obs.percepts:
            if p.kind == "entity/predator" and p.distance is not None and p.distance < 5 and p.bearing is not None:
                return api.Action("intent/move", {"dir": _dir_to(p.bearing + np.pi, r)})
        # 2. stress termico: l'acqua e' un rifugio sia dal caldo sia dal freddo estremo
        if (temp > 0.64 or temp < self.cold_threshold) and obs.cell.get("terrain") not in (
                "terrain/pond", "terrain/river", "terrain/sea", "terrain/cave"):
            a = self._go(obs, "terrain/water", "intent/rest")
            if a:
                return a
        if temp < self.cold_threshold:
            for k, item in enumerate(obs.inventory):
                if item != "item/none" and not obs.cell.get("fire"):
                    return api.Action("intent/fire", {"slot": k})
            if obs.cell.get("terrain") == "terrain/cave" or obs.cell.get("shelter") or obs.cell.get("fire"):
                return api.Action("intent/rest")
        # 3. sale
        if s < 0.35:
            if obs.cell.get("salt", 0) > 0.3:
                return api.Action("intent/take_salt")
            a = self._go(obs, "resource/salt", "intent/take_salt")
            if a:
                return a
        # 4. cibo
        if e < 0.6:
            if obs.cell.get("meat", 0) > 0.2 or obs.cell.get("plants", 0) > 0.2:
                return api.Action("intent/eat")
            for kind in ("resource/meat", "resource/plant"):
                a = self._go(obs, kind, "intent/eat")
                if a:
                    return a
            if obs.cell.get("terrain") in ("terrain/pond", "terrain/river", "terrain/sea"):
                return api.Action("intent/eat")
        # 5. cura delle larve
        for i, p in enumerate(obs.percepts):
            if p.kind == "entity/vel" and p.attrs.get("stage") == "stage/larva" and p.distance is not None:
                if p.distance <= 1.5 and e > 0.55:
                    return api.Action("intent/feed", {"target": i})
                if p.distance < 6 and e > 0.55:
                    return api.Action("intent/move", {"dir": _dir_to(p.bearing, r)})
        # 6. riproduzione
        if obs.intero["repro"] == 0.5 and e > 0.55 and s > 0.12:
            for i, p in enumerate(obs.percepts):
                if (p.kind == "entity/vel" and p.attrs.get("stage") in ("stage/adult",)
                        and p.attrs.get("sex") != obs.cell.get("self_sex")
                        and p.distance is not None and p.distance <= 1.5):
                    return api.Action("intent/mate", {"target": i})
            for p in obs.percepts:
                if (p.kind == "entity/vel" and p.attrs.get("stage") == "stage/adult"
                        and p.attrs.get("sex") != obs.cell.get("self_sex")
                        and p.distance is not None and p.distance < 10):
                    return api.Action("intent/move", {"dir": _dir_to(p.bearing, r)})
        # 7. riposo se sazio, altrimenti esplora
        if e > 0.85 and r.random() < 0.5:
            return api.Action("intent/rest")
        return api.Action("intent/move", {"dir": int(r.integers(8)) if r.random() < 0.3 else 0})


def run_policy(world, policy_factory, ticks: int, decide_every: int = 4):
    """Esegue il mondo con una politica per individuo, ricalcolando le decisioni
    ogni `decide_every` tick. Restituisce la lista dei riassunti giornalieri."""
    space = world.action_space()
    policies: dict[int, object] = {}
    history = []
    for _ in range(ticks):
        outputs = {}
        if world.tick % decide_every == 0:
            for aid, obs in world.observe().items():
                pol = policies.get(aid)
                if pol is None:
                    pol = policies[aid] = policy_factory(space, aid)
                outputs[aid] = api.MindOutput(agent_id=aid, tick=world.tick, action=pol.act(obs))
        res = world.step(outputs, {})
        if world.tick % world.cfg.time.ticks_per_day == 0:
            history.append(world.summary())
        if res.done:
            break
    return history
