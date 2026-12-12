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
            if (p.kind == "entity/vel" and p.attrs.get("stage") == "stage/larva" and p.attrs.get("kin")
                    and p.distance is not None):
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


class OraclePolicy(ScriptedPolicy):
    """Baseline con conoscenza completa delle risorse (non solo dei sensi).

    Serve a un solo scopo: dimostrare che il mondo e' sopravvivibile da una
    popolazione che sa dove sono cibo, sale e acqua sicura. Usa gli stessi
    intenti e la stessa fisica degli altri agenti, ma sceglie le mete leggendo
    le mappe vere. NON e' un controllo per le metriche di emergenza.
    """

    def __init__(self, space: api.ActionSpace, world, seed: int = 0):
        super().__init__(space, seed)
        self.w = world

    # -- ricerca della meta piu' vicina, con cache per tick ---------------------
    def _nearest_cell(self, y: int, x: int, mask_fn, key: str):
        w = self.w
        cache = w.__dict__.setdefault("_oracle_cache", {})
        if cache.get("tick") != w.tick // 8:
            cache.clear()
            cache["tick"] = w.tick // 8
        if key not in cache:
            cache[key] = np.argwhere(mask_fn(w))
        pts = cache[key]
        if len(pts) == 0:
            return None
        d = (pts[:, 0] - y) ** 2 + (pts[:, 1] - x) ** 2
        k = int(np.argmin(d))
        return int(pts[k, 0]), int(pts[k, 1])

    def _toward(self, s: int, ty: int, tx: int) -> api.Action:
        w = self.w
        dy = int(np.sign(ty - w.y[s]))
        dx = int(np.sign(tx - w.x[s]))
        from .terrain import NEIGHBORS
        if dy == 0 and dx == 0:
            return api.Action("intent/move", {"dir": int(self.rng.integers(8))})
        comp = next(i for i, (a, b) in enumerate(NEIGHBORS) if a == dy and b == dx)
        return api.Action("intent/move", {"dir": int((int(w.heading[s]) - comp) % 8)})

    def act(self, obs: api.Observation) -> api.Action:
        from .terrain import SEA, RIVER, POND, CAVE
        w = self.w
        s = w.slot_of(obs.agent_id)
        y, x = int(w.y[s]), int(w.x[s])
        e, sl, temp = obs.intero["energy"], obs.intero["salt"], obs.intero["temp"]
        here = int(w.terrain.cell[y, x])
        # 1. predatori vicini (verita' del mondo)
        pr = w.eco.pred
        pi = np.flatnonzero(pr.alive & (np.abs(pr.y - y) <= 6) & (np.abs(pr.x - x) <= 6))
        if len(pi):
            k = pi[int(np.argmin((pr.y[pi] - y) ** 2 + (pr.x[pi] - x) ** 2))]
            return self._toward(s, int(np.clip(2 * y - pr.y[k], 0, w.n - 1)),
                                int(np.clip(2 * x - pr.x[k], 0, w.n - 1)))
        # 2. sale
        if sl < 0.45 or (sl < 0.85 and w.salt_state[y, x] > 0.3):
            if w.salt_state[y, x] > 0.2:
                return api.Action("intent/take_salt")
            t = self._nearest_cell(y, x, lambda W: W.salt_state > 0.3, "salt")
            if t:
                return self._toward(s, *t)
        # 3. cibo
        if e < 0.62:
            if w.eco.meat[y, x] > 0.2 or w.eco.plants[y, x] > 0.2:
                return api.Action("intent/eat")
            t = self._nearest_cell(y, x, lambda W: (W.eco.plants > 0.8) | (W.eco.meat > 0.5), "food")
            if t:
                return self._toward(s, *t)
        # 4. stress termico: acqua corrente o mare (mai stagni: parassita)
        if temp > 0.64 or temp < 0.4:
            if here in (SEA, RIVER, CAVE):
                return api.Action("intent/rest")
            t = self._nearest_cell(y, x, lambda W: (W.terrain.cell == RIVER) | (W.terrain.cell == CAVE), "refuge")
            if t:
                return self._toward(s, *t)
        # 5-0. cura: i figli e i fratelli (la cura vale solo verso i propri), ovunque nel mondo
        if e > 0.55:
            st0 = w.stages()
            lar = np.flatnonzero(w.alive & (st0 == 1))
            lar = [int(l) for l in lar if w._is_kin(s, int(l))]
            if lar:
                k = min(lar, key=lambda l: (int(w.y[l]) - y) ** 2 + (int(w.x[l]) - x) ** 2)
                if max(abs(int(w.y[k]) - y), abs(int(w.x[k]) - x)) <= 1:
                    for i, p in enumerate(obs.percepts):
                        if (p.kind == "entity/vel" and p.attrs.get("kin") and p.attrs.get("stage") == "stage/larva"
                                and p.distance is not None and p.distance <= 1.5):
                            return api.Action("intent/feed", {"target": i})
                else:
                    return self._toward(s, int(w.y[k]), int(w.x[k]))
        # 5a. riproduzione: cerca il partner idoneo piu' vicino ovunque nel mondo
        if obs.intero["repro"] == 0.5 and e > 0.6 and sl > 0.12:
            st = w.stages()
            opp = 1 - int(w.sex[s])
            ok = (w.alive & (st >= 2) & (w.sex == opp) & (w.mate_cooldown <= 0)
                  & (w.pregnant_until < 0) & (w.energy > 0.45))
            ok[s] = False
            cand = np.flatnonzero(ok)
            if len(cand):
                k = cand[int(np.argmin((w.y[cand] - y) ** 2 + (w.x[cand] - x) ** 2))]
                d = max(abs(int(w.y[k]) - y), abs(int(w.x[k]) - x))
                if d <= 1:
                    for i, p in enumerate(obs.percepts):
                        if (p.kind == "entity/vel" and p.distance is not None and p.distance <= 1.5
                                and p.attrs.get("sex") == opp and p.attrs.get("stage") != "stage/larva"):
                            return api.Action("intent/mate", {"target": i})
                else:
                    return self._toward(s, int(w.y[k]), int(w.x[k]))
        # 5. cura e riproduzione come la baseline cieca, ma con target a vista
        base = super().act(obs)
        if base.intent in ("intent/feed", "intent/mate"):
            return base
        # 6. semina nel tempo libero per sostenere il cibo
        if (w.terrain.cell[y, x] == 0 and w.terrain.fertility[y, x] > 0.2 and e > 0.8
                and w.eco.cultivated[y, x] <= 0 and self.rng.random() < 0.3):
            return api.Action("intent/sow")
        if e > 0.8 and here in (SEA, RIVER, CAVE, POND) and False:
            return api.Action("intent/rest")
        # ritorna alle zone fertili se ozia lontano
        if self.rng.random() < 0.5:
            t = self._nearest_cell(y, x, lambda W: W.eco.plants > 1.5, "lush")
            if t and (abs(t[0] - y) + abs(t[1] - x)) > 3:
                return self._toward(s, *t)
        return base
