"""Ecologia: piante coltivabili, alghe, erbivori (piccoli e grandi), predatori,
carcasse, parassita dell'acqua stagnante.

Leggi esatte:
- piante: crescita logistica r·B·(1 - B/K) modulata da temperatura, umidità e
  luce stagionale; K = capacità·fertilità, moltiplicata se la cella è seminata;
  diffusione spontanea dei semi verso le celle vicine.
- alghe: crescono in acqua dolce e salata con temperatura e luce.
- erbivori: fuggono le minacce (predatori, Vel adulti) lungo il gradiente di
  densità; altrimenti salgono il gradiente di biomassa vegetale; si riproducono
  oltre una soglia di energia. I grandi richiedono almeno due Vel che attaccano
  insieme nello stesso tick (gestito in world.py).
- predatori: solo terrestri (l'acqua è un rifugio), evitano il fuoco, inseguono
  la preda più densa nel raggio; attaccano nella stessa cella. I gruppi di Vel
  adulti riducono la probabilità di successo.
- parassita: la carica cresce nelle celle stagnanti sopra una soglia termica,
  decresce al freddo; un Vel che nuota o mangia alghe in una cella carica si infetta.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import EcologyConfig
from .spatial import MOVES, density, integral, directional_sums, clip_move, one_per_cell
from .terrain import Terrain, LAND, ROCK, CAVE, SEA, RIVER, POND, blur

MEAT_SMALL, MEAT_LARGE, MEAT_PREDATOR = 1.5, 5.0, 2.0
MEAT_DECAY_PER_DAY = 0.25
HERB_HP_SMALL, HERB_HP_LARGE, PRED_HP = 0.2, 1.0, 0.8


@dataclass
class AnimalArrays:
    y: np.ndarray
    x: np.ndarray
    energy: np.ndarray
    age: np.ndarray        # tick
    lifespan: np.ndarray   # tick
    hp: np.ndarray
    large: np.ndarray      # bool (solo erbivori)
    alive: np.ndarray

    @classmethod
    def empty(cls, cap: int) -> "AnimalArrays":
        return cls(
            y=np.zeros(cap, np.int64), x=np.zeros(cap, np.int64), energy=np.zeros(cap),
            age=np.zeros(cap, np.int64), lifespan=np.zeros(cap, np.int64), hp=np.zeros(cap),
            large=np.zeros(cap, bool), alive=np.zeros(cap, bool),
        )

    def spawn(self, ys, xs, energy, lifespan, hp, large) -> int:
        free = np.flatnonzero(~self.alive)[: len(ys)]
        k = len(free)
        if k == 0:
            return 0
        self.y[free] = ys[:k]
        self.x[free] = xs[:k]
        self.energy[free] = energy[:k] if np.ndim(energy) else energy
        self.age[free] = 0
        self.lifespan[free] = lifespan[:k]
        self.hp[free] = hp[:k] if np.ndim(hp) else hp
        self.large[free] = large[:k] if np.ndim(large) else large
        self.alive[free] = True
        return k

    @property
    def count(self) -> int:
        return int(self.alive.sum())


class Ecology:
    def __init__(self, cfg: EcologyConfig, terrain: Terrain, ticks_per_day: int,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.t = terrain
        self.tpd = ticks_per_day
        self.rng = rng
        n = terrain.size
        cell = terrain.cell
        self.land_walkable = (cell == LAND) | (cell == ROCK) | (cell == CAVE)
        self.plant_capacity = (cfg.plant_capacity * terrain.fertility).astype(np.float32)
        self.plants = (self.plant_capacity * rng.uniform(0.3, 0.8, (n, n))).astype(np.float32)
        self.cultivated = np.zeros((n, n), np.float32)   # giorni residui di effetto semina
        water = (cell == SEA) | (cell == RIVER) | (cell == POND)
        self.water = water
        self.algae_capacity = np.where(water, cfg.algae_capacity, 0.0).astype(np.float32)
        self.algae_capacity[cell == SEA] *= 0.6
        self.algae = (self.algae_capacity * 0.5).astype(np.float32)
        self.meat = np.zeros((n, n), np.float32)
        self.parasite = (terrain.stagnation * 0.3).astype(np.float32)

        self.herb = AnimalArrays.empty(cfg.herbivore_max)
        self.pred = AnimalArrays.empty(cfg.predator_max)
        self._seed_animals()

    # -- inizializzazione ----------------------------------------------------
    def _seed_animals(self) -> None:
        c, rng = self.cfg, self.rng
        fertile = np.argwhere(self.land_walkable & (self.plant_capacity > 0.5))
        idx = rng.choice(len(fertile), size=c.herbivore_init, replace=True)
        ys, xs = fertile[idx].T
        large = rng.random(c.herbivore_init) < c.herbivore_large_fraction
        hp = np.where(large, HERB_HP_LARGE, HERB_HP_SMALL)
        ls = rng.integers(c.animal_lifespan_days[0] // 2, c.animal_lifespan_days[0],
                          c.herbivore_init) * self.tpd
        self.herb.spawn(ys, xs, rng.uniform(0.8, 1.6, c.herbivore_init), ls, hp, large)
        self.herb.age[: c.herbivore_init] = rng.integers(0, ls)
        walk = np.argwhere(self.land_walkable)
        idx = rng.choice(len(walk), size=c.predator_init, replace=True)
        ys, xs = walk[idx].T
        ls = rng.integers(c.animal_lifespan_days[1] // 2, c.animal_lifespan_days[1],
                          c.predator_init) * self.tpd
        self.pred.spawn(ys, xs, rng.uniform(1.0, 2.0, c.predator_init), ls, PRED_HP, False)
        self.pred.age[: c.predator_init] = rng.integers(0, ls)

    # -- processi lenti ------------------------------------------------------
    def slow_update(self, dt_days: float, temp: np.ndarray, humidity: float, light_season: float) -> None:
        c = self.cfg
        # Risposta termica delle piante: zero sotto 2°, ottimo tra 16 e 26, cala oltre 34.
        tf = np.clip((temp - 2.0) / 14.0, 0.0, 1.0) * np.clip((36.0 - temp) / 10.0, 0.0, 1.0)
        growth = c.plant_growth_per_day * tf * (0.3 + 0.7 * humidity) * light_season
        K = self.plant_capacity * np.where(self.cultivated > 0, c.cultivated_bonus, 1.0)
        B = self.plants
        dB = growth * B * (1.0 - B / np.maximum(K, 1e-6)) * dt_days
        # Diffusione dei semi: le piante colonizzano celle fertili vicine vuote.
        spread = c.plant_seed_spread * dt_days * blur(B, 1, 1) * (self.plant_capacity > 0)
        # Gelo: sotto -2° la biomassa muore lentamente.
        frost = np.where(temp < -2.0, 0.04 * dt_days * B, 0.0)
        self.plants = np.clip(B + dB + spread - frost, 0.0, K).astype(np.float32)
        self.cultivated = np.maximum(self.cultivated - dt_days, 0.0)

        af = np.clip((temp - 0.0) / 18.0, 0.0, 1.0)
        A = self.algae
        dA = c.algae_growth_per_day * af * light_season * A * (1 - A / np.maximum(self.algae_capacity, 1e-6))
        self.algae = np.clip(A + (dA + 0.002 * (self.algae_capacity > 0)) * dt_days, 0.0,
                             self.algae_capacity).astype(np.float32)

        self.meat = (self.meat * (1.0 - MEAT_DECAY_PER_DAY) ** dt_days).astype(np.float32)
        self.meat[self.meat < 0.01] = 0.0

        # Parassita: logistico sopra soglia termica, decade al freddo. La siccità
        # (umidità bassa) concentra l'acqua e favorisce la crescita.
        stag = self.t.stagnation
        warm = np.clip((temp - c.parasite_temp_threshold) / 10.0, -1.0, 1.0)
        conc = 1.0 + 0.8 * (1.0 - humidity)
        P = self.parasite
        dP = c.parasite_growth_per_day * dt_days * np.where(
            warm > 0, warm * conc * P * (1 - P) + 0.01 * stag, warm * P)
        self.parasite = (np.clip(P + dP, 0.0, 1.0) * (stag > 0)).astype(np.float32)

    def immigrate(self, day: int) -> int:
        """Arrivo di predatori dalla terraferma quando la popolazione e' sotto soglia."""
        c = self.cfg
        if c.predator_immigration_n <= 0 or day % max(c.predator_immigration_interval_days, 1) != 0:
            return 0
        if self.pred.count >= c.predator_immigration_floor:
            return 0
        n = self.t.size
        walk = np.argwhere(self.land_walkable)
        edge = np.minimum.reduce([walk[:, 0], n - 1 - walk[:, 0], walk[:, 1], n - 1 - walk[:, 1]])
        pool = walk[edge <= np.quantile(edge, 0.15)]
        idx = self.rng.choice(len(pool), size=c.predator_immigration_n, replace=True)
        ys, xs = pool[idx].T
        ls = self.rng.integers(c.animal_lifespan_days[1] // 2, c.animal_lifespan_days[1],
                               c.predator_immigration_n) * self.tpd
        return self.pred.spawn(ys, xs, self.rng.uniform(1.5, 2.5, c.predator_immigration_n), ls, PRED_HP, False)

    # -- animali, ogni tick --------------------------------------------------
    def step_animals(self, vel_y: np.ndarray, vel_x: np.ndarray, vel_adult: np.ndarray,
                     vel_vulnerable: np.ndarray, fire: np.ndarray, tick: int,
                     events: "list[tuple]") -> dict[str, np.ndarray]:
        """Muove e nutre gli animali. Restituisce gli attacchi dei predatori ai Vel
        come dict con indici dei Vel colpiti (gestiti dal mondo)."""
        c, rng, n = self.cfg, self.rng, self.t.size
        h, p = self.herb, self.pred
        hi = np.flatnonzero(h.alive)
        pi = np.flatnonzero(p.alive)

        herb_den = density(h.y[hi], h.x[hi], n)
        pred_den = density(p.y[pi], p.x[pi], n)
        vel_adult_den = density(vel_y[vel_adult], vel_x[vel_adult], n)
        vel_vuln_den = density(vel_y[vel_vulnerable], vel_x[vel_vulnerable], n)
        fire_grid = (fire > 0).astype(np.float64)

        # Erbivori -----------------------------------------------------------
        if len(hi):
            threat = integral(pred_den * 3.0 + vel_adult_den + fire_grid * 2.0)
            threat_l = integral(pred_den * 3.0 + fire_grid * 2.0
                                + (vel_adult_den if c.large_herbivore_flees_vel else 0.0))
            food = integral(self.plants.astype(np.float64))
            r = c.herbivore_sense
            t_dir = np.where(h.large[hi][:, None],
                             directional_sums(threat_l, h.y[hi], h.x[hi], r, reach=2),
                             directional_sums(threat, h.y[hi], h.x[hi], r, reach=2))
            f_dir = directional_sums(food, h.y[hi], h.x[hi], 2, reach=1)
            score = f_dir / (f_dir.max(axis=1, keepdims=True) + 1e-9) - 3.0 * t_dir / (
                t_dir.max(axis=1, keepdims=True) + 1e-9) * (t_dir.max(axis=1, keepdims=True) > 0)
            score += 0.35 * rng.standard_normal(score.shape)
            moves = self._walkable_argmax(h.y[hi], h.x[hi], score)
            ny, nx = clip_move(h.y[hi], h.x[hi], moves, n)
            ok = self.land_walkable[ny, nx]
            h.y[hi] = np.where(ok, ny, h.y[hi])
            h.x[hi] = np.where(ok, nx, h.x[hi])
            # Mangiare: un morso per tick dalla cella (in ordine casuale di conflitto
            # approssimato: ogni erbivoro prende min(morso, biomassa/occupanti)).
            occ = density(h.y[hi], h.x[hi], n)
            avail = self.plants[h.y[hi], h.x[hi]] / np.maximum(occ[h.y[hi], h.x[hi]], 1.0)
            bite = np.minimum(c.herbivore_bite * np.where(h.large[hi], 1.6, 1.0), avail)
            np.subtract.at(self.plants, (h.y[hi], h.x[hi]), bite.astype(np.float32))
            np.maximum(self.plants, 0.0, out=self.plants)
            meta = c.herbivore_metabolism * np.where(h.large[hi], 1.6, 1.0)
            h.energy[hi] = np.minimum(h.energy[hi] + bite * c.herbivore_efficiency - meta,
                                      c.herbivore_energy_cap)
            h.age[hi] += 1

        # Predatori -----------------------------------------------------------
        attacks_on_vel: list[int] = []
        if len(pi):
            prey = integral(herb_den + 1.5 * vel_vuln_den + 0.4 * vel_adult_den
                            + 0.5 * np.minimum(self.meat.astype(np.float64), 3.0))
            fear = integral(fire_grid * 5.0 + vel_adult_den * 0.35)
            r = c.predator_sense
            pr_dir = directional_sums(prey, p.y[pi], p.x[pi], r, reach=2)
            fe_dir = directional_sums(fear, p.y[pi], p.x[pi], 2, reach=1)
            score = pr_dir / (pr_dir.max(axis=1, keepdims=True) + 1e-9) - 1.5 * fe_dir
            score += 0.3 * rng.standard_normal(score.shape)
            moves = self._walkable_argmax(p.y[pi], p.x[pi], score)
            ny, nx = clip_move(p.y[pi], p.x[pi], moves, n)
            ok = self.land_walkable[ny, nx] & (fire[ny, nx] <= 0)
            p.y[pi] = np.where(ok, ny, p.y[pi])
            p.x[pi] = np.where(ok, nx, p.x[pi])
            p.energy[pi] -= c.predator_metabolism
            p.age[pi] += 1
            # Necrofagia: i predatori mangiano carcasse nella propria cella.
            occ = density(p.y[pi], p.x[pi], n)
            share = self.meat[p.y[pi], p.x[pi]] / np.maximum(occ[p.y[pi], p.x[pi]], 1.0)
            bite = np.minimum(c.predator_scavenge_rate, share)
            np.subtract.at(self.meat, (p.y[pi], p.x[pi]), bite.astype(np.float32))
            np.maximum(self.meat, 0.0, out=self.meat)
            p.energy[pi] += bite * c.predator_scavenge_efficiency

            # Caccia agli erbivori nella stessa cella.
            if len(hi):
                hcell = one_per_cell(h.y, h.x, n, h.alive)
                target = hcell[p.y[pi] * n + p.x[pi]]
                has = target >= 0
                # successo: piccolo 0.5, grande 0.12 per tick
                prob = np.where(h.large[np.maximum(target, 0)], 0.12, 0.5)
                win = has & (rng.random(len(pi)) < prob)
                for k in np.flatnonzero(win):
                    t = target[k]
                    if not h.alive[t]:
                        continue
                    h.alive[t] = False
                    gain = c.predator_kill_gain * (2.0 if h.large[t] else 1.0)
                    p.energy[pi[k]] += gain
                    leftover = (MEAT_LARGE if h.large[t] else MEAT_SMALL) * 0.3
                    self.meat[h.y[t], h.x[t]] += leftover
                    events.append((tick, "herb_killed_by_predator", int(t), int(pi[k]),
                                   int(h.y[t]), int(h.x[t]), 0.0))
            # Attacchi ai Vel nella stessa cella: il mondo applica danno e difesa.
            if len(vel_y):
                vel_any = np.ones(len(vel_y), bool)
                vcell = one_per_cell(vel_y, vel_x, n, vel_any)
                target = vcell[p.y[pi] * n + p.x[pi]]
                hungry = p.energy[pi] < 1.6
                for k in np.flatnonzero((target >= 0) & hungry):
                    attacks_on_vel.append(int(target[k]) * 100000 + int(pi[k]))

        # Riproduzione e morte ------------------------------------------------
        self._reproduce(h, c.herbivore_birth_energy, c.animal_lifespan_days[0], large_from_parent=True)
        self._reproduce(p, c.predator_birth_energy, c.animal_lifespan_days[1], large_from_parent=False)
        for arr, kind in ((h, "herb"), (p, "pred")):
            dead = arr.alive & ((arr.energy <= 0) | (arr.age >= arr.lifespan) | (arr.hp <= 0))
            for k in np.flatnonzero(dead):
                self.meat[arr.y[k], arr.x[k]] += (MEAT_LARGE if arr.large[k] else MEAT_SMALL) * 0.5 \
                    if kind == "herb" else MEAT_PREDATOR * 0.5
            arr.alive[dead] = False
        att = np.array(attacks_on_vel, dtype=np.int64)
        return {"vel": att // 100000, "predator": att % 100000}

    def _walkable_argmax(self, ys: np.ndarray, xs: np.ndarray, score: np.ndarray) -> np.ndarray:
        n = self.t.size
        ny = np.clip(ys[:, None] + MOVES[None, :, 0], 0, n - 1)
        nx = np.clip(xs[:, None] + MOVES[None, :, 1], 0, n - 1)
        s = np.where(self.land_walkable[ny, nx], score, -np.inf)
        return np.argmax(s, axis=1)

    def _reproduce(self, arr: AnimalArrays, threshold: float, lifespan_days: int,
                   large_from_parent: bool) -> None:
        ready = np.flatnonzero(arr.alive & (arr.energy > threshold))
        if len(ready) == 0:
            return
        free = np.flatnonzero(~arr.alive)
        k = min(len(ready), len(free))
        if k == 0:
            return
        parents = ready[:k]
        arr.energy[parents] *= 0.5
        ls = self.rng.integers(lifespan_days // 2, lifespan_days, k) * self.tpd
        large = arr.large[parents] if large_from_parent else np.zeros(k, bool)
        hp = np.where(large, HERB_HP_LARGE, HERB_HP_SMALL) if large_from_parent else np.full(k, PRED_HP)
        arr.spawn(arr.y[parents], arr.x[parents], arr.energy[parents].copy(), ls, hp, large)

    # -- interazioni dei Vel con l'ecologia --------------------------------
    def harvest_plants(self, y: np.ndarray, x: np.ndarray, amount: np.ndarray) -> np.ndarray:
        """Prende fino ad `amount` di biomassa per ciascun richiedente; conflitti in
        ordine dell'array (i richiedenti successivi trovano meno)."""
        got = np.zeros(len(y))
        for i in range(len(y)):
            a = min(float(amount[i]), float(self.plants[y[i], x[i]]))
            self.plants[y[i], x[i]] -= a
            got[i] = a
        return got

    def take(self, grid_name: str, y: np.ndarray, x: np.ndarray, amount: np.ndarray) -> np.ndarray:
        grid = getattr(self, grid_name)
        got = np.zeros(len(y))
        for i in range(len(y)):
            a = min(float(amount[i]), float(grid[y[i], x[i]]))
            grid[y[i], x[i]] -= a
            got[i] = a
        return got
