"""VelWorld: il mondo completo con i corpi dei Vel.

Implementa il contratto mondo↔mente (`velmind.schema.World`) per duck typing:
gli oggetti scambiati sono dataclass di `vel.api` con gli stessi nomi e campi
dello schema, convertibili 1:1. Il mondo non contiene mai parole umane: ogni
percetto ha un id di concetto opaco ("terrain/water"), e lo stato interno
esce già normalizzato con dolore e piacere calcolati.

Ordine di un tick:
 1. costo di pensare e parlare sottratto all'energia;
 2. intenti (uno per adulto/larva, in ordine casuale riproducibile);
 3. fisiologia passiva (metabolismo, sale, temperatura, parassita, età, gravidanza);
 4. ecologia animale e attacchi dei predatori;
 5. caccia cooperativa ai grandi erbivori, fuochi, rifugi, tracce;
 6. processi lenti (clima, piante, sostanze) ogni `slow_update_ticks`;
 7. morti, nascite, log.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import api
from .chemistry import Chemistry, PROPS, P, generate_chemistry, folk_knowledge
from .climate import Climate
from .config import WorldConfig
from .ecology import Ecology, MEAT_LARGE, MEAT_SMALL
from .genome import (EmanationBasis, G, crossover, express, random_genomes)
from .sky import Sky
from .spatial import one_per_cell
from .terrain import (CAVE, CELL_NAMES, LAND, NEIGHBORS, POND, RIVER, ROCK, SEA,
                      Terrain, generate_terrain)

STAGES = ("egg", "larva", "adult", "elder")
EGG, LARVA, ADULT, ELDER = range(4)
ENERGY_SET, SALT_SET = 0.65, 0.55
SCALE_PLEASURE = 25.0
INTENT_COOLDOWN_REST = 0.0

Event = dict[str, Any]


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def compass_angle(i: int) -> float:
    dy, dx = NEIGHBORS[i]
    return float(np.arctan2(-dy, dx))


class VelWorld:
    MATE_WINDOW = 12
    CAUSE_MAP = {"old_age": "age", "parasite": "disease", "killed": "violence", "injury": "other",
                 "heat": "other"}
    """Simulatore di mondo. Un `seed` determina tutto: terreno, chimica, clima
    nascosto, fondatori e ogni scelta casuale del mondo (disegno appaiato)."""

    def __init__(self, cfg: WorldConfig | None = None, sink: Callable[[Event], None] | None = None):
        self.cfg = cfg or WorldConfig()
        c = self.cfg
        self.sink = sink or (lambda e: None)
        root = np.random.SeedSequence(c.seed)
        s_terrain, s_chem, s_climate, s_eco, s_pop, s_dyn, s_basis, s_info = root.spawn(8)
        self.rng = np.random.default_rng(s_dyn)
        self.rng_info = np.random.default_rng(s_info)  # depositi: stesso seed, stessi depositi tra ablazioni
        self.tick = 0
        n = c.terrain.size
        self.n = n

        self.terrain: Terrain = generate_terrain(c.terrain, c.chemistry, np.random.default_rng(s_terrain))
        self.chem: Chemistry = generate_chemistry(c.chemistry, np.random.default_rng(s_chem))
        self.folk = folk_knowledge(self.chem, c.chemistry, np.random.default_rng(s_chem.spawn(1)[0]))
        self.sky = Sky(c.time)
        self.climate = Climate(c.climate, self.terrain, np.random.default_rng(s_climate))
        self.eco = Ecology(c.ecology, self.terrain, c.time.ticks_per_day, np.random.default_rng(s_eco))
        self.emanation_basis = EmanationBasis.generate(np.random.default_rng(s_basis), 16, 32, 4)

        # Oggetti del mondo
        self.fire = np.zeros((n, n), np.int32)             # tick residui
        self.shelter = np.zeros((n, n), np.float32)         # giorni di durata residua
        self.trace_strength = np.zeros((n, n), np.float16)
        self.trace_frame = np.zeros((n, n, 8, 4), np.float16)
        self.salt_state = self.terrain.salt.copy()
        self.substances = self.terrain.substances.copy()

        # Individui (slot a capacità fissa)
        cap = c.species.max_population
        self.cap = cap
        S = c.species
        self.alive = np.zeros(cap, bool)
        self.aid = np.full(cap, -1, np.int64)
        self.next_id = 0
        self.id_to_slot: dict[int, int] = {}
        self.y = np.zeros(cap, np.int64)
        self.x = np.zeros(cap, np.int64)
        self.heading = np.zeros(cap, np.int64)
        self.genome = np.zeros((cap, 32))
        self.sex = np.zeros(cap, np.int64)                  # 0 femmina, 1 maschio
        self.age = np.zeros(cap, np.int64)
        self.lifespan = np.zeros(cap, np.int64)
        self.energy = np.zeros(cap)
        self.salt = np.zeros(cap)
        self.integrity = np.zeros(cap)
        self.core_temp = np.full(cap, S.core_temp_set)
        self.parasite_load = np.zeros(cap)
        self.move_progress = np.zeros(cap)
        self.inventory = np.full((cap, S.inventory_slots), -1, np.int64)
        self.inv_item = np.full((cap, S.inventory_slots), -1, np.int64)  # id istanza oggetto
        self._next_item = 0
        self.partner_id = np.full(cap, -1, np.int64)
        self.cache_radius = np.zeros(cap)
        self.sentinel_radius = np.zeros(cap)
        self._hunters: list[int] = []
        self._task_last: dict[tuple, int] = {}
        self.caches: list[dict[str, Any]] = []
        self.cache_food = np.zeros((n, n), np.float32)
        self.cache_salt = np.zeros((n, n), np.float32)
        self._next_cache = 0
        self._cache_cells = np.argwhere((self.terrain.cell == LAND) | (self.terrain.cell == ROCK))
        self._next_task = 0
        self._harm_seen: set[tuple[int, str]] = set()
        self._harm_open: dict[tuple[int, str], list[float]] = {}
        self._law_last: dict[tuple[int, str], int] = {}
        self.calm = np.zeros(cap, bool)
        self.mate_cooldown = np.zeros(cap, np.int64)
        self.pregnant_until = np.full(cap, -1, np.int64)
        self.partner_genome = np.zeros((cap, 32))
        self.lineage = np.zeros(cap, np.int64)
        self.generation = np.zeros(cap, np.int64)
        self.parents = [(-1, -1)] * cap
        self.drive_prev = np.zeros(cap)
        self.pain = np.zeros(cap)
        self.pleasure = np.zeros(cap)
        self.reward_acc = np.zeros(cap)
        self.intent: list[api.Action | None] = [None] * cap
        self._intent_ref: list[tuple[str, int] | None] = [None] * cap
        self.last_result: list[api.ActionResult | None] = [None] * cap
        self.seg_start = np.zeros(cap, np.int64)
        self.seg_task: list[str | None] = [None] * cap
        self.deaths_pending: list[tuple[int, str]] = []
        self.births_tick: list[int] = []
        self.deaths_tick: list[int] = []
        self.pheno: dict[str, np.ndarray] = {}
        self._refs: dict[int, list[tuple[str, int]]] = {}
        self._events_cache: list[Event] = []
        self.totals = {"births": 0, "deaths": 0}
        self.death_causes: dict[str, int] = {}

        self._action_space = self._build_action_space()
        self._found_population(s_pop)
        self._refresh_climate(force=True)
        self._update_caches(initial=True)

    # ------------------------------------------------------------------ setup
    def _found_population(self, ss: np.random.SeedSequence) -> None:
        rng = np.random.default_rng(ss)
        S = self.cfg.species
        n0 = S.n_init
        # Fondatori raggruppati in 2-3 gruppi vicino all'acqua dolce e a terreno fertile.
        fertile = np.argwhere((self.terrain.cell == LAND) & (self.terrain.fertility > 0.35))
        if len(fertile) == 0:
            fertile = np.argwhere(self.terrain.cell == LAND)
        n_groups = 3
        # I gruppi fondatori partono a meno di 14 celle da un giacimento di sale:
        # il sale resta una pressione (si esaurisce, bisogna migrare) ma non uccide al via.
        salt_cells = np.argwhere(self.terrain.salt_capacity > 0.5)
        if len(salt_cells):
            d = np.sqrt(((fertile[:, None, :] - salt_cells[None, ::7, :]) ** 2).sum(-1)).min(axis=1)
            near = fertile[d < 14]
            if len(near) >= n_groups:
                fertile = near
        centers = fertile[rng.choice(len(fertile), n_groups, replace=False)]
        genomes = random_genomes(rng, n0)
        for i in range(n0):
            cy, cx = centers[i % n_groups]
            y = int(np.clip(cy + rng.integers(-4, 5), 0, self.n - 1))
            x = int(np.clip(cx + rng.integers(-4, 5), 0, self.n - 1))
            if self.terrain.cell[y, x] == SEA:
                y, x = int(cy), int(cx)
            slot = self._spawn(genomes[i], y, x, parents=(-1, -1), generation=0,
                               age=int(rng.integers(self.cfg.time.ticks_per_day * 80,
                                                    self.cfg.time.ticks_per_day * 170)),
                               lineage=i % n_groups, sex=i % 2)
            self.energy[slot] = rng.uniform(0.6, 0.9)
            self.salt[slot] = rng.uniform(0.45, 0.7)
        self._update_pheno()

    def _spawn(self, genome: np.ndarray, y: int, x: int, parents: tuple[int, int],
               generation: int, age: int, lineage: int, sex: int) -> int:
        free = np.flatnonzero(~self.alive)
        if len(free) == 0:
            return -1
        s = int(free[0])
        S = self.cfg.species
        self.alive[s] = True
        self.aid[s] = self.next_id
        self.id_to_slot[self.next_id] = s
        self.next_id += 1
        self.y[s], self.x[s] = y, x
        self.heading[s] = int(self.rng.integers(8))
        self.genome[s] = genome
        self.sex[s] = sex
        self.age[s] = age
        life = express(genome[None, :])["lifespan"][0]
        jitter = self.rng.uniform(0.9, 1.1)
        self.lifespan[s] = int(life * self.cfg.time.ticks_per_season * jitter)
        self.energy[s] = 0.5
        self.salt[s] = 0.5
        self.integrity[s] = 1.0
        self.core_temp[s] = S.core_temp_set
        self.parasite_load[s] = 0.0
        self.move_progress[s] = 0.0
        self.inventory[s] = -1
        self.inv_item[s] = -1
        self.calm[s] = False
        self.mate_cooldown[s] = 0
        self.pregnant_until[s] = -1
        self.partner_id[s] = -1
        self.lineage[s] = lineage
        self.generation[s] = generation
        self.parents[s] = parents
        self.drive_prev[s] = 0.0
        self.pain[s] = self.pleasure[s] = self.reward_acc[s] = 0.0
        self.intent[s] = None
        self._intent_ref[s] = None
        self.last_result[s] = None
        self.seg_task[s] = None
        self._pheno_dirty = True
        self.births_tick.append(int(self.aid[s]))
        self.totals["births"] += 1
        self._emit(dict(type="birth", t=self.tick, gen=int(generation), agent=int(self.aid[s]),
                        parents=[int(p) for p in parents if p >= 0], lineage=int(lineage),
                        pos=[int(x), int(y)], genome=[round(float(v), 4) for v in genome]))
        return s

    def _update_pheno(self) -> None:
        self.pheno = express(self.genome)
        self._pheno_dirty = False
        I = self.cfg.info
        gc = self.genome[:, G[I.cache_gene]]
        self.cache_radius = np.where(
            gc >= I.cache_gene_threshold,
            I.cache_sense_min + (I.cache_sense_max - I.cache_sense_min)
            * (gc - I.cache_gene_threshold) / max(1.0 - I.cache_gene_threshold, 1e-9), 0.0)
        gs = self.genome[:, G[I.sentinel_gene]]
        self.sentinel_radius = np.where(
            gs >= I.sentinel_gene_threshold,
            I.sentinel_min + (I.sentinel_max - I.sentinel_min)
            * (gs - I.sentinel_gene_threshold) / max(1.0 - I.sentinel_gene_threshold, 1e-9),
            I.sentinel_blind_range)

    # ------------------------------------------------------- depositi nascosti
    def _cache_target(self) -> int:
        I = self.cfg.info
        if not I.caches_enabled:
            return 0
        return max(1, int(round(I.cache_per_10k_cells * self.n * self.n / 1e4)))

    def _update_caches(self, initial: bool = False) -> None:
        """Scadenza e rifornimento: sempre `_cache_target()` depositi attivi, posizioni dal
        flusso `rng_info` (indipendente dal resto, quindi uguale tra ablazioni)."""
        I = self.cfg.info
        tpd = self.cfg.time.ticks_per_day
        live = []
        for ch in self.caches:
            if ch["expire"] <= self.tick:
                self.cache_food[ch["y"], ch["x"]] = 0.0
                self.cache_salt[ch["y"], ch["x"]] = 0.0
            else:
                live.append(ch)
        self.caches = live
        for _ in range(self._cache_target() - len(self.caches)):
            k = int(self.rng_info.integers(len(self._cache_cells)))
            y, x = (int(v) for v in self._cache_cells[k])
            kind = "salt" if self.rng_info.random() < I.cache_salt_fraction else "food"
            life = I.cache_lifetime_days * tpd
            if initial:  # fase sfalsata: non scadono tutti insieme
                life *= float(self.rng_info.uniform(0.2, 1.0))
            stock = I.cache_salt if kind == "salt" else I.cache_food
            grid = self.cache_salt if kind == "salt" else self.cache_food
            grid[y, x] += stock
            self.caches.append({"id": self._next_cache, "y": y, "x": x, "kind": kind, "stock0": stock,
                                "expire": int(self.tick + max(life, 1))})
            self._next_cache += 1

    # --------------------------------------------------------------- utilities
    def _emit(self, e: Event) -> None:
        self.sink(e)

    def stage_of(self, s: int) -> int:
        S = self.cfg.species
        tpd = self.cfg.time.ticks_per_day
        a = int(self.age[s])
        if a < S.egg_days * tpd:
            return EGG
        if a < (S.egg_days + S.larva_days) * tpd:
            return LARVA
        if a > S.elder_fraction * self.lifespan[s]:
            return ELDER
        return ADULT

    def stages(self) -> np.ndarray:
        S = self.cfg.species
        tpd = self.cfg.time.ticks_per_day
        a = self.age
        st = np.full(self.cap, ADULT, np.int64)
        st[a > S.elder_fraction * self.lifespan] = ELDER
        st[a < (S.egg_days + S.larva_days) * tpd] = LARVA
        st[a < S.egg_days * tpd] = EGG
        return st

    def _refresh_climate(self, force: bool = False) -> None:
        self.sky_state = self.sky.state(self.tick)
        t_years = self.tick / self.cfg.time.ticks_per_year
        self.humidity = self.climate.humidity(self.sky_state, t_years)
        if force or self.tick % self.cfg.slow_update_ticks == 0 or not hasattr(self, "temp_field"):
            self.temp_field = self.climate.temperature_field(self.sky_state)

    def ambient(self, y: int, x: int) -> float:
        return float(self.temp_field[y, x])

    def cell_has_fire(self, y: int, x: int) -> bool:
        n = self.n
        return bool(self.fire[max(0, y - 1):min(n, y + 2), max(0, x - 1):min(n, x + 2)].max() > 0)

    # ------------------------------------------------------------ action space
    def _build_action_space(self) -> api.ActionSpace:
        P_dir = api.ParamSpec("dir", "choice", n=8)
        P_tgt = api.ParamSpec("target", "percept")
        P_slot = api.ParamSpec("slot", "choice", n=self.cfg.species.inventory_slots)
        P_slot2 = api.ParamSpec("slot2", "choice", n=self.cfg.species.inventory_slots)
        subs = tuple(f"substance/s{i}" for i in range(self.chem.n_base))
        P_sub = api.ParamSpec("substance", "concept", options=subs)
        return api.ActionSpace(intents=(
            api.IntentSpec("intent/move", (P_dir,), 0.0),
            api.IntentSpec("intent/rest", (), 0.0),
            api.IntentSpec("intent/eat", (), 0.0),
            api.IntentSpec("intent/take_salt", (), 0.0),
            api.IntentSpec("intent/gather", (P_sub,), 0.0),
            api.IntentSpec("intent/combine", (P_slot, P_slot2), 0.002),
            api.IntentSpec("intent/use", (P_slot,), 0.0),
            api.IntentSpec("intent/shelter", (P_slot,), 0.004),
            api.IntentSpec("intent/fire", (P_slot,), 0.002),
            api.IntentSpec("intent/sow", (), 0.003),
            api.IntentSpec("intent/mate", (P_tgt,), 0.0),
            api.IntentSpec("intent/feed", (P_tgt,), 0.0),
            api.IntentSpec("intent/give", (P_tgt, P_slot), 0.0),
            api.IntentSpec("intent/attack", (P_tgt,), 0.0),
            api.IntentSpec("intent/hunt", (), 0.0),
            api.IntentSpec("intent/calm", (), 0.0),
        ), max_refs=8)

    def action_space(self) -> api.ActionSpace:
        return self._action_space

    def concepts(self) -> Sequence[str]:
        out = {"terrain/" + n for n in CELL_NAMES}
        out |= {"terrain/water", "terrain/shelter", "terrain/fire", "resource/plant", "resource/algae",
                "resource/meat", "resource/salt", "entity/vel", "entity/herbivore_small",
                "entity/herbivore_large", "entity/predator", "orient/north", "trace/frame",
                "stage/egg", "stage/larva", "stage/adult", "stage/elder", "item/none"}
        out |= {f"substance/s{i}" for i in range(self.chem.n_substances)}
        out |= {f"item/c{i}" for i in range(self.chem.n_substances)}
        out |= {i.name for i in self._action_space.intents}
        return sorted(out)

    def terrain_medium(self) -> "api.TerrainMedium":
        return api.TerrainMedium(self.terrain, self.cfg.field)

    # nome del protocollo velmind: World.terrain()
    def terrain_(self) -> "api.TerrainMedium":
        return self.terrain_medium()

    # -------------------------------------------------------------- agent view
    def agent_states(self) -> Mapping[int, api.AgentState]:
        if self._pheno_dirty:
            self._update_pheno()
        ph = self.pheno
        out: dict[int, api.AgentState] = {}
        st = self.stages()
        for s in np.flatnonzero(self.alive & (st != EGG)):
            eps = float(ph["emanation"][s]) * (self.cfg.field.calm_emanation_factor if self.calm[s] else 1.0)
            out[int(self.aid[s])] = api.AgentState(
                agent_id=int(self.aid[s]), x=float(self.x[s]), y=float(self.y[s]),
                heading=compass_angle(int(self.heading[s])), alive=True,
                lineage=int(self.lineage[s]), stage=STAGES[int(st[s])],
                band_sensitivity=tuple(float(v) for v in ph["band_sensitivity"][s]),
                tx_gain=float(ph["field_power"][s]),
                noise_sigma=float(0.05 + (self.cfg.field.calm_thought_noise if self.calm[s] else 0.0) * 0.0),
                emanation_eps=eps,
                traits={"trait/size": float(ph["size"][s]), "trait/curiosity": float(ph["curiosity"][s]),
                        "trait/social": float(ph["social_bond"][s])},
            )
        return out

    def drive_discomfort(self, s: int) -> tuple[float, np.ndarray]:
        S = self.cfg.species
        ph = self.pheno
        d = np.array([
            max(0.0, ENERGY_SET - self.energy[s]) / ENERGY_SET,
            max(0.0, SALT_SET - self.salt[s]) / SALT_SET,
            max(0.0, 1.0 - self.integrity[s]),
            abs(self.core_temp[s] - S.core_temp_set) / 12.0,
        ])
        w = np.array([ph["w_pain_energy"][s], ph["w_pain_salt"][s], ph["w_pain_integrity"][s],
                      ph["w_pain_temp"][s]])
        return float((w * d ** 1.5).sum()), d

    def observe(self) -> Mapping[int, api.Observation]:
        if self._pheno_dirty:
            self._update_pheno()
        out: dict[int, api.Observation] = {}
        st = self.stages()
        sky = self.sky_state
        sky_d = {"sun": float((sky.sun_elevation + 1) / 2), "moon1": float(sky.moon_phases[0]),
                 "moon2": float(sky.moon_phases[1]), "light": float(sky.light),
                 "season": float(sky.season / 4.0), "day_phase": float(sky.day_phase)}
        ids_by_cell = one_per_cell(self.y, self.x, self.n, self.alive)
        for s in np.flatnonzero(self.alive & (st != EGG)):
            out[int(self.aid[s])] = self._observe_one(int(s), int(st[s]), sky_d, ids_by_cell)
        return out

    def _bearing(self, s: int, dy: int, dx: int) -> float:
        a = np.arctan2(-dy, dx)
        return wrap_angle(float(a) - compass_angle(int(self.heading[s])))

    def _observe_one(self, s: int, stage: int, sky_d: dict, ids_by_cell: np.ndarray) -> api.Observation:
        c, ph, S = self.cfg, self.pheno, self.cfg.species
        n = self.n
        y, x = int(self.y[s]), int(self.x[s])
        D, d = self.drive_discomfort(s)
        intero = {
            "energy": float(np.clip(self.energy[s] / (2 * ENERGY_SET), 0, 1)),
            "salt": float(np.clip(self.salt[s] / (2 * SALT_SET), 0, 1)),
            "integrity": float(np.clip(self.integrity[s], 0, 1)),
            "temp": float(np.clip(0.5 + (self.core_temp[s] - S.core_temp_set) / 24.0, 0, 1)),
            "age": float(np.clip(self.age[s] / max(self.lifespan[s], 1), 0, 1)),
            "repro": float(0.0 if stage < ADULT else (1.0 if self.pregnant_until[s] >= 0 else
                           (0.5 if self.mate_cooldown[s] <= 0 else 0.25))),
            "infection": float(np.clip(self.parasite_load[s], 0, 1)),
        }
        percepts: list[api.Percept] = []
        refs: list[tuple[str, int]] = []
        # --- chimica: risorse nel raggio olfattivo -----------------------
        rc = int(round(ph["range_chem"][s]))
        y0, y1, x0, x1 = max(0, y - rc), min(n, y + rc + 1), max(0, x - rc), min(n, x + rc + 1)
        cands: list[tuple[float, api.Percept]] = []
        def add(kind, mag, yy, xx, **attrs):
            dist = float(np.hypot(yy - y, xx - x))
            p = api.Percept(sense="chem", kind=kind, magnitude=float(mag), distance=dist,
                            bearing=None if dist == 0 else self._bearing(s, yy - y, xx - x), attrs=attrs)
            cands.append((dist - 0.2 * mag, p))
        pl = self.eco.plants[y0:y1, x0:x1]
        for (iy, ix) in zip(*np.nonzero(pl > 0.3)):
            add("resource/plant", pl[iy, ix], y0 + iy, x0 + ix)
        mt = self.eco.meat[y0:y1, x0:x1]
        for (iy, ix) in zip(*np.nonzero(mt > 0.2)):
            add("resource/meat", mt[iy, ix], y0 + iy, x0 + ix)
        sl = self.salt_state[y0:y1, x0:x1]
        for (iy, ix) in zip(*np.nonzero(sl > 0.3)):
            add("resource/salt", sl[iy, ix], y0 + iy, x0 + ix)
        rc_cache = float(self.cache_radius[s])
        for ch in self.caches:
            d = float(np.hypot(ch["y"] - y, ch["x"] - x))
            if d <= rc_cache or d == 0:
                grid = self.cache_salt if ch["kind"] == "salt" else self.cache_food
                stock = float(grid[ch["y"], ch["x"]])
                if stock > 0.05:
                    add("resource/cache_" + ch["kind"], stock / ch["stock0"], ch["y"], ch["x"])
        wc = self.terrain.water_mask[y0:y1, x0:x1]
        if wc.any():
            iy, ix = np.unravel_index(np.argmin(np.where(wc, (np.arange(y0, y1)[:, None] - y) ** 2 +
                                                        (np.arange(x0, x1)[None, :] - x) ** 2, 1e9)), wc.shape)
            add("terrain/water", 1.0, y0 + iy, x0 + ix)
        for k in range(self.chem.n_base):
            sub = self.substances[k, y0:y1, x0:x1]
            for (iy, ix) in zip(*np.nonzero(sub > 0.5)):
                add(f"substance/s{k}", sub[iy, ix], y0 + iy, x0 + ix)
        cands.sort(key=lambda t: t[0])
        # raggruppa per tipo: massimo 3 per tipo, 10 in tutto, così nessun senso soffoca gli altri
        count: dict[str, int] = {}
        for _, p in cands:
            if count.get(p.kind, 0) >= 3 or len(percepts) >= 10:
                continue
            count[p.kind] = count.get(p.kind, 0) + 1
            percepts.append(p)
            refs.append(("pos", int(0)))
        # --- vibrazione: entità mobili ------------------------------------
        rv = float(ph["range_vibration"][s])
        near_slots = np.flatnonzero(self.alive & (np.abs(self.y - y) <= rv) & (np.abs(self.x - x) <= rv))
        ent: list[tuple[float, api.Percept, tuple[str, int]]] = []
        stg = self.stages()
        for o in near_slots:
            if o == s or stg[o] == EGG:
                continue
            dy, dx = int(self.y[o] - y), int(self.x[o] - x)
            dist = float(np.hypot(dy, dx))
            if dist > rv:
                continue
            p = api.Percept(sense="vib" if dist > 1.5 else "touch", kind="entity/vel",
                            magnitude=float(ph["size"][o] / (1.0 + dist)), distance=dist,
                            bearing=None if dist == 0 else self._bearing(s, dy, dx),
                            attrs={"stage": f"stage/{STAGES[int(stg[o])]}", "lineage_same": bool(self.lineage[o] == self.lineage[s]),
                                   "integrity": float(round(self.integrity[o], 2)), "sex": int(self.sex[o]),
                                   "kin": bool(self._is_kin(int(s), int(o)))})
            ent.append((dist, p, ("vel", int(self.aid[o]))))
        for arr, kind in ((self.eco.herb, None), (self.eco.pred, "entity/predator")):
            rad = float(self.sentinel_radius[s]) if (kind and self.cfg.info.sentinel_enabled) else rv
            idx = np.flatnonzero(arr.alive & (np.abs(arr.y - y) <= rad) & (np.abs(arr.x - x) <= rad))
            for o in idx:
                dy, dx = int(arr.y[o] - y), int(arr.x[o] - x)
                dist = float(np.hypot(dy, dx))
                if dist > rad:
                    continue
                k = kind or ("entity/herbivore_large" if arr.large[o] else "entity/herbivore_small")
                ent.append((dist, api.Percept(sense="vib" if dist > 1.5 else "touch", kind=k,
                                              magnitude=float(1.0 / (1.0 + dist)), distance=dist,
                                              bearing=None if dist == 0 else self._bearing(s, dy, dx)),
                            ("pred" if kind else "herb", int(o))))
        ent.sort(key=lambda t: t[0])
        for dist, p, ref in ent[:10]:
            percepts.append(p)
            refs.append(ref)
        # --- orientamento -------------------------------------------------
        mag = float(self.terrain.magnetic_angle[y, x])
        percepts.append(api.Percept(sense="orient", kind="orient/north", magnitude=1.0,
                                    bearing=wrap_angle(np.pi / 2 + mag - compass_angle(int(self.heading[s])))))
        refs.append(("none", 0))
        percepts = percepts[:self._action_space.max_refs * 3]
        refs = refs[:len(percepts)]
        self._refs[int(self.aid[s])] = refs
        amb = self.ambient(y, x)
        cell = {
            "terrain": f"terrain/{CELL_NAMES[int(self.terrain.cell[y, x])]}",
            "shelter": bool(self.shelter[y, x] > 0), "fire": bool(self.cell_has_fire(y, x)),
            "ambient": float(np.clip(0.5 + (amb - 12.0) / 40.0, 0, 1)),
            "plants": float(round(float(self.eco.plants[y, x]), 2)),
            "meat": float(round(float(self.eco.meat[y, x]), 2)),
            "salt": float(round(float(self.salt_state[y, x]), 2)),
            "trace": bool(self.trace_strength[y, x] > 0.05),
            "self_sex": int(self.sex[s]),
            "cache_food": float(round(float(self.cache_food[y, x]), 2)),
            "cache_salt": float(round(float(self.cache_salt[y, x]), 2)),
        }
        inv = [f"item/c{int(v)}" if v >= 0 else "item/none" for v in self.inventory[s]]
        return api.Observation(
            agent_id=int(self.aid[s]), tick=self.tick, intero=intero,
            pain=float(self.pain[s]), pleasure=float(self.pleasure[s]), percepts=percepts,
            sky=sky_d, inventory=inv, cell=cell, last_result=self.last_result[s])

    def ground_truth(self) -> api.GroundTruth:
        sky = self.sky_state
        facts: list[tuple[str, str, str]] = []
        for r in self.chem.reactions:
            facts.append((f"substance/s{r.a}+substance/s{r.b}", "yields", f"substance/s{r.product}"))
        for ch in self.caches:
            facts.append((f"cache/{ch['id']}", "kind", f"resource/cache_{ch['kind']}"))
            facts.append((f"cache/{ch['id']}", "at", f"cell/{ch['y']},{ch['x']}"))
        variables: dict[str, Any] = {
            "n_caches": len(self.caches),
            "tide": sky.tide, "season": int(sky.season), "year": int(sky.year),
            "drought": self.climate.drought(self.tick / self.cfg.time.ticks_per_year, sky.season),
            "humidity": self.humidity, "n_alive": int(self.alive.sum()),
            "n_herb": self.eco.herb.count, "n_pred": self.eco.pred.count,
            "parasite_max": float(self.eco.parasite.max()),
        }
        per = {}
        for s in np.flatnonzero(self.alive):
            ref = self._referent(int(s))
            per[int(self.aid[s])] = {"referent": ref[0], "referent_dy": ref[1], "referent_dx": ref[2],
                                      "referent_sensed": ref[3],
                                      "cache_radius": float(self.cache_radius[s]),
                                      "sentinel_radius": float(self.sentinel_radius[s]),
                                      "y": int(self.y[s]), "x": int(self.x[s]),
                                      "energy": float(self.energy[s]), "salt": float(self.salt[s]),
                                      "integrity": float(self.integrity[s]),
                                      "infected": float(self.parasite_load[s]),
                                      "terrain": CELL_NAMES[int(self.terrain.cell[self.y[s], self.x[s]])]}
        return api.GroundTruth(tick=self.tick, facts=facts, variables=variables, per_agent=per)

    def _referent(self, s: int, radius: int = 12) -> tuple[str, int, int, bool]:
        """Contenuto vero piu' saliente per un messaggio di questo individuo, con la
        priorita' al pericolo e poi ai depositi nascosti: (concetto, dy, dx, `sensed`).
        `sensed` = l'individuo stesso lo percepisce con i propri sensi (quindi parlarne
        non gli serve; serve a chi non lo percepisce). Solo verita' del mondo."""
        y, x, n = int(self.y[s]), int(self.x[s]), self.n
        I = self.cfg.info
        pr = self.eco.pred
        pi = np.flatnonzero(pr.alive & (np.abs(pr.y - y) <= max(radius, 16)) & (np.abs(pr.x - x) <= max(radius, 16)))
        if len(pi):
            k = pi[int(np.argmin((pr.y[pi] - y) ** 2 + (pr.x[pi] - x) ** 2))]
            d = float(np.hypot(pr.y[k] - y, pr.x[k] - x))
            rad = float(self.sentinel_radius[s]) if I.sentinel_enabled else float(self.pheno["range_vibration"][s])
            if d <= max(radius, rad):
                return "entity/predator", int(pr.y[k] - y), int(pr.x[k] - x), bool(d <= rad)
        best_c = None
        for ch in self.caches:
            d = float(np.hypot(ch["y"] - y, ch["x"] - x))
            if d <= 20 and (best_c is None or d < best_c[0]):
                best_c = (d, ch)
        if best_c is not None:
            d, ch = best_c
            return ("resource/cache_" + ch["kind"], int(ch["y"] - y), int(ch["x"] - x),
                    bool(d <= float(self.cache_radius[s]) or d == 0))
        y0, y1, x0, x1 = max(0, y - radius), min(n, y + radius + 1), max(0, x - radius), min(n, x + radius + 1)
        best: tuple[float, str, int, int] | None = None
        for kind, grid, thr in (("resource/meat", self.eco.meat, 0.5), ("resource/plant", self.eco.plants, 1.0),
                                ("resource/salt", self.salt_state, 0.3),
                                ("terrain/water", self.terrain.water_mask.astype(np.float32), 0.5)):
            sub = grid[y0:y1, x0:x1]
            pts = np.argwhere(sub > thr)
            if len(pts) == 0:
                continue
            d = (pts[:, 0] + y0 - y) ** 2 + (pts[:, 1] + x0 - x) ** 2
            k = int(np.argmin(d))
            if best is None or d[k] < best[0]:
                best = (float(d[k]), kind, int(pts[k, 0] + y0 - y), int(pts[k, 1] + x0 - x))
        return ("none", 0, 0, True) if best is None else (best[1], best[2], best[3], True)

    # ------------------------------------------------------------------- step
    def step(self, outputs: Mapping[int, api.MindOutput] | None = None,
             thinking_cost: Mapping[int, float] | None = None) -> api.StepResult:
        c, S = self.cfg, self.cfg.species
        tpd_ = c.time.ticks_per_day
        outputs = outputs or {}
        thinking_cost = thinking_cost or {}
        self._refresh_climate()
        self.births_tick, self.deaths_tick = [], []
        self._hunters = []
        if self._pheno_dirty:
            self._update_pheno()
        st = self.stages()

        # 1. costi di pensare/parlare e scrittura di tracce
        for aid, cost in thinking_cost.items():
            s = self.id_to_slot.get(int(aid))
            if s is not None and self.alive[s]:
                self.energy[s] -= float(cost)
        for aid, out in outputs.items():
            s = self.id_to_slot.get(int(aid))
            if s is None or not self.alive[s] or st[s] == EGG:
                continue
            if out.action is not None:
                self.intent[s] = out.action
                # Il riferimento a un percetto si risolve al momento della decisione:
                # gli intenti persistono per piu' tick e gli indici diventano obsoleti.
                self._intent_ref[s] = self._resolve_target(s, int(aid), out.action.args)
            if out.trace is not None and self.energy[s] > c.field.trace_write_cost:
                self.energy[s] -= c.field.trace_write_cost
                self.trace_frame[self.y[s], self.x[s]] = out.trace.frame.astype(np.float16)
                self.trace_strength[self.y[s], self.x[s]] = min(1.0, float(out.trace.strength))

        # 2. intenti in ordine casuale riproducibile
        order = self.rng.permutation(np.flatnonzero(self.alive & (st != EGG)))
        for s in order:
            if not self.alive[s]:
                continue
            self._execute_intent(int(s), int(st[s]))
        self._resolve_cooperative_hunts()

        # 3. fisiologia
        self._physiology(st)

        # 4. ecologia animale
        vel_alive = self.alive & (st != EGG)
        vy, vx = self.y[vel_alive], self.x[vel_alive]
        slots = np.flatnonzero(vel_alive)
        adult = (st[slots] >= ADULT)
        vulnerable = (st[slots] == LARVA) | (self.integrity[slots] < 0.5)
        events: list[tuple] = []
        att = self.eco.step_animals(vy, vx, adult, vulnerable, self.fire, self.tick, events)
        self._apply_predator_attacks(att, slots)

        # 5. fuochi, rifugi, tracce, depositi
        if self.tick % tpd_ == 0:
            self._update_caches()
        np.maximum(self.fire - 1, 0, out=self.fire)
        if self.tick % c.time.ticks_per_day == 0:
            self.eco.immigrate(self.tick // c.time.ticks_per_day)
            self.shelter = np.maximum(self.shelter - 1.0, 0.0)
            decay = 1.0 - c.field.trace_decay_per_day
            self.trace_strength = (self.trace_strength * decay).astype(np.float16)
            self.trace_strength[self.trace_strength < 0.02] = 0
            # rigenerazione sale e sostanze
            reg = c.chemistry.regen_per_day
            self.substances = np.minimum(self.substances + reg * self.terrain.substance_capacity,
                                         self.terrain.substance_capacity)
            self.salt_state = np.minimum(self.salt_state + 0.01 * self.terrain.salt_capacity,
                                         self.terrain.salt_capacity)

        # 6. processi lenti
        if self.tick % c.slow_update_ticks == 0:
            dt_days = c.slow_update_ticks / c.time.ticks_per_day
            light_season = float(np.clip(0.55 + 0.45 * np.cos(2 * np.pi * (self.sky_state.year_phase - 0.375)), 0.1, 1))
            self.eco.slow_update(dt_days, self.temp_field, self.humidity, light_season)

        # 7. morti e nascite
        self._finalize_deaths()
        self._births()

        self.tick += 1
        if self.tick % c.time.ticks_per_day == 0:
            self._emit(dict(type="census", t=self.tick, gen=int(self.generation[self.alive].max()) if self.alive.any() else 0,
                            n_alive=int(self.alive.sum()), year=int(self.sky_state.year),
                            n_births=self.totals["births"], n_deaths=self.totals["deaths"]))
        if self.tick % c.slow_update_ticks == 0:
            self._emit_states()
        return api.StepResult(tick=self.tick, births=list(self.births_tick), deaths=list(self.deaths_tick),
                              done=not self.alive.any(), info={"n_alive": int(self.alive.sum())})

    def _emit_states(self) -> None:
        for s in np.flatnonzero(self.alive):
            if self.stage_of(int(s)) == EGG:
                continue
            self._emit(dict(type="state", t=self.tick, gen=int(self.generation[s]), agent=int(self.aid[s]),
                            energy=float(self.energy[s]), integrity=float(self.integrity[s]),
                            pain=float(self.pain[s]), pleasure=float(self.pleasure[s]),
                            reward=float(self.reward_acc[s]), salt=float(self.salt[s]),
                            temp=float(self.core_temp[s]), pos=[int(self.x[s]), int(self.y[s])]))
            self.reward_acc[s] = 0.0

    # --------------------------------------------------------------- intenti
    def _resolve_target(self, s: int, aid: int, params: Mapping[str, Any]) -> tuple[str, int] | None:
        refs = self._refs.get(aid, [])
        t = params.get("target")
        if t is None:
            return None
        try:
            t = int(t)
        except (TypeError, ValueError):
            return None
        if 0 <= t < len(refs):
            return refs[t]
        return None

    def _log_segment(self, s: int, task: str | None) -> None:
        if task != self.seg_task[s]:
            if self.seg_task[s] is not None:
                self._emit(dict(type="action", t=int(self.seg_start[s]), gen=int(self.generation[s]),
                                agent=int(self.aid[s]), task=self.seg_task[s],
                                dur=int(self.tick - self.seg_start[s]),
                                pos=[int(self.x[s]), int(self.y[s])]))
            self.seg_task[s] = task
            self.seg_start[s] = self.tick

    # legge -> (intento sfruttatore, probabilita' che una politica uniforme lo scelga con i parametri giusti)
    LAWS = {"shelter_cold": ("intent/shelter", 1 / 16 / 4), "fire_cold": ("intent/fire", 1 / 16 / 4),
            "medicine_parasite": ("intent/use", 1 / 16 / 4), "salt_deposit": ("intent/take_salt", 1 / 16)}

    def _laws_applicable(self, s: int) -> list[str]:
        inv = [int(v) for v in self.inventory[s] if v >= 0]
        props = self.chem.properties
        y, x = int(self.y[s]), int(self.x[s])
        cold = self.core_temp[s] < self.cfg.species.core_temp_set - 6.0
        out = []
        if cold and any(props[i, P["insulation"]] >= 0.4 for i in inv) and self.shelter[y, x] <= 0:
            out.append("shelter_cold")
        if cold and any(props[i, P["fuel"]] >= 0.4 for i in inv) and not self.cell_has_fire(y, x):
            out.append("fire_cold")
        if self.parasite_load[s] > 0.3 and any(props[i, P["medicine"]] >= 0.3 for i in inv):
            out.append("medicine_parasite")
        if self.salt[s] < 0.3 and self.salt_state[y, x] > 0.3:
            out.append("salt_deposit")
        return out

    def _emit_laws(self, s: int, laws: list[str], intent: str, ok: bool) -> None:
        aid = int(self.aid[s])
        for law in laws:
            key = (aid, law)
            if self.tick - self._law_last.get(key, -10**9) < 16:
                continue
            self._law_last[key] = self.tick
            want, p = self.LAWS[law]
            self._emit(dict(type="law_opportunity", t=self.tick, gen=int(self.generation[s]), law=law,
                            agent=aid, exploited=bool(ok and intent == want), p_chance=float(p)))

    # -- danni (harm) --------------------------------------------------------
    def _emit_harm(self, s: int, source: str, intensity: float, dur: int) -> None:
        aid = int(self.aid[s])
        first = (aid, source) not in self._harm_seen
        self._harm_seen.add((aid, source))
        self._emit(dict(type="harm", t=self.tick, gen=int(self.generation[s]), agent=aid, source=source,
                        intensity=float(intensity), dur=int(dur), first_exposure=bool(first)))

    def _close_harm(self, s: int, final: bool = False, only: set | None = None) -> None:
        aid = int(self.aid[s])
        for key in [k for k in self._harm_open if k[0] == aid and (only is None or k[1] in only)]:
            start, total = self._harm_open.pop(key)
            dur = max(1, self.tick - int(start))
            self._emit_harm(s, key[1], total / dur, dur)

    def _track_harm(self, s: int, active: dict[str, float]) -> None:
        aid = int(self.aid[s])
        for src, val in active.items():
            k = (aid, src)
            if k in self._harm_open:
                self._harm_open[k][1] += val
            else:
                self._harm_open[k] = [self.tick, val]
        self._close_harm(s, only={k[1] for k in self._harm_open if k[0] == aid} - set(active))

    TASK_CLASS = {"intent/move": "explore", "intent/rest": "rest", "intent/eat": "forage",
                  "intent/take_salt": "forage", "intent/gather": "forage", "intent/combine": "craft",
                  "intent/use": "craft", "intent/shelter": "build", "intent/fire": "craft",
                  "intent/sow": "forage", "intent/mate": "mate", "intent/feed": "care",
                  "intent/give": "trade", "intent/attack": "fight", "intent/hunt": "forage",
                  "intent/calm": "calm"}

    def _execute_intent(self, s: int, stage: int) -> None:
        act = self.intent[s]
        aid = int(self.aid[s])
        if act is None:
            act = api.Action("intent/rest")
        name = act.intent
        self._log_segment(s, self.TASK_CLASS.get(name, "rest"))
        if stage == EGG:
            return
        spec = None
        try:
            spec = self._action_space.intent(name)
        except KeyError:
            self.last_result[s] = api.ActionResult(name, False, {"reason": 1})
            return
        self.energy[s] -= spec.energy_cost
        handler = getattr(self, "_do_" + name.split("/")[1], None)
        if handler is None:
            self.last_result[s] = api.ActionResult(name, False, {"reason": 2})
            return
        self.calm[s] = (name == "intent/calm")
        if name == "intent/calm":
            self.energy[s] -= self.cfg.field.calm_cost_per_tick
        laws = self._laws_applicable(s)
        ok, detail = handler(s, stage, act.args)
        self.last_result[s] = api.ActionResult(name, bool(ok), detail)
        self._emit_laws(s, laws, name, bool(ok))

    # -- movimento -----------------------------------------------------------
    def _do_move(self, s: int, stage: int, args) -> tuple[bool, dict]:
        S, ph = self.cfg.species, self.pheno
        k = int(args.get("dir", 0)) % 8
        comp = (int(self.heading[s]) - k) % 8
        in_water = bool(self.terrain.water_mask[self.y[s], self.x[s]])
        speed = ph["speed_water"][s] if in_water else ph["speed_land"][s]
        if stage == LARVA:
            speed *= 0.6
        self.move_progress[s] += speed
        if self.move_progress[s] < 1.0:
            self.heading[s] = comp
            return True, {"moved": 0}
        self.move_progress[s] -= 1.0
        dy, dx = NEIGHBORS[comp]
        ny, nx = int(np.clip(self.y[s] + dy, 0, self.n - 1)), int(np.clip(self.x[s] + dx, 0, self.n - 1))
        if (ny, nx) == (self.y[s], self.x[s]):
            return False, {"blocked": 1}
        if self.fire[ny, nx] > 0:
            return False, {"fire": 1}
        self.y[s], self.x[s] = ny, nx
        self.heading[s] = comp
        cost = (S.move_cost_water if self.terrain.water_mask[ny, nx] else S.move_cost_land) * ph["size"][s]
        self.energy[s] -= cost
        return True, {"moved": 1}

    def _do_rest(self, s, stage, args):
        self.energy[s] += 0.00015  # recupero marginale: dormire riduce il metabolismo (vedi fisiologia)
        return True, {}

    # -- cibo e sale -----------------------------------------------------------
    def _do_eat(self, s, stage, args):
        S, E = self.cfg.species, self.eco
        y, x = int(self.y[s]), int(self.x[s])
        eff = 1.0 if stage != LARVA else S.larva_self_feed_factor
        gained = 0.0
        src = ""
        I = self.cfg.info
        if self.cache_food[y, x] > 0.05:
            amt = min(I.cache_eat_rate, float(self.cache_food[y, x]))
            self.cache_food[y, x] -= amt
            gained, src = amt * I.cache_eat_efficiency, "cache"
        elif E.meat[y, x] > 0.05:
            amt = E.take("meat", np.array([y]), np.array([x]), np.array([S.eat_rate]))[0]
            gained, src = amt * 0.9, "meat"
        elif E.plants[y, x] > 0.05:
            amt = E.harvest_plants(np.array([y]), np.array([x]), np.array([S.eat_rate]))[0]
            gained, src = amt * 0.45, "plant"
        elif E.algae[y, x] > 0.05 and self.terrain.water_mask[y, x]:
            amt = E.take("algae", np.array([y]), np.array([x]), np.array([S.eat_rate]))[0]
            gained, src = amt * 0.35, "algae"
            if self.terrain.cell[y, x] in (POND, RIVER):
                self._maybe_infect(s, y, x)
        if gained <= 0:
            return False, {"nothing": 1}
        self.energy[s] = min(S.energy_max, self.energy[s] + gained * eff)
        return True, {"gained": float(gained * eff)}

    def _do_take_salt(self, s, stage, args):
        S = self.cfg.species
        y, x = int(self.y[s]), int(self.x[s])
        if self.cache_salt[y, x] > 0.02:
            take = min(S.salt_rate, float(self.cache_salt[y, x]))
            self.cache_salt[y, x] -= take
            self.salt[s] = min(S.salt_max, self.salt[s] + take * 0.8)
            return True, {"gained": float(take)}
        take = min(S.salt_rate, float(self.salt_state[y, x]))
        if take <= 0:
            return False, {"nothing": 1}
        self.salt_state[y, x] -= take
        self.salt[s] = min(S.salt_max, self.salt[s] + take * 0.8)
        return True, {"gained": float(take)}

    def _maybe_infect(self, s: int, y: int, x: int, scale: float = 1.0) -> None:
        load = float(self.eco.parasite[y, x])
        if load > 0.02 and self.rng.random() < self.cfg.ecology.parasite_infection_rate * 10 * scale * load * (
                1.0 - self.pheno["parasite_resistance"][s]):
            self.parasite_load[s] = min(1.0, self.parasite_load[s] + 0.2 + 0.4 * load)

    # -- inventario e chimica ----------------------------------------------------
    def _free_slot(self, s: int) -> int:
        free = np.flatnonzero(self.inventory[s] < 0)
        return int(free[0]) if len(free) else -1

    def _do_gather(self, s, stage, args):
        if stage == LARVA:
            return False, {"larva": 1}
        sub = str(args.get("substance", ""))
        if not sub.startswith("substance/s"):
            return False, {"bad": 1}
        k = int(sub[len("substance/s"):])
        if not (0 <= k < self.chem.n_base):
            return False, {"bad": 1}
        y, x = int(self.y[s]), int(self.x[s])
        slot = self._free_slot(s)
        if slot < 0:
            return False, {"full": 1}
        if self.substances[k, y, x] < 0.25:
            return False, {"nothing": 1}
        self.substances[k, y, x] -= 0.25
        self.inventory[s, slot] = k
        self.inv_item[s, slot] = self._new_item_id()
        return True, {"slot": slot}

    def _present_substances(self, s: int, y: int, x: int) -> set[int]:
        present = {int(v) for v in self.inventory[s] if v >= 0}
        for k in range(self.chem.n_base):
            if self.substances[k, y, x] > 0.2:
                present.add(k)
        return present

    def _do_combine(self, s, stage, args):
        if stage == LARVA:
            return False, {"larva": 1}
        i, j = int(args.get("slot", 0)), int(args.get("slot2", 1))
        m = self.cfg.species.inventory_slots
        if not (0 <= i < m and 0 <= j < m) or i == j:
            return False, {"bad": 1}
        a, b = int(self.inventory[s, i]), int(self.inventory[s, j])
        if a < 0 or b < 0:
            return False, {"empty": 1}
        y, x = int(self.y[s]), int(self.x[s])
        fire = self.cell_has_fire(y, x)
        temp = self.ambient(y, x)
        if self.shelter[y, x] > 0:
            temp += 3.0
        pressure = float(self.climate.pressure[y, x])
        r = self.chem.attempt(a, b, temp, self.humidity, pressure, fire, self._present_substances(s, y, x))
        if r is None:
            return False, {"no_reaction": 1}
        nb = self.chem.n_base
        parents = [int(self.inv_item[s, k]) for k, sub in ((i, a), (j, b)) if sub >= nb]
        iid = self._new_item_id()
        self.inventory[s, i] = r.product
        self.inv_item[s, i] = iid
        self.inventory[s, j] = -1
        self.inv_item[s, j] = -1
        pr = self.chem.properties[r.product]
        kind = "tool" if pr[P["hardness"]] >= 0.5 else "artifact"
        self._emit(dict(type="item", t=self.tick, gen=int(self.generation[s]), id=iid, kind=kind,
                        creator=int(self.aid[s]), parents=parents, cell=[int(x), int(y)],
                        label=f"substance/s{r.product}"))
        self._emit(dict(type="item_eval", t=self.tick, gen=int(self.generation[s]), item=iid,
                        score=self.item_value(int(r.product)), evaluator="property_sum"))
        return True, {"product": int(r.product)}

    def _do_use(self, s, stage, args):
        i = int(args.get("slot", 0))
        if not (0 <= i < self.cfg.species.inventory_slots):
            return False, {"bad": 1}
        it = int(self.inventory[s, i])
        if it < 0:
            return False, {"empty": 1}
        pr = self.chem.properties[it]
        iid = int(self.inv_item[s, i])
        self.inventory[s, i] = -1
        self.inv_item[s, i] = -1
        if it >= self.chem.n_base:
            self._emit(dict(type="item_use", t=self.tick, gen=int(self.generation[s]), item=iid,
                            agent=int(self.aid[s]), use="consume"))
        return True, {"item": it}

    def _consume_by_prop(self, s: int, slot: int, prop: str, minimum: float) -> bool:
        if not (0 <= slot < self.cfg.species.inventory_slots):
            return False
        it = int(self.inventory[s, slot])
        if it < 0 or self.chem.properties[it, P[prop]] < minimum:
            return False
        if it >= self.chem.n_base:
            self._emit(dict(type="item_use", t=self.tick, gen=int(self.generation[s]),
                            item=int(self.inv_item[s, slot]), agent=int(self.aid[s]), use="tool"))
        self.inventory[s, slot] = -1
        self.inv_item[s, slot] = -1
        return True

    def _new_item_id(self) -> int:
        self._next_item += 1
        return self._next_item - 1

    def item_value(self, substance: int) -> float:
        """Valutatore fisso (mai un agente o un LLM): utilita' vera di una sostanza secondo le leggi."""
        pr = self.chem.properties[substance]
        useful = sum(float(pr[P[k]]) for k in ("nutrition", "fuel", "preserve", "medicine", "hardness",
                                               "insulation", "salt"))
        return float(useful - 1.5 * float(pr[P["toxicity"]]))

    def _do_shelter(self, s, stage, args):
        y, x = int(self.y[s]), int(self.x[s])
        if self.terrain.water_mask[y, x]:
            return False, {"water": 1}
        if not self._consume_by_prop(s, int(args.get("slot", 0)), "insulation", 0.4):
            return False, {"no_material": 1}
        self.shelter[y, x] = 90.0
        return True, {}

    def _do_fire(self, s, stage, args):
        y, x = int(self.y[s]), int(self.x[s])
        if self.terrain.water_mask[y, x]:
            return False, {"water": 1}
        if not self._consume_by_prop(s, int(args.get("slot", 0)), "fuel", 0.4):
            return False, {"no_fuel": 1}
        self.fire[y, x] = self.cfg.time.ticks_per_day
        return True, {}

    def _do_sow(self, s, stage, args):
        y, x = int(self.y[s]), int(self.x[s])
        if self.terrain.cell[y, x] != LAND or self.terrain.fertility[y, x] <= 0.05:
            return False, {"infertile": 1}
        self.eco.cultivated[y, x] = self.cfg.ecology.cultivated_decay_days
        return True, {}

    # -- sociale ---------------------------------------------------------------
    def _target_vel(self, s: int, args) -> int | None:
        r = self._intent_ref[s]
        if r is None or r[0] != "vel":
            return None
        o = self.id_to_slot.get(r[1])
        if o is None or not self.alive[o]:
            return None
        if max(abs(int(self.y[o] - self.y[s])), abs(int(self.x[o] - self.x[s]))) > 1:
            return None
        return o

    def _do_mate(self, s, stage, args):
        S = self.cfg.species
        tpd = self.cfg.time.ticks_per_day
        o = self._target_vel(s, args)
        if o is None:
            return False, {"no_target": 1}
        if self.stages()[o] < ADULT or stage < ADULT or self.sex[o] == self.sex[s]:
            return False, {"incompatible": 1}
        f, m = (s, o) if self.sex[s] == 0 else (o, s)
        if self.mate_cooldown[f] > 0 or self.mate_cooldown[m] > 0 or self.pregnant_until[f] >= 0:
            return False, {"cooldown": 1}
        if self.energy[f] < 0.4 or self.energy[m] < 0.3:
            return False, {"weak": 1}
        # Il consenso e' reciproco: una proposta resta valida MATE_WINDOW tick, cosi'
        # l'altro puo' rispondere al suo prossimo ciclo di decisione.
        if not hasattr(self, "_mate_props"):
            self._mate_props: dict[tuple[int, int], int] = {}
        other = (int(self.aid[s]), int(self.aid[o]))
        reverse = (other[1], other[0])
        if self.tick - self._mate_props.get(reverse, -10**9) <= self.MATE_WINDOW:
            self.pregnant_until[f] = self.tick + S.gestation_days * tpd
            self.partner_genome[f] = self.genome[m]
            self.partner_id[f] = int(self.aid[m])
            self.mate_cooldown[f] = self.mate_cooldown[m] = S.mating_cooldown_days * tpd
            self.energy[f] -= 0.05
            self.energy[m] -= 0.03
            self._mate_props.pop(reverse, None)
            self._mate_props.pop(other, None)
            self._emit(dict(type="interaction", t=self.tick, gen=int(self.generation[f]), kind="mate",
                            src=int(self.aid[m]), dst=int(self.aid[f])))
            return True, {"conceived": 1}
        self._mate_props[other] = self.tick
        return True, {"proposed": 1}

    def _is_kin(self, a: int, o: int) -> bool:
        """Genitore, figlio o fratello (almeno un genitore in comune). I fondatori non hanno parenti."""
        pa = {p for p in self.parents[a] if p >= 0}
        po = {p for p in self.parents[o] if p >= 0}
        return bool(int(self.aid[a]) in po or int(self.aid[o]) in pa or (pa & po))

    def _do_feed(self, s, stage, args):
        S = self.cfg.species
        o = self._target_vel(s, args)
        if o is None or stage < ADULT:
            return False, {"no_target": 1}
        if S.care_kin_only:
            if self.stage_of(o) != LARVA:
                return False, {"not_larva": 1}
            if not self._is_kin(s, o):
                return False, {"not_kin": 1}
        amt = min(S.larva_feed_rate, max(0.0, self.energy[s] - 0.25))
        if amt <= 0:
            return False, {"hungry": 1}
        self.energy[s] -= amt
        self.energy[o] = min(S.energy_max, self.energy[o] + amt * 0.9)
        self._emit(dict(type="interaction", t=self.tick, gen=int(self.generation[s]), kind="care",
                        src=int(self.aid[s]), dst=int(self.aid[o]), amount=float(amt)))
        return True, {"amount": float(amt)}

    def _do_give(self, s, stage, args):
        o = self._target_vel(s, args)
        i = int(args.get("slot", 0))
        if o is None or not (0 <= i < self.cfg.species.inventory_slots) or self.inventory[s, i] < 0:
            return False, {"bad": 1}
        slot = self._free_slot(o)
        if slot < 0:
            return False, {"full": 1}
        self.inventory[o, slot] = self.inventory[s, i]
        self.inv_item[o, slot] = self.inv_item[s, i]
        crafted = int(self.inventory[o, slot]) >= self.chem.n_base
        self.inventory[s, i] = -1
        self.inv_item[s, i] = -1
        self._emit(dict(type="interaction", t=self.tick, gen=int(self.generation[s]), kind="gift",
                        src=int(self.aid[s]), dst=int(self.aid[o]),
                        ref=int(self.inv_item[o, slot]) if crafted else None))
        return True, {}

    def _do_attack(self, s, stage, args):
        o = self._target_vel(s, args)
        if o is None or stage < ADULT:
            return False, {"no_target": 1}
        dmg = self.cfg.species.attack_damage * self.pheno["strength"][s] / max(self.pheno["size"][o], 0.3)
        self.integrity[o] -= dmg
        self.energy[s] -= 0.003
        self._emit(dict(type="interaction", t=self.tick, gen=int(self.generation[s]), kind="attack",
                        src=int(self.aid[s]), dst=int(self.aid[o]), amount=float(dmg)))
        if self.integrity[o] <= 0:
            self.deaths_pending.append((o, "killed"))
        return True, {"damage": float(dmg)}

    def _do_calm(self, s, stage, args):
        return True, {}

    # -- caccia ------------------------------------------------------------------
    def _do_hunt(self, s, stage, args):
        if stage < ADULT:
            return False, {"larva": 1}
        self._hunters.append(s)
        return True, {}

    def _emit_task(self, key: tuple, hunters: list[int], joint: bool, success: bool, meat: float) -> None:
        """Un evento per tentativo, ma al piu' uno ogni 8 tick per la stessa preda/cacciatore."""
        if not success and self.tick - self._task_last.get(key, -10**9) < 8:
            return
        self._task_last[key] = self.tick
        self._emit(dict(type="task", t=self.tick, gen=int(self.generation[hunters[0]]),
                        id=self._next_task, kind="joint" if joint else "solo",
                        participants=[int(self.aid[q]) for q in hunters], success=bool(success),
                        payoff=float(meat if success else 0.0), min_participants=2 if joint else 1))
        self._next_task += 1

    def _resolve_cooperative_hunts(self) -> None:
        """Prede piccole: un cacciatore nella cella della preda. Prede grandi: modo `pincer` =
        almeno 2 cacciatori simultanei su celle DIVERSE entro `hunt_reach` dalla preda; modo
        `colocated` = almeno 2 nella cella della preda."""
        if not self._hunters:
            return
        I, h, n = self.cfg.info, self.eco.herb, self.n
        pincer = I.hunt_mode == "pincer"
        reach = int(I.hunt_reach) if pincer else 0
        cell_of = one_per_cell(h.y, h.x, n, h.alive)
        large_idx = np.flatnonzero(h.alive & h.large)
        groups: dict[int, list[int]] = {}
        for s in self._hunters:
            y, x = int(self.y[s]), int(self.x[s])
            t = int(cell_of[y * n + x])
            if t >= 0 and h.alive[t] and not h.large[t]:
                ok = bool(self.rng.random() < min(0.9, 0.35 * float(self.pheno["strength"][s])))
                if ok:
                    h.alive[t] = False
                    self.eco.meat[y, x] += MEAT_SMALL
                self._emit_task(("S", s), [s], False, ok, MEAT_SMALL)
                continue
            if len(large_idx):
                d = np.maximum(np.abs(h.y[large_idx] - y), np.abs(h.x[large_idx] - x))
                k = int(np.argmin(d))
                if d[k] <= reach:
                    groups.setdefault(int(large_idx[k]), []).append(s)
        for t, hunters in groups.items():
            if not h.alive[t]:
                continue
            cells = {(int(self.y[q]), int(self.x[q])) for q in hunters}
            coordinated = len(hunters) >= 2 and (len(cells) >= 2 if pincer else True)
            power = sum(float(self.pheno["strength"][q]) for q in hunters)
            ok = coordinated and bool(self.rng.random() < min(0.85, 0.12 * power))
            if ok:
                h.alive[t] = False
                self.eco.meat[h.y[t], h.x[t]] += MEAT_LARGE
            self._emit_task(("L", t), hunters, True, ok, MEAT_LARGE)

    # ------------------------------------------------------------- fisiologia
    def _physiology(self, st: np.ndarray) -> None:
        c, S, ph = self.cfg, self.cfg.species, self.pheno
        tpd = c.time.ticks_per_day
        idx = np.flatnonzero(self.alive & (st != EGG))
        # uova: solo invecchiano; tutti invecchiano
        self.age[self.alive] += 1
        if len(idx) == 0:
            return
        y, x = self.y[idx], self.x[idx]
        # metabolismo: scala con taglia^0.75, genoma, stadio; il riposo costa meno
        size_f = ph["size"][idx] ** 0.75
        resting = np.array([self.intent[s] is None or self.intent[s].intent in ("intent/rest", "intent/calm")
                            for s in idx])
        meta = S.basal_metabolism * size_f * ph["metabolism"][idx] * np.where(resting, 0.7, 1.0)
        meta = meta * np.where(st[idx] == LARVA, 0.7, 1.0)
        self.energy[idx] -= meta
        self.salt[idx] -= S.salt_loss_per_tick * ph["size"][idx]
        # temperatura corporea
        amb = self.temp_field[y, x].astype(np.float64)
        shelter = self.shelter[y, x] > 0
        fire_near = np.array([self.cell_has_fire(int(a), int(b)) for a, b in zip(y, x)])
        in_cave = self.terrain.cell[y, x] == CAVE
        ins = np.where(shelter | in_cave, S.shelter_insulation, 0.0)
        amb_eff = amb + ins * (12.0 - amb) + np.where(fire_near, S.fire_heat, 0.0)
        # Termoregolazione parziale: il corpo compensa la meta' dello scarto ambientale
        # rispetto a 12 gradi; la fame abbassa il set point (meno calore prodotto);
        # stare in acqua raffredda.
        in_water = self.terrain.water_mask[y, x]
        amb_eff = amb_eff - np.where(in_water, 4.0, 0.0)
        starve_drop = 8.0 * (1.0 - np.clip(self.energy[idx] / ENERGY_SET, 0.0, 1.0))
        target = S.core_temp_set + 0.5 * (amb_eff - 12.0) - starve_drop
        self.core_temp[idx] += S.thermal_inertia * (target - self.core_temp[idx])
        # danni
        low = S.core_temp_lethal_low - ph["cold_tolerance"][idx]
        cold = np.clip((low - self.core_temp[idx]) / 6.0, 0, 3)
        hot = np.clip((self.core_temp[idx] - S.core_temp_lethal_high) / 6.0, 0, 3)
        starving = (self.energy[idx] <= 0).astype(float)
        saltless = (self.salt[idx] <= 0).astype(float)
        para = self.parasite_load[idx] * (1.0 - ph["parasite_resistance"][idx])
        dmg = (cold * S.cold_damage + hot * S.heat_damage + starving * S.starvation_damage
               + saltless * S.salt_damage + para * c.ecology.parasite_damage_per_tick * 8)
        for k, sl in enumerate(idx):
            act = {}
            if cold[k] > 0:
                act["cold"] = float(cold[k] * S.cold_damage)
            if hot[k] > 0:
                act["heat"] = float(hot[k] * S.heat_damage)
            if starving[k] > 0:
                act["starvation"] = float(S.starvation_damage)
            if saltless[k] > 0:
                act["salt"] = float(S.salt_damage)
            if para[k] > 0.05:
                act["disease"] = float(para[k])
            self._track_harm(int(sl), act)
        regen = np.where((dmg == 0) & (self.energy[idx] > 0.3), S.integrity_regen, 0.0)
        self.integrity[idx] = np.clip(self.integrity[idx] - dmg + regen, -0.5, 1.0)
        self.energy[idx] = np.maximum(self.energy[idx], 0.0)
        self.salt[idx] = np.maximum(self.salt[idx], 0.0)
        self.parasite_load[idx] = np.maximum(self.parasite_load[idx] - c.ecology.parasite_clear_per_tick * 12, 0.0)
        # infezione passiva: stare in acqua stagnante carica
        wet = np.isin(self.terrain.cell[y, x], (POND, RIVER))
        for k in np.flatnonzero(wet):
            self._maybe_infect(int(idx[k]), int(y[k]), int(x[k]), scale=0.1)
        # piacere e dolore: riduzione/aumento dello scarto omeostatico
        for s in idx:
            D, _ = self.drive_discomfort(int(s))
            delta = self.drive_prev[s] - D
            self.pleasure[s] = max(0.0, delta) * SCALE_PLEASURE * ph["w_pleasure"][s]
            self.pain[s] = D + max(0.0, -delta) * SCALE_PLEASURE
            self.reward_acc[s] += self.pleasure[s] - self.pain[s] * 0.1 - 0.0
            self.drive_prev[s] = D
        # morte per cause fisiologiche
        for s in idx:
            if self.integrity[s] <= 0:
                cause = ("cold" if self.core_temp[s] < S.core_temp_lethal_low else
                         "heat" if self.core_temp[s] > S.core_temp_lethal_high else
                         "starvation" if self.energy[s] <= 0 else
                         "salt" if self.salt[s] <= 0 else
                         "parasite" if self.parasite_load[s] > 0.2 else "injury")
                if not any(p[0] == s for p in self.deaths_pending):
                    self.deaths_pending.append((int(s), cause))
            elif self.age[s] >= self.lifespan[s]:
                self.deaths_pending.append((int(s), "old_age"))

    def _apply_predator_attacks(self, att: Mapping[str, np.ndarray], slots: np.ndarray) -> None:
        c = self.cfg
        pred = self.eco.pred
        for vi, pj in zip(att["vel"], att["predator"]):
            s = int(slots[int(vi)])
            if not self.alive[s] or not pred.alive[pj]:
                continue
            y, x = int(self.y[s]), int(self.x[s])
            # difesa di gruppo: adulti vicini feriscono il predatore
            helpers = 0
            for o in np.flatnonzero(self.alive):
                if o != s and abs(int(self.y[o]) - y) <= 1 and abs(int(self.x[o]) - x) <= 1 and \
                        self.stage_of(int(o)) >= ADULT:
                    helpers += 1
            pred.hp[pj] -= 0.2 * helpers * self.pheno["strength"][s]
            if self.rng.random() < 0.55:
                dmg = c.species.predator_damage * (1.4 if self.stage_of(s) == LARVA else 1.0) / (
                    self.pheno["size"][s])
                self.integrity[s] -= dmg
                self._emit_harm(s, "predator", float(dmg), 1)
                if self.integrity[s] <= 0:
                    self.deaths_pending.append((s, "predator"))

    # ------------------------------------------------------- morti e nascite
    def _finalize_deaths(self) -> None:
        seen: set[int] = set()
        for s, cause in self.deaths_pending:
            if s in seen or not self.alive[s]:
                continue
            seen.add(s)
            self._log_segment(s, None)
            self.alive[s] = False
            aid = int(self.aid[s])
            self.id_to_slot.pop(aid, None)
            self.deaths_tick.append(aid)
            self.totals["deaths"] += 1
            cause = self.CAUSE_MAP.get(cause, cause)
            self.death_causes[cause] = self.death_causes.get(cause, 0) + 1
            self._close_harm(s, final=True)
            # il corpo diventa carcassa nutriente
            self.eco.meat[self.y[s], self.x[s]] += 0.6 * float(self.pheno["size"][s])
            self._emit(dict(type="death", t=self.tick, gen=int(self.generation[s]), agent=aid,
                            cause=cause, age_ticks=int(self.age[s])))
        self.deaths_pending = []

    def _births(self) -> None:
        S = self.cfg.species
        for f in np.flatnonzero(self.alive & (self.pregnant_until >= 0)):
            if self.tick < self.pregnant_until[f]:
                continue
            self.pregnant_until[f] = -1
            if self.alive.sum() >= self.cap:
                continue
            fert = float(self.pheno["fertility"][f])
            n_kids = 1 + int(self.rng.random() < 0.35 * fert)
            for _ in range(n_kids):
                child = crossover(self.rng, self.genome[f], self.partner_genome[f],
                                  S.mutation_sigma, S.mutation_rate)
                y = int(np.clip(self.y[f] + self.rng.integers(-1, 2), 0, self.n - 1))
                x = int(np.clip(self.x[f] + self.rng.integers(-1, 2), 0, self.n - 1))
                if self.terrain.water_mask[y, x]:
                    y, x = int(self.y[f]), int(self.x[f])
                pid = int(self.aid[f])
                self._spawn(child, y, x, parents=(pid, int(self.partner_id[f])), generation=int(self.generation[f]) + 1,
                            age=0, lineage=int(self.lineage[f]), sex=int(self.rng.integers(2)))
            self.energy[f] = max(0.05, self.energy[f] - 0.25)
        self.mate_cooldown[self.alive] = np.maximum(self.mate_cooldown[self.alive] - 1, 0)
        if self._pheno_dirty:
            self._update_pheno()

    # ------------------------------------------------------------- convenience
    @property
    def n_alive(self) -> int:
        return int(self.alive.sum())

    def slot_of(self, agent_id: int) -> int:
        return self.id_to_slot[agent_id]

    def summary(self) -> dict[str, Any]:
        stg = self.stages()
        a = self.alive
        return {
            "tick": self.tick, "day": self.tick // self.cfg.time.ticks_per_day,
            "year": float(self.tick / self.cfg.time.ticks_per_year),
            "alive": int(a.sum()), "larvae": int((a & (stg == LARVA)).sum()),
            "eggs": int((a & (stg == EGG)).sum()), "adults": int((a & (stg >= ADULT)).sum()),
            "generation_max": int(self.generation[a].max()) if a.any() else 0,
            "herb": self.eco.herb.count, "pred": self.eco.pred.count,
            "plants": float(self.eco.plants.sum()), "births": self.totals["births"],
            "deaths": self.totals["deaths"], "death_causes": dict(self.death_causes),
        }
