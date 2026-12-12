"""Mappe statiche e stato iniziale presi dal mondo numpy originale.

Il terreno, il clima nascosto (basi del meteo, fase della siccità, sequenza AR(1)
dei pesi giornalieri), l'ecologia iniziale e i fondatori vengono generati da
`vel.world.VelWorld` con lo stesso seme: il mondo JAX parte quindi *identico*
al mondo di riferimento, bit per bit sulle mappe, e diverge solo per il
generatore casuale della dinamica. È questo che rende il test differenziale
una prova sulla dinamica e non sulla generazione.
"""
from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from vel.config import WorldConfig
from vel.terrain import CAVE, LAND, ROCK
from vel.world import VelWorld

from . import info
from .state import AnimalState, State, VelState


@struct.dataclass
class Statics:
    """Tutto ciò che non cambia durante un episodio (per seme)."""

    cell: jax.Array             # int32 (n, n) tipo di cella
    water: jax.Array            # bool
    rock: jax.Array             # bool: roccia o grotta
    land_walkable: jax.Array    # bool: terra, roccia, grotta
    fertility: jax.Array        # f32
    plant_capacity: jax.Array   # f32
    algae_capacity: jax.Array   # f32
    stagnation: jax.Array       # f32
    salt_capacity: jax.Array    # f32
    magnetic_angle: jax.Array   # f32
    substances: jax.Array       # f32 (n_base, n, n): fisse finché non si raccoglie
    moderation: jax.Array       # f32
    altitude_offset: jax.Array  # f32
    weather_bases: jax.Array    # f32 (8, n, n)
    weather_w: jax.Array        # f32 (days, 8) pesi AR(1) del meteo, giorno per giorno
    drought_phase: jax.Array    # f32 scalare (segreto)
    immigration_pool: jax.Array  # bool (n, n): bordo da cui arrivano i predatori
    cache_cells: jax.Array       # bool (n, n): celle dove possono comparire i depositi (terra, roccia)
    founder_lineages: jax.Array  # int32 scalare: numero di lignaggi fondatori


def _immigration_pool(land_walkable: np.ndarray) -> np.ndarray:
    n = land_walkable.shape[0]
    walk = np.argwhere(land_walkable)
    edge = np.minimum.reduce([walk[:, 0], n - 1 - walk[:, 0], walk[:, 1], n - 1 - walk[:, 1]])
    pool = walk[edge <= np.quantile(edge, 0.15)]
    m = np.zeros((n, n), bool)
    m[pool[:, 0], pool[:, 1]] = True
    return m


def _animals(arr, cap: int) -> AnimalState:
    assert len(arr.alive) == cap
    return AnimalState(
        y=jnp.asarray(arr.y, jnp.int32), x=jnp.asarray(arr.x, jnp.int32),
        energy=jnp.asarray(arr.energy, jnp.float32), age=jnp.asarray(arr.age, jnp.int32),
        lifespan=jnp.asarray(arr.lifespan, jnp.int32), hp=jnp.asarray(arr.hp, jnp.float32),
        large=jnp.asarray(arr.large, bool), alive=jnp.asarray(arr.alive, bool),
    )


def from_velworld(w: VelWorld, horizon_days: int, any_tick: bool = False) -> tuple[Statics, State]:
    """Estrae mappe e stato da un VelWorld. Di norma appena costruito (tick 0); con
    `any_tick` anche a metà corsa, per confrontare istantanee (percezione, azioni):
    in quel caso i contatori (morti per causa) e gli intenti in corso non sono copiati."""
    if w.tick != 0 and not any_tick:
        raise ValueError("from_velworld vuole un mondo appena creato (tick 0)")
    c = w.cfg
    t = w.terrain
    clim = w.climate
    # Pesi del meteo: la stessa sequenza AR(1) che il mondo numpy userebbe giorno per giorno.
    ww = np.zeros((horizon_days + 1, clim.N_WEATHER_BASES), np.float32)
    day0 = w.tick // c.time.ticks_per_day
    for d in range(horizon_days + 1):
        if d >= day0 or d in clim._weights_by_day:
            ww[d] = clim._weights_for_day(d)
        else:  # any_tick: giorni passati non più in memoria nel mondo numpy (non servono più)
            ww[d] = clim._weights_for_day(day0)
    cell = t.cell.astype(np.int32)
    land_walkable = (cell == LAND) | (cell == ROCK) | (cell == CAVE)
    statics = Statics(
        cell=jnp.asarray(cell), water=jnp.asarray(t.water_mask), rock=jnp.asarray(t.rock_mask),
        land_walkable=jnp.asarray(land_walkable), fertility=jnp.asarray(t.fertility, jnp.float32),
        plant_capacity=jnp.asarray(w.eco.plant_capacity, jnp.float32),
        algae_capacity=jnp.asarray(w.eco.algae_capacity, jnp.float32),
        stagnation=jnp.asarray(t.stagnation, jnp.float32),
        salt_capacity=jnp.asarray(t.salt_capacity, jnp.float32),
        magnetic_angle=jnp.asarray(t.magnetic_angle, jnp.float32),
        substances=jnp.asarray(w.substances, jnp.float32),
        moderation=jnp.asarray(clim.moderation, jnp.float32),
        altitude_offset=jnp.asarray(clim.altitude_offset, jnp.float32),
        weather_bases=jnp.asarray(clim.weather_bases, jnp.float32),
        weather_w=jnp.asarray(ww), drought_phase=jnp.asarray(clim.drought_phase, jnp.float32),
        immigration_pool=jnp.asarray(_immigration_pool(land_walkable)),
        founder_lineages=jnp.asarray(int(w.lineage[w.alive].max()) + 1, jnp.int32),
        cache_cells=jnp.asarray((cell == LAND) | (cell == ROCK)),
    )
    S = c.species
    vel = VelState(
        alive=jnp.asarray(w.alive), aid=jnp.asarray(w.aid, jnp.int32),
        y=jnp.asarray(w.y, jnp.int32), x=jnp.asarray(w.x, jnp.int32),
        heading=jnp.asarray(w.heading, jnp.int32), genome=jnp.asarray(w.genome, jnp.float32),
        sex=jnp.asarray(w.sex, jnp.int32), age=jnp.asarray(w.age, jnp.int32),
        lifespan=jnp.asarray(w.lifespan, jnp.int32), energy=jnp.asarray(w.energy, jnp.float32),
        salt=jnp.asarray(w.salt, jnp.float32), integrity=jnp.asarray(w.integrity, jnp.float32),
        core_temp=jnp.asarray(w.core_temp, jnp.float32),
        parasite=jnp.asarray(w.parasite_load, jnp.float32),
        move_progress=jnp.asarray(w.move_progress, jnp.float32), calm=jnp.asarray(w.calm),
        mate_cooldown=jnp.asarray(w.mate_cooldown, jnp.int32),
        pregnant_until=jnp.asarray(w.pregnant_until, jnp.int32),
        partner_genome=jnp.asarray(w.partner_genome, jnp.float32),
        lineage=jnp.asarray(w.lineage, jnp.int32), generation=jnp.asarray(w.generation, jnp.int32),
        mother=jnp.asarray([p[0] for p in w.parents], jnp.int32),
        father=jnp.asarray([p[1] for p in w.parents], jnp.int32),
        partner_aid=jnp.asarray(getattr(w, "partner_id", np.full(S.max_population, -1)), jnp.int32),
        drive_prev=jnp.asarray(w.drive_prev, jnp.float32),
        pain=jnp.asarray(w.pain, jnp.float32), pleasure=jnp.asarray(w.pleasure, jnp.float32),
        intent=jnp.full(S.max_population, -1, jnp.int32),
        intent_dir=jnp.zeros(S.max_population, jnp.int32),
        target_slot=jnp.full(S.max_population, -1, jnp.int32),
        target_aid=jnp.full(S.max_population, -1, jnp.int32),
        prop_aid=jnp.full(S.max_population, -1, jnp.int32),
        prop_tick=jnp.full(S.max_population, -(10 ** 6), jnp.int32),
        last_intent=jnp.full(S.max_population, -1, jnp.int32),
        last_ok=jnp.zeros(S.max_population, bool),
    )
    e = w.eco
    state = State(
        vel=vel, herb=_animals(e.herb, c.ecology.herbivore_max), pred=_animals(e.pred, c.ecology.predator_max),
        plants=jnp.asarray(e.plants, jnp.float32), cultivated=jnp.asarray(e.cultivated, jnp.float32),
        algae=jnp.asarray(e.algae, jnp.float32), meat=jnp.asarray(e.meat, jnp.float32),
        parasite=jnp.asarray(e.parasite, jnp.float32),
        **_caches(w, c), fire=jnp.asarray(w.fire, jnp.int32),
        shelter=jnp.asarray(w.shelter, jnp.float32), salt_state=jnp.asarray(w.salt_state, jnp.float32),
        temp_field=jnp.asarray(w.temp_field, jnp.float32),
        next_id=jnp.asarray(w.next_id, jnp.int32),
        n_births=jnp.asarray(w.totals["births"], jnp.int32),
        n_deaths=jnp.asarray(0, jnp.int32), deaths_by_cause=jnp.zeros(9, jnp.int32),
    )
    return statics, state


def _caches(w: VelWorld, c: WorldConfig) -> dict:
    """Depositi iniziali copiati dal mondo numpy (stesse posizioni, scorte, scadenze)."""
    K = info.table_size(c)
    rows = list(getattr(w, "caches", []))
    assert len(rows) <= K, (len(rows), K)
    pad = K - len(rows)
    col = lambda f, d: np.array([r[f] for r in rows] + [d] * pad)  # noqa: E731
    n = c.terrain.size
    z = np.zeros((n, n), np.float32)
    return dict(
        cache_food=jnp.asarray(getattr(w, "cache_food", z), jnp.float32),
        cache_salt=jnp.asarray(getattr(w, "cache_salt", z), jnp.float32),
        cache_y=jnp.asarray(col("y", 0), jnp.int32), cache_x=jnp.asarray(col("x", 0), jnp.int32),
        cache_kind=jnp.asarray([1 if r["kind"] == "salt" else 0 for r in rows] + [0] * pad, jnp.int32),
        cache_stock0=jnp.asarray(col("stock0", 1.0), jnp.float32),
        cache_expire=jnp.asarray(col("expire", 0), jnp.int32),
        cache_live=jnp.asarray([True] * len(rows) + [False] * pad),
        cache_key=jax.random.fold_in(jax.random.PRNGKey(int(c.seed)), 0xCAC4E),
        cache_count=jnp.asarray(getattr(w, "_next_cache", 0), jnp.int32),
    )


def build(cfg: WorldConfig, horizon_days: int) -> tuple[Statics, State]:
    return from_velworld(VelWorld(cfg), horizon_days)


def build_batch(cfg: WorldConfig, seeds: Sequence[int], horizon_days: int) -> tuple[Statics, State]:
    """Un mondo per seme, impilati sull'asse 0 (per vmap). Stessa configurazione."""
    parts = [build(cfg.replace(seed=int(s)), horizon_days) for s in seeds]
    return jax.tree.map(lambda *xs: jnp.stack(xs), *parts)

