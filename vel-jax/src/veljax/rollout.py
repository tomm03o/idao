"""Esecuzione a blocchi di giorni di molti mondi in parallelo (vmap sui semi).

Il tick è uno scalare condiviso: i rami giornalieri/lenti e il ritmo delle
decisioni restano `cond` veri anche con centinaia di mondi in batch.
"""
from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from flax import struct

from vel.config import WorldConfig

from .percept import perceive
from .scripted import scripted_actions
from .world import ADULT, EGG, LARVA, Actions, TickInfo, make_step, stages


@struct.dataclass
class DaySummary:
    alive: jax.Array
    eggs: jax.Array
    larvae: jax.Array
    adults: jax.Array
    generation_max: jax.Array
    herb: jax.Array
    pred: jax.Array
    plants: jax.Array
    births: jax.Array          # cumulati
    deaths: jax.Array          # cumulati
    deaths_by_cause: jax.Array  # cumulati (9,)
    hunts: jax.Array           # nel giorno
    hunts_ok: jax.Array
    conceptions: jax.Array
    care: jax.Array


def summarize(cfg: WorldConfig, s, day_info: TickInfo) -> DaySummary:
    v = s.vel
    st = stages(cfg, v)
    a = v.alive
    return DaySummary(
        alive=a.sum(), eggs=(a & (st == EGG)).sum(), larvae=(a & (st == LARVA)).sum(),
        adults=(a & (st >= ADULT)).sum(), generation_max=jnp.where(a, v.generation, 0).max(),
        herb=s.herb.alive.sum(), pred=s.pred.alive.sum(), plants=s.plants.sum(),
        births=s.n_births, deaths=s.n_deaths, deaths_by_cause=s.deaths_by_cause,
        hunts=day_info.hunts, hunts_ok=day_info.hunts_ok, conceptions=day_info.conceptions,
        care=day_info.care,
    )


def scripted_policy(cfg: WorldConfig, asym=None):
    def policy(st, s, key, tick):
        p = perceive(cfg, st, s, asym)
        v = s.vel
        decide = v.alive & (stages(cfg, v) != EGG)
        return scripted_actions(p, decide, key)
    return policy


def make_runner(cfg: WorldConfig, policy: Callable | None = None, decide_every: int = 4, asym=None):
    """run(statics_b, state_b, keys_b, tick0, n_days) -> (state_b, keys_b, DaySummary[days, B])."""
    step = make_step(cfg, asym)
    pol = policy or scripted_policy(cfg, asym)
    N = cfg.species.max_population
    tpd = cfg.time.ticks_per_day

    def env_tick(st, s, key, tick):
        key, kp, ks = jax.random.split(key, 3)
        act = jax.lax.cond(tick % decide_every == 0, lambda: pol(st, s, kp, tick), lambda: Actions.none(N))
        out = step(st, s, act, ks, tick)
        return out.state, key, out.tick

    batched = jax.vmap(env_tick, in_axes=(0, 0, 0, None))

    def run_day(carry, _, st):
        s, keys, tick = carry

        def one(c, _):
            s, keys, tick = c
            s, keys, info = batched(st, s, keys, tick)
            return (s, keys, tick + 1), info

        (s, keys, tick), infos = jax.lax.scan(one, (s, keys, tick), None, length=tpd)
        day = jax.tree.map(lambda a: a.sum(0), infos)
        summ = jax.vmap(lambda s_, d_: summarize(cfg, s_, d_))(s, day)
        return (s, keys, tick), summ

    def run(st, s, keys, tick0, n_days: int):
        (s, keys, tick), summ = jax.lax.scan(lambda c, x: run_day(c, x, st), (s, keys, jnp.int32(tick0)),
                                             None, length=n_days)
        return s, keys, summ

    return jax.jit(run, static_argnums=(4,))
