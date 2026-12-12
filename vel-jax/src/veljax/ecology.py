"""Ecologia in JAX: stesse leggi di `vel.ecology` (piante, alghe, carne, parassita,
erbivori piccoli e grandi, predatori, immigrazione).

I punti in cui il mondo numpy itera in ordine sono resi in parallelo con la
stessa regola di precedenza: tra più predatori vincenti sulla stessa preda
vince quello di indice minore, i figli occupano i primi slot liberi in ordine
dei genitori, a parità di cella `one_per_cell` sceglie l'indice più alto.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from vel.config import WorldConfig
from vel.ecology import HERB_HP_LARGE, HERB_HP_SMALL, MEAT_DECAY_PER_DAY, MEAT_LARGE, MEAT_PREDATOR, MEAT_SMALL, PRED_HP

from . import info as INFO
from .spatial import box_grid, box_mean3, clip_move, density, directional_sums, flat, one_per_cell, walkable_argmax
from .state import AnimalState


def slow_update(cfg: WorldConfig, st, plants, cultivated, algae, meat, parasite, temp, humidity,
                light_season):
    c = cfg.ecology
    dt = cfg.slow_update_ticks / cfg.time.ticks_per_day
    tf = jnp.clip((temp - 2.0) / 14.0, 0.0, 1.0) * jnp.clip((36.0 - temp) / 10.0, 0.0, 1.0)
    growth = c.plant_growth_per_day * tf * (0.3 + 0.7 * humidity) * light_season
    K = st.plant_capacity * jnp.where(cultivated > 0, c.cultivated_bonus, 1.0)
    B = plants
    dB = growth * B * (1.0 - B / jnp.maximum(K, 1e-6)) * dt
    spread = c.plant_seed_spread * dt * box_mean3(B) * (st.plant_capacity > 0)
    frost = jnp.where(temp < -2.0, 0.04 * dt * B, 0.0)
    plants = jnp.clip(B + dB + spread - frost, 0.0, K)
    cultivated = jnp.maximum(cultivated - dt, 0.0)

    af = jnp.clip(temp / 18.0, 0.0, 1.0)
    A = algae
    dA = c.algae_growth_per_day * af * light_season * A * (1 - A / jnp.maximum(st.algae_capacity, 1e-6))
    algae = jnp.clip(A + (dA + 0.002 * (st.algae_capacity > 0)) * dt, 0.0, st.algae_capacity)

    meat = meat * (1.0 - MEAT_DECAY_PER_DAY) ** dt
    meat = jnp.where(meat < 0.01, 0.0, meat)

    stag = st.stagnation
    warm = jnp.clip((temp - c.parasite_temp_threshold) / 10.0, -1.0, 1.0)
    conc = 1.0 + 0.8 * (1.0 - humidity)
    P = parasite
    dP = c.parasite_growth_per_day * dt * jnp.where(warm > 0, warm * conc * P * (1 - P) + 0.01 * stag, warm * P)
    parasite = jnp.clip(P + dP, 0.0, 1.0) * (stag > 0)
    return plants, cultivated, algae, meat, parasite


def _first_free(alive, k: int):
    """Indici dei primi k slot liberi (riempiti con len(alive) se mancano)."""
    return jnp.nonzero(~alive, size=k, fill_value=alive.shape[0])[0]


def spawn(arr: AnimalState, want, ys, xs, energy, lifespan, hp, large) -> AnimalState:
    """Mette nei primi slot liberi, in ordine, le entità candidate con `want` vero
    (come AnimalArrays.spawn applicato alla lista dei candidati in ordine)."""
    cap = arr.alive.shape[0]
    M = want.shape[0]
    rank = jnp.cumsum(want) - 1
    free = _first_free(arr.alive, M)
    slot = jnp.where(want, free[jnp.clip(rank, 0, M - 1)], cap)  # cap = scarta (mode drop)

    def put(field, val):
        return field.at[slot].set(val.astype(field.dtype), mode="drop")

    return AnimalState(
        y=put(arr.y, ys), x=put(arr.x, xs), energy=put(arr.energy, energy), age=put(arr.age, jnp.zeros_like(ys)),
        lifespan=put(arr.lifespan, lifespan), hp=put(arr.hp, hp), large=put(arr.large, large),
        alive=put(arr.alive, jnp.ones_like(want)),
    )


def _reproduce(cfg: WorldConfig, arr: AnimalState, key, threshold: float, lifespan_days: int, herb: bool):
    tpd = cfg.time.ticks_per_day
    ready = arr.alive & (arr.energy > threshold)
    n_free = jnp.sum(~arr.alive)
    rank = jnp.cumsum(ready) - 1
    parent = ready & (rank < n_free)
    energy = jnp.where(parent, arr.energy * 0.5, arr.energy)
    arr = arr.replace(energy=energy)
    ls = jax.random.randint(key, arr.alive.shape, lifespan_days // 2, lifespan_days) * tpd
    large = arr.large if herb else jnp.zeros_like(arr.large)
    hp = jnp.where(large, HERB_HP_LARGE, HERB_HP_SMALL) if herb else jnp.full(arr.hp.shape, PRED_HP)
    return spawn(arr, parent, arr.y, arr.x, energy, ls, hp, large)


def immigrate(cfg: WorldConfig, st, pred: AnimalState, key, day):
    c = cfg.ecology
    if c.predator_immigration_n <= 0:
        return pred
    due = (day % max(c.predator_immigration_interval_days, 1) == 0) & (jnp.sum(pred.alive) < c.predator_immigration_floor)
    k1, k2, k3 = jax.random.split(key, 3)
    n = st.cell.shape[0]
    m = c.predator_immigration_n
    logits = jnp.where(st.immigration_pool.reshape(-1), 0.0, -jnp.inf)
    idx = jax.random.categorical(k1, logits, shape=(m,))
    ys, xs = idx // n, idx % n
    ls = jax.random.randint(k2, (m,), c.animal_lifespan_days[1] // 2, c.animal_lifespan_days[1]) * cfg.time.ticks_per_day
    en = jax.random.uniform(k3, (m,), minval=1.5, maxval=2.5)
    want = jnp.full((m,), due)
    return spawn(pred, want, ys.astype(jnp.int32), xs.astype(jnp.int32), en, ls, jnp.full((m,), PRED_HP),
                 jnp.zeros((m,), bool))


def step_animals(cfg: WorldConfig, st, herb: AnimalState, pred: AnimalState, plants, meat, fire,
                 vel_y, vel_x, vel_adult, vel_vuln, vel_obs_mask, key):
    """Un tick di erbivori e predatori. Restituisce i nuovi stati, le griglie
    aggiornate e, per ogni predatore, lo slot del Vel che attacca (-1 se nessuno).

    vel_obs_mask: Vel vivi e non uova (la lista compatta del mondo numpy)."""
    c = cfg.ecology
    n = st.cell.shape[0]
    walk = st.land_walkable
    kh, kp, khunt, kr1, kr2 = jax.random.split(key, 5)
    h, p = herb, pred
    herb_den = density(h.y, h.x, h.alive, n)
    pred_den = density(p.y, p.x, p.alive, n)
    adult_den = density(vel_y, vel_x, vel_adult, n)
    vuln_den = density(vel_y, vel_x, vel_vuln, n)
    fire_grid = (fire > 0).astype(jnp.float32)

    # --- erbivori ---------------------------------------------------------
    threat = box_grid(pred_den * 3.0 + adult_den + fire_grid * 2.0, c.herbivore_sense, 2)
    food = box_grid(plants, 2, 1)
    t_dir = directional_sums(threat, h.y, h.x, 2)
    if not INFO.large_flees_vel(cfg):   # PR #15: i grandi non scappano dai Vel (si possono accerchiare)
        threat_l = box_grid(pred_den * 3.0 + fire_grid * 2.0, c.herbivore_sense, 2)
        t_dir = jnp.where(h.large[:, None], directional_sums(threat_l, h.y, h.x, 2), t_dir)
    f_dir = directional_sums(food, h.y, h.x, 1)
    tmax = t_dir.max(axis=1, keepdims=True)
    score = f_dir / (f_dir.max(axis=1, keepdims=True) + 1e-9) - 3.0 * t_dir / (tmax + 1e-9) * (tmax > 0)
    score = score + 0.35 * jax.random.normal(kh, score.shape)
    mv = walkable_argmax(walk, h.y, h.x, score)
    ny, nx = clip_move(h.y, h.x, mv, n)
    ok = walk[ny, nx] & h.alive
    hy = jnp.where(ok, ny, h.y)
    hx = jnp.where(ok, nx, h.x)
    occ = density(hy, hx, h.alive, n)
    avail = plants[hy, hx] / jnp.maximum(occ[hy, hx], 1.0)
    big = jnp.where(h.large, 1.6, 1.0)
    bite = jnp.where(h.alive, jnp.minimum(c.herbivore_bite * big, avail), 0.0)
    plants = jnp.maximum(plants.reshape(-1).at[flat(hy, hx, n)].add(-bite).reshape(n, n), 0.0)
    henergy = jnp.where(h.alive, jnp.minimum(h.energy + bite * c.herbivore_efficiency
                                             - c.herbivore_metabolism * big, c.herbivore_energy_cap), h.energy)
    h = h.replace(y=hy, x=hx, energy=henergy, age=h.age + h.alive.astype(jnp.int32))

    # --- predatori --------------------------------------------------------
    prey = box_grid(herb_den + 1.5 * vuln_den + 0.4 * adult_den + 0.5 * jnp.minimum(meat, 3.0),
                    c.predator_sense, 2)
    fear = box_grid(fire_grid * 5.0 + adult_den * 0.35, 2, 1)
    pr_dir = directional_sums(prey, p.y, p.x, 2)
    fe_dir = directional_sums(fear, p.y, p.x, 1)
    score = pr_dir / (pr_dir.max(axis=1, keepdims=True) + 1e-9) - 1.5 * fe_dir
    score = score + 0.3 * jax.random.normal(kp, score.shape)
    mv = walkable_argmax(walk, p.y, p.x, score)
    ny, nx = clip_move(p.y, p.x, mv, n)
    ok = walk[ny, nx] & (fire[ny, nx] <= 0) & p.alive
    py = jnp.where(ok, ny, p.y)
    px = jnp.where(ok, nx, p.x)
    pen = jnp.where(p.alive, p.energy - c.predator_metabolism, p.energy)
    # necrofagia
    occ = density(py, px, p.alive, n)
    share = meat[py, px] / jnp.maximum(occ[py, px], 1.0)
    pbite = jnp.where(p.alive, jnp.minimum(c.predator_scavenge_rate, share), 0.0)
    meat = jnp.maximum(meat.reshape(-1).at[flat(py, px, n)].add(-pbite).reshape(n, n), 0.0)
    pen = pen + pbite * c.predator_scavenge_efficiency
    # caccia agli erbivori nella stessa cella: vince il predatore di indice minore
    hcell = one_per_cell(h.y, h.x, h.alive, n)
    target = hcell[flat(py, px, n)]
    has = (target >= 0) & p.alive
    tl = h.large[jnp.maximum(target, 0)]
    prob = jnp.where(tl, 0.12, 0.5)
    win = has & (jax.random.uniform(khunt, target.shape) < prob)
    P = p.alive.shape[0]
    H = h.alive.shape[0]
    pidx = jnp.arange(P, dtype=jnp.int32)
    first = jnp.full(H, P, jnp.int32).at[jnp.where(win, target, H)].min(pidx, mode="drop")
    killer = win & (first[jnp.maximum(target, 0)] == pidx)
    pen = pen + jnp.where(killer, c.predator_kill_gain * jnp.where(tl, 2.0, 1.0), 0.0)
    killed_h = jnp.zeros(H, bool).at[jnp.where(killer, target, H)].set(True, mode="drop")
    leftover = jnp.where(h.large, MEAT_LARGE, MEAT_SMALL) * 0.3
    meat = meat.reshape(-1).at[flat(h.y, h.x, n)].add(jnp.where(killed_h, leftover, 0.0)).reshape(n, n)
    h = h.replace(alive=h.alive & ~killed_h)
    p = p.replace(y=py, x=px, energy=pen, age=p.age + p.alive.astype(jnp.int32))
    # attacchi ai Vel nella stessa cella (applicati dal mondo)
    vcell = one_per_cell(vel_y, vel_x, vel_obs_mask, n)
    vt = vcell[flat(p.y, p.x, n)]
    attack = jnp.where(p.alive & (vt >= 0) & (p.energy < 1.6), vt, -1)

    # --- riproduzione e morte --------------------------------------------
    h = _reproduce(cfg, h, kr1, c.herbivore_birth_energy, c.animal_lifespan_days[0], herb=True)
    p = _reproduce(cfg, p, kr2, c.predator_birth_energy, c.animal_lifespan_days[1], herb=False)
    hdead = h.alive & ((h.energy <= 0) | (h.age >= h.lifespan) | (h.hp <= 0))
    pdead = p.alive & ((p.energy <= 0) | (p.age >= p.lifespan) | (p.hp <= 0))
    carcass_h = jnp.where(hdead, jnp.where(h.large, MEAT_LARGE, MEAT_SMALL) * 0.5, 0.0)
    carcass_p = jnp.where(pdead, MEAT_PREDATOR * 0.5, 0.0)
    m = meat.reshape(-1).at[flat(h.y, h.x, n)].add(carcass_h)
    meat = m.at[flat(p.y, p.x, n)].add(carcass_p).reshape(n, n)
    h = h.replace(alive=h.alive & ~hdead)
    p = p.replace(alive=p.alive & ~pdead)
    attack = jnp.where(p.alive, attack, -1)  # un predatore morto ora non attacca
    return h, p, plants, meat, attack
