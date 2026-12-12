"""`vel.policy.ScriptedPolicy` in JAX, regola per regola, per il test differenziale.

Legge solo i percetti (nessuna verità nascosta), come l'originale. Unica
differenza: il generatore casuale (JAX invece di numpy per individuo), quindi il
confronto con il mondo numpy è sulle distribuzioni, non sulle traiettorie.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from vel.terrain import CAVE, POND, RIVER, SEA

from .percept import K_MEAT, K_PLANT, K_SALT, K_WATER, Percepts, bearing
from .world import ADULT, EAT, FEED, LARVA, MATE, MOVE, REST, TAKE_SALT, Actions

COLD = 0.38


def dir_to(b):
    return (jnp.round(b / (jnp.pi / 4)).astype(jnp.int32)) % 8


def _nearest_kind(p: Percepts, kind: int):
    m = p.chem_kind == kind
    d = jnp.where(m, p.chem_dist, jnp.inf)
    i = jnp.argmin(d, axis=1)
    take = lambda a: jnp.take_along_axis(a, i[:, None], 1)[:, 0]  # noqa: E731
    return m.any(1), take(d), take(p.chem_dy), take(p.chem_dx)


def scripted_actions(p: Percepts, decide, key) -> Actions:
    N = p.heading.shape[0]
    k1, k2, k3, k4 = jax.random.split(key, 4)
    e, s, temp, repro = p.intero[:, 0], p.intero[:, 1], p.intero[:, 3], p.intero[:, 5]
    rnd_dir = jax.random.randint(k1, (N,), 0, 8)
    h = p.heading

    def go(kind):
        has, d, dy, dx = _nearest_kind(p, kind)
        on = has & (d < 0.5)
        dirv = jnp.where(d == 0, rnd_dir, dir_to(bearing(dy, dx, h)))
        return has, on, dirv

    # le regole in ordine di priorità: (condizione, intento, direzione, bersaglio)
    rules = []
    # 1. fuga dal predatore percepito più vicino entro 5
    flee = p.pred_valid & (p.pred_dist < 5)
    rules.append((flee, MOVE, dir_to(bearing(p.pred_dy, p.pred_dx, h) + jnp.pi), -1))
    # 2. stress termico: verso l'acqua, poi riparo se freddo
    terr = p.cell_terrain
    in_ref = (terr == POND) | (terr == RIVER) | (terr == SEA) | (terr == CAVE)
    stress = ((temp > 0.64) | (temp < COLD)) & ~in_ref
    w_has, w_on, w_dir = go(K_WATER)
    rules.append((stress & w_has & w_on, REST, 0, -1))
    rules.append((stress & w_has & ~w_on, MOVE, w_dir, -1))
    rules.append(((temp < COLD) & ((terr == CAVE) | p.cell_shelter | p.cell_fire), REST, 0, -1))
    # 3. sale
    low_salt = s < 0.35
    rules.append((low_salt & (p.cell_salt > 0.3), TAKE_SALT, 0, -1))
    s_has, s_on, s_dir = go(K_SALT)
    rules.append((low_salt & s_has & s_on, TAKE_SALT, 0, -1))
    rules.append((low_salt & s_has & ~s_on, MOVE, s_dir, -1))
    # 4. cibo
    hungry = e < 0.6
    rules.append((hungry & ((p.cell_meat > 0.2) | (p.cell_plants > 0.2)), EAT, 0, -1))
    m_has, m_on, m_dir = go(K_MEAT)
    rules.append((hungry & m_has & m_on, EAT, 0, -1))
    rules.append((hungry & m_has & ~m_on, MOVE, m_dir, -1))
    p_has, p_on, p_dir = go(K_PLANT)
    rules.append((hungry & p_has & p_on, EAT, 0, -1))
    rules.append((hungry & p_has & ~p_on, MOVE, p_dir, -1))
    rules.append((hungry & ((terr == POND) | (terr == RIVER) | (terr == SEA)), EAT, 0, -1))
    # 5. cura della larva parente percepita più vicina
    is_larva = p.vel_valid & (p.vel_stage == LARVA) & p.vel_kin   # PR #15: solo larve parenti
    li = jnp.argmax(is_larva, axis=1)
    pick = lambda a, i: jnp.take_along_axis(a, i[:, None], 1)[:, 0]  # noqa: E731
    l_has = is_larva.any(1)
    l_d = pick(p.vel_dist, li)
    l_dir = dir_to(bearing(pick(p.vel_dy, li), pick(p.vel_dx, li), h))
    l_dir = jnp.where(l_d == 0, rnd_dir, l_dir)
    fed = e > 0.55
    rules.append((l_has & fed & (l_d <= 1.5), FEED, 0, pick(p.vel_slot, li)))
    rules.append((l_has & fed & (l_d < 6), MOVE, l_dir, -1))
    # 6. riproduzione
    want = (repro == 0.5) & (e > 0.55) & (s > 0.12)
    mate_ok = p.vel_valid & (p.vel_stage == ADULT) & (p.vel_sex != p.sex[:, None])
    close = mate_ok & (p.vel_dist <= 1.5)
    ci = jnp.argmax(close, axis=1)
    rules.append((want & close.any(1), MATE, 0, pick(p.vel_slot, ci)))
    far = mate_ok & (p.vel_dist < 10)
    fi = jnp.argmax(far, axis=1)
    f_dir = dir_to(bearing(pick(p.vel_dy, fi), pick(p.vel_dx, fi), h))
    rules.append((want & far.any(1), MOVE, f_dir, -1))
    # 7. riposo se sazio, altrimenti esplora
    sated = (e > 0.85) & (jax.random.uniform(k2, (N,)) < 0.5)
    rules.append((sated, REST, 0, -1))
    wander = jnp.where(jax.random.uniform(k3, (N,)) < 0.3, jax.random.randint(k4, (N,), 0, 8), 0)

    intent = jnp.full(N, MOVE, jnp.int32)
    dirv = wander.astype(jnp.int32)
    target = jnp.full(N, -1, jnp.int32)
    for cond, it, d, t in reversed(rules):
        intent = jnp.where(cond, it, intent)
        dirv = jnp.where(cond, jnp.asarray(d, jnp.int32), dirv)
        target = jnp.where(cond, jnp.asarray(t, jnp.int32), target)
    return Actions(decide=decide, intent=intent, dir=dirv, target=target,
                   think_cost=jnp.zeros(N, jnp.float32))
