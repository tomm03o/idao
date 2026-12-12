"""Un tick del mondo dei Vel in JAX, con la stessa semantica di `VelWorld.step`.

Ordine del tick (identico al mondo numpy):
 1. costo di pensare/parlare; i nuovi intenti sostituiscono quelli persistenti;
 2. intenti in ordine casuale (reso con ranghi di priorità per cella), caccia cooperativa;
 3. fisiologia passiva;
 4. animali e attacchi dei predatori;
 5. fuochi, rifugi, immigrazione e rigenerazione del sale (giornalieri);
 6. processi lenti ogni `slow_update_ticks`;
 7. morti e nascite.

Dove il mondo numpy esegue gli intenti uno per uno in ordine casuale, qui ogni
agente riceve una priorità da una permutazione casuale e le risorse di cella
(carne, piante, alghe, sale) vengono assegnate per rango: chi ha rango r in una
cella trova ciò che gli r precedenti hanno lasciato. Per mangiare e prendere il
sale questo coincide esattamente con l'esecuzione sequenziale. Gli intenti
sociali (accoppiamento, nutrire, attaccare) leggono le posizioni dopo i
movimenti di tutti; i conflitti di accoppiamento si risolvono per priorità.

Intenti non ancora portati: `gather` (e quindi inventario e chimica). Senza
raccolta l'inventario resta vuoto, per cui combine/use/shelter/fire/give
falliscono pagando il loro costo energetico esattamente come nel mondo numpy
con inventario vuoto; `gather` fallisce senza effetti ed è escluso dagli spazi
d'azione delle politiche JAX.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from vel.config import WorldConfig
from vel.ecology import MEAT_LARGE, MEAT_SMALL
from vel.genome import G, TRAIT_RANGES
from vel.terrain import CAVE, LAND, POND, RIVER
from vel.world import ENERGY_SET, SALT_SET, SCALE_PLEASURE, VelWorld

from . import ecology as eco
from . import info as INFO
from .climate import Sky, sky, temperature_field
from .spatial import NEIGHBORS, box_grid, density, flat, max3, one_per_cell, rank_within_groups
from .state import (C_COLD, C_HEAT, C_INJURY, C_KILLED, C_OLD, C_PARA, C_PRED, C_SALT, C_STARV, State,
                    VelState)

EGG, LARVA, ADULT, ELDER = range(4)
INTENTS = ("move", "rest", "eat", "take_salt", "gather", "combine", "use", "shelter", "fire", "sow",
           "mate", "feed", "give", "attack", "hunt", "calm")
I = {name: i for i, name in enumerate(INTENTS)}
MOVE, REST, EAT, TAKE_SALT, GATHER, COMBINE, USE, SHELTER, FIRE, SOW, MATE, FEED, GIVE, ATTACK, HUNT, CALM = range(16)
BIG = np.int32(2 ** 30)


def _intent_costs() -> np.ndarray:
    """Costi energetici degli intenti letti dallo spazio d'azione del mondo numpy."""
    from types import SimpleNamespace
    fake = SimpleNamespace(cfg=WorldConfig(), chem=SimpleNamespace(n_base=8))
    space = VelWorld._build_action_space(fake)
    names = tuple(i.name.split("/")[1] for i in space.intents)
    assert names == INTENTS, names
    return np.array([i.energy_cost for i in space.intents], np.float32)


INTENT_COST = jnp.asarray(_intent_costs())
MATE_WINDOW = VelWorld.MATE_WINDOW

_TRAIT_NAMES = tuple(TRAIT_RANGES)
_TRAIT_G = np.array([G[k] for k in _TRAIT_NAMES])
_TRAIT_LO = np.array([TRAIT_RANGES[k][0] for k in _TRAIT_NAMES], np.float32)
_TRAIT_HI = np.array([TRAIT_RANGES[k][1] for k in _TRAIT_NAMES], np.float32)


def express(genome) -> dict:
    """Fenotipo come `vel.genome.express` (solo i tratti scalari usati dalla dinamica)."""
    t = _TRAIT_LO + (_TRAIT_HI - _TRAIT_LO) * genome[..., _TRAIT_G]
    out = {k: t[..., i] for i, k in enumerate(_TRAIT_NAMES)}
    bs = 0.05 + 0.95 * genome[..., G["band0"]:G["band7"] + 1]
    out["band_sensitivity"] = bs
    return out


def stages(cfg: WorldConfig, v: VelState):
    S, tpd = cfg.species, cfg.time.ticks_per_day
    st = jnp.full(v.age.shape, ADULT, jnp.int32)
    st = jnp.where(v.age > S.elder_fraction * v.lifespan, ELDER, st)
    st = jnp.where(v.age < (S.egg_days + S.larva_days) * tpd, LARVA, st)
    st = jnp.where(v.age < S.egg_days * tpd, EGG, st)
    return st


def discomfort(cfg: WorldConfig, v: VelState, ph):
    S = cfg.species
    d = jnp.stack([
        jnp.maximum(0.0, ENERGY_SET - v.energy) / ENERGY_SET,
        jnp.maximum(0.0, SALT_SET - v.salt) / SALT_SET,
        jnp.maximum(0.0, 1.0 - v.integrity),
        jnp.abs(v.core_temp - S.core_temp_set) / 12.0,
    ], axis=-1)
    w = jnp.stack([ph["w_pain_energy"], ph["w_pain_salt"], ph["w_pain_integrity"], ph["w_pain_temp"]], axis=-1)
    return jnp.sum(w * d ** 1.5, axis=-1)


@struct.dataclass
class Actions:
    """Decisioni del tick. Dove `decide` è falso l'intento precedente persiste."""
    decide: jax.Array       # bool (N,)
    intent: jax.Array       # int32 (N,) indice in INTENTS
    dir: jax.Array          # int32 (N,) 0..7 relativo alla direzione di marcia
    target: jax.Array       # int32 (N,) slot del Vel bersaglio, -1 se nessuno
    think_cost: jax.Array   # f32 (N,) energia spesa per pensare/parlare in questo tick

    @staticmethod
    def none(N: int) -> "Actions":
        return Actions(decide=jnp.zeros(N, bool), intent=jnp.full(N, -1, jnp.int32),
                       dir=jnp.zeros(N, jnp.int32), target=jnp.full(N, -1, jnp.int32),
                       think_cost=jnp.zeros(N, jnp.float32))


@struct.dataclass
class AgentInfo:
    """Esiti per individuo nel tick (per ricompense, drive e metriche)."""
    reward: jax.Array        # piacere - 0.1 dolore (VelWorld.reward_acc)
    ate_cache: jax.Array     # f32 cibo preso da depositi nascosti
    died: jax.Array          # bool: morto in questo tick
    cause: jax.Array         # int32 causa (CAUSES) o -1
    conceived: jax.Array     # bool: partecipa a un concepimento
    gave_birth: jax.Array    # int32 figli partoriti
    care: jax.Array          # f32 energia data nutrendo
    care_to_larva: jax.Array  # f32 parte di `care` data a larve
    hunt_success: jax.Array  # bool: guida di una caccia riuscita
    attacked: jax.Array      # bool: ha colpito un conspecifico
    born: jax.Array          # bool: slot occupato da un nuovo nato


@struct.dataclass
class TickInfo:
    n_alive: jax.Array
    births: jax.Array
    deaths: jax.Array
    deaths_by_cause: jax.Array
    n_herb: jax.Array
    n_pred: jax.Array
    plants: jax.Array
    hunts: jax.Array
    hunts_ok: jax.Array
    joint_hunts: jax.Array
    joint_ok: jax.Array
    conceptions: jax.Array
    attacks: jax.Array
    care: jax.Array


class StepOut(NamedTuple):
    state: State
    agents: AgentInfo
    tick: TickInfo


def _infect(cfg, key, parasite_grid, y, x, load_agent, resistance, scale, mask):
    load = parasite_grid[y, x]
    p = cfg.ecology.parasite_infection_rate * 10 * scale * load * (1.0 - resistance)
    hit = mask & (load > 0.02) & (jax.random.uniform(key, load.shape) < p)
    return jnp.where(hit, jnp.minimum(1.0, load_agent + 0.2 + 0.4 * load), load_agent)


def _crossover(key, a, b, sigma, rate):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    mask = jax.random.uniform(k1, a.shape) < 0.5
    mix = jax.random.uniform(k2, a.shape, minval=0.0, maxval=0.25)
    child = jnp.where(mask, a * (1 - mix) + b * mix, b * (1 - mix) + a * mix)
    mutate = jax.random.uniform(k3, a.shape) < rate
    child = child + mutate * sigma * jax.random.normal(k4, a.shape)
    return jnp.clip(child, 0.0, 1.0)


def make_step(cfg: WorldConfig):
    """Restituisce step(statics, state, actions, key, tick) -> StepOut.

    `tick` è uno scalare condiviso da tutti i mondi di un batch (vmap con
    in_axes None): così i rami giornalieri e lenti restano veri `cond`."""
    S, E, F = cfg.species, cfg.ecology, cfg.field
    IC = INFO.info_cfg(cfg)
    KIN_ONLY = INFO.care_kin_only(cfg)
    tpd = cfg.time.ticks_per_day
    n = cfg.terrain.size
    N = S.max_population

    def step(st, s: State, act: Actions, key, tick) -> StepOut:
        v = s.vel
        ks = jax.random.split(key, 16)
        sk = sky(cfg, st, tick)
        temp_field = jax.lax.cond(tick % cfg.slow_update_ticks == 0,
                                  lambda: temperature_field(cfg, st, sk), lambda: s.temp_field)
        ph = express(v.genome)
        stage = stages(cfg, v)
        active = v.alive & (stage != EGG)
        slots = jnp.arange(N, dtype=jnp.int32)

        # ---- 1. costo di pensare e nuovi intenti -------------------------
        energy = v.energy - jnp.where(v.alive, act.think_cost, 0.0)
        dec = act.decide & active
        tgt_in = jnp.clip(act.target, 0, N - 1)
        intent = jnp.where(dec, act.intent, v.intent)
        intent_dir = jnp.where(dec, act.dir, v.intent_dir)
        target_slot = jnp.where(dec, act.target, v.target_slot)
        target_aid = jnp.where(dec, jnp.where(act.target >= 0, v.aid[tgt_in], -1), v.target_aid)

        # ---- 2. intenti -----------------------------------------------
        perm = jax.random.permutation(ks[0], N)
        prio = jnp.zeros(N, jnp.int32).at[perm].set(slots)
        ie = jnp.where(intent < 0, REST, intent)
        energy = energy - jnp.where(active, INTENT_COST[ie], 0.0)
        calm = jnp.where(active, ie == CALM, v.calm)
        energy = energy - jnp.where(active & (ie == CALM), F.calm_cost_per_tick, 0.0)
        is_ = lambda k: active & (ie == k)  # noqa: E731
        y, x, heading = v.y, v.x, v.heading
        larva = stage == LARVA
        adult_up = stage >= ADULT

        # movimento
        mv = is_(MOVE)
        comp = (heading - intent_dir % 8) % 8
        speed = jnp.where(st.water[y, x], ph["speed_water"], ph["speed_land"]) * jnp.where(larva, 0.6, 1.0)
        prog = v.move_progress + jnp.where(mv, speed, 0.0)
        step_now = mv & (prog >= 1.0)
        prog = jnp.where(step_now, prog - 1.0, prog)
        ny = jnp.clip(y + NEIGHBORS[comp, 0], 0, n - 1)
        nx = jnp.clip(x + NEIGHBORS[comp, 1], 0, n - 1)
        blocked = (ny == y) & (nx == x)
        moved = step_now & ~blocked & (s.fire[ny, nx] <= 0)
        heading = jnp.where((mv & ~step_now) | moved, comp, heading)
        y = jnp.where(moved, ny, y)
        x = jnp.where(moved, nx, x)
        energy = energy - jnp.where(moved, jnp.where(st.water[y, x], S.move_cost_water, S.move_cost_land) * ph["size"], 0.0)
        ok = jnp.where(mv, ~step_now | moved, False)

        # riposo
        energy = energy + jnp.where(is_(REST), 0.00015, 0.0)
        ok = ok | is_(REST) | is_(CALM)

        # mangiare: ranghi per cella = esecuzione sequenziale esatta
        cid = flat(y, x, n)
        eat = is_(EAT)
        r = rank_within_groups(cid, prio, eat, n * n).astype(jnp.float32)
        rate = S.eat_rate
        c0, m0, p0, a0 = s.cache_food[y, x], s.meat[y, x], s.plants[y, x], s.algae[y, x]
        crate = IC.cache_eat_rate

        def n_takers(v0, rt, thr=0.05):
            return jnp.where(v0 > thr, jnp.ceil((v0 - thr) / rt), 0.0)

        # ordine di VelWorld._do_eat: deposito, carne, piante, alghe
        n_c, n_m, n_p = n_takers(c0, crate), n_takers(m0, rate), n_takers(p0, rate)
        jm = r - n_c          # rango tra chi trova il deposito finito
        j = jm - n_m          # ... e la carne finita
        kq = j - n_p          # ... e le piante finite
        w_here = st.water[y, x]
        take_c = eat & (r < n_c)
        take_m = eat & ~take_c & (jm < n_m)
        take_p = eat & ~take_c & ~take_m & (j < n_p)
        take_a = eat & ~take_c & ~take_m & ~take_p & w_here & (a0 - kq * rate > 0.05)
        amt_c = jnp.where(take_c, jnp.minimum(crate, c0 - r * crate), 0.0)
        amt_m = jnp.where(take_m, jnp.minimum(rate, m0 - jm * rate), 0.0)
        amt_p = jnp.where(take_p, jnp.minimum(rate, p0 - j * rate), 0.0)
        amt_a = jnp.where(take_a, jnp.minimum(rate, a0 - kq * rate), 0.0)
        gained = amt_c * IC.cache_eat_efficiency + amt_m * 0.9 + amt_p * 0.45 + amt_a * 0.35
        eff = jnp.where(larva, S.larva_self_feed_factor, 1.0)
        ate = gained > 0
        energy = jnp.where(ate, jnp.minimum(S.energy_max, energy + gained * eff), energy)
        ok = ok | ate
        cache_food = s.cache_food.reshape(-1).at[cid].add(-amt_c).reshape(n, n)
        meat = s.meat.reshape(-1).at[cid].add(-amt_m).reshape(n, n)
        plants = s.plants.reshape(-1).at[cid].add(-amt_p).reshape(n, n)
        algae = s.algae.reshape(-1).at[cid].add(-amt_a).reshape(n, n)
        fresh = (st.cell[y, x] == POND) | (st.cell[y, x] == RIVER)
        parasite_load = _infect(cfg, ks[1], s.parasite, y, x, v.parasite, ph["parasite_resistance"], 1.0,
                                take_a & fresh)

        # sale
        ts = is_(TAKE_SALT)
        r = rank_within_groups(cid, prio, ts, n * n).astype(jnp.float32)
        cs0, s0 = s.cache_salt[y, x], s.salt_state[y, x]
        n_cs = n_takers(cs0, S.salt_rate, 0.02)          # deposito di sale prima (soglia 0.02)
        take_cs = jnp.where(ts & (r < n_cs), jnp.minimum(S.salt_rate, cs0 - r * S.salt_rate), 0.0)
        rs_ = r - n_cs
        take = jnp.where(ts & (r >= n_cs), jnp.clip(s0 - rs_ * S.salt_rate, 0.0, S.salt_rate), 0.0)
        got_salt = take_cs + take
        salt = jnp.where(got_salt > 0, jnp.minimum(S.salt_max, v.salt + got_salt * 0.8), v.salt)
        salt_state = s.salt_state.reshape(-1).at[cid].add(-take).reshape(n, n)
        cache_salt = s.cache_salt.reshape(-1).at[cid].add(-take_cs).reshape(n, n)
        ok = ok | (got_salt > 0)

        # semina
        sow = is_(SOW) & (st.cell[y, x] == LAND) & (st.fertility[y, x] > 0.05)
        cultivated = s.cultivated.reshape(-1).at[jnp.where(sow, cid, n * n)].set(
            E.cultivated_decay_days, mode="drop").reshape(n, n)
        ok = ok | sow

        # intenti sociali: bersaglio vivo, stesso individuo, a distanza di Chebyshev <= 1
        o = jnp.clip(target_slot, 0, N - 1)
        tvalid = ((target_slot >= 0) & v.alive[o] & (v.aid[o] == target_aid)
                  & (jnp.maximum(jnp.abs(y[o] - y), jnp.abs(x[o] - x)) <= 1))

        # accoppiamento con consenso reciproco entro MATE_WINDOW tick
        mate = is_(MATE)
        compat = tvalid & adult_up[o] & adult_up & (v.sex[o] != v.sex)
        fem = jnp.where(v.sex == 0, slots, o)
        mal = jnp.where(v.sex == 0, o, slots)
        cool = (v.mate_cooldown[fem] <= 0) & (v.mate_cooldown[mal] <= 0) & (v.pregnant_until[fem] < 0)
        strong = (energy[fem] >= 0.4) & (energy[mal] >= 0.3)
        cand = mate & compat & cool & strong
        rev_old = (v.prop_aid[o] == v.aid) & (tick - v.prop_tick[o] <= MATE_WINDOW)
        rev_now = cand[o] & (target_slot[o] == slots) & (prio[o] < prio)
        conceive = cand & (rev_old | rev_now)
        fmin = jnp.full(N + 1, BIG).at[jnp.where(conceive, fem, N)].min(prio, mode="drop")
        mmin = jnp.full(N + 1, BIG).at[jnp.where(conceive, mal, N)].min(prio, mode="drop")
        win = conceive & (fmin[fem] == prio) & (mmin[mal] == prio)
        wf = jnp.where(win, fem, N)
        wm = jnp.where(win, mal, N)
        pregnant_until = v.pregnant_until.at[wf].set(tick + S.gestation_days * tpd, mode="drop")
        partner_genome = v.partner_genome.at[wf].set(v.genome[mal], mode="drop")
        partner_aid = v.partner_aid.at[wf].set(v.aid[mal], mode="drop")
        cd = S.mating_cooldown_days * tpd
        mate_cooldown = v.mate_cooldown.at[wf].set(cd, mode="drop").at[wm].set(cd, mode="drop")
        energy = energy.at[wf].add(-0.05, mode="drop").at[wm].add(-0.03, mode="drop")
        propose = cand & ~conceive
        prop_aid = jnp.where(propose, v.aid[o], v.prop_aid)
        prop_tick = jnp.where(propose, tick, v.prop_tick)
        prop_aid = prop_aid.at[wf].set(-1, mode="drop").at[wm].set(-1, mode="drop")
        in_conception = jnp.zeros(N + 1, bool).at[wf].set(True, mode="drop").at[wm].set(True, mode="drop")[:N]
        ok = ok | cand

        # nutrire
        feed = is_(FEED) & tvalid & adult_up
        if KIN_ONLY:
            feed = feed & larva[o] & INFO.is_kin(v, slots, o)
        amt = jnp.where(feed, jnp.minimum(S.larva_feed_rate, jnp.maximum(0.0, energy - 0.25)), 0.0)
        energy = energy - amt
        recv = jnp.zeros(N, jnp.float32).at[o].add(amt * 0.9)
        energy = jnp.where(recv > 0, jnp.minimum(S.energy_max, energy + recv), energy)
        care_to_larva = jnp.where(larva[o], amt, 0.0)
        ok = ok | (amt > 0)

        # attaccare un conspecifico
        att = is_(ATTACK) & tvalid & adult_up
        dmg = jnp.where(att, S.attack_damage * ph["strength"] / jnp.maximum(ph["size"][o], 0.3), 0.0)
        hurt = jnp.zeros(N, jnp.float32).at[o].add(dmg)
        integrity = v.integrity - hurt
        energy = energy - jnp.where(att, 0.003, 0.0)
        killed = v.alive & (hurt > 0) & (integrity <= 0)
        ok = ok | att

        # caccia (VelWorld._resolve_cooperative_hunts dopo la PR #15)
        hunt = is_(HUNT) & adult_up
        h = s.herb
        H = h.alive.shape[0]
        hidx = jnp.arange(H, dtype=jnp.int32)
        # prede piccole: ogni cacciatore tenta la preda della propria cella; ne muore al più una
        hc = one_per_cell(h.y, h.x, h.alive, n)
        t_s = hc[cid]
        small_try = hunt & (t_s >= 0) & ~h.large[jnp.maximum(t_s, 0)]
        small_win = small_try & (jax.random.uniform(ks[2], (N,)) < jnp.minimum(0.9, 0.35 * ph["strength"]))
        killed_s = jnp.zeros(H, bool).at[jnp.where(small_win, t_s, H)].set(True, mode="drop")
        meat = meat.reshape(-1).at[jnp.where(killed_s, flat(h.y, h.x, n), n * n)].add(
            MEAT_SMALL, mode="drop").reshape(n, n)
        # prede grandi: gruppo sul grande più vicino (Chebyshev <= reach); a tenaglia servono celle diverse
        pincer = IC.hunt_mode == "pincer"
        reach = int(IC.hunt_reach) if pincer else 0
        lgrid = jnp.full(n * n, H, jnp.int32).at[jnp.where(h.alive & h.large, flat(h.y, h.x, n), n * n)].min(
            hidx, mode="drop")
        offs = jnp.asarray([(dy, dx) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)], jnp.int32)
        oy, ox = y[:, None] + offs[None, :, 0], x[:, None] + offs[None, :, 1]
        inb = (oy >= 0) & (oy < n) & (ox >= 0) & (ox < n)
        cand = jnp.where(inb, lgrid[flat(jnp.clip(oy, 0, n - 1), jnp.clip(ox, 0, n - 1), n)], H)
        cheb = jnp.maximum(jnp.abs(offs[:, 0]), jnp.abs(offs[:, 1]))[None, :]
        keyl = jnp.where(cand < H, cheb * H + cand, BIG)
        best = jnp.argmin(keyl, axis=1)
        t_l = jnp.where(hunt & (keyl.min(1) < BIG), cand[slots, best], H)
        n_t = jnp.zeros(H + 1, jnp.int32).at[t_l].add(1)[:H]
        s_t = jnp.zeros(H + 1, jnp.float32).at[t_l].add(ph["strength"])[:H]
        cmax = jnp.full(H + 1, -1, jnp.int32).at[t_l].max(cid)[:H]
        cmin = jnp.full(H + 1, BIG, jnp.int32).at[t_l].min(cid)[:H]
        coord = (n_t >= 2) & ((cmax != cmin) if pincer else True)
        group = n_t > 0
        large_win = coord & h.alive & (jax.random.uniform(ks[10], (H,)) < jnp.minimum(0.85, 0.12 * s_t))
        meat = meat.reshape(-1).at[jnp.where(large_win, flat(h.y, h.x, n), n * n)].add(
            MEAT_LARGE, mode="drop").reshape(n, n)
        h = h.replace(alive=h.alive & ~killed_s & ~large_win)
        success = small_win | (large_win.at[jnp.minimum(t_l, H - 1)].get() & (t_l < H))
        ok = ok | hunt

        last_intent = jnp.where(active, ie, v.last_intent)
        last_ok = jnp.where(active, ok, v.last_ok)

        # ---- 3. fisiologia ----------------------------------------------
        age = v.age + v.alive.astype(jnp.int32)
        resting = (intent < 0) | (intent == REST) | (intent == CALM)
        meta = S.basal_metabolism * ph["size"] ** 0.75 * ph["metabolism"] * jnp.where(resting, 0.7, 1.0)
        meta = meta * jnp.where(larva, 0.7, 1.0)
        energy = energy - jnp.where(active, meta, 0.0)
        salt = salt - jnp.where(active, S.salt_loss_per_tick * ph["size"], 0.0)
        amb = temp_field[y, x]
        cell = st.cell[y, x]
        insul = jnp.where((s.shelter[y, x] > 0) | (cell == CAVE), S.shelter_insulation, 0.0)
        fire_near = max3(s.fire > 0)[y, x]
        amb_eff = amb + insul * (12.0 - amb) + jnp.where(fire_near, S.fire_heat, 0.0)
        amb_eff = amb_eff - jnp.where(st.water[y, x], 4.0, 0.0)
        starve_drop = 8.0 * (1.0 - jnp.clip(energy / ENERGY_SET, 0.0, 1.0))
        target = S.core_temp_set + 0.5 * (amb_eff - 12.0) - starve_drop
        core = jnp.where(active, v.core_temp + S.thermal_inertia * (target - v.core_temp), v.core_temp)
        low = S.core_temp_lethal_low - ph["cold_tolerance"]
        cold = jnp.clip((low - core) / 6.0, 0, 3)
        hot = jnp.clip((core - S.core_temp_lethal_high) / 6.0, 0, 3)
        starving = (energy <= 0).astype(jnp.float32)
        saltless = (salt <= 0).astype(jnp.float32)
        para = parasite_load * (1.0 - ph["parasite_resistance"])
        dmg = (cold * S.cold_damage + hot * S.heat_damage + starving * S.starvation_damage
               + saltless * S.salt_damage + para * E.parasite_damage_per_tick * 8)
        regen = jnp.where((dmg == 0) & (energy > 0.3), S.integrity_regen, 0.0)
        integrity = jnp.where(active, jnp.clip(integrity - dmg + regen, -0.5, 1.0), integrity)
        energy = jnp.where(active, jnp.maximum(energy, 0.0), energy)
        salt = jnp.where(active, jnp.maximum(salt, 0.0), salt)
        parasite_load = jnp.where(active, jnp.maximum(parasite_load - E.parasite_clear_per_tick * 12, 0.0),
                                  parasite_load)
        parasite_load = _infect(cfg, ks[3], s.parasite, y, x, parasite_load, ph["parasite_resistance"], 0.1,
                                active & fresh)
        vv = v.replace(energy=energy, salt=salt, integrity=integrity, core_temp=core)
        D = discomfort(cfg, vv, ph)
        delta = v.drive_prev - D
        pleasure = jnp.where(active, jnp.maximum(0.0, delta) * SCALE_PLEASURE * ph["w_pleasure"], v.pleasure)
        pain = jnp.where(active, D + jnp.maximum(0.0, -delta) * SCALE_PLEASURE, v.pain)
        drive_prev = jnp.where(active, D, v.drive_prev)
        reward = jnp.where(active, pleasure - 0.1 * pain, 0.0)
        phys_dead = active & (integrity <= 0)
        phys_cause = jnp.select(
            [core < S.core_temp_lethal_low, core > S.core_temp_lethal_high, energy <= 0, salt <= 0,
             parasite_load > 0.2], [C_COLD, C_HEAT, C_STARV, C_SALT, C_PARA], C_INJURY)
        old = active & ~phys_dead & (age >= v.lifespan)

        # ---- 4. animali e attacchi dei predatori ------------------------
        vuln = active & (larva | (integrity < 0.5))
        herb, pred, plants, meat, attack = eco.step_animals(
            cfg, st, h, s.pred, plants, meat, s.fire, y, x, active & adult_up, vuln, active, ks[4])
        victim = attack
        vic = jnp.clip(victim, 0, N - 1)
        has_att = victim >= 0
        adults_grid = density(y, x, v.alive & adult_up, n)
        helpers = box_grid(adults_grid, 1, 0)[y, x] - (v.alive & adult_up).astype(jnp.float32)
        pred = pred.replace(hp=pred.hp - jnp.where(has_att, 0.2 * helpers[vic] * ph["strength"][vic], 0.0))
        hit = has_att & (jax.random.uniform(ks[5], victim.shape) < 0.55)
        pdmg = jnp.where(hit, S.predator_damage * jnp.where(larva[vic], 1.4, 1.0) / ph["size"][vic], 0.0)
        bitten = jnp.zeros(N, jnp.float32).at[vic].add(pdmg)
        integrity = integrity - bitten
        pred_dead = (bitten > 0) & (integrity <= 0)

        # ---- 5. fuochi, rifugi, eventi giornalieri ----------------------
        fire = jnp.maximum(s.fire - 1, 0)
        daily = tick % tpd == 0

        cs = s.replace(cache_food=cache_food, cache_salt=cache_salt)

        def _daily(args):
            pred, shelter, salt_state, cs = args
            cs = INFO.update_caches(cfg, st, cs, tick)
            pred = eco.immigrate(cfg, st, pred, ks[6], tick // tpd)
            shelter = jnp.maximum(shelter - 1.0, 0.0)
            salt_state = jnp.minimum(salt_state + 0.01 * st.salt_capacity, st.salt_capacity)
            return pred, shelter, salt_state, cs

        pred, shelter, salt_state, cs = jax.lax.cond(daily, _daily, lambda a: a, (pred, s.shelter, salt_state, cs))

        # ---- 6. processi lenti ------------------------------------------
        slow = tick % cfg.slow_update_ticks == 0
        plants, cultivated, algae, meat, parasite_grid = jax.lax.cond(
            slow,
            lambda a: eco.slow_update(cfg, st, *a, temp_field, sk.humidity, sk.light_season),
            lambda a: a, (plants, cultivated, algae, meat, s.parasite))

        # ---- 7. morti e nascite -----------------------------------------
        cause = jnp.where(killed, C_KILLED, jnp.where(phys_dead, phys_cause,
                          jnp.where(old, C_OLD, jnp.where(pred_dead, C_PRED, -1))))
        dead = v.alive & (cause >= 0)
        meat = meat.reshape(-1).at[jnp.where(dead, flat(y, x, n), n * n)].add(
            0.6 * ph["size"], mode="drop").reshape(n, n)
        by_cause = jnp.zeros(10, jnp.int32).at[jnp.where(dead, cause, 9)].add(1)[:9]
        alive = v.alive & ~dead

        # nascite (madri in ordine di slot, figli nei primi slot liberi)
        ready = alive & (pregnant_until >= 0) & (tick >= pregnant_until)
        pregnant_until = jnp.where(ready, -1, pregnant_until)
        fert = ph["fertility"]
        n_kids = 1 + (jax.random.uniform(ks[7], (N,)) < 0.35 * fert).astype(jnp.int32)
        want = (ready[:, None] & (jnp.arange(2)[None, :] < n_kids[:, None])).reshape(-1)
        mother = jnp.repeat(slots, 2)
        rank = jnp.cumsum(want) - 1
        n_free = jnp.sum(~alive)
        got = want & (rank < n_free)
        free = jnp.nonzero(~alive, size=N, fill_value=N)[0]
        child_slot = jnp.where(got, free[jnp.clip(rank, 0, N - 1)], N)
        first_ok = got.reshape(N, 2)[:, 0]
        energy = jnp.where(first_ok, jnp.maximum(0.05, energy - 0.25), energy)
        kk = jax.random.split(ks[8], 6)
        cg = _crossover(kk[0], v.genome[mother], partner_genome[mother], S.mutation_sigma, S.mutation_rate)
        cy = jnp.clip(y[mother] + jax.random.randint(kk[1], (2 * N,), -1, 2), 0, n - 1)
        cx = jnp.clip(x[mother] + jax.random.randint(kk[2], (2 * N,), -1, 2), 0, n - 1)
        wet = st.water[cy, cx]
        cy = jnp.where(wet, y[mother], cy)
        cx = jnp.where(wet, x[mother], cx)
        life = express(cg)["lifespan"] * cfg.time.ticks_per_season * jax.random.uniform(kk[3], (2 * N,), minval=0.9, maxval=1.1)
        child_heading = jax.random.randint(kk[4], (2 * N,), 0, 8)
        child_sex = jax.random.randint(kk[5], (2 * N,), 0, 2)
        n_born = jnp.sum(got)
        child_aid = s.next_id + rank

        def put(field, val):
            return field.at[child_slot].set(jnp.asarray(val, field.dtype), mode="drop")

        def fill(field, const):
            return field.at[child_slot].set(jnp.full(child_slot.shape + field.shape[1:], const, field.dtype), mode="drop")

        born = jnp.zeros(N + 1, bool).at[child_slot].set(True, mode="drop")[:N]
        gave_birth = jnp.zeros(N, jnp.int32).at[jnp.where(got, mother, N)].add(1, mode="drop")
        mate_cooldown = jnp.where(alive | born, jnp.maximum(fill(mate_cooldown, 0) - 1, 0), mate_cooldown)
        nv = VelState(
            alive=put(alive, jnp.ones_like(got)), aid=put(v.aid, child_aid), y=put(y, cy), x=put(x, cx),
            heading=put(heading, child_heading), genome=put(v.genome, cg), sex=put(v.sex, child_sex),
            age=fill(age, 0), lifespan=put(v.lifespan, life.astype(jnp.int32)), energy=fill(energy, 0.5),
            salt=fill(salt, 0.5), integrity=fill(integrity, 1.0), core_temp=fill(core, S.core_temp_set),
            parasite=fill(parasite_load, 0.0), move_progress=fill(prog, 0.0), calm=fill(calm, False),
            mate_cooldown=mate_cooldown, pregnant_until=fill(pregnant_until, -1),
            partner_genome=partner_genome, lineage=put(v.lineage, v.lineage[mother]),
            generation=put(v.generation, v.generation[mother] + 1), mother=put(v.mother, v.aid[mother]),
            father=put(v.father, partner_aid[mother]), partner_aid=fill(partner_aid, -1),
            drive_prev=fill(drive_prev, 0.0), pain=fill(pain, 0.0), pleasure=fill(pleasure, 0.0),
            intent=fill(intent, -1), intent_dir=fill(intent_dir, 0), target_slot=fill(target_slot, -1),
            target_aid=fill(target_aid, -1), prop_aid=fill(prop_aid, -1), prop_tick=fill(prop_tick, -(10 ** 6)),
            last_intent=fill(last_intent, -1), last_ok=fill(last_ok, False),
        )
        ns = State(
            vel=nv, herb=herb, pred=pred, plants=plants, cultivated=cultivated, algae=algae, meat=meat,
            parasite=parasite_grid, cache_food=cs.cache_food, cache_salt=cs.cache_salt, cache_y=cs.cache_y,
            cache_x=cs.cache_x, cache_kind=cs.cache_kind, cache_stock0=cs.cache_stock0,
            cache_expire=cs.cache_expire, cache_live=cs.cache_live, cache_key=cs.cache_key,
            cache_count=cs.cache_count, fire=fire, shelter=shelter, salt_state=salt_state, temp_field=temp_field,
            next_id=s.next_id + n_born, n_births=s.n_births + n_born, n_deaths=s.n_deaths + jnp.sum(dead),
            deaths_by_cause=s.deaths_by_cause + by_cause,
        )
        agents = AgentInfo(
            reward=reward, ate_cache=amt_c, died=dead, cause=jnp.where(dead, cause, -1), conceived=in_conception,
            gave_birth=gave_birth, care=amt, care_to_larva=care_to_larva, hunt_success=success,
            attacked=att, born=born,
        )
        info = TickInfo(
            n_alive=jnp.sum(nv.alive), births=n_born, deaths=jnp.sum(dead), deaths_by_cause=by_cause,
            n_herb=jnp.sum(herb.alive), n_pred=jnp.sum(pred.alive), plants=jnp.sum(plants),
            hunts=jnp.sum(small_try) + jnp.sum(group), hunts_ok=jnp.sum(killed_s) + jnp.sum(large_win),
            joint_hunts=jnp.sum(group), joint_ok=jnp.sum(large_win), conceptions=jnp.sum(win), attacks=jnp.sum(att),
            care=jnp.sum(amt),
        )
        return StepOut(ns, agents, info)

    return step


__all__ = ["make_step", "Actions", "AgentInfo", "TickInfo", "StepOut", "INTENTS", "I", "express", "stages",
           "discomfort", "Sky", "EGG", "LARVA", "ADULT", "ELDER"]
