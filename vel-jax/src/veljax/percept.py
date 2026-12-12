"""Percezione dei Vel in JAX, con le stesse regole di `VelWorld._observe_one`.

Chimica: finestra quadrata di raggio round(range_chem); candidati piante > 0.3,
carne > 0.2, sale > 0.3, la cella d'acqua più vicina, sostanze base > 0.5;
ordinati per distanza - 0.2·intensità, al più 3 per tipo e 10 in tutto.

Vibrazione: Vel (non uova, non sé), erbivori e predatori entro range_vibration
(euclideo), ordinati per distanza con precedenza a parità Vel < erbivori <
predatori, al più 10. Per gli animali si lavora per cella con molteplicità
(griglie di conteggio in finestra), per i Vel coppia per coppia (servono gli
attributi). L'inclusione nei primi 10 è calcolata esattamente per classi di
distanza: le distanze tra celle intere sono un insieme finito e piccolo.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from vel.config import WorldConfig
from vel.world import ENERGY_SET, SALT_SET

from .spatial import COMPASS, density, max3, wrap_angle
from .asym import AsymConfig
from .world import ADULT, CALM, EGG, REST, express, stages

R_VIB = 12                       # massimo di range_vibration
R_CHEM = 3                       # massimo di round(range_chem)
K_CHEM = 10
K_VIB = 10

# --- finestra di vibrazione: celle entro distanza 12, classi di distanza -------
_off = np.array([(dy, dx) for dy in range(-R_VIB, R_VIB + 1) for dx in range(-R_VIB, R_VIB + 1)
                 if dy * dy + dx * dx <= R_VIB * R_VIB], np.int32)
_d2 = (_off ** 2).sum(1)
_d2_values = np.unique(_d2)
VIB_OFF = jnp.asarray(_off)
VIB_DIST = jnp.asarray(np.sqrt(_d2).astype(np.float32))
VIB_BIN = jnp.asarray(np.searchsorted(_d2_values, _d2).astype(np.int32))
BIN_DIST = jnp.asarray(np.sqrt(_d2_values).astype(np.float32))
N_BINS = len(_d2_values)
_lut = np.full((2 * R_VIB + 1, 2 * R_VIB + 1), N_BINS, np.int32)
for (dy, dx), b in zip(_off, np.searchsorted(_d2_values, _d2)):
    _lut[dy + R_VIB, dx + R_VIB] = b
BIN_LUT = jnp.asarray(_lut)

# --- finestra chimica 7x7 -------------------------------------------------
_coff = np.array([(dy, dx) for dy in range(-R_CHEM, R_CHEM + 1) for dx in range(-R_CHEM, R_CHEM + 1)], np.int32)
CHEM_OFF = jnp.asarray(_coff)
CHEM_DIST = jnp.asarray(np.hypot(_coff[:, 0], _coff[:, 1]).astype(np.float32))
# tipi chimici nell'ordine di inserimento del mondo numpy
CHEM_KINDS = ("resource/plant", "resource/meat", "resource/salt", "terrain/water") + tuple(
    f"substance/s{k}" for k in range(8)) + ("resource/bloom",)   # bloom: solo con asym.py
K_BLOOM = 12
N_CHEM_KINDS = len(CHEM_KINDS)
K_PLANT, K_MEAT, K_SALT, K_WATER = range(4)


@struct.dataclass
class Percepts:
    intero: jax.Array        # (N, 7): energy, salt, integrity, temp, age, repro, infection
    pain: jax.Array
    pleasure: jax.Array
    cell_terrain: jax.Array  # int32 tipo di cella
    cell_shelter: jax.Array
    cell_fire: jax.Array
    cell_ambient: jax.Array
    cell_plants: jax.Array   # arrotondati a 2 decimali come nel mondo numpy
    cell_meat: jax.Array
    cell_salt: jax.Array
    # lista chimica (N, 10)
    chem_kind: jax.Array     # int32 in CHEM_KINDS, -1 se vuoto
    chem_dist: jax.Array
    chem_dy: jax.Array
    chem_dx: jax.Array
    chem_mag: jax.Array
    # Vel percepiti (N, 10), ordinati per distanza
    vel_valid: jax.Array
    vel_slot: jax.Array
    vel_dist: jax.Array
    vel_dy: jax.Array
    vel_dx: jax.Array
    vel_stage: jax.Array
    vel_sex: jax.Array
    vel_same_lineage: jax.Array
    vel_integrity: jax.Array
    vel_size: jax.Array
    # animali inclusi nei primi 10
    herb_count: jax.Array    # (N,) erbivori percepiti
    pred_count: jax.Array    # (N,) predatori percepiti
    pred_valid: jax.Array    # predatore percepito più vicino con distanza > 0
    pred_dist: jax.Array
    pred_dy: jax.Array
    pred_dx: jax.Array
    herb_large_valid: jax.Array  # grande erbivoro percepito più vicino
    herb_large_dist: jax.Array
    herb_large_dy: jax.Array
    herb_large_dx: jax.Array
    bloom_valid: jax.Array   # controllo simmetrico: fioritura più vicina entro bloom_sense
    bloom_dist: jax.Array
    bloom_dy: jax.Array
    bloom_dx: jax.Array
    north: jax.Array         # rilevamento del nord magnetico rispetto alla marcia
    heading: jax.Array
    sex: jax.Array
    lineage: jax.Array


def bearing(dy, dx, heading):
    return wrap_angle(jnp.arctan2(-dy.astype(jnp.float32), dx.astype(jnp.float32)) - COMPASS[heading])


def _chem(cfg: WorldConfig, st, s, ph, y, x):
    n = st.cell.shape[0]
    rc = jnp.round(ph["range_chem"]).astype(jnp.int32)
    yy = y[:, None] + CHEM_OFF[None, :, 0]
    xx = x[:, None] + CHEM_OFF[None, :, 1]
    inb = (yy >= 0) & (yy < n) & (xx >= 0) & (xx < n)
    inwin = inb & (jnp.abs(CHEM_OFF[None, :, 0]) <= rc[:, None]) & (jnp.abs(CHEM_OFF[None, :, 1]) <= rc[:, None])
    yc, xc = jnp.clip(yy, 0, n - 1), jnp.clip(xx, 0, n - 1)
    dist = jnp.broadcast_to(CHEM_DIST, yy.shape)
    pl, mt, sl = s.plants[yc, xc], s.meat[yc, xc], s.salt_state[yc, xc]
    wat = st.water[yc, xc] & inwin
    # acqua: solo la cella più vicina (prima in ordine di riga a parità)
    d2 = (CHEM_OFF[:, 0] ** 2 + CHEM_OFF[:, 1] ** 2)[None, :]
    wi = jnp.argmin(jnp.where(wat, d2, 10 ** 9), axis=1)
    wmask = jnp.zeros_like(wat).at[jnp.arange(wat.shape[0]), wi].set(True) & wat
    subs = st.substances[:, yc, xc]  # (8, N, 49)
    bl = s.bloom[yc, xc]
    mags = jnp.concatenate([pl[None], mt[None], sl[None], jnp.ones_like(pl)[None], subs, bl[None]], axis=0)
    masks = jnp.concatenate([(pl > 0.3)[None], (mt > 0.2)[None], (sl > 0.3)[None], wmask[None], subs > 0.5,
                             (bl > 0.2)[None]], axis=0) & inwin[None]  # (13, N, 49)
    key = jnp.where(masks, dist[None] - 0.2 * mags, jnp.inf)
    # al più 3 per tipo
    neg, idx = jax.lax.top_k(-key, 3)                      # (12, N, 3)
    kind = jnp.broadcast_to(jnp.arange(N_CHEM_KINDS)[:, None, None], idx.shape)
    flat_key = jnp.transpose(-neg, (1, 0, 2)).reshape(key.shape[1], -1)       # (N, 36)
    flat_idx = jnp.transpose(idx, (1, 0, 2)).reshape(key.shape[1], -1)
    flat_kind = jnp.transpose(kind, (1, 0, 2)).reshape(key.shape[1], -1)
    flat_mag = jnp.take_along_axis(jnp.transpose(mags, (1, 0, 2)).reshape(key.shape[1], -1),
                                   flat_kind * 49 + flat_idx, axis=1)
    # al più 10 in tutto
    neg10, sel = jax.lax.top_k(-flat_key, K_CHEM)
    valid = jnp.isfinite(neg10)
    ck = jnp.where(valid, jnp.take_along_axis(flat_kind, sel, 1), -1)
    ci = jnp.take_along_axis(flat_idx, sel, 1)
    return (ck, jnp.where(valid, CHEM_DIST[ci], jnp.inf), CHEM_OFF[ci, 0], CHEM_OFF[ci, 1],
            jnp.where(valid, jnp.take_along_axis(flat_mag, sel, 1), 0.0))


def perceive(cfg: WorldConfig, st, s, asym: AsymConfig | None = None) -> Percepts:
    AC = asym or AsymConfig()
    v = s.vel
    S = cfg.species
    n = st.cell.shape[0]
    N = v.alive.shape[0]
    ph = express(v.genome)
    stage = stages(cfg, v)
    y, x = v.y, v.x
    obs_mask = v.alive & (stage != EGG)

    # interocezione
    repro = jnp.where(stage < ADULT, 0.0, jnp.where(v.pregnant_until >= 0, 1.0,
                                                    jnp.where(v.mate_cooldown <= 0, 0.5, 0.25)))
    intero = jnp.stack([
        jnp.clip(v.energy / (2 * ENERGY_SET), 0, 1), jnp.clip(v.salt / (2 * SALT_SET), 0, 1),
        jnp.clip(v.integrity, 0, 1), jnp.clip(0.5 + (v.core_temp - S.core_temp_set) / 24.0, 0, 1),
        jnp.clip(v.age / jnp.maximum(v.lifespan, 1), 0, 1), repro, jnp.clip(v.parasite, 0, 1)], axis=1)

    ck, cd, cdy, cdx, cm = _chem(cfg, st, s, ph, y, x)

    # --- vibrazione: Vel coppia per coppia ------------------------------
    rv = ph["range_vibration"]
    if AC.busy_vib_mult != 1.0:
        still = (v.intent < 0) | (v.intent == REST) | (v.intent == CALM)
        rv = rv * jnp.where(still, 1.0, AC.busy_vib_mult)
    dy = y[None, :] - y[:, None]
    dx = x[None, :] - x[:, None]
    d2 = (dy * dy + dx * dx).astype(jnp.float32)
    vis = (obs_mask[None, :] & ~jnp.eye(N, dtype=bool) & (jnp.abs(dy) <= R_VIB) & (jnp.abs(dx) <= R_VIB)
           & (jnp.sqrt(d2) <= rv[:, None]))
    vbin = jnp.where(vis, BIN_LUT[jnp.clip(dy + R_VIB, 0, 2 * R_VIB), jnp.clip(dx + R_VIB, 0, 2 * R_VIB)], N_BINS)
    vel_bin = jnp.zeros((N, N_BINS + 1), jnp.float32).at[jnp.arange(N)[:, None], vbin].add(1.0)[:, :N_BINS]

    # --- vibrazione: animali per cella in finestra ------------------------
    hd = density(s.herb.y, s.herb.x, s.herb.alive, n)
    hl = density(s.herb.y, s.herb.x, s.herb.alive & s.herb.large, n)
    pdn = density(s.pred.y, s.pred.x, s.pred.alive, n)
    wy = y[:, None] + VIB_OFF[None, :, 0]
    wx = x[:, None] + VIB_OFF[None, :, 1]
    inb = (wy >= 0) & (wy < n) & (wx >= 0) & (wx < n) & (VIB_DIST[None, :] <= rv[:, None])
    wyc, wxc = jnp.clip(wy, 0, n - 1), jnp.clip(wx, 0, n - 1)
    hcnt = jnp.where(inb, hd[wyc, wxc], 0.0)
    lcnt = jnp.where(inb, hl[wyc, wxc], 0.0)
    pcnt = jnp.where(inb, pdn[wyc, wxc], 0.0)
    onehot = jax.nn.one_hot(VIB_BIN, N_BINS, dtype=jnp.float32)  # (C, B)
    herb_bin = hcnt @ onehot
    pred_bin = pcnt @ onehot
    tot = vel_bin + herb_bin + pred_bin
    before = jnp.cumsum(tot, axis=1) - tot                       # esclusivo
    herb_incl = jnp.clip(K_VIB - before - vel_bin, 0, herb_bin)
    pred_incl = jnp.clip(K_VIB - before - vel_bin - herb_bin, 0, pred_bin)

    # primi 10 Vel per (classe di distanza, slot)
    key = jnp.where(vis, vbin * N + jnp.arange(N)[None, :], 2 ** 30)
    negk, vsel = jax.lax.top_k(-key, K_VIB)
    kv = -negk < 2 ** 30
    kb = jnp.where(kv, vbin[jnp.arange(N)[:, None], vsel], N_BINS)
    pos = jnp.arange(K_VIB)[None, :]
    newbin = jnp.concatenate([jnp.ones((N, 1), bool), kb[:, 1:] != kb[:, :-1]], axis=1)
    start = jax.lax.cummax(jnp.where(newbin, pos, 0), axis=1)
    rank_in_bin = pos - start
    before_k = jnp.take_along_axis(jnp.pad(before, ((0, 0), (0, 1)), constant_values=1e9), kb, axis=1)
    vel_valid = kv & (before_k + rank_in_bin < K_VIB)
    o = vsel
    vdy = jnp.take_along_axis(dy, o, 1)
    vdx = jnp.take_along_axis(dx, o, 1)

    # predatore incluso più vicino con distanza > 0 (rilevamento definito)
    nz = BIN_DIST > 0
    pmask = (pred_incl > 0) & nz[None, :]
    pb = jnp.argmax(pmask, axis=1)
    pvalid = pmask.any(axis=1)
    cellsel = (VIB_BIN[None, :] == pb[:, None]) & (pcnt > 0)
    pc = jnp.argmax(cellsel, axis=1)
    # grande erbivoro più vicino entro le classi in cui gli erbivori sono inclusi
    lmask = (herb_incl > 0)[:, VIB_BIN] & (lcnt > 0)
    lmask_d = jnp.where(lmask, VIB_DIST[None, :], jnp.inf)
    lc = jnp.argmin(lmask_d, axis=1)

    if AC.bloom_sense > 0:
        Rb = AC.bloom_sense
        ob = jnp.asarray([(a, b) for a in range(-Rb, Rb + 1) for b in range(-Rb, Rb + 1)], jnp.int32)
        by, bx = y[:, None] + ob[None, :, 0], x[:, None] + ob[None, :, 1]
        okb = (by >= 0) & (by < n) & (bx >= 0) & (bx < n)
        bd = jnp.sqrt((ob ** 2).sum(1).astype(jnp.float32))
        has_b = okb & (s.bloom[jnp.clip(by, 0, n - 1), jnp.clip(bx, 0, n - 1)] > 0.2) & (bd[None, :] <= Rb)
        dd = jnp.where(has_b, bd[None, :], jnp.inf)
        bi = jnp.argmin(dd, axis=1)
        b_valid, b_dist, b_dy, b_dx = has_b.any(1), dd.min(1), ob[bi, 0], ob[bi, 1]
    else:
        b_valid = jnp.zeros(N, bool)
        b_dist = jnp.full(N, jnp.inf)
        b_dy = b_dx = jnp.zeros(N, jnp.int32)
    fire_near = max3(s.fire > 0)[y, x]
    amb = s.temp_field[y, x]
    r2 = lambda a: jnp.round(a * 100.0) / 100.0  # noqa: E731
    return Percepts(
        intero=intero, pain=v.pain, pleasure=v.pleasure, cell_terrain=st.cell[y, x],
        cell_shelter=s.shelter[y, x] > 0, cell_fire=fire_near,
        cell_ambient=jnp.clip(0.5 + (amb - 12.0) / 40.0, 0, 1),
        cell_plants=r2(s.plants[y, x]), cell_meat=r2(s.meat[y, x]), cell_salt=r2(s.salt_state[y, x]),
        chem_kind=ck, chem_dist=cd, chem_dy=cdy, chem_dx=cdx, chem_mag=cm,
        vel_valid=vel_valid, vel_slot=jnp.where(vel_valid, o, -1),
        vel_dist=jnp.where(vel_valid, jnp.sqrt((vdy * vdy + vdx * vdx).astype(jnp.float32)), jnp.inf),
        vel_dy=vdy, vel_dx=vdx, vel_stage=stage[o], vel_sex=v.sex[o],
        vel_same_lineage=v.lineage[o] == v.lineage[:, None], vel_integrity=v.integrity[o],
        vel_size=ph["size"][o],
        herb_count=herb_incl.sum(1), pred_count=pred_incl.sum(1),
        pred_valid=pvalid, pred_dist=jnp.where(pvalid, BIN_DIST[pb], jnp.inf),
        pred_dy=VIB_OFF[pc, 0], pred_dx=VIB_OFF[pc, 1],
        herb_large_valid=jnp.isfinite(lmask_d.min(1)), herb_large_dist=lmask_d.min(1),
        herb_large_dy=VIB_OFF[lc, 0], herb_large_dx=VIB_OFF[lc, 1],
        bloom_valid=b_valid, bloom_dist=b_dist, bloom_dy=b_dy, bloom_dx=b_dx,
        north=wrap_angle(jnp.pi / 2 + st.magnetic_angle[y, x] - COMPASS[v.heading]),
        heading=v.heading, sex=v.sex, lineage=v.lineage,
    )
