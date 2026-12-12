"""Percezione dei Vel in JAX, con le stesse regole di `VelWorld._observe_one`.

Chimica: finestra quadrata di raggio round(range_chem); candidati piante > 0.3,
carne > 0.2, sale > 0.3, la cella d'acqua più vicina, sostanze base > 0.5;
ordinati per distanza - 0.2·intensità, al più 3 per tipo e 10 in tutto.

Depositi nascosti (PR #15, `info.py`): candidati chimici in più, tipi
resource/cache_food e resource/cache_salt, sentiti entro `cache_radius` (gene
range_chem) o sulla cella stessa, con magnitudine stock/stock0; seguono lo stesso
ordinamento e gli stessi limiti (3 per tipo, 10 in tutto).

Vibrazione: Vel (non uova, non sé) ed erbivori entro range_vibration, predatori
entro il raggio di sentinella (gene range_light; con le sentinelle spente è
range_vibration), distanze euclidee, ordinati per distanza con precedenza a parità Vel < erbivori <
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
from . import info as INFO
from .world import ADULT, EGG, express, stages

R_VIB = 16                       # massimo tra range_vibration (12) e il raggio di sentinella (16)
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
CHEM_KINDS = ("resource/plant", "resource/meat", "resource/salt", "resource/cache_food", "resource/cache_salt",
              "terrain/water") + tuple(f"substance/s{k}" for k in range(8))
N_CHEM_KINDS = len(CHEM_KINDS)
K_PLANT, K_MEAT, K_SALT, K_CACHE_FOOD, K_CACHE_SALT, K_WATER = range(6)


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
    cell_cache_food: jax.Array
    cell_cache_salt: jax.Array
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
    vel_kin: jax.Array       # genitore, figlio o fratello (attrs.kin)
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
    cache_radius: jax.Array  # raggi sensoriali per individuo (verità del mondo, per le analisi)
    sentinel_radius: jax.Array
    north: jax.Array         # rilevamento del nord magnetico rispetto alla marcia
    heading: jax.Array
    sex: jax.Array
    lineage: jax.Array


def bearing(dy, dx, heading):
    return wrap_angle(jnp.arctan2(-dy.astype(jnp.float32), dx.astype(jnp.float32)) - COMPASS[heading])


def _top3(key, *vals):
    """Primi 3 per chiave crescente lungo l'ultimo asse (riempiti con inf se mancano)."""
    k = min(3, key.shape[-1])
    neg, idx = jax.lax.top_k(-key, k)
    out = [-neg] + [jnp.take_along_axis(v, idx, -1) for v in vals]
    if k < 3:
        pad = [(0, 0)] * (key.ndim - 1) + [(0, 3 - k)]
        out = [jnp.pad(o, pad, constant_values=(jnp.inf if i == 0 else 0)) for i, o in enumerate(out)]
    return out


def _chem(cfg: WorldConfig, st, s, ph, y, x, crad):
    n = st.cell.shape[0]
    N = y.shape[0]
    rc = jnp.round(ph["range_chem"]).astype(jnp.int32)
    yy = y[:, None] + CHEM_OFF[None, :, 0]
    xx = x[:, None] + CHEM_OFF[None, :, 1]
    inb = (yy >= 0) & (yy < n) & (xx >= 0) & (xx < n)
    inwin = inb & (jnp.abs(CHEM_OFF[None, :, 0]) <= rc[:, None]) & (jnp.abs(CHEM_OFF[None, :, 1]) <= rc[:, None])
    yc, xc = jnp.clip(yy, 0, n - 1), jnp.clip(xx, 0, n - 1)
    pl, mt, sl = s.plants[yc, xc], s.meat[yc, xc], s.salt_state[yc, xc]
    wat = st.water[yc, xc] & inwin
    # acqua: solo la cella più vicina (prima in ordine di riga a parità)
    d2 = (CHEM_OFF[:, 0] ** 2 + CHEM_OFF[:, 1] ** 2)[None, :]
    wi = jnp.argmin(jnp.where(wat, d2, 10 ** 9), axis=1)
    wmask = jnp.zeros_like(wat).at[jnp.arange(N), wi].set(True) & wat
    subs = st.substances[:, yc, xc]  # (8, N, 49)
    # tipi della finestra, nell'ordine di CHEM_KINDS senza i depositi
    mags = jnp.concatenate([pl[None], mt[None], sl[None], jnp.ones_like(pl)[None], subs], axis=0)
    masks = jnp.concatenate([(pl > 0.3)[None], (mt > 0.2)[None], (sl > 0.3)[None], wmask[None], subs > 0.5],
                            axis=0) & inwin[None]                              # (12, N, 49)
    dist_w = jnp.broadcast_to(CHEM_DIST, mags.shape)
    dy_w = jnp.broadcast_to(CHEM_OFF[:, 0], mags.shape)
    dx_w = jnp.broadcast_to(CHEM_OFF[:, 1], mags.shape)
    kw, mw, dw, yw, xw = _top3(jnp.where(masks, dist_w - 0.2 * mags, jnp.inf), mags, dist_w, dy_w, dx_w)
    # depositi nascosti: tabella a K righe
    if INFO.n_caches(cfg) > 0:
        cdy = s.cache_y[None, :] - y[:, None]
        cdx = s.cache_x[None, :] - x[:, None]
        cd = jnp.sqrt((cdy * cdy + cdx * cdx).astype(jnp.float32))
        stock = jnp.where(s.cache_kind == 1, s.cache_salt[s.cache_y, s.cache_x], s.cache_food[s.cache_y, s.cache_x])
        ok = s.cache_live[None, :] & (stock > 0.05)[None, :] & ((cd <= crad[:, None]) | (cd == 0))
        cmag = jnp.broadcast_to((stock / jnp.maximum(s.cache_stock0, 1e-9))[None, :], cd.shape)
        per = [_top3(jnp.where(ok & (s.cache_kind == kk)[None, :], cd - 0.2 * cmag, jnp.inf), cmag, cd, cdy, cdx)
               for kk in (0, 1)]
        kc, mc, dc, yc_, xc_ = (jnp.stack([per[0][i], per[1][i]], 0) for i in range(5))
    else:
        kc = jnp.full((2, N, 3), jnp.inf)
        mc = dc = jnp.zeros((2, N, 3))
        yc_ = xc_ = jnp.zeros((2, N, 3), jnp.int32)
    cat = lambda w, c: jnp.concatenate([w[:3], c.astype(w.dtype), w[3:]], 0)  # noqa: E731
    keys, mag, dist, dy, dx = cat(kw, kc), cat(mw, mc), cat(dw, dc), cat(yw, yc_), cat(xw, xc_)  # (14, N, 3)
    kind = jnp.broadcast_to(jnp.arange(N_CHEM_KINDS)[:, None, None], keys.shape)
    flat = lambda a: jnp.transpose(a, (1, 0, 2)).reshape(N, -1)  # noqa: E731
    # al più 10 in tutto
    neg10, sel = jax.lax.top_k(-flat(keys), K_CHEM)
    valid = jnp.isfinite(neg10)
    g = lambda a: jnp.take_along_axis(flat(a), sel, 1)  # noqa: E731
    return (jnp.where(valid, g(kind), -1), jnp.where(valid, g(dist), jnp.inf), jnp.where(valid, g(dy), 0),
            jnp.where(valid, g(dx), 0), jnp.where(valid, g(mag), 0.0))


def perceive(cfg: WorldConfig, st, s) -> Percepts:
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

    crad = INFO.cache_radius(cfg, v.genome)
    ck, cd, cdy, cdx, cm = _chem(cfg, st, s, ph, y, x, crad)

    # --- vibrazione: Vel coppia per coppia ------------------------------
    rv = ph["range_vibration"]
    srad = INFO.sentinel_radius(cfg, v.genome, rv)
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
    inb = (wy >= 0) & (wy < n) & (wx >= 0) & (wx < n)
    inh = inb & (VIB_DIST[None, :] <= rv[:, None])
    inp = inb & (VIB_DIST[None, :] <= srad[:, None])
    wyc, wxc = jnp.clip(wy, 0, n - 1), jnp.clip(wx, 0, n - 1)
    hcnt = jnp.where(inh, hd[wyc, wxc], 0.0)
    lcnt = jnp.where(inh, hl[wyc, wxc], 0.0)
    pcnt = jnp.where(inp, pdn[wyc, wxc], 0.0)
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

    fire_near = max3(s.fire > 0)[y, x]
    amb = s.temp_field[y, x]
    r2 = lambda a: jnp.round(a * 100.0) / 100.0  # noqa: E731
    return Percepts(
        intero=intero, pain=v.pain, pleasure=v.pleasure, cell_terrain=st.cell[y, x],
        cell_shelter=s.shelter[y, x] > 0, cell_fire=fire_near,
        cell_ambient=jnp.clip(0.5 + (amb - 12.0) / 40.0, 0, 1),
        cell_plants=r2(s.plants[y, x]), cell_meat=r2(s.meat[y, x]), cell_salt=r2(s.salt_state[y, x]),
        cell_cache_food=r2(s.cache_food[y, x]), cell_cache_salt=r2(s.cache_salt[y, x]),
        chem_kind=ck, chem_dist=cd, chem_dy=cdy, chem_dx=cdx, chem_mag=cm,
        vel_valid=vel_valid, vel_slot=jnp.where(vel_valid, o, -1),
        vel_dist=jnp.where(vel_valid, jnp.sqrt((vdy * vdy + vdx * vdx).astype(jnp.float32)), jnp.inf),
        vel_dy=vdy, vel_dx=vdx, vel_stage=stage[o], vel_sex=v.sex[o],
        vel_same_lineage=v.lineage[o] == v.lineage[:, None],
        vel_kin=vel_valid & INFO.is_kin(v, jnp.arange(N)[:, None], o), vel_integrity=v.integrity[o],
        vel_size=ph["size"][o],
        herb_count=herb_incl.sum(1), pred_count=pred_incl.sum(1),
        pred_valid=pvalid, pred_dist=jnp.where(pvalid, BIN_DIST[pb], jnp.inf),
        pred_dy=VIB_OFF[pc, 0], pred_dx=VIB_OFF[pc, 1],
        herb_large_valid=jnp.isfinite(lmask_d.min(1)), herb_large_dist=lmask_d.min(1),
        herb_large_dy=VIB_OFF[lc, 0], herb_large_dx=VIB_OFF[lc, 1],
        cache_radius=crad, sentinel_radius=srad,
        north=wrap_angle(jnp.pi / 2 + st.magnetic_angle[y, x] - COMPASS[v.heading]),
        heading=v.heading, sex=v.sex, lineage=v.lineage,
    )
