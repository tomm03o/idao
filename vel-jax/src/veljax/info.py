"""Asimmetria informativa di vel-world (`WorldConfig.info`, PR #15) in forma array.

Riferimento: vel-world/docs/INFO_ASYMMETRY_ARRAYS.md e `vel.world.VelWorld`.
(a) depositi nascosti di cibo e sale, a vita breve, annusati da lontano solo da
    chi ha il gene `cache_gene` sopra soglia; tabella a K fisso, chiave dedicata;
(b) sentinelle: i predatori si vedono da lontano solo con `sentinel_gene` sopra soglia;
(c) caccia a tenaglia ai grandi erbivori (>= 2 cacciatori su celle diverse entro `hunt_reach`);
(d) cura solo alle larve parenti (`species.care_kin_only`).

Con un vel-world senza `info` (prima della PR #15) tutto è spento e la dinamica
coincide con quella precedente.
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp

from vel.genome import G

_OFF = SimpleNamespace(caches_enabled=False, sentinel_enabled=False, hunt_mode="colocated", hunt_reach=0,
                       cache_per_10k_cells=0.0, cache_lifetime_days=3.0, cache_food=6.0, cache_salt=1.5,
                       cache_salt_fraction=0.35, cache_eat_rate=0.15, cache_eat_efficiency=0.9,
                       cache_gene="range_chem", cache_gene_threshold=0.5, cache_sense_min=2.0, cache_sense_max=16.0,
                       sentinel_gene="range_light", sentinel_gene_threshold=0.5, sentinel_blind_range=2.5,
                       sentinel_min=5.0, sentinel_max=16.0)


# Mondi degli esperimenti, come override puntati su WorldConfig (vel-world >= PR #15).
#  asym: InfoConfig di default (sensi diversi per individuo: chi sente cosa dipende dal genoma);
#  sym:  stesse meccaniche, ma depositi e predatori sentiti da tutti entro 16 celle (nessuno
#        ha qualcosa da dire che l'altro non sappia già): controllo per "l'asimmetria fa parlare";
#  base: meccaniche spente (dinamica prima della PR #15).
WORLDS = {
    "asym": {},
    "sym": {"info.cache_gene_threshold": 0.0, "info.cache_sense_min": 16.0, "info.cache_sense_max": 16.0,
            "info.sentinel_gene_threshold": 0.0, "info.sentinel_min": 16.0, "info.sentinel_max": 16.0},
    "base": {"info.caches_enabled": False, "info.sentinel_enabled": False, "info.hunt_mode": "colocated",
             "info.hunt_reach": 0, "ecology.large_herbivore_flees_vel": True, "species.care_kin_only": False},
}


def world_overrides(name: str) -> dict:
    return dict(WORLDS[name])


def info_cfg(cfg):
    return getattr(cfg, "info", None) or _OFF


def care_kin_only(cfg) -> bool:
    return bool(getattr(cfg.species, "care_kin_only", False))


def large_flees_vel(cfg) -> bool:
    return bool(getattr(cfg.ecology, "large_herbivore_flees_vel", True))


def n_caches(cfg) -> int:
    I = info_cfg(cfg)
    if not I.caches_enabled:
        return 0
    n = cfg.terrain.size
    return max(1, int(round(I.cache_per_10k_cells * n * n / 1e4)))


def table_size(cfg) -> int:
    return max(1, n_caches(cfg))


def _ramp(g, thr, lo, hi, below):
    return jnp.where(g >= thr, lo + (hi - lo) * (g - thr) / max(1.0 - thr, 1e-9), below)


def cache_radius(cfg, genome):
    I = info_cfg(cfg)
    return _ramp(genome[..., G[I.cache_gene]], I.cache_gene_threshold, I.cache_sense_min, I.cache_sense_max, 0.0)


def sentinel_radius(cfg, genome, range_vibration):
    I = info_cfg(cfg)
    if not I.sentinel_enabled:
        return range_vibration
    return _ramp(genome[..., G[I.sentinel_gene]], I.sentinel_gene_threshold, I.sentinel_min, I.sentinel_max,
                 I.sentinel_blind_range)


def update_caches(cfg, st, s, tick):
    """VelWorld._update_caches: scadenza, poi rifornimento fino a K depositi attivi.
    Le nuove posizioni vengono da fold_in(chiave dedicata, contatore)."""
    I = info_cfg(cfg)
    K = n_caches(cfg)
    if K == 0:
        return s
    n = st.cell.shape[0]
    tpd = cfg.time.ticks_per_day
    exp = s.cache_live & (s.cache_expire <= tick)
    cell = jnp.where(exp, s.cache_y * n + s.cache_x, n * n)
    food = s.cache_food.reshape(-1).at[cell].set(0.0, mode="drop").reshape(n, n)
    salt = s.cache_salt.reshape(-1).at[cell].set(0.0, mode="drop").reshape(n, n)
    live = s.cache_live & ~exp
    free = ~live
    rank = jnp.cumsum(free) - 1
    ids = s.cache_count + rank

    def draw(i):
        k = jax.random.fold_in(s.cache_key, i)
        k1, k2 = jax.random.split(k)
        c = jax.random.categorical(k1, jnp.where(st.cache_cells.reshape(-1), 0.0, -jnp.inf))
        return c // n, c % n, (jax.random.uniform(k2) < I.cache_salt_fraction).astype(jnp.int32)
    ny, nx, nk = jax.vmap(draw)(ids)
    stock = jnp.where(nk == 1, I.cache_salt, I.cache_food)
    life = max(int(I.cache_lifetime_days * tpd), 1)
    put = jnp.where(free, ny * n + nx, n * n)
    food = food.reshape(-1).at[jnp.where(nk == 0, put, n * n)].add(stock, mode="drop").reshape(n, n)
    salt = salt.reshape(-1).at[jnp.where(nk == 1, put, n * n)].add(stock, mode="drop").reshape(n, n)
    return s.replace(
        cache_food=food, cache_salt=salt, cache_y=jnp.where(free, ny, s.cache_y).astype(jnp.int32),
        cache_x=jnp.where(free, nx, s.cache_x).astype(jnp.int32), cache_kind=jnp.where(free, nk, s.cache_kind),
        cache_stock0=jnp.where(free, stock, s.cache_stock0), cache_expire=jnp.where(free, tick + life, s.cache_expire),
        cache_live=jnp.ones_like(live), cache_count=s.cache_count + jnp.sum(free))


def is_kin(v, a, o):
    """Genitore, figlio o fratello (almeno un genitore in comune); i fondatori non hanno parenti."""
    ma, fa, mo, fo = v.mother[a], v.father[a], v.mother[o], v.father[o]
    aa, ao = v.aid[a], v.aid[o]
    par = (aa == mo) | (aa == fo) | (ao == ma) | (ao == fa)
    sib = ((ma >= 0) & ((ma == mo) | (ma == fo))) | ((fa >= 0) & ((fa == mo) | (fa == fo)))
    return par | sib
