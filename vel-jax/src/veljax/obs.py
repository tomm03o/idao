"""Codifica delle osservazioni in token a dimensione fissa per il nucleo JAX.

Stessi contenuti dell'ObsEncoder del nucleo v2 (velmind.core.encoding), resi
come tensori densi: un token globale, 10 token chimici, 10 token-Vel (bersagli
del puntatore), 2 token animali, 4 token ascoltati (frame + meta).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .climate import Sky
from .field import FieldState
from .percept import N_CHEM_KINDS, Percepts, bearing
from .world import INTENTS, express

N_CHEM, N_VELT, N_ANIM = 10, 10, 2
G_DIM = 7 + 2 + 6 + 6 + 8 + 1 + 4 + len(INTENTS) + 1 + 3 + 2 + 2 + 2
C_DIM = N_CHEM_KINDS + 4
V_DIM = 4 + 3 + 2 + 1 + 4
A_DIM = 2 + 4


@struct.dataclass
class Tokens:
    g: jax.Array        # (..., G_DIM)
    c: jax.Array        # (..., 10, C_DIM)
    c_mask: jax.Array
    v: jax.Array        # (..., 10, V_DIM)
    v_mask: jax.Array
    target_mask: jax.Array  # Vel a contatto (Chebyshev <= 1): bersagli validi
    a: jax.Array        # (..., 2, A_DIM)
    a_mask: jax.Array
    h_frames: jax.Array  # (..., 4, T, 32)
    h_meta: jax.Array    # (..., 4, 6)
    h_mask: jax.Array


def _dir_feats(valid, dist, dy, dx, heading, scale):
    b = bearing(dy, dx, heading if dy.ndim == heading.ndim else heading[:, None])
    return jnp.stack([valid.astype(jnp.float32), jnp.where(valid, jnp.minimum(dist, 3 * scale) / scale, 0.0),
                      jnp.where(valid & (dist > 0), jnp.sin(b), 0.0), jnp.where(valid & (dist > 0), jnp.cos(b), 0.0)], -1)


def encode(p: Percepts, fs: FieldState, sk: Sky, vel, stage) -> Tokens:
    N = p.heading.shape[0]
    h = p.heading
    ph = express(vel.genome)
    oh = lambda i, k: jax.nn.one_hot(i, k, dtype=jnp.float32)  # noqa: E731
    sky_f = jnp.broadcast_to(jnp.stack([(sk.sun_elevation + 1) / 2, sk.moon1, sk.moon2, sk.light, sk.season / 4.0,
                                        sk.day_phase]).astype(jnp.float32), (N, 6))
    cell = jnp.stack([p.cell_shelter.astype(jnp.float32), p.cell_fire.astype(jnp.float32), p.cell_ambient,
                      jnp.log1p(p.cell_plants), jnp.log1p(p.cell_meat), jnp.log1p(p.cell_salt),
                      jnp.log1p(p.cell_cache_food), jnp.log1p(p.cell_cache_salt)], -1)
    # tratti sensoriali propri (il genoma li fissa; servono per sapere chi ascoltare e cosa dire)
    senses = jnp.stack([p.cache_radius / 16.0, p.sentinel_radius / 16.0], -1)
    g = jnp.concatenate([
        p.intero, jnp.stack([jnp.log1p(p.pain), jnp.log1p(p.pleasure)], -1), sky_f, oh(p.cell_terrain, 6), cell,
        p.sex[:, None].astype(jnp.float32), oh(stage, 4), oh(vel.last_intent, len(INTENTS)),
        vel.last_ok[:, None].astype(jnp.float32),
        jnp.stack([ph["size"], ph["curiosity"], ph["social_bond"]], -1),
        jnp.stack([jnp.sin(p.north), jnp.cos(p.north)], -1),
        jnp.stack([p.herb_count / 10.0, p.pred_count / 10.0], -1), senses], -1)
    cv = p.chem_kind >= 0
    cb = bearing(p.chem_dy, p.chem_dx, h[:, None])
    cnz = cv & (p.chem_dist > 0)
    c = jnp.concatenate([oh(jnp.where(cv, p.chem_kind, 0), N_CHEM_KINDS) * cv[..., None],
                         jnp.stack([jnp.where(cv, p.chem_dist / 4.0, 0.0), jnp.where(cnz, jnp.sin(cb), 0.0),
                                    jnp.where(cnz, jnp.cos(cb), 0.0), jnp.log1p(p.chem_mag)], -1)], -1)
    vv = p.vel_valid
    vb = bearing(p.vel_dy, p.vel_dx, h[:, None])
    vnz = vv & (p.vel_dist > 0)
    v = jnp.concatenate([oh(p.vel_stage, 4),
                         jnp.stack([(p.vel_sex == p.sex[:, None]).astype(jnp.float32),
                                    p.vel_same_lineage.astype(jnp.float32), p.vel_kin.astype(jnp.float32)], -1),
                         jnp.stack([p.vel_integrity, p.vel_size], -1),
                         (p.vel_dist <= 1.5)[..., None].astype(jnp.float32),
                         jnp.stack([vv.astype(jnp.float32), jnp.where(vv, p.vel_dist / 12.0, 0.0),
                                    jnp.where(vnz, jnp.sin(vb), 0.0), jnp.where(vnz, jnp.cos(vb), 0.0)], -1)], -1)
    v = v * vv[..., None]
    a = jnp.stack([
        jnp.concatenate([jnp.array([1.0, 0.0])[None].repeat(N, 0),
                         _dir_feats(p.pred_valid, p.pred_dist, p.pred_dy, p.pred_dx, h, 12.0)], -1),
        jnp.concatenate([jnp.array([0.0, 1.0])[None].repeat(N, 0),
                         _dir_feats(p.herb_large_valid, p.herb_large_dist, p.herb_large_dy, p.herb_large_dx, h, 12.0)],
                        -1)], 1)
    a_mask = jnp.stack([p.pred_valid, p.herb_large_valid], 1)
    return Tokens(g=g, c=c, c_mask=cv, v=v, v_mask=vv, target_mask=vv & (p.vel_dist <= 1.5), a=a, a_mask=a_mask,
                  h_frames=fs.h_frames, h_meta=fs.h_meta, h_mask=fs.h_mask)


def zero_heard(t: Tokens) -> Tokens:
    return t.replace(h_frames=jnp.zeros_like(t.h_frames), h_meta=jnp.zeros_like(t.h_meta),
                     h_mask=jnp.zeros_like(t.h_mask))
