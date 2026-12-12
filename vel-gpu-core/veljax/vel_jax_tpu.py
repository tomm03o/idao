"""vel_jax_tpu.py: Pure JAX (XLA + lax.scan + jax.pmap) Vel World + System-1 Core + PPO
engineered to saturate ALL 8 chips of a Kaggle TPU v5e-8 (128 GB HBM)!

Zero Python loops inside the simulation/training step:
- `jax.vmap` across W worlds per TPU chip (e.g., W=32 worlds/chip -> 256 worlds across 8 chips!)
- `jax.lax.scan` compiles an entire multi-day rollout (world physics + physical 8x4 field
  + private cognitive map + CoreNet attention/GRU + SMDP + Hamilton kin fitness + drives)
  into ONE fused XLA computation running 100% in TPU HBM!
- `jax.pmap` + `jax.lax.pmean` synchronizes PPO gradients across all 8 TPU v5e chips for
  phylogenetic species prior pretraining (~10^7+ decisions in minutes!), AND runs completely
  independent per-world parameters (`jax.vmap` over params!) for statistically independent
  20-32 paired-seed ablations testing all 5 pre-registered claims from MENTE_V2_RISULTATI.md!

Preserves every scientific mechanism from vel-world + velmind.core:
- 64 ticks/day, seasonal & diurnal climate, terrain (land/sea/river/pond/rock/cave), salt, plants, meat
- 32-gene genome, crossover + sparse mutation, exact homeostatic discomfort (w * d^1.5)
- All key actions including 12-tick mutual-consent mating, larva-only care tracking,
  conspecific attack (violence death attribution), cooperative large-herbivore hunting (>=2 Vel),
  predators with group defense, foraging, salt, rest, move
- Exact t+1 physical 8x4 field propagation with distance & band attenuation + causal controls
  ("none", "silent", "scrambled")
- Absorbing death value = -death_pain / (1 - gamma) = -100.0
- Innate drives (conceive=+10, birth=+10, larva-only care=5/energy)
- Hamilton inclusive fitness (kin_weight=0.5 per-tick mean other kin + kin death penalty)
- Recurrent PPO + GAE + Eccles positive signalling & listening biases + exact counterfactual CIC
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.stats import wilcoxon

import jax
import jax.numpy as jnp
from jax import lax, random


# ==============================================================================
# Constants (matching vel-world & velmind.core)
# ==============================================================================
TICKS_PER_DAY = 64
DAYS_PER_SEASON = 30
SEASONS_PER_YEAR = 4
TICKS_PER_YEAR = TICKS_PER_DAY * DAYS_PER_SEASON * SEASONS_PER_YEAR
ACT_EVERY = 4

ENERGY_SET = 0.65
SALT_SET = 0.55
SCALE_PLEASURE = 25.0
MATE_WINDOW = 12

# Intents (12 core intents covering all ecological, reproductive, social & combat dynamics)
I_MOVE = 0
I_REST = 1
I_EAT = 2
I_SALT = 3
I_SOW = 4
I_SHELTER = 5
I_FIRE = 6
I_MATE = 7
I_FEED = 8
I_ATTACK = 9
I_HUNT = 10
I_CALM = 11
N_INTENTS = 12

# Stages
EGG = 0
LARVA = 1
ADULT = 2
ELDER = 3

# Death causes
C_STARV = 0
C_SALT = 1
C_COLD = 2
C_PRED = 3
C_VIOL = 4
C_AGE = 5
C_OTHER = 6
N_CAUSES = 7

# Field
N_BANDS = 8
N_COMP = 4
FRAME_DIM = N_BANDS * N_COMP  # 32
SAY_FRAMES = 2
SPEECH_DIM = SAY_FRAMES * FRAME_DIM  # 64

# 8-neighbor offsets
NB_DY = jnp.array([0, -1, -1, -1, 0, 1, 1, 1], dtype=jnp.int32)
NB_DX = jnp.array([1, 1, 0, -1, -1, -1, 0, 1], dtype=jnp.int32)
COMPASS_ANG = jnp.arange(8, dtype=jnp.float32) * (math.pi / 4.0)

# Dimensions
GRID = 96
C_MAX = 48
N_INIT = 24
N_LINEAGES = 4
H_HERB = 128
P_PRED = 16
D_OBS = 56
D_HIDDEN = 128
D_MODEL = 64


# ==============================================================================
# World State PyTree (pure JAX arrays for a SINGLE world -> vmapped across W!)
# ==============================================================================
class WorldState(NamedTuple):
    tick: jnp.ndarray                 # () int32
    # Static terrain [GRID, GRID]
    elev: jnp.ndarray                 # float32
    water_mask: jnp.ndarray           # bool
    cave_mask: jnp.ndarray            # bool
    fertility: jnp.ndarray            # float32
    salt_cap: jnp.ndarray             # float32
    # Dynamic grids [GRID, GRID]
    plants: jnp.ndarray               # float32
    cultivated: jnp.ndarray           # float32
    meat: jnp.ndarray                 # float32
    salt_grid: jnp.ndarray            # float32
    shelter: jnp.ndarray              # float32
    fire: jnp.ndarray                 # int32
    # Agents [C_MAX]
    alive: jnp.ndarray                # bool
    y: jnp.ndarray                    # int32
    x: jnp.ndarray                    # int32
    heading: jnp.ndarray              # int32
    move_prog: jnp.ndarray            # float32
    energy: jnp.ndarray               # float32
    salt: jnp.ndarray                 # float32
    integrity: jnp.ndarray            # float32
    core_temp: jnp.ndarray            # float32
    age: jnp.ndarray                  # int32
    lifespan: jnp.ndarray             # int32
    sex: jnp.ndarray                  # int32 (0=F, 1=M)
    lineage: jnp.ndarray              # int32
    pregnant_until: jnp.ndarray       # int32 (-1 if not pregnant)
    mate_cooldown: jnp.ndarray        # int32
    genome: jnp.ndarray               # [C_MAX, 32] float32
    partner_genome: jnp.ndarray       # [C_MAX, 32] float32
    drive_prev: jnp.ndarray           # float32
    pleasure: jnp.ndarray             # float32
    pain: jnp.ndarray                 # float32
    mate_props: jnp.ndarray           # [C_MAX, C_MAX] int32
    # Current persistent command [C_MAX]
    cur_intent: jnp.ndarray           # int32
    cur_dir: jnp.ndarray              # int32
    cur_target: jnp.ndarray           # int32 (-1 if none)
    # Fauna
    herb_alive: jnp.ndarray           # [H_HERB] bool
    herb_y: jnp.ndarray               # [H_HERB] int32
    herb_x: jnp.ndarray               # [H_HERB] int32
    herb_large: jnp.ndarray           # [H_HERB] bool
    pred_alive: jnp.ndarray           # [P_PRED] bool
    pred_y: jnp.ndarray               # [P_PRED] int32
    pred_x: jnp.ndarray               # [P_PRED] int32
    pred_hp: jnp.ndarray              # [P_PRED] float32
    # Private Cognitive Map [C_MAX] (non-inherited: remembered nearest food/salt/predator vectors)
    mem_food_dx: jnp.ndarray          # float32
    mem_food_dy: jnp.ndarray          # float32
    mem_food_conf: jnp.ndarray        # float32
    mem_salt_dx: jnp.ndarray          # float32
    mem_salt_dy: jnp.ndarray          # float32
    mem_salt_conf: jnp.ndarray        # float32
    # Physical Field t+1 pending buffer [C_MAX, ...]
    pend_speak: jnp.ndarray           # [C_MAX] bool
    pend_frames: jnp.ndarray          # [C_MAX, SPEECH_DIM] float32
    pend_y: jnp.ndarray               # [C_MAX] int32
    pend_x: jnp.ndarray               # [C_MAX] int32
    pend_lin: jnp.ndarray             # [C_MAX] int32
    # Telemetry scalars
    agent_ticks_alive: jnp.ndarray    # () float32
    total_births: jnp.ndarray         # () int32
    total_deaths: jnp.ndarray         # () int32
    death_causes: jnp.ndarray         # [N_CAUSES] int32
    total_conceptions: jnp.ndarray    # () int32
    total_care_larva: jnp.ndarray     # () int32
    total_utterances: jnp.ndarray     # () int32
    total_joint_hunts: jnp.ndarray    # () int32


def _traits(genome: jnp.ndarray) -> dict[str, jnp.ndarray]:
    return {
        "size": 0.6 + 0.8 * genome[:, 0],
        "speed_land": 0.30 + 0.35 * genome[:, 1],
        "speed_water": 0.60 + 0.40 * genome[:, 2],
        "strength": 0.6 + 0.8 * genome[:, 3],
        "metabolism": 0.75 + 0.50 * genome[:, 4],
        "lifespan": 6.0 + 4.0 * genome[:, 5],
        "fertility": 0.5 + 1.0 * genome[:, 6],
        "cold_tol": 5.0 * genome[:, 7],
        "field_power": 0.5 + 1.5 * genome[:, 12],
        "band_sens": 0.05 + 0.95 * genome[:, 14:22],
        "w_pain_e": 0.5 + 1.5 * genome[:, 22],
        "w_pain_s": 0.5 + 1.5 * genome[:, 23],
        "w_pain_i": 0.5 + 2.0 * genome[:, 24],
        "w_pain_t": 0.5 + 1.5 * genome[:, 25],
        "w_pleasure": 0.5 + 1.0 * genome[:, 26],
    }


def _stages(age: jnp.ndarray, lifespan: jnp.ndarray) -> jnp.ndarray:
    t_egg = 6 * TICKS_PER_DAY
    t_larva = (6 + 36) * TICKS_PER_DAY
    t_elder = (lifespan.astype(jnp.float32) * 0.8).astype(jnp.int32)
    st = jnp.full_like(age, ADULT)
    st = jnp.where(age < t_larva, LARVA, st)
    st = jnp.where(age < t_egg, EGG, st)
    st = jnp.where(age >= t_elder, ELDER, st)
    return st


def _drive_discomfort(energy, salt, integrity, core_temp, ph):
    d_e = jnp.maximum(0.0, (ENERGY_SET - energy) / ENERGY_SET)
    d_s = jnp.maximum(0.0, (SALT_SET - salt) / SALT_SET)
    d_i = jnp.maximum(0.0, 1.0 - integrity)
    d_t = jnp.abs(core_temp - 30.0) / 12.0
    return (
        ph["w_pain_e"] * (d_e ** 1.5)
        + ph["w_pain_s"] * (d_s ** 1.5)
        + ph["w_pain_i"] * (d_i ** 1.5)
        + ph["w_pain_t"] * (d_t ** 1.5)
    )


def init_world_jax(key: jnp.ndarray) -> WorldState:
    """Deterministically initialize one Vel world purely in JAX (vmappable!)."""
    keys = random.split(key, 12)
    # Smooth island elevation via separable Fourier modes
    yy, xx = jnp.meshgrid(jnp.linspace(-1.0, 1.0, GRID), jnp.linspace(-1.0, 1.0, GRID), indexing="ij")
    freqs = jnp.array([1.0, 2.0, 3.5, 6.0])
    ph_y = random.uniform(keys[0], (4,), minval=0.0, maxval=2.0 * math.pi)
    ph_x = random.uniform(keys[1], (4,), minval=0.0, maxval=2.0 * math.pi)
    amps = jnp.array([0.45, 0.28, 0.16, 0.11])
    noise = jnp.zeros((GRID, GRID), dtype=jnp.float32)
    for i in range(4):
        noise = noise + amps[i] * jnp.sin(freqs[i] * math.pi * yy + ph_y[i]) * jnp.cos(freqs[i] * math.pi * xx + ph_x[i])
    noise = (noise - noise.min()) / jnp.maximum(noise.max() - noise.min(), 1e-6)
    r2 = jnp.clip(yy * yy + xx * xx, 0.0, 2.0)
    elev = jnp.clip(noise * (1.15 - 0.45 * r2), 0.0, 1.0)

    sea_thr = jnp.quantile(elev, 0.22)
    rock_thr = jnp.quantile(elev, 0.80)
    water_mask = elev <= sea_thr
    cave_mask = (elev >= rock_thr) & (random.uniform(keys[2], (GRID, GRID)) < 0.04)

    fert_n = 0.5 + 0.5 * jnp.cos(2.5 * math.pi * yy + ph_x[0]) * jnp.sin(2.5 * math.pi * xx + ph_y[1])
    fertility = jnp.where(~water_mask & (elev < rock_thr), jnp.clip(0.35 + 0.65 * fert_n, 0.0, 1.0), 0.0)

    # Salt deposits (12 deposits + coastal band)
    sy = random.randint(keys[3], (12,), 6, GRID - 6)
    sx = random.randint(keys[4], (12,), 6, GRID - 6)
    gy, gx = jnp.meshgrid(jnp.arange(GRID), jnp.arange(GRID), indexing="ij")
    d_salt = jnp.sqrt((gy[:, :, None] - sy[None, None, :]) ** 2 + (gx[:, :, None] - sx[None, None, :]) ** 2)
    salt_cap = jnp.clip(1.0 - d_salt.min(axis=-1) / 3.5, 0.0, 1.0) * 2.5
    coastal = (~water_mask) & (elev < sea_thr + 0.04)
    salt_cap = jnp.maximum(salt_cap, jnp.where(coastal, 0.7, 0.0))

    plants = fertility * 4.0 * random.uniform(keys[5], (GRID, GRID), minval=0.35, maxval=0.75)

    # Spawn N_INIT founders around central fertile anchor
    land_score = fertility + jnp.where(~water_mask, 1.0, -5.0) - 0.3 * r2
    flat_best = jnp.argmax(land_score)
    ay = flat_best // GRID
    ax = flat_best % GRID

    idx = jnp.arange(C_MAX)
    alive = idx < N_INIT
    lin = idx % N_LINEAGES
    sex = idx % 2
    oy = ((lin // 2) * 4 - 2) + random.randint(keys[6], (C_MAX,), -3, 4)
    ox = ((lin % 2) * 4 - 2) + random.randint(keys[7], (C_MAX,), -3, 4)
    y = jnp.clip(ay + oy, 1, GRID - 2)
    x = jnp.clip(ax + ox, 1, GRID - 2)
    # Snap off water
    in_w = water_mask[y, x]
    y = jnp.where(in_w, ay, y)
    x = jnp.where(in_w, ax, x)

    genome = jnp.clip(0.5 + 0.15 * random.normal(keys[8], (C_MAX, 32)), 0.0, 1.0)
    ph = _traits(genome)
    lifespan = (ph["lifespan"] * DAYS_PER_SEASON * TICKS_PER_DAY).astype(jnp.int32)
    age = (42 + random.randint(keys[9], (C_MAX,), 5, 25)) * TICKS_PER_DAY
    energy = jnp.full((C_MAX,), 0.75, dtype=jnp.float32)
    salt = jnp.full((C_MAX,), 0.70, dtype=jnp.float32)
    integrity = jnp.ones((C_MAX,), dtype=jnp.float32)
    core_temp = jnp.full((C_MAX,), 30.0, dtype=jnp.float32)
    d0 = _drive_discomfort(energy, salt, integrity, core_temp, ph)

    # Fauna
    hy = random.randint(keys[10], (H_HERB,), 4, GRID - 4)
    hx = random.randint(keys[11], (H_HERB,), 4, GRID - 4)
    h_alive = ~water_mask[hy, hx]
    h_large = (jnp.arange(H_HERB) % 4) == 0

    k_p1, k_p2 = random.split(keys[11])
    py = random.randint(k_p1, (P_PRED,), 4, GRID - 4)
    px = random.randint(k_p2, (P_PRED,), 4, GRID - 4)
    far = ((py - ay) ** 2 + (px - ax) ** 2) > 14 ** 2
    p_alive = (~water_mask[py, px]) & far

    return WorldState(
        tick=jnp.int32(0),
        elev=elev,
        water_mask=water_mask,
        cave_mask=cave_mask,
        fertility=fertility,
        salt_cap=salt_cap,
        plants=plants,
        cultivated=jnp.zeros((GRID, GRID), dtype=jnp.float32),
        meat=jnp.zeros((GRID, GRID), dtype=jnp.float32),
        salt_grid=salt_cap,
        shelter=jnp.zeros((GRID, GRID), dtype=jnp.float32),
        fire=jnp.zeros((GRID, GRID), dtype=jnp.int32),
        alive=alive,
        y=y,
        x=x,
        heading=random.randint(keys[6], (C_MAX,), 0, 8),
        move_prog=jnp.zeros((C_MAX,), dtype=jnp.float32),
        energy=energy,
        salt=salt,
        integrity=integrity,
        core_temp=core_temp,
        age=age,
        lifespan=lifespan,
        sex=sex,
        lineage=lin,
        pregnant_until=jnp.full((C_MAX,), -1, dtype=jnp.int32),
        mate_cooldown=jnp.zeros((C_MAX,), dtype=jnp.int32),
        genome=genome,
        partner_genome=genome,
        drive_prev=d0,
        pleasure=jnp.zeros((C_MAX,), dtype=jnp.float32),
        pain=jnp.zeros((C_MAX,), dtype=jnp.float32),
        mate_props=jnp.full((C_MAX, C_MAX), -1000000, dtype=jnp.int32),
        cur_intent=jnp.full((C_MAX,), I_REST, dtype=jnp.int32),
        cur_dir=jnp.zeros((C_MAX,), dtype=jnp.int32),
        cur_target=jnp.full((C_MAX,), -1, dtype=jnp.int32),
        herb_alive=h_alive,
        herb_y=hy,
        herb_x=hx,
        herb_large=h_large,
        pred_alive=p_alive,
        pred_y=py,
        pred_x=px,
        pred_hp=jnp.ones((P_PRED,), dtype=jnp.float32),
        mem_food_dx=jnp.zeros((C_MAX,), dtype=jnp.float32),
        mem_food_dy=jnp.zeros((C_MAX,), dtype=jnp.float32),
        mem_food_conf=jnp.zeros((C_MAX,), dtype=jnp.float32),
        mem_salt_dx=jnp.zeros((C_MAX,), dtype=jnp.float32),
        mem_salt_dy=jnp.zeros((C_MAX,), dtype=jnp.float32),
        mem_salt_conf=jnp.zeros((C_MAX,), dtype=jnp.float32),
        pend_speak=jnp.zeros((C_MAX,), dtype=jnp.bool_),
        pend_frames=jnp.zeros((C_MAX, SPEECH_DIM), dtype=jnp.float32),
        pend_y=jnp.zeros((C_MAX,), dtype=jnp.int32),
        pend_x=jnp.zeros((C_MAX,), dtype=jnp.int32),
        pend_lin=jnp.zeros((C_MAX,), dtype=jnp.int32),
        agent_ticks_alive=jnp.float32(0.0),
        total_births=jnp.int32(0),
        total_deaths=jnp.int32(0),
        death_causes=jnp.zeros((N_CAUSES,), dtype=jnp.int32),
        total_conceptions=jnp.int32(0),
        total_care_larva=jnp.int32(0),
        total_utterances=jnp.int32(0),
        total_joint_hunts=jnp.int32(0),
    )


# ==============================================================================
# Pure JAX Observation + Physical 8x4 Field Reception (zero loops!)
# ==============================================================================
def observe_and_hear_jax(
    ws: WorldState,
    key: jnp.ndarray,
    channel_mode: int,   # 0=none, 1=silent, 2=scrambled
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return:
      obs: [C_MAX, D_OBS] float32 (intero + sky + local patch + nearest vel/herb/pred + cogmap)
      heard_frame: [C_MAX, SPEECH_DIM] float32 (received physical 8x4 x 2 frame)
      heard_meta: [C_MAX, 5] float32 ([power, sin_b, cos_b, dist, same_lin])
      heard_mask: [C_MAX] bool
      nearest_adj_vel: [C_MAX] int32 (-1 if no adjacent Vel; used as social target)
    """
    st = _stages(ws.age, ws.lifespan)
    active = ws.alive & (st != EGG)
    ph = _traits(ws.genome)
    head_ang = COMPASS_ANG[ws.heading]

    # Sky
    day_p = (ws.tick % TICKS_PER_DAY) / float(TICKS_PER_DAY)
    year_p = (ws.tick % TICKS_PER_YEAR) / float(TICKS_PER_YEAR)
    sun = jnp.sin(2.0 * math.pi * (day_p - 0.25))
    temp_offset = -16.0 * jnp.cos(2.0 * math.pi * year_p) + 5.0 * sun

    # Local cell resources & gradients (4 cardinal offsets)
    pl_0 = ws.plants[ws.y, ws.x]
    mt_0 = ws.meat[ws.y, ws.x]
    sl_0 = ws.salt_grid[ws.y, ws.x]
    yp = jnp.clip(ws.y + 1, 0, GRID - 1)
    ym = jnp.clip(ws.y - 1, 0, GRID - 1)
    xp = jnp.clip(ws.x + 1, 0, GRID - 1)
    xm = jnp.clip(ws.x - 1, 0, GRID - 1)
    pl_gy = ws.plants[yp, ws.x] - ws.plants[ym, ws.x]
    pl_gx = ws.plants[ws.y, xp] - ws.plants[ws.y, xm]
    mt_gy = ws.meat[yp, ws.x] - ws.meat[ym, ws.x]
    mt_gx = ws.meat[ws.y, xp] - ws.meat[ws.y, xm]
    sl_gy = ws.salt_grid[yp, ws.x] - ws.salt_grid[ym, ws.x]
    sl_gx = ws.salt_grid[ws.y, xp] - ws.salt_grid[ws.y, xm]

    # Wider 3-cell olfactory gradient for food & salt
    y3p = jnp.clip(ws.y + 3, 0, GRID - 1)
    y3m = jnp.clip(ws.y - 3, 0, GRID - 1)
    x3p = jnp.clip(ws.x + 3, 0, GRID - 1)
    x3m = jnp.clip(ws.x - 3, 0, GRID - 1)
    pl3_gy = ws.plants[y3p, ws.x] - ws.plants[y3m, ws.x]
    pl3_gx = ws.plants[ws.y, x3p] - ws.plants[ws.y, x3m]
    sl3_gy = ws.salt_grid[y3p, ws.x] - ws.salt_grid[y3m, ws.x]
    sl3_gx = ws.salt_grid[ws.y, x3p] - ws.salt_grid[ws.y, x3m]

    # Nearest other Vel [C_MAX, C_MAX]
    dy_v = (ws.y[None, :] - ws.y[:, None]).astype(jnp.float32)
    dx_v = (ws.x[None, :] - ws.x[:, None]).astype(jnp.float32)
    dist_v = jnp.sqrt(dy_v ** 2 + dx_v ** 2 + 1e-6)
    not_self = ~jnp.eye(C_MAX, dtype=jnp.bool_)
    ok_v = active[None, :] & not_self & (dist_v <= 12.0)
    d_masked = jnp.where(ok_v, dist_v, 1e4)
    nv_idx = jnp.argmin(d_masked, axis=-1)  # [C_MAX]
    nv_dist = d_masked[jnp.arange(C_MAX), nv_idx]
    nv_ok = nv_dist < 1e3
    nv_dy = dy_v[jnp.arange(C_MAX), nv_idx]
    nv_dx = dx_v[jnp.arange(C_MAX), nv_idx]
    nv_ang = jnp.arctan2(-nv_dy, nv_dx) - head_ang
    nv_adj = nv_ok & (jnp.abs(nv_dy) <= 1.0) & (jnp.abs(nv_dx) <= 1.0)
    nearest_adj_vel = jnp.where(nv_adj, nv_idx, -1)

    nv_same_lin = (ws.lineage[nv_idx] == ws.lineage).astype(jnp.float32)
    nv_opp_sex = (ws.sex[nv_idx] != ws.sex).astype(jnp.float32)
    nv_stage = st[nv_idx].astype(jnp.float32) / 3.0

    # Nearest herbivore & predator
    dy_h = (ws.herb_y[None, :] - ws.y[:, None]).astype(jnp.float32)
    dx_h = (ws.herb_x[None, :] - ws.x[:, None]).astype(jnp.float32)
    dist_h = jnp.sqrt(dy_h ** 2 + dx_h ** 2 + 1e-6)
    dh_m = jnp.where(ws.herb_alive[None, :] & (dist_h <= 12.0), dist_h, 1e4)
    nh_i = jnp.argmin(dh_m, axis=-1)
    nh_d = dh_m[jnp.arange(C_MAX), nh_i]
    nh_ok = (nh_d < 1e3).astype(jnp.float32)
    nh_ang = jnp.arctan2(-dy_h[jnp.arange(C_MAX), nh_i], dx_h[jnp.arange(C_MAX), nh_i]) - head_ang

    dy_p = (ws.pred_y[None, :] - ws.y[:, None]).astype(jnp.float32)
    dx_p = (ws.pred_x[None, :] - ws.x[:, None]).astype(jnp.float32)
    dist_p = jnp.sqrt(dy_p ** 2 + dx_p ** 2 + 1e-6)
    dp_m = jnp.where(ws.pred_alive[None, :] & (dist_p <= 12.0), dist_p, 1e4)
    np_i = jnp.argmin(dp_m, axis=-1)
    np_d = dp_m[jnp.arange(C_MAX), np_i]
    np_ok = (np_d < 1e3).astype(jnp.float32)
    np_ang = jnp.arctan2(-dy_p[jnp.arange(C_MAX), np_i], dx_p[jnp.arange(C_MAX), np_i]) - head_ang

    # Interoception (first 9 dims = self-prediction targets!)
    repro = jnp.where(
        st < ADULT, 0.0,
        jnp.where(ws.pregnant_until >= 0, 1.0, jnp.where(ws.mate_cooldown <= 0, 0.5, 0.25))
    )
    amb_here = 12.0 - 22.0 * ws.elev[ws.y, ws.x] + jnp.where(ws.water_mask[ws.y, ws.x], 0.55, 1.0) * temp_offset

    # Private cognitive map vectors rotated into ego frame
    mf_ang = jnp.arctan2(-ws.mem_food_dy, ws.mem_food_dx) - head_ang
    mf_d = jnp.sqrt(ws.mem_food_dx ** 2 + ws.mem_food_dy ** 2 + 1e-6)
    ms_ang = jnp.arctan2(-ws.mem_salt_dy, ws.mem_salt_dx) - head_ang
    ms_d = jnp.sqrt(ws.mem_salt_dx ** 2 + ws.mem_salt_dy ** 2 + 1e-6)

    obs = jnp.stack(
        [
            # [0..8] intero + pain/pleasure (9)
            jnp.clip(ws.energy / (2.0 * ENERGY_SET), 0.0, 1.0),
            jnp.clip(ws.salt / (2.0 * SALT_SET), 0.0, 1.0),
            jnp.clip(ws.integrity, 0.0, 1.0),
            jnp.clip(0.5 + (ws.core_temp - 30.0) / 24.0, 0.0, 1.0),
            jnp.clip(ws.age / jnp.maximum(ws.lifespan.astype(jnp.float32), 1.0), 0.0, 1.0),
            repro,
            jnp.tanh(ws.pain * 0.25),
            jnp.tanh(ws.pleasure * 0.25),
            jnp.clip(0.5 + (amb_here - 12.0) / 40.0, 0.0, 1.0),
            # [9..14] sky & self traits (6)
            jnp.full((C_MAX,), sun),
            jnp.full((C_MAX,), year_p),
            ws.sex.astype(jnp.float32),
            (st == LARVA).astype(jnp.float32),
            (st >= ADULT).astype(jnp.float32),
            ws.water_mask[ws.y, ws.x].astype(jnp.float32),
            # [15..29] local cell & olfactory gradients (15)
            jnp.tanh(pl_0 * 0.5),
            jnp.tanh(mt_0 * 0.5),
            jnp.tanh(sl_0 * 0.5),
            (ws.shelter[ws.y, ws.x] > 0).astype(jnp.float32),
            (ws.fire[ws.y, ws.x] > 0).astype(jnp.float32),
            jnp.tanh(pl_gy), jnp.tanh(pl_gx),
            jnp.tanh(mt_gy), jnp.tanh(mt_gx),
            jnp.tanh(sl_gy), jnp.tanh(sl_gx),
            jnp.tanh(pl3_gy * 0.5), jnp.tanh(pl3_gx * 0.5),
            jnp.tanh(sl3_gy * 0.5), jnp.tanh(sl3_gx * 0.5),
            # [30..37] nearest Vel (8)
            nv_ok.astype(jnp.float32),
            nv_adj.astype(jnp.float32),
            jnp.where(nv_ok, nv_dist / 12.0, 1.0),
            jnp.where(nv_ok, jnp.sin(nv_ang), 0.0),
            jnp.where(nv_ok, jnp.cos(nv_ang), 0.0),
            jnp.where(nv_ok, nv_same_lin, 0.0),
            jnp.where(nv_ok, nv_opp_sex, 0.0),
            jnp.where(nv_ok, nv_stage, 0.0),
            # [38..45] nearest herbivore & predator (8)
            nh_ok,
            jnp.where(nh_ok > 0, nh_d / 12.0, 1.0),
            jnp.where(nh_ok > 0, jnp.sin(nh_ang), 0.0),
            jnp.where(nh_ok > 0, jnp.cos(nh_ang), 0.0),
            np_ok,
            jnp.where(np_ok > 0, np_d / 12.0, 1.0),
            jnp.where(np_ok > 0, jnp.sin(np_ang), 0.0),
            jnp.where(np_ok > 0, jnp.cos(np_ang), 0.0),
            # [46..55] private cognitive map + heading (10)
            ws.mem_food_conf,
            jnp.clip(mf_d / 24.0, 0.0, 2.0),
            jnp.sin(mf_ang) * ws.mem_food_conf,
            jnp.cos(mf_ang) * ws.mem_food_conf,
            ws.mem_salt_conf,
            jnp.clip(ms_d / 24.0, 0.0, 2.0),
            jnp.sin(ms_ang) * ws.mem_salt_conf,
            jnp.cos(ms_ang) * ws.mem_salt_conf,
            jnp.sin(head_ang),
            jnp.cos(head_ang),
        ],
        axis=-1,
    )  # [C_MAX, 56]

    # --- Physical 8x4 Field Reception (t+1 buffered utterances) ---
    dy_f = (ws.pend_y[None, :] - ws.y[:, None]).astype(jnp.float32)
    dx_f = (ws.pend_x[None, :] - ws.x[:, None]).astype(jnp.float32)
    dist_f = jnp.sqrt(dy_f ** 2 + dx_f ** 2 + 1e-6)
    can_hear = active[:, None] & ws.pend_speak[None, :] & not_self & (dist_f <= 32.0)
    att = ph["field_power"][None, :] / (1.0 + (dist_f / 4.0) ** 2)
    sc_f = jnp.where(can_hear, att, -1.0)
    tx_i = jnp.argmax(sc_f, axis=-1)
    best_sc = sc_f[jnp.arange(C_MAX), tx_i]
    h_mask = (best_sc > 0.0) & (channel_mode != 1)

    # Band sensitivity modulation + channel noise
    k_noise, k_perm = random.split(key)
    raw_fr = ws.pend_frames[tx_i].reshape(C_MAX, SAY_FRAMES, N_BANDS, N_COMP)
    mod_fr = (raw_fr * ph["band_sens"][:, None, :, None] * jnp.maximum(best_sc, 0.0)[:, None, None, None]).reshape(C_MAX, SPEECH_DIM)
    mod_fr = mod_fr + 0.05 * random.normal(k_noise, mod_fr.shape)
    h_frames = jnp.where(h_mask[:, None], mod_fr, 0.0)

    ang_f = jnp.arctan2(-dy_f[jnp.arange(C_MAX), tx_i], dx_f[jnp.arange(C_MAX), tx_i]) - head_ang
    same_l = (ws.pend_lin[tx_i] == ws.lineage).astype(jnp.float32)
    h_meta = jnp.stack(
        [
            jnp.clip(best_sc, 0.0, 2.0),
            jnp.sin(ang_f),
            jnp.cos(ang_f),
            jnp.clip(dist_f[jnp.arange(C_MAX), tx_i] / 32.0, 0.0, 1.0),
            same_l,
        ],
        axis=-1,
    )
    h_meta = jnp.where(h_mask[:, None], h_meta, 0.0)

    # Causal control: scrambled (channel_mode == 2) permutes received signals among active agents
    rk = jnp.where(active, random.uniform(k_perm, (C_MAX,)), 2.0)
    perm = jnp.argsort(rk)
    h_frames = jnp.where(channel_mode == 2, jnp.where(active[:, None], h_frames[perm], 0.0), h_frames)
    h_meta = jnp.where(channel_mode == 2, jnp.where(active[:, None], h_meta[perm], 0.0), h_meta)
    h_mask = jnp.where(channel_mode == 2, jnp.where(active, h_mask[perm], False), h_mask)

    return obs, h_frames, h_meta, h_mask, nearest_adj_vel


# ==============================================================================
# Pure JAX World Physics Step (1 tick, 100% XLA-compiled!)
# ==============================================================================
def step_world_jax(
    ws: WorldState,
    key: jnp.ndarray,
    extra_cost: jnp.ndarray,
) -> tuple[WorldState, dict[str, jnp.ndarray]]:
    k1, k2, k3, k4, k5 = random.split(key, 5)
    st = _stages(ws.age, ws.lifespan)
    active = ws.alive & (st != EGG)
    ph = _traits(ws.genome)

    energy = jnp.where(active, ws.energy - extra_cost, ws.energy)
    salt = ws.salt
    integrity = ws.integrity
    y, x, heading, move_prog = ws.y, ws.x, ws.heading, ws.move_prog
    plants, meat, salt_grid, cultivated = ws.plants, ws.meat, ws.salt_grid, ws.cultivated
    shelter, fire = ws.shelter, ws.fire
    it = ws.cur_intent

    # 1. REST & CALM
    energy = jnp.where(active & (it == I_REST), energy + 0.00015, energy)
    energy = jnp.where(active & (it == I_CALM), energy - 0.0006, energy)

    # 2. MOVE
    m_mv = active & (it == I_MOVE)
    comp = (heading - (ws.cur_dir % 8)) % 8
    spd = jnp.where(ws.water_mask[y, x], ph["speed_water"], ph["speed_land"])
    spd = jnp.where(st == LARVA, spd * 0.6, spd)
    prog = jnp.where(m_mv, move_prog + spd, move_prog)
    do_st = m_mv & (prog >= 1.0)
    ny = jnp.clip(y + NB_DY[comp], 0, GRID - 1)
    nx = jnp.clip(x + NB_DX[comp], 0, GRID - 1)
    moved = do_st & ~((ny == y) & (nx == x)) & (fire[ny, nx] == 0)
    dy_moved = jnp.where(moved, (ny - y).astype(jnp.float32), 0.0)
    dx_moved = jnp.where(moved, (nx - x).astype(jnp.float32), 0.0)
    y = jnp.where(moved, ny, y)
    x = jnp.where(moved, nx, x)
    heading = jnp.where(m_mv & (~do_st | moved), comp, heading)
    move_prog = jnp.where(do_st, prog - 1.0, prog)
    mcost = jnp.where(ws.water_mask[y, x], 0.0002, 0.00035) * ph["size"]
    energy = jnp.where(moved, energy - mcost, energy)

    # 3. EAT (meat -> plants; larva self-feed 0.15x)
    m_eat = active & (it == I_EAT)
    eff = jnp.where(st == LARVA, 0.15, 1.0)
    mt_c = meat[y, x]
    pl_c = plants[y, x]
    use_mt = m_eat & (mt_c > 0.05)
    use_pl = m_eat & ~use_mt & (pl_c > 0.05)
    tk_mt = jnp.where(use_mt, jnp.minimum(mt_c, 0.06), 0.0)
    tk_pl = jnp.where(use_pl, jnp.minimum(pl_c, 0.06), 0.0)
    meat = jnp.maximum(0.0, meat.at[y, x].add(-tk_mt))
    plants = jnp.maximum(0.0, plants.at[y, x].add(-tk_pl))
    energy = jnp.minimum(1.0, energy + (tk_mt * 0.9 + tk_pl * 0.45) * eff)

    # 4. TAKE SALT
    m_sl = active & (it == I_SALT)
    sl_c = salt_grid[y, x]
    tk_sl = jnp.where(m_sl & (sl_c > 0.01), jnp.minimum(sl_c, 0.05), 0.0)
    salt_grid = jnp.maximum(0.0, salt_grid.at[y, x].add(-tk_sl))
    salt = jnp.minimum(1.0, salt + tk_sl * 0.8)

    # 5. SOW / SHELTER / FIRE
    m_sow = active & (it == I_SOW) & (~ws.water_mask[y, x]) & (ws.fertility[y, x] > 0.05)
    energy = jnp.where(active & (it == I_SOW), energy - 0.003, energy)
    cultivated = cultivated.at[y, x].max(jnp.where(m_sow, 90.0, 0.0))

    m_sh = active & (it == I_SHELTER) & (~ws.water_mask[y, x]) & (energy > 0.15)
    energy = jnp.where(m_sh, energy - 0.004, energy)
    shelter = shelter.at[y, x].max(jnp.where(m_sh, 90.0, 0.0))

    m_fi = active & (it == I_FIRE) & (~ws.water_mask[y, x]) & (energy > 0.15)
    energy = jnp.where(m_fi, energy - 0.002, energy)
    fire = fire.at[y, x].max(jnp.where(m_fi, TICKS_PER_DAY, 0))

    # 6. SOCIAL TARGETED ACTIONS (mate, feed, attack)
    tgt = ws.cur_target
    tgt_s = jnp.clip(tgt, 0, C_MAX - 1)
    tgt_ok = (tgt >= 0) & active[tgt_s] & (tgt_s != jnp.arange(C_MAX)) & (jnp.abs(y[tgt_s] - y) <= 1) & (jnp.abs(x[tgt_s] - x) <= 1)
    tgt_st = st[tgt_s]

    # 6a. MATE (exact 12-tick mutual consent!)
    m_mate = active & (st >= ADULT) & (it == I_MATE) & tgt_ok & (tgt_st >= ADULT) & (ws.sex != ws.sex[tgt_s])
    can_m = (
        m_mate
        & (ws.mate_cooldown <= 0)
        & (ws.mate_cooldown[tgt_s] <= 0)
        & (ws.pregnant_until < 0)
        & (ws.pregnant_until[tgt_s] < 0)
        & (energy >= 0.35)
        & (energy[tgt_s] >= 0.35)
    )
    # Record proposal (s -> tgt)
    new_props = ws.mate_props.at[jnp.arange(C_MAX), tgt_s].set(
        jnp.where(can_m, ws.tick, ws.mate_props[jnp.arange(C_MAX), tgt_s])
    )
    rev_age = ws.tick - new_props[tgt_s, jnp.arange(C_MAX)]
    mutual = can_m & (rev_age <= MATE_WINDOW)
    # Female conceives if she is in mutual (or if male is in mutual and targets her)
    f_conceived = mutual & (ws.sex == 0)
    m_conceived = mutual & (ws.sex == 1)
    # Propagate male-side mutual to female
    f_from_m = jnp.zeros((C_MAX,), dtype=jnp.bool_).at[tgt_s].max(m_conceived) & (ws.sex == 0) & (ws.pregnant_until < 0)
    conceived_f = f_conceived | f_from_m
    conceived_any = conceived_f | m_conceived
    pregnant_until = jnp.where(conceived_f, ws.tick + 4 * TICKS_PER_DAY, ws.pregnant_until)
    partner_genome = jnp.where(conceived_f[:, None], ws.genome[tgt_s], ws.partner_genome)
    mate_cooldown = jnp.where(conceived_any, 24 * TICKS_PER_DAY, ws.mate_cooldown)
    energy = jnp.where(conceived_f, energy - 0.05, energy)
    energy = jnp.where(m_conceived, energy - 0.03, energy)

    # 6b. FEED (larva-only drive tracking!)
    m_feed = active & (st >= ADULT) & (it == I_FEED) & tgt_ok
    feed_amt = jnp.where(m_feed, jnp.clip(energy - 0.25, 0.0, 0.04), 0.0)
    energy = energy - feed_amt
    energy = jnp.minimum(1.0, energy.at[tgt_s].add(feed_amt * 0.9))
    feed_larva = (feed_amt > 0.0) & (tgt_st == LARVA)

    # 6c. ATTACK (conspecific violence!)
    m_att = active & (st >= ADULT) & (it == I_ATTACK) & tgt_ok
    dmg_att = jnp.where(m_att, 0.12 * ph["strength"] / jnp.maximum(ph["size"][tgt_s], 0.3), 0.0)
    energy = jnp.where(m_att, energy - 0.003, energy)
    integrity = integrity.at[tgt_s].add(-dmg_att)
    hit_by_vel = jnp.zeros((C_MAX,), dtype=jnp.bool_).at[tgt_s].max(m_att)
    killed_viol = hit_by_vel & (integrity <= 0.0)

    # 7. COOPERATIVE HUNT (>=2 Vel required for large herbivores!)
    m_hunt = active & (st >= ADULT) & (it == I_HUNT)
    h_cnt = jnp.zeros((GRID, GRID), dtype=jnp.float32).at[y, x].add(m_hunt.astype(jnp.float32))
    h_pow = jnp.zeros((GRID, GRID), dtype=jnp.float32).at[y, x].add(jnp.where(m_hunt, ph["strength"], 0.0))
    c_at = h_cnt[ws.herb_y, ws.herb_x]
    p_at = h_pow[ws.herb_y, ws.herb_x]
    can_h = ws.herb_alive & (c_at >= 1.0) & (~ws.herb_large | (c_at >= 2.0))
    p_succ = jnp.where(ws.herb_large, jnp.minimum(0.85, 0.12 * p_at), jnp.minimum(0.90, 0.35 * p_at))
    killed_h = can_h & (random.uniform(k1, (H_HERB,)) < p_succ)
    herb_alive = ws.herb_alive & ~killed_h
    meat = meat.at[ws.herb_y, ws.herb_x].add(jnp.where(killed_h, jnp.where(ws.herb_large, 4.5, 1.6), 0.0))
    n_joint_ok = (killed_h & ws.herb_large).astype(jnp.int32).sum()

    # 8. PHYSIOLOGY & HOMEOSTASIS
    age = jnp.where(ws.alive, ws.age + 1, ws.age)
    resting = (it == I_REST) | (it == I_CALM)
    meta = 0.00045 * (ph["size"] ** 0.75) * ph["metabolism"] * jnp.where(resting, 0.7, 1.0) * jnp.where(st == LARVA, 0.7, 1.0)
    energy = jnp.where(active, energy - meta, energy)
    salt = jnp.where(active, salt - 0.00008 * ph["size"], salt)

    day_p = (ws.tick % TICKS_PER_DAY) / float(TICKS_PER_DAY)
    year_p = (ws.tick % TICKS_PER_YEAR) / float(TICKS_PER_YEAR)
    sun = jnp.sin(2.0 * math.pi * (day_p - 0.25))
    temp_off = -16.0 * jnp.cos(2.0 * math.pi * year_p) + 5.0 * sun
    in_w = ws.water_mask[y, x]
    in_sh = (shelter[y, x] > 0.0) | ws.cave_mask[y, x]
    mod = jnp.where(ws.cave_mask[y, x], 0.2, jnp.where(in_w, 0.55, 1.0))
    amb = 12.0 - 22.0 * ws.elev[y, x] + mod * temp_off
    amb_eff = amb + jnp.where(in_sh, 0.85 * (12.0 - amb), 0.0) + jnp.where(fire[y, x] > 0, 14.0, 0.0) - jnp.where(in_w, 4.0, 0.0)
    starve_drop = 8.0 * (1.0 - jnp.clip(energy / ENERGY_SET, 0.0, 1.0))
    core_temp = jnp.where(active, ws.core_temp + 0.02 * (30.0 + 0.5 * (amb_eff - 12.0) - starve_drop - ws.core_temp), ws.core_temp)

    cold = jnp.clip((18.0 - ph["cold_tol"] - core_temp) / 6.0, 0.0, 3.0)
    hot = jnp.clip((core_temp - 44.0) / 6.0, 0.0, 3.0)
    dmg = cold * 0.004 + hot * 0.003 + (energy <= 0.0).astype(jnp.float32) * 0.002 + (salt <= 0.0).astype(jnp.float32) * 0.0012
    regen = jnp.where((dmg == 0.0) & (energy > 0.3), 0.0004, 0.0)
    integrity = jnp.where(active, jnp.clip(integrity - dmg + regen, -0.5, 1.0), integrity)
    energy = jnp.where(active, jnp.maximum(energy, 0.0), energy)
    salt = jnp.where(active, jnp.maximum(salt, 0.0), salt)

    # 9. FAUNA (Herbivores & Predators + Group Defense)
    hd = random.randint(k2, (H_HERB,), 0, 8)
    hmv = herb_alive & (random.uniform(k2, (H_HERB,)) < 0.5)
    hny = jnp.clip(ws.herb_y + NB_DY[hd], 0, GRID - 1)
    hnx = jnp.clip(ws.herb_x + NB_DX[hd], 0, GRID - 1)
    hok = hmv & ~ws.water_mask[hny, hnx]
    herb_y = jnp.where(hok, hny, ws.herb_y)
    herb_x = jnp.where(hok, hnx, ws.herb_x)

    # Predators chase nearest active Vel within 9 cells
    dy_pv = (y[None, :] - ws.pred_y[:, None]).astype(jnp.float32)
    dx_pv = (x[None, :] - ws.pred_x[:, None]).astype(jnp.float32)
    dist_pv = jnp.sqrt(dy_pv ** 2 + dx_pv ** 2 + 1e-6)
    dp_m = jnp.where(active[None, :] & (dist_pv <= 9.0), dist_pv, 1e4)
    min_v = jnp.argmin(dp_m, axis=-1)
    min_d = dp_m[jnp.arange(P_PRED), min_v]
    has_prey = ws.pred_alive & (min_d < 1e3)
    pd_r = random.randint(k3, (P_PRED,), 0, 8)
    pdy = jnp.where(has_prey, jnp.sign(y[min_v] - ws.pred_y), NB_DY[pd_r])
    pdx = jnp.where(has_prey, jnp.sign(x[min_v] - ws.pred_x), NB_DX[pd_r])
    pmv = ws.pred_alive & (random.uniform(k3, (P_PRED,)) < 0.6)
    pny = jnp.clip(ws.pred_y + pdy, 0, GRID - 1)
    pnx = jnp.clip(ws.pred_x + pdx, 0, GRID - 1)
    pok = pmv & ~ws.water_mask[pny, pnx] & (fire[pny, pnx] == 0)
    pred_y = jnp.where(pok, pny, ws.pred_y)
    pred_x = jnp.where(pok, pnx, ws.pred_x)

    adj_p = has_prey & (jnp.abs(y[min_v] - pred_y) <= 1) & (jnp.abs(x[min_v] - pred_x) <= 1)
    # Group defense reduces predator HP
    helpers = (
        active[None, :] & (st[None, :] >= ADULT)
        & (jnp.abs(y[None, :] - y[min_v][:, None]) <= 1)
        & (jnp.abs(x[None, :] - x[min_v][:, None]) <= 1)
    ).astype(jnp.float32).sum(axis=-1) - 1.0
    pred_hp = ws.pred_hp - jnp.where(adj_p, 0.2 * jnp.maximum(helpers, 0.0) * ph["strength"][min_v], 0.0)
    pred_hit = adj_p & (random.uniform(k4, (P_PRED,)) < 0.55)
    p_dmg = jnp.where(pred_hit, 0.25 * jnp.where(st[min_v] == LARVA, 1.4, 1.0) / jnp.maximum(ph["size"][min_v], 0.3), 0.0)
    integrity = integrity.at[min_v].add(-p_dmg)
    hit_by_pred = jnp.zeros((C_MAX,), dtype=jnp.bool_).at[min_v].max(pred_hit)
    killed_pred = hit_by_pred & (integrity <= 0.0)
    pred_alive = ws.pred_alive & (pred_hp > 0.0)

    # 10. HOMEOSTATIC PLEASURE & PAIN
    D = _drive_discomfort(energy, salt, integrity, core_temp, ph)
    delta = ws.drive_prev - D
    pleasure = jnp.where(active, jnp.maximum(0.0, delta) * SCALE_PLEASURE * ph["w_pleasure"], 0.0)
    pain = jnp.where(active, D + jnp.maximum(0.0, -delta) * SCALE_PLEASURE, 0.0)
    drive_prev = jnp.where(active, D, ws.drive_prev)

    # 11. ECOLOGY & FIRES (every tick lightweight update)
    fire = jnp.maximum(0, fire - 1)
    # Logistic plant regrowth + cultivated bonus + salt regen
    cap = ws.fertility * 4.0
    g_rate = (0.08 / TICKS_PER_DAY) * jnp.where(cultivated > 0.0, 2.2, 1.0)
    plants = jnp.minimum(cap, plants + g_rate * (plants + 0.02) * jnp.maximum(0.0, 1.0 - plants / jnp.maximum(cap, 1e-4)))
    cultivated = jnp.maximum(0.0, cultivated - 1.0 / TICKS_PER_DAY)
    shelter = jnp.maximum(0.0, shelter - 1.0 / TICKS_PER_DAY)
    meat = jnp.maximum(0.0, meat * (1.0 - 0.12 / TICKS_PER_DAY))
    salt_grid = jnp.minimum(ws.salt_cap, salt_grid + (0.01 / TICKS_PER_DAY) * ws.salt_cap)

    # 12. DEATHS & CARCASSES
    dead_i = active & (integrity <= 0.0)
    dead_a = active & ~dead_i & (age >= ws.lifespan)
    died = dead_i | dead_a
    cause = jnp.full((C_MAX,), C_OTHER, dtype=jnp.int32)
    cause = jnp.where(salt <= 0.0, C_SALT, cause)
    cause = jnp.where(energy <= 0.0, C_STARV, cause)
    cause = jnp.where(core_temp < 18.0, C_COLD, cause)
    cause = jnp.where(killed_pred, C_PRED, cause)
    cause = jnp.where(killed_viol, C_VIOL, cause)
    cause = jnp.where(dead_a, C_AGE, cause)

    death_causes = ws.death_causes + jnp.bincount(jnp.where(died, cause, N_CAUSES), length=N_CAUSES + 1)[:N_CAUSES]
    meat = meat.at[y, x].add(jnp.where(died, 0.6 * ph["size"], 0.0))
    alive = ws.alive & ~died
    pregnant_until = jnp.where(died, -1, pregnant_until)

    # 13. BIRTHS (pure XLA: up to 1 birth per tick per world without Python loops!)
    due = alive & (pregnant_until >= 0) & (ws.tick >= pregnant_until)
    has_due = due.any()
    has_free = (~alive).any()
    mother = jnp.argmax(due)
    free_sl = jnp.argmax(~alive)
    do_birth = has_due & has_free
    gave_birth = jnp.zeros((C_MAX,), dtype=jnp.bool_).at[mother].set(has_due)
    pregnant_until = jnp.where(gave_birth, -1, pregnant_until)
    energy = jnp.where(gave_birth, jnp.maximum(0.05, energy - 0.25), energy)

    # Child crossover + sparse mutation
    kb1, kb2, kb3, kb4 = random.split(k5, 4)
    ga, gb = ws.genome[mother], partner_genome[mother]
    mask_g = random.uniform(kb1, (32,)) < 0.5
    mix_g = random.uniform(kb2, (32,)) * 0.25
    cg = jnp.where(mask_g, ga * (1.0 - mix_g) + gb * mix_g, gb * (1.0 - mix_g) + ga * mix_g)
    mut_m = random.uniform(kb3, (32,)) < 0.15
    cg = jnp.clip(cg + mut_m * random.normal(kb4, (32,)) * 0.05, 0.0, 1.0)
    child_life = ((6.0 + 4.0 * cg[5]) * DAYS_PER_SEASON * TICKS_PER_DAY).astype(jnp.int32)

    born_mask = jnp.zeros((C_MAX,), dtype=jnp.bool_).at[free_sl].set(do_birth)
    alive = alive | born_mask
    y = jnp.where(born_mask, y[mother], y)
    x = jnp.where(born_mask, x[mother], x)
    energy = jnp.where(born_mask, 0.55, energy)
    salt = jnp.where(born_mask, 0.55, salt)
    integrity = jnp.where(born_mask, 1.0, integrity)
    core_temp = jnp.where(born_mask, 30.0, core_temp)
    age = jnp.where(born_mask, 0, age)
    lifespan = jnp.where(born_mask, child_life, ws.lifespan)
    sex = jnp.where(born_mask, random.randint(kb1, (), 0, 2), ws.sex)
    lineage = jnp.where(born_mask, ws.lineage[mother], ws.lineage)
    genome = jnp.where(born_mask[:, None], cg[None, :], ws.genome)
    mate_cooldown = jnp.where(alive, jnp.maximum(0, mate_cooldown - 1), 0)

    # 14. Update private Cognitive Map (shift by -dx_moved/-dy_moved, refresh on food/salt, wipe on death/birth)
    wipe = died | born_mask
    see_food = (plants[y, x] > 0.6) | (meat[y, x] > 0.3)
    see_salt = salt_grid[y, x] > 0.4
    mf_dx = jnp.where(wipe | see_food, 0.0, ws.mem_food_dx - dx_moved)
    mf_dy = jnp.where(wipe | see_food, 0.0, ws.mem_food_dy - dy_moved)
    mf_c = jnp.where(wipe, 0.0, jnp.where(see_food, 1.0, ws.mem_food_conf * 0.9995))
    ms_dx = jnp.where(wipe | see_salt, 0.0, ws.mem_salt_dx - dx_moved)
    ms_dy = jnp.where(wipe | see_salt, 0.0, ws.mem_salt_dy - dy_moved)
    ms_c = jnp.where(wipe, 0.0, jnp.where(see_salt, 1.0, ws.mem_salt_conf * 0.9995))

    new_ws = ws._replace(
        tick=ws.tick + 1,
        plants=plants,
        cultivated=cultivated,
        meat=meat,
        salt_grid=salt_grid,
        shelter=shelter,
        fire=fire,
        alive=alive,
        y=y,
        x=x,
        heading=heading,
        move_prog=move_prog,
        energy=energy,
        salt=salt,
        integrity=integrity,
        core_temp=core_temp,
        age=age,
        lifespan=lifespan,
        sex=sex,
        lineage=lineage,
        pregnant_until=pregnant_until,
        mate_cooldown=mate_cooldown,
        genome=genome,
        partner_genome=partner_genome,
        drive_prev=drive_prev,
        pleasure=pleasure,
        pain=pain,
        mate_props=new_props,
        herb_alive=herb_alive,
        herb_y=herb_y,
        herb_x=herb_x,
        pred_alive=pred_alive,
        pred_y=pred_y,
        pred_x=pred_x,
        pred_hp=pred_hp,
        mem_food_dx=mf_dx,
        mem_food_dy=mf_dy,
        mem_food_conf=mf_c,
        mem_salt_dx=ms_dx,
        mem_salt_dy=ms_dy,
        mem_salt_conf=ms_c,
        agent_ticks_alive=ws.agent_ticks_alive + alive.astype(jnp.float32).sum(),
        total_births=ws.total_births + do_birth.astype(jnp.int32),
        total_deaths=ws.total_deaths + died.astype(jnp.int32).sum(),
        death_causes=death_causes,
        total_conceptions=ws.total_conceptions + conceived_f.astype(jnp.int32).sum(),
        total_care_larva=ws.total_care_larva + feed_larva.astype(jnp.int32).sum(),
        total_joint_hunts=ws.total_joint_hunts + n_joint_ok,
    )
    info = {
        "active_before": active,
        "died": died,
        "born": born_mask,
        "pleasure": pleasure,
        "pain": pain,
        "conceived": conceived_any,
        "gave_birth": gave_birth,
        "feed_amt": feed_amt,
        "feed_larva": feed_larva,
    }
    return new_ws, info


# ==============================================================================
# Pure JAX CoreNet (Encoder + ListenHead + GRU + Factored Heads + SpeechHead + Critic)
# ==============================================================================
def _ortho_w(key, shape, gain=math.sqrt(2.0)):
    flat = (shape[0], int(np.prod(shape[1:])))
    a = random.normal(key, flat)
    u, _, vt = jnp.linalg.svd(a, full_matrices=False)
    q = u if u.shape == flat else vt
    return (q.reshape(shape) * gain).astype(jnp.float32)


def init_net_params(key: jnp.ndarray) -> dict[str, jnp.ndarray]:
    ks = random.split(key, 24)
    p = {
        # Obs encoder
        "enc_w1": _ortho_w(ks[0], (D_OBS, D_MODEL)),
        "enc_b1": jnp.zeros((D_MODEL,), jnp.float32),
        "enc_w2": _ortho_w(ks[1], (D_MODEL, D_MODEL)),
        "enc_b2": jnp.zeros((D_MODEL,), jnp.float32),
        # ListenHead (communication organ -> reset by reset_comm!)
        "lis_w1": _ortho_w(ks[2], (SPEECH_DIM + 5, D_MODEL)),
        "lis_b1": jnp.zeros((D_MODEL,), jnp.float32),
        "lis_w2": _ortho_w(ks[3], (D_MODEL, D_MODEL)),
        "lis_b2": jnp.zeros((D_MODEL,), jnp.float32),
        # Fusion
        "fus_w": _ortho_w(ks[4], (2 * D_MODEL, D_MODEL)),
        "fus_b": jnp.zeros((D_MODEL,), jnp.float32),
        # GRU(D_MODEL -> D_HIDDEN)
        "gru_wx": _ortho_w(ks[5], (D_MODEL, 3 * D_HIDDEN), 1.0),
        "gru_wh": _ortho_w(ks[6], (D_HIDDEN, 3 * D_HIDDEN), 1.0),
        "gru_b": jnp.zeros((3 * D_HIDDEN,), jnp.float32),
        # Trunk
        "tr_w": _ortho_w(ks[7], (D_HIDDEN, D_MODEL)),
        "tr_b": jnp.zeros((D_MODEL,), jnp.float32),
        # Policy heads (gain=0.01)
        "int_w": _ortho_w(ks[8], (D_MODEL, N_INTENTS), 0.01),
        "int_b": jnp.zeros((N_INTENTS,), jnp.float32),
        "dir_w": _ortho_w(ks[9], (D_MODEL, 8), 0.01),
        "dir_b": jnp.zeros((8,), jnp.float32),
        # Value critic (gain=1.0)
        "val_w1": _ortho_w(ks[10], (D_HIDDEN, D_MODEL)),
        "val_b1": jnp.zeros((D_MODEL,), jnp.float32),
        "val_w2": _ortho_w(ks[11], (D_MODEL, 1), 1.0),
        "val_b2": jnp.zeros((1,), jnp.float32),
        # SpeechHead (communication organ -> reset by reset_comm!)
        "say_gw": _ortho_w(ks[12], (D_MODEL, 1), 0.01),
        "say_gb": jnp.zeros((1,), jnp.float32),
        "say_mw": _ortho_w(ks[13], (D_MODEL, SPEECH_DIM), 0.01),
        "say_mb": jnp.zeros((SPEECH_DIM,), jnp.float32),
        "say_ls": jnp.full((SPEECH_DIM,), math.log(0.3), jnp.float32),
        # Self-prediction head (first 9 dims of obs)
        "prd_w1": _ortho_w(ks[14], (D_MODEL + N_INTENTS, D_MODEL)),
        "prd_b1": jnp.zeros((D_MODEL,), jnp.float32),
        "prd_w2": _ortho_w(ks[15], (D_MODEL, 9), 1.0),
        "prd_b2": jnp.zeros((9,), jnp.float32),
    }
    return p


def reset_comm_params(params: dict[str, jnp.ndarray], key: jnp.ndarray) -> dict[str, jnp.ndarray]:
    """Reinitialize ONLY communication organs (ListenHead + SpeechHead); keep survival body."""
    fresh = init_net_params(key)
    out = dict(params)
    for k in ("lis_w1", "lis_b1", "lis_w2", "lis_b2", "say_gw", "say_gb", "say_mw", "say_mb", "say_ls"):
        out[k] = fresh[k]
    return out


def net_step(
    p: dict[str, jnp.ndarray],
    obs: jnp.ndarray,            # [..., D_OBS]
    h_frames: jnp.ndarray,       # [..., SPEECH_DIM]
    h_meta: jnp.ndarray,         # [..., 5]
    h_mask: jnp.ndarray,         # [...] bool
    h_prev: jnp.ndarray,         # [..., D_HIDDEN]
    has_target: jnp.ndarray,     # [...] bool
    drop_heard: bool = False,
) -> dict[str, jnp.ndarray]:
    e = jax.nn.gelu(obs @ p["enc_w1"] + p["enc_b1"])
    e = jax.nn.gelu(e @ p["enc_w2"] + p["enc_b2"])

    if drop_heard:
        l_vec = jnp.zeros_like(e)
    else:
        li = jnp.concatenate([h_frames, h_meta], axis=-1)
        l_vec = jax.nn.gelu(li @ p["lis_w1"] + p["lis_b1"])
        l_vec = jax.nn.gelu(l_vec @ p["lis_w2"] + p["lis_b2"])
        l_vec = jnp.where(h_mask[..., None], l_vec, 0.0)

    x = jax.nn.gelu(jnp.concatenate([e, l_vec], axis=-1) @ p["fus_w"] + p["fus_b"])

    # GRU step
    gx = x @ p["gru_wx"] + p["gru_b"]
    gh = h_prev @ p["gru_wh"]
    rx, zx, nx = jnp.split(gx, 3, axis=-1)
    rh, zh, nh = jnp.split(gh, 3, axis=-1)
    r = jax.nn.sigmoid(rx + rh)
    z = jax.nn.sigmoid(zx + zh)
    n = jnp.tanh(nx + r * nh)
    h_new = (1.0 - z) * n + z * h_prev

    tr = jax.nn.gelu(h_new @ p["tr_w"] + p["tr_b"])
    int_lg = tr @ p["int_w"] + p["int_b"]
    # Mask social target intents (mate=7, feed=8, attack=9) when no adjacent Vel
    needs_t = jnp.array([False, False, False, False, False, False, False, True, True, True, False, False])
    mask = ~(needs_t & (~has_target[..., None]))
    int_lg = jnp.where(mask, int_lg, -1e9)

    dir_lg = tr @ p["dir_w"] + p["dir_b"]
    val = (jax.nn.gelu(h_new @ p["val_w1"] + p["val_b1"]) @ p["val_w2"] + p["val_b2"]).squeeze(-1)

    say_gate = (tr @ p["say_gw"] + p["say_gb"]).squeeze(-1)
    say_mu = jnp.tanh(tr @ p["say_mw"] + p["say_mb"])
    say_ls = jnp.broadcast_to(jnp.clip(p["say_ls"], math.log(0.05), math.log(1.0)), say_mu.shape)

    return {
        "h_new": h_new,
        "tr": tr,
        "int_lg": int_lg,
        "dir_lg": dir_lg,
        "value": val,
        "say_gate": say_gate,
        "say_mu": say_mu,
        "say_ls": say_ls,
    }


def logp_entropy_jax(out, intent, arg_dir, speak, frames):
    lp_i = jax.nn.log_softmax(out["int_lg"], axis=-1)
    p_i = jnp.exp(lp_i)
    logp = jnp.take_along_axis(lp_i, intent[..., None], axis=-1).squeeze(-1)
    ent = -(p_i * jnp.where(p_i > 0, lp_i, 0.0)).sum(axis=-1)

    lp_d = jax.nn.log_softmax(out["dir_lg"], axis=-1)
    p_d = jnp.exp(lp_d)
    on_d = (intent == I_MOVE).astype(jnp.float32)
    logp = logp + on_d * jnp.take_along_axis(lp_d, arg_dir[..., None], axis=-1).squeeze(-1)
    ent = ent + on_d * (-(p_d * jnp.where(p_d > 0, lp_d, 0.0)).sum(axis=-1))

    gate = out["say_gate"]
    s = speak.astype(jnp.float32)
    logp = logp + s * jax.nn.log_sigmoid(gate) + (1.0 - s) * jax.nn.log_sigmoid(-gate)
    std = jnp.exp(out["say_ls"])
    gl = (-0.5 * ((frames - out["say_mu"]) / std) ** 2 - out["say_ls"] - 0.5 * math.log(2.0 * math.pi)).sum(axis=-1)
    logp = logp + s * gl
    pg = jax.nn.sigmoid(gate)
    ent = ent - (pg * jax.nn.log_sigmoid(gate) + (1.0 - pg) * jax.nn.log_sigmoid(-gate))
    return logp, ent


# ==============================================================================
# Pure JAX Adam Optimizer (zero external dependencies like optax needed!)
# ==============================================================================
class AdamState(NamedTuple):
    step: jnp.ndarray
    m: Any
    v: Any


def adam_init(params):
    return AdamState(
        step=jnp.int32(0),
        m=jax.tree_util.tree_map(jnp.zeros_like, params),
        v=jax.tree_util.tree_map(jnp.zeros_like, params),
    )


def adam_update(params, grads, opt_st: AdamState, lr=3e-4, b1=0.9, b2=0.999, eps=1e-5, max_norm=0.5):
    # Global gradient norm clip
    sq = sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads))
    gnorm = jnp.sqrt(sq + 1e-12)
    scale = jnp.minimum(1.0, max_norm / gnorm)
    grads = jax.tree_util.tree_map(lambda g: g * scale, grads)

    step = opt_st.step + 1
    m = jax.tree_util.tree_map(lambda mi, g: b1 * mi + (1.0 - b1) * g, opt_st.m, grads)
    v = jax.tree_util.tree_map(lambda vi, g: b2 * vi + (1.0 - b2) * (g * g), opt_st.v, grads)
    m_hat = jax.tree_util.tree_map(lambda mi: mi / (1.0 - b1 ** step), m)
    v_hat = jax.tree_util.tree_map(lambda vi: vi / (1.0 - b2 ** step), v)
    new_p = jax.tree_util.tree_map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat)
    return new_p, AdamState(step=step, m=m, v=v)


# ==============================================================================
# Single-world Rollout (lax.scan over T_DEC decisions x ACT_EVERY ticks)
# ==============================================================================
def _kin_reward_jax(base_r, active, lineage, kin_weight):
    af = active.astype(jnp.float32)
    tot_r = jnp.zeros((N_LINEAGES,), jnp.float32).at[lineage].add(base_r * af)
    tot_n = jnp.zeros((N_LINEAGES,), jnp.float32).at[lineage].add(af)
    others_n = jnp.maximum(0.0, tot_n[lineage] - 1.0)
    others_m = jnp.where(others_n > 0.0, (tot_r[lineage] - base_r) / jnp.maximum(others_n, 1.0), 0.0)
    return base_r + kin_weight * others_m


def _kin_death_pen_jax(died, alive_now, lineage, kin_weight, death_val):
    nd = jnp.zeros((N_LINEAGES,), jnp.float32).at[lineage].add(died.astype(jnp.float32))
    na = jnp.zeros((N_LINEAGES,), jnp.float32).at[lineage].add(alive_now.astype(jnp.float32))
    d_in = nd[lineage]
    a_in = na[lineage]
    return jnp.where(alive_now & (d_in > 0) & (a_in > 0), d_in * kin_weight * death_val / jnp.maximum(a_in, 1.0), 0.0)


def rollout_one_world(
    params: dict[str, jnp.ndarray],
    ws: WorldState,
    h: jnp.ndarray,
    key: jnp.ndarray,
    t_dec: int,
    drives_on: float,
    kin_weight: float,
    channel_mode: int,
) -> tuple[WorldState, jnp.ndarray, dict[str, jnp.ndarray], jnp.ndarray]:
    """Run one world for `t_dec` semi-MDP decisions (= t_dec * ACT_EVERY ticks) inside lax.scan."""
    gamma = 0.99
    death_val = -100.0

    def dec_body(carry, _):
        ws_c, h_c, key_c = carry
        key_c, k_obs, k_act, k_sub = random.split(key_c, 4)

        obs, h_fr, h_mt, h_mk, adj_v = observe_and_hear_jax(ws_c, k_obs, channel_mode)
        st = _stages(ws_c.age, ws_c.lifespan)
        active = ws_c.alive & (st != EGG)
        has_tgt = adj_v >= 0

        out = net_step(params, obs, h_fr, h_mt, h_mk, h_c, has_tgt, drop_heard=False)
        # Exact counterfactual zeroed CIC on this decision
        out_z = net_step(params, obs, h_fr, h_mt, h_mk, h_c, has_tgt, drop_heard=True)
        p_f = jax.nn.softmax(out["int_lg"], axis=-1)
        p_z = jax.nn.softmax(out_z["int_lg"], axis=-1)
        cic_l1 = jnp.where(active & h_mk, jnp.abs(p_f - p_z).sum(axis=-1), 0.0)
        cic_cnt = (active & h_mk).astype(jnp.float32)

        # Sample actions & speech
        ka1, ka2, ka3, ka4 = random.split(k_act, 4)
        intent = random.categorical(ka1, out["int_lg"], axis=-1)
        arg_dir = random.categorical(ka2, out["dir_lg"], axis=-1)
        speak = random.uniform(ka3, (C_MAX,)) < jax.nn.sigmoid(out["say_gate"])
        frames = jnp.where(speak[:, None], out["say_mu"] + jnp.exp(out["say_ls"]) * random.normal(ka4, out["say_mu"].shape), 0.0)
        logp, _ = logp_entropy_jax(out, intent, arg_dir, speak, frames)

        h_next = jnp.where(active[:, None], out["h_new"], 0.0)

        # Set decisions & buffer speech for t+1 delivery
        em = speak & active & (channel_mode != 1)
        speech_cost = jnp.where(em, 0.0004 * (frames ** 2).sum(axis=-1), 0.0)
        ws_c = ws_c._replace(
            cur_intent=jnp.where(active, intent, ws_c.cur_intent),
            cur_dir=jnp.where(active, arg_dir, ws_c.cur_dir),
            cur_target=jnp.where(active, adj_v, -1),
            pend_speak=em,
            pend_frames=jnp.where(em[:, None], frames, 0.0),
            pend_y=ws_c.y,
            pend_x=ws_c.x,
            pend_lin=ws_c.lineage,
            total_utterances=ws_c.total_utterances + em.astype(jnp.int32).sum(),
        )

        # Inner loop: ACT_EVERY physics ticks accumulating exact SMDP return
        def sub_step(sc, j):
            ws_s, r_acc, done_acc, h_s, ks = sc
            ks, kt = random.split(ks)
            ec = jnp.where(j == 0, speech_cost, 0.0)
            ws_s, info = step_world_jax(ws_s, kt, ec)
            innate = drives_on * (
                info["conceived"].astype(jnp.float32) * 10.0
                + info["gave_birth"].astype(jnp.float32) * 10.0
                + jnp.where(info["feed_larva"], info["feed_amt"] * 5.0, 0.0)
            )
            base_r = info["pleasure"] - info["pain"] + innate
            tot_r = _kin_reward_jax(base_r, info["active_before"], ws_s.lineage, kin_weight)
            g_pow = gamma ** j
            r_acc = jnp.where(~done_acc, r_acc + g_pow * tot_r, r_acc)

            # Absorbing death value + Hamilton kin death penalty
            died = info["died"]
            r_acc = jnp.where(died & ~done_acc, r_acc + (gamma ** (j + 1)) * death_val, r_acc)
            kin_pen = _kin_death_pen_jax(died, ws_s.alive, ws_s.lineage, kin_weight, death_val)
            r_acc = jnp.where(~done_acc & ~died, r_acc + g_pow * kin_pen, r_acc)
            done_acc = done_acc | died
            h_s = jnp.where((died | info["born"])[:, None], 0.0, h_s)
            return (ws_s, r_acc, done_acc, h_s, ks), None

        (ws_c, r_tot, d_tot, h_next, _), _ = lax.scan(
            sub_step,
            (ws_c, jnp.zeros((C_MAX,), jnp.float32), jnp.zeros((C_MAX,), jnp.bool_), h_next, k_sub),
            jnp.arange(ACT_EVERY),
        )

        tr = {
            "obs": obs,
            "h_frames": h_fr,
            "h_meta": h_mt,
            "h_mask": h_mk,
            "has_tgt": has_tgt,
            "h_prev": h_c,
            "intent": intent,
            "arg_dir": arg_dir,
            "speak": speak.astype(jnp.float32),
            "frames": frames,
            "logp": logp,
            "value": out["value"],
            "valid": active,
            "reward": r_tot,
            "done": d_tot,
            "cic_l1": cic_l1,
            "cic_cnt": cic_cnt,
        }
        return (ws_c, h_next, key_c), tr

    (ws_f, h_f, key_f), traj = lax.scan(dec_body, (ws, h, key), None, length=t_dec)
    # Bootstrap value at end of rollout
    obs_b, hf_b, hm_b, hk_b, av_b = observe_and_hear_jax(ws_f, key_f, channel_mode)
    boot_v = net_step(params, obs_b, hf_b, hm_b, hk_b, h_f, av_b >= 0)["value"]
    return ws_f, h_f, traj, boot_v


# ==============================================================================
# Pure JAX Recurrent PPO Loss + GAE + Eccles Signal/Listen Biases
# ==============================================================================
def compute_gae_jax(rewards, values, dones, valid, boot_v, gamma_k, lam=0.95, scale=15.0):
    r_sc = jnp.clip(rewards / jnp.maximum(scale, 1.0), -10.0, 10.0)

    def body(carry, x):
        next_v, next_valid, last_gae = carry
        r_t, v_t, d_t, val_t = x
        nonterm = (~d_t & next_valid).astype(jnp.float32)
        delta = r_t + gamma_k * next_v * nonterm - v_t
        gae_t = jnp.where(val_t, delta + gamma_k * lam * nonterm * last_gae, 0.0)
        return (v_t, val_t, gae_t), gae_t

    _, adv_rev = lax.scan(
        body,
        (boot_v, jnp.ones_like(boot_v, dtype=jnp.bool_), jnp.zeros_like(boot_v)),
        (r_sc[::-1], values[::-1], dones[::-1], valid[::-1]),
    )
    adv = adv_rev[::-1]
    return adv, adv + values


def ppo_loss_fn(params, traj, adv, ret, signal_coef: float, listen_coef: float):
    """traj shapes: [W_batch, T_dec, C_MAX, ...] or [T_dec, C_MAX, ...]."""
    # Unroll GRU along time axis (-3 -> T_dec) using lax.scan!
    # Expects leading dims [..., T_dec, C_MAX, ...] -> reshape batch to B
    orig_shape = traj["valid"].shape  # [..., T, C]
    T = orig_shape[-2]
    C = orig_shape[-1]
    B = int(np.prod(orig_shape[:-2])) if len(orig_shape) > 2 else 1

    def flat_b(x):
        return x.reshape((B, T, C) + x.shape[len(orig_shape):]).transpose((1, 0, 2) + tuple(range(3, x.ndim - len(orig_shape) + 3))).reshape((T, B * C) + x.shape[len(orig_shape):])

    obs_t = flat_b(traj["obs"])
    hf_t = flat_b(traj["h_frames"])
    hm_t = flat_b(traj["h_meta"])
    hk_t = flat_b(traj["h_mask"])
    ht_t = flat_b(traj["has_tgt"])
    h0 = traj["h_prev"].reshape((B, T, C, D_HIDDEN))[:, 0].reshape((B * C, D_HIDDEN))
    done_t = flat_b(traj["done"])
    valid_t = flat_b(traj["valid"])

    def step_fn(h_c, inp):
        o, hf, hm, hk, ht, d_prev = inp
        h_in = jnp.where(d_prev[:, None], 0.0, h_c)
        out = net_step(params, o, hf, hm, hk, h_in, ht, drop_heard=False)
        out_cf = net_step(params, o, hf, hm, hk, h_in, ht, drop_heard=True)
        return out["h_new"], (out, out_cf)

    d_prev_t = jnp.concatenate([jnp.zeros((1, B * C), jnp.bool_), done_t[:-1]], axis=0)
    _, (outs, outs_cf) = lax.scan(step_fn, h0, (obs_t, hf_t, hm_t, hk_t, ht_t, d_prev_t))

    intent_t = flat_b(traj["intent"])
    dir_t = flat_b(traj["arg_dir"])
    spk_t = flat_b(traj["speak"])
    fr_t = flat_b(traj["frames"])
    old_lp = flat_b(traj["logp"])
    old_v = flat_b(traj["value"])
    adv_t = flat_b(adv)
    ret_t = flat_b(ret)

    vf = valid_t.astype(jnp.float32)
    cnt = jnp.maximum(vf.sum(), 1.0)
    logp, ent = logp_entropy_jax(outs, intent_t, dir_t, spk_t, fr_t)

    a_m = (adv_t * vf).sum() / cnt
    a_s = jnp.sqrt((((adv_t - a_m) ** 2) * vf).sum() / cnt + 1e-8)
    a_n = (adv_t - a_m) / a_s

    lr_ = jnp.clip(logp - old_lp, -15.0, 15.0)
    ratio = jnp.exp(lr_)
    pg = -jnp.minimum(ratio * a_n, jnp.clip(ratio, 0.8, 1.2) * a_n)
    pg_loss = (pg * vf).sum() / cnt

    v_new = outs["value"]
    v_cl = old_v + jnp.clip(v_new - old_v, -0.2, 0.2)
    v_loss = 0.5 * (jnp.maximum((v_new - ret_t) ** 2, (v_cl - ret_t) ** 2) * vf).sum() / cnt
    ent_m = (ent * vf).sum() / cnt

    # Self-prediction auxiliary loss (first 9 dims of next obs)
    tr_z = outs["tr"][:-1]
    int_oh = jax.nn.one_hot(intent_t[:-1], N_INTENTS)
    pr_h = jax.nn.gelu(jnp.concatenate([tr_z, int_oh], axis=-1) @ params["prd_w1"] + params["prd_b1"])
    pred = pr_h @ params["prd_w2"] + params["prd_b2"]
    pv = (valid_t[:-1] & valid_t[1:] & ~done_t[:-1]).astype(jnp.float32)
    pred_loss = ((((pred - obs_t[1:, :, :9]) ** 2).mean(axis=-1)) * pv).sum() / jnp.maximum(pv.sum(), 1.0)

    loss = pg_loss + 0.5 * v_loss - 0.01 * ent_m + 0.5 * pred_loss

    # Eccles et al. (2019) positive signalling & listening biases
    if signal_coef > 0.0:
        w = vf / cnt
        mu = outs["say_mu"]  # [T, BC, 64]
        mean_mu = (w[..., None] * mu).sum(axis=(0, 1))
        var_mu = (w[..., None] * (mu - mean_mu) ** 2).sum(axis=(0, 1))
        ls_vec = jnp.clip(params["say_ls"], math.log(0.05), math.log(1.0))
        sig_info = 0.5 * jnp.log1p(var_mu / jnp.exp(2.0 * ls_vec)).sum() / SPEECH_DIM
        pg_s = jnp.clip(jax.nn.sigmoid(outs["say_gate"]), 1e-6, 1.0 - 1e-6)
        p_bar = (w * pg_s).sum()
        h_bar = -(p_bar * jnp.log(jnp.clip(p_bar, 1e-6, 1.0 - 1e-6)) + (1.0 - p_bar) * jnp.log(jnp.clip(1.0 - p_bar, 1e-6, 1.0 - 1e-6)))
        h_exp = (w * (-(pg_s * jnp.log(pg_s) + (1.0 - pg_s) * jnp.log(1.0 - pg_s)))).sum()
        loss = loss - signal_coef * (sig_info + (h_bar - h_exp))

    if listen_coef > 0.0:
        heard_v = (hk_t & valid_t).astype(jnp.float32)
        p_m = jax.nn.softmax(outs["int_lg"], axis=-1)
        p_0 = jax.nn.softmax(outs_cf["int_lg"], axis=-1)
        l1 = (jnp.abs(p_m - p_0).sum(axis=-1) * heard_v).sum() / jnp.maximum(heard_v.sum(), 1.0)
        loss = loss - listen_coef * l1

    return loss, {"pg": pg_loss, "vf": v_loss, "ent": ent_m, "pred": pred_loss}


# ==============================================================================
# TPU v5e-8 Multi-Chip Experiment Orchestrator (pmap across ALL devices!)
# ==============================================================================
def paired_wilcoxon(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict[str, Any]:
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    out: dict[str, Any] = {
        "n": n,
        "a_mean": float(np.mean(a)), "a_std": float(np.std(a, ddof=1)) if n > 1 else 0.0,
        "b_mean": float(np.mean(b)), "b_std": float(np.std(b, ddof=1)) if n > 1 else 0.0,
        "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
        "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
        "p_wilcoxon": None,
    }
    if n >= 6 and np.any(d != 0):
        out["p_wilcoxon"] = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(2000, n), replace=True).mean(axis=1)
    out["ci95"] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
    return out


def extract_world_metrics(ws_batch: WorldState, cic_sum: np.ndarray, cic_cnt: np.ndarray, days: int) -> dict[str, np.ndarray]:
    # ws_batch has leading dims [N_dev, W_per_dev, ...] -> flatten to [W_tot, ...]
    def fl(arr):
        a = np.asarray(arr)
        return a.reshape((-1,) + a.shape[2:])

    at = fl(ws_batch.agent_ticks_alive).astype(np.float64)
    alive_end = fl(ws_batch.alive).sum(axis=-1).astype(np.float64)
    births = fl(ws_batch.total_births).astype(np.float64)
    deaths = fl(ws_batch.total_deaths).astype(np.float64)
    causes = fl(ws_batch.death_causes).astype(np.float64)
    concep = fl(ws_batch.total_conceptions).astype(np.float64)
    care = fl(ws_batch.total_care_larva).astype(np.float64)
    utts = fl(ws_batch.total_utterances).astype(np.float64)
    jh = fl(ws_batch.total_joint_hunts).astype(np.float64)
    cs = np.asarray(cic_sum).reshape(-1).astype(np.float64)
    cc = np.asarray(cic_cnt).reshape(-1).astype(np.float64)

    agent_days = at / float(TICKS_PER_DAY)
    return {
        "agent_days": agent_days,
        "n_alive_mean": agent_days / float(days),
        "n_alive_end": alive_end,
        "births": births,
        "deaths": deaths,
        "births_per_death": births / np.maximum(deaths, 1.0),
        "violence_deaths": causes[:, C_VIOL],
        "violence_share": causes[:, C_VIOL] / np.maximum(deaths, 1.0),
        "starvation_share": causes[:, C_STARV] / np.maximum(deaths, 1.0),
        "predator_share": causes[:, C_PRED] / np.maximum(deaths, 1.0),
        "conceptions": concep,
        "care_larva": care,
        "utterances": utts,
        "joint_hunts": jh,
        "cic_l1_zero": cs / np.maximum(cc, 1.0),
    }


def run_phylo_tpu(
    out_dir: Path,
    n_rounds: int = 8,
    worlds_per_chip: int = 32,
    days_per_round: int = 60,
) -> tuple[dict[str, jnp.ndarray], dict[str, Any]]:
    """Saturate ALL 8 TPU v5e chips via jax.pmap + jax.lax.pmean for phylogenetic pretraining!"""
    n_dev = jax.local_device_count()
    W_tot = n_dev * worlds_per_chip
    t_dec = 16  # 16 decisions = 64 ticks (1 world-day) per PPO update
    gamma_k = 0.99 ** ACT_EVERY

    print(f"[JAX-TPU PHYLO] Devices={n_dev} ({jax.devices()[0].device_kind}) | W_tot={W_tot} worlds | {n_rounds} rounds x {days_per_round}d", flush=True)

    params0 = init_net_params(random.PRNGKey(2026))
    opt0 = adam_init(params0)
    # Replicate params & optimizer across all TPU chips (compatible with JAX 0.4 .. 0.11+)
    p_rep = jax.tree_util.tree_map(lambda a: jnp.stack([jnp.asarray(a)] * n_dev, axis=0), params0)
    opt_rep = jax.tree_util.tree_map(lambda a: jnp.stack([jnp.asarray(a)] * n_dev, axis=0), opt0)

    @functools.partial(jax.pmap, axis_name="chip")
    def init_worlds_pmap(keys):
        return jax.vmap(init_world_jax)(keys)

    @functools.partial(jax.pmap, axis_name="chip")
    def train_chunk_pmap(params, opt_st, ws_b, h_b, keys_b):
        # Rollout W_per_chip worlds in parallel on each chip
        ws_b, h_b, traj, boot_v = jax.vmap(
            lambda w, h, k: rollout_one_world(params, w, h, k, t_dec, 1.0, 0.5, 0)
        )(ws_b, h_b, keys_b)
        adv, ret = jax.vmap(lambda r, v, d, va, bv: compute_gae_jax(r, v, d, va, bv, gamma_k))(
            traj["reward"], traj["value"], traj["done"], traj["valid"], boot_v
        )

        # 3 PPO epochs per day, averaging gradients across ALL 8 TPU chips via lax.pmean!
        def ppo_ep(carry, _):
            p_c, o_c = carry
            (loss, aux), grads = jax.value_and_grad(ppo_loss_fn, has_aux=True)(p_c, traj, adv, ret, 0.0, 0.0)
            grads = lax.pmean(grads, axis_name="chip")
            p_c, o_c = adam_update(p_c, grads, o_c, lr=3e-4)
            return (p_c, o_c), aux

        (params, opt_st), aux = lax.scan(ppo_ep, (params, opt_st), None, length=3)
        dec_cnt = traj["valid"].astype(jnp.int32).sum()
        return params, opt_st, ws_b, h_b, dec_cnt, jax.tree_util.tree_map(jnp.mean, aux)

    t0 = time.perf_counter()
    cum_dec = 0
    history = []

    for rnd in range(n_rounds):
        tr0 = time.perf_counter()
        seeds = np.arange(10000 + rnd * W_tot, 10000 + (rnd + 1) * W_tot).reshape(n_dev, worlds_per_chip)
        k_init = jax.vmap(jax.vmap(random.PRNGKey))(seeds)
        ws_b = init_worlds_pmap(k_init)
        h_b = jnp.zeros((n_dev, worlds_per_chip, C_MAX, D_HIDDEN), dtype=jnp.float32)

        rnd_dec = 0
        last_aux = {}
        for d in range(days_per_round):
            k_step = jax.vmap(jax.vmap(random.PRNGKey))(seeds * 1000 + d + 1)
            p_rep, opt_rep, ws_b, h_b, dcnt, aux = train_chunk_pmap(p_rep, opt_rep, ws_b, h_b, k_step)
            rnd_dec += int(np.asarray(dcnt).sum())
            if d == days_per_round - 1:
                last_aux = {k: float(np.asarray(v).mean()) for k, v in aux.items()}
        jax.block_until_ready(p_rep)
        dt = time.perf_counter() - tr0
        cum_dec += rnd_dec

        m = extract_world_metrics(ws_b, np.zeros((n_dev, worlds_per_chip)), np.ones((n_dev, worlds_per_chip)), days_per_round)
        row = {
            "round": rnd + 1,
            "elapsed_s": round(dt, 2),
            "world_days_per_s": round((W_tot * days_per_round) / max(dt, 1e-6), 1),
            "decisions_per_s": round(rnd_dec / max(dt, 1e-6), 1),
            "cum_decisions": cum_dec,
            "n_alive_mean": float(m["n_alive_mean"].mean()),
            "n_alive_end": float(m["n_alive_end"].mean()),
            "births_mean": float(m["births"].mean()),
            "conceptions_mean": float(m["conceptions"].mean()),
            "violence_share": float(m["violence_share"].mean()),
            "ent": last_aux.get("ent"),
            "pred": last_aux.get("pred"),
        }
        history.append(row)
        print(
            f"[PHYLO R{rnd+1}/{n_rounds}] {dt:5.1f}s | {row['world_days_per_s']:7.1f} w-days/s | "
            f"{row['decisions_per_s']:9.0f} dec/s | cum={cum_dec:,} | alive={row['n_alive_mean']:.2f} | "
            f"births={row['births_mean']:.2f} | viol={row['violence_share']:.3f} | ent={row['ent']:.2f}",
            flush=True,
        )

    prior = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), p_rep)
    np.savez(out_dir / "prior_jax_tpu.npz", **prior)
    return prior, {
        "n_devices": n_dev,
        "device_kind": jax.devices()[0].device_kind,
        "worlds_total": W_tot,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "cum_decisions": cum_dec,
        "rounds": history,
    }


def run_independent_condition_tpu(
    name: str,
    prior: dict[str, jnp.ndarray] | None,
    seeds: np.ndarray,           # [N_dev, W_per_dev]
    days: int,
    drives_on: float,
    kin_weight: float,
    channel_mode: int,
    learn: bool,
    signal_coef: float = 0.0,
    listen_coef: float = 0.0,
    reset_comm: bool = True,
) -> dict[str, np.ndarray]:
    """Run strictly INDEPENDENT per-world networks (1 net + 1 Adam per seed!) in parallel
    across all 8 TPU chips via pmap(vmap(...)) -> 100% statistically independent paired seeds!"""
    n_dev, w_per = seeds.shape
    t_dec = 16
    gamma_k = 0.99 ** ACT_EVERY

    # Build independent initial params per seed [n_dev, w_per, ...]
    def make_p(seed_i):
        k1, k2 = random.split(random.PRNGKey(seed_i * 1009 + 7))
        if prior is None:
            return init_net_params(k1)
        pr_j = jax.tree_util.tree_map(jnp.asarray, prior)
        return reset_comm_params(pr_j, k2) if reset_comm else pr_j

    @functools.partial(jax.pmap, axis_name="chip")
    def init_ind(seed_row):
        ws = jax.vmap(lambda s: init_world_jax(random.PRNGKey(s)))(seed_row)
        ps = jax.vmap(make_p)(seed_row)
        os_ = jax.vmap(adam_init)(ps)
        return ws, ps, os_

    @functools.partial(jax.pmap, axis_name="chip")
    def step_ind(ps, os_, ws, h, keys):
        def one_world(p, o, w, hc, k):
            w, hc, traj, bv = rollout_one_world(p, w, hc, k, t_dec, drives_on, kin_weight, channel_mode)
            cs = traj["cic_l1"].sum()
            cc = traj["cic_cnt"].sum()
            if learn:
                adv, ret = compute_gae_jax(traj["reward"], traj["value"], traj["done"], traj["valid"], bv, gamma_k)
                def ep(c_, _):
                    pc, oc = c_
                    (_, _), g = jax.value_and_grad(ppo_loss_fn, has_aux=True)(pc, traj, adv, ret, signal_coef, listen_coef)
                    return adam_update(pc, g, oc, lr=3e-4), None
                (p, o), _ = lax.scan(ep, (p, o), None, length=3)
            return p, o, w, hc, cs, cc
        return jax.vmap(one_world)(ps, os_, ws, h, keys)

    t0 = time.perf_counter()
    ws_b, ps_b, os_b = init_ind(seeds)
    h_b = jnp.zeros((n_dev, w_per, C_MAX, D_HIDDEN), dtype=jnp.float32)
    cic_s = np.zeros((n_dev, w_per), dtype=np.float64)
    cic_c = np.zeros((n_dev, w_per), dtype=np.float64)

    for d in range(days):
        k_d = jax.vmap(jax.vmap(random.PRNGKey))(seeds * 10000 + d + 1)
        ps_b, os_b, ws_b, h_b, cs, cc = step_ind(ps_b, os_b, ws_b, h_b, k_d)
        cic_s += np.asarray(cs)
        cic_c += np.asarray(cc)
    jax.block_until_ready(ws_b)
    dt = time.perf_counter() - t0
    m = extract_world_metrics(ws_b, cic_s, cic_c, days)
    print(
        f"[ABL-TPU {name:20s}] {dt:5.1f}s | alive={m['n_alive_mean'].mean():5.2f}±{m['n_alive_mean'].std():4.2f} | "
        f"b/d={m['births_per_death'].mean():.3f} | viol={m['violence_share'].mean():.3f} | "
        f"cic_l1={m['cic_l1_zero'].mean():.4f} | jh={m['joint_hunts'].mean():.2f}",
        flush=True,
    )
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="vel_jax_out")
    ap.add_argument("--phylo-rounds", type=int, default=8)
    ap.add_argument("--phylo-worlds-per-chip", type=int, default=32)
    ap.add_argument("--phylo-days", type=int, default=60)
    ap.add_argument("--ablation-worlds-per-chip", type=int, default=4)  # 8 chips * 4 = 32 paired independent seeds!
    ap.add_argument("--ablation-days", type=int, default=90)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_dev = jax.local_device_count()
    print(f"=== VEL-JAX-TPU | {n_dev}x {jax.devices()[0].device_kind} ===", flush=True)

    # 1. Phylogenetic species prior on ALL TPU chips
    prior, phylo_summary = run_phylo_tpu(
        out_dir,
        n_rounds=args.phylo_rounds,
        worlds_per_chip=args.phylo_worlds_per_chip,
        days_per_round=args.phylo_days,
    )

    # 2. Full 7-Condition Paired Ablations + Emergent Communication Iteration (Eccles vs Scrambled)
    # 8 chips x 4 worlds/chip = 32 INDEPENDENT paired seeds!
    w_per = args.ablation_worlds_per_chip
    n_seeds = n_dev * w_per
    eval_seeds = np.arange(50000, 50000 + n_seeds, dtype=np.int32).reshape(n_dev, w_per)

    specs = {
        "core":                 dict(prior=prior, drives=1.0, kin=0.5, ch=0, learn=True,  sig=0.0,  lis=0.0),
        "no_prior":             dict(prior=None,  drives=1.0, kin=0.5, ch=0, learn=True,  sig=0.0,  lis=0.0),
        "no_drives":            dict(prior=prior, drives=0.0, kin=0.5, ch=0, learn=True,  sig=0.0,  lis=0.0),
        "no_kin":               dict(prior=prior, drives=1.0, kin=0.0, ch=0, learn=True,  sig=0.0,  lis=0.0),
        "silent":               dict(prior=prior, drives=1.0, kin=0.5, ch=1, learn=True,  sig=0.0,  lis=0.0),
        "scrambled":            dict(prior=prior, drives=1.0, kin=0.5, ch=2, learn=True,  sig=0.0,  lis=0.0),
        "frozen":               dict(prior=prior, drives=1.0, kin=0.5, ch=0, learn=False, sig=0.0,  lis=0.0),
        "random_frozen":        dict(prior=None,  drives=1.0, kin=0.5, ch=0, learn=False, sig=0.0,  lis=0.0),
        "core_eccles":          dict(prior=prior, drives=1.0, kin=0.5, ch=0, learn=True,  sig=0.08, lis=0.08),
        "scrambled_eccles":     dict(prior=prior, drives=1.0, kin=0.5, ch=2, learn=True,  sig=0.08, lis=0.08),
    }

    conds: dict[str, dict[str, np.ndarray]] = {}
    for name, sp in specs.items():
        conds[name] = run_independent_condition_tpu(
            name,
            prior=sp["prior"],
            seeds=eval_seeds,
            days=args.ablation_days,
            drives_on=sp["drives"],
            kin_weight=sp["kin"],
            channel_mode=sp["ch"],
            learn=sp["learn"],
            signal_coef=sp["sig"],
            listen_coef=sp["lis"],
            reset_comm=True,
        )

    # 3. Pre-registered Claims + Eccles Communication Comparisons (paired Wilcoxon on N=n_seeds!)
    claims = {
        "eval_prior_vs_random_frozen_survival": paired_wilcoxon(conds["frozen"]["n_alive_mean"], conds["random_frozen"]["n_alive_mean"], 0),
        "claim1_prior_vs_no_prior_survival":    paired_wilcoxon(conds["core"]["n_alive_mean"], conds["no_prior"]["n_alive_mean"], 1),
        "claim2_drives_vs_no_drives_bpd":       paired_wilcoxon(conds["core"]["births_per_death"], conds["no_drives"]["births_per_death"], 2),
        "claim3_kin_vs_no_kin_violence":        paired_wilcoxon(conds["core"]["violence_share"], conds["no_kin"]["violence_share"], 3),
        "claim4_sleep_ppo_vs_frozen_survival":  paired_wilcoxon(conds["core"]["n_alive_mean"], conds["frozen"]["n_alive_mean"], 4),
        "claim5a_field_vs_silent_cic":          paired_wilcoxon(conds["core"]["cic_l1_zero"], conds["silent"]["cic_l1_zero"], 5),
        "claim5b_field_vs_scrambled_survival":  paired_wilcoxon(conds["core"]["n_alive_mean"], conds["scrambled"]["n_alive_mean"], 6),
        "iter3_eccles_vs_core_cic":             paired_wilcoxon(conds["core_eccles"]["cic_l1_zero"], conds["core"]["cic_l1_zero"], 7),
        "iter3_eccles_vs_scrambled_survival":   paired_wilcoxon(conds["core_eccles"]["n_alive_mean"], conds["scrambled_eccles"]["n_alive_mean"], 8),
        "iter3_eccles_vs_scrambled_cic":        paired_wilcoxon(conds["core_eccles"]["cic_l1_zero"], conds["scrambled_eccles"]["cic_l1_zero"], 9),
    }

    summary = {
        "n_devices": n_dev,
        "device_kind": jax.devices()[0].device_kind,
        "n_paired_seeds": int(n_seeds),
        "ablation_days": args.ablation_days,
        "phylo": phylo_summary,
        "conditions_summary": {
            k: {mk: {"mean": float(mv.mean()), "std": float(mv.std(ddof=1))} for mk, mv in v.items()}
            for k, v in conds.items()
        },
        "conditions_per_world": {
            k: {mk: mv.tolist() for mk, mv in v.items()}
            for k, v in conds.items()
        },
        "claims": claims,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PRE-REGISTERED CLAIMS (N=%d paired seeds) ===" % n_seeds, flush=True)
    for cname, res in claims.items():
        print(
            f"  {cname:40s}: A={res['a_mean']:.4f} vs B={res['b_mean']:.4f} | "
            f"diff={res['mean_diff']:+.4f} | W={res['wins']}/{res['n']} | p={res['p_wilcoxon']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
