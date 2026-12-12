"""Batched GPU-accelerated Vel World (PyTorch CUDA).

Faithfully implements the physics, climate, dual-moon sky, 8-substance + 40-reaction
chemistry, logistic ecology, herbivore/predator fauna, 32-gene diploid-crossover genome,
homeostatic pleasure/pain, all 16 intents (including 12-tick mutual-consent mating,
larva-only feeding tracking, cooperative large-herbivore hunting, violence tracking),
and zero-string vectorized observations for W parallel worlds on CUDA.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    ADULT,
    CAUSE_IDX,
    CAVE,
    EGG,
    ELDER,
    ENERGY_SET,
    G,
    INTENT_IDX,
    LAND,
    LARVA,
    MATE_WINDOW,
    MEAT_LARGE,
    MEAT_SMALL,
    N_CAUSES,
    N_CELL_TYPES,
    N_PROPS,
    NEIGHBORS_DX,
    NEIGHBORS_DY,
    PK_HERB_LARGE,
    PK_HERB_SMALL,
    PK_MEAT,
    PK_NORTH,
    PK_PAD,
    PK_PLANT,
    PK_PREDATOR,
    PK_SALT,
    PK_SUB0,
    PK_VEL,
    PK_WATER,
    POND,
    PROP_FUEL,
    PROP_INSULATION,
    PROP_MEDICINE,
    PROP_NUTRITION,
    PROP_SALT,
    PROP_TOXICITY,
    RIVER,
    ROCK,
    SALT_SET,
    SCALE_PLEASURE,
    SEA,
    SENSE_CHEM,
    SENSE_ORIENT,
    SENSE_TOUCH,
    SENSE_VIB,
    TRAIT_RANGES,
    WorldConfigGPU,
)


def _value_noise_2d(rng: np.random.Generator, size: int, octaves: int = 5, base_cells: int = 6) -> np.ndarray:
    """Fast smooth multi-octave 2D value noise in [0, 1]."""
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    for o in range(octaves):
        cells = min(size, base_cells * (2 ** o))
        grid = rng.random((cells + 1, cells + 1), dtype=np.float32)
        ys = np.linspace(0, cells - 1e-5, size)
        xs = np.linspace(0, cells - 1e-5, size)
        yi = ys.astype(np.int32)
        xi = xs.astype(np.int32)
        fy = (ys - yi)[:, None]
        fx = (xs - xi)[None, :]
        # Smoothstep
        sy = fy * fy * (3.0 - 2.0 * fy)
        sx = fx * fx * (3.0 - 2.0 * fx)
        v00 = grid[yi[:, None], xi[None, :]]
        v10 = grid[yi[:, None] + 1, xi[None, :]]
        v01 = grid[yi[:, None], xi[None, :] + 1]
        v11 = grid[yi[:, None] + 1, xi[None, :] + 1]
        top = v00 * (1.0 - sx) + v01 * sx
        bot = v10 * (1.0 - sx) + v11 * sx
        acc += amp * (top * (1.0 - sy) + bot * sy)
        amp_sum += amp
        amp *= 0.5
    acc /= max(amp_sum, 1e-6)
    mn, mx = float(acc.min()), float(acc.max())
    return (acc - mn) / max(mx - mn, 1e-6)


def _generate_world_cpu(seed: int, cfg: WorldConfigGPU) -> dict[str, np.ndarray]:
    """Deterministically generate terrain, resources, chemistry, and initial fauna/Vel for one seed."""
    rng = np.random.default_rng(seed)
    n = cfg.grid_size

    # 1. Elevation & island falloff
    elev = _value_noise_2d(rng, n, octaves=5, base_cells=6)
    yy, xx = np.mgrid[0:n, 0:n]
    cy, cx = (yy - n * 0.5) / (n * 0.5), (xx - n * 0.5) / (n * 0.5)
    r2 = np.clip(cy * cy + cx * cx, 0.0, 2.0)
    elev = np.clip(elev * (1.15 - 0.45 * r2), 0.0, 1.0)

    sea_thr = float(np.quantile(elev, cfg.sea_fraction))
    rock_thr = float(np.quantile(elev, cfg.rock_height_quantile))

    cell = np.full((n, n), LAND, dtype=np.int64)
    cell[elev <= sea_thr] = SEA
    cell[elev >= rock_thr] = ROCK

    # Rivers: carve 3-4 winding paths from high rock to sea
    n_rivers = max(2, n // 40)
    high_pts = np.argwhere(elev > rock_thr * 0.92)
    for _ in range(n_rivers):
        if len(high_pts) == 0:
            break
        ry, rx = high_pts[rng.integers(len(high_pts))]
        for _step in range(n * 2):
            if cell[ry, rx] == SEA:
                break
            cell[ry, rx] = RIVER
            best_e = elev[ry, rx]
            by, bx = ry, rx
            for dy, dx in zip(NEIGHBORS_DY, NEIGHBORS_DX):
                ny, nx = ry + dy, rx + dx
                if 0 <= ny < n and 0 <= nx < n and elev[ny, nx] < best_e:
                    best_e = elev[ny, nx]
                    by, bx = ny, nx
            if (by, bx) == (ry, rx):
                # Small pond in local basin
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = ry + dy, rx + dx
                        if 0 <= ny < n and 0 <= nx < n and cell[ny, nx] == LAND:
                            cell[ny, nx] = POND
                break
            ry, rx = by, bx

    # Extra ponds in low depressions
    low_land = (cell == LAND) & (elev < sea_thr + 0.06)
    pond_noise = _value_noise_2d(rng, n, octaves=3, base_cells=10)
    cell[low_land & (pond_noise > 0.74)] = POND

    # Caves in rock cells
    rock_mask = cell == ROCK
    caves = rock_mask & (rng.random((n, n)) < cfg.cave_density * 2.5)
    cell[caves] = CAVE

    water_mask = (cell == SEA) | (cell == RIVER) | (cell == POND)

    # Fertility
    fert_noise = _value_noise_2d(rng, n, octaves=4, base_cells=8)
    fertility = np.where(cell == LAND, np.clip(0.35 + 0.65 * fert_noise, 0.0, 1.0), 0.0).astype(np.float32)

    # Salt deposits (coastal + mineral deposits)
    salt_cap = np.zeros((n, n), dtype=np.float32)
    # Coastal salt near sea
    sea_dilated = np.zeros((n, n), dtype=bool)
    for dy, dx in zip(NEIGHBORS_DY, NEIGHBORS_DX):
        shifted = np.roll(np.roll(cell == SEA, dy, axis=0), dx, axis=1)
        sea_dilated |= shifted
    salt_cap[sea_dilated & (cell == LAND)] = 0.6
    land_pts = np.argwhere((cell == LAND) | (cell == ROCK))
    for _ in range(cfg.salt_deposits):
        if len(land_pts) == 0:
            break
        sy, sx = land_pts[rng.integers(len(land_pts))]
        r = cfg.salt_deposit_radius
        y0, y1 = max(0, sy - r), min(n, sy + r + 1)
        x0, x1 = max(0, sx - r), min(n, sx + r + 1)
        dy = np.arange(y0, y1)[:, None] - sy
        dx = np.arange(x0, x1)[None, :] - sx
        d = np.sqrt(dy * dy + dx * dx)
        dep = np.clip(1.0 - d / (r + 0.5), 0.0, 1.0) * 2.5
        salt_cap[y0:y1, x0:x1] = np.maximum(salt_cap[y0:y1, x0:x1], dep.astype(np.float32))

    # Magnetic anomalies
    mag_angle = np.zeros((n, n), dtype=np.float32)
    for _ in range(cfg.magnetic_anomalies):
        ay, ax = rng.integers(0, n), rng.integers(0, n)
        strength = float(rng.uniform(-1.2, 1.2))
        d2 = (yy - ay) ** 2 + (xx - ax) ** 2
        mag_angle += (strength * np.exp(-d2 / (2.0 * 10.0 * 10.0))).astype(np.float32)

    # Initial plants, algae, substances
    plants = (fertility * cfg.plant_capacity * rng.uniform(0.35, 0.75, size=(n, n))).astype(np.float32)
    algae = np.where(water_mask, cfg.algae_capacity * rng.uniform(0.3, 0.7, size=(n, n)), 0.0).astype(np.float32)
    sub_cap = np.zeros((cfg.n_base, n, n), dtype=np.float32)
    for k in range(cfg.n_base):
        sn = _value_noise_2d(rng, n, octaves=3, base_cells=6)
        sub_cap[k] = np.where(sn > 0.62, (sn - 0.62) * 3.0 * cfg.base_abundance, 0.0).astype(np.float32)

    # Chemistry: 8 base + 40 reactions (layers 20, 14, 6)
    n_tot = cfg.n_base + cfg.n_reactions
    chem_props = np.zeros((n_tot, N_PROPS), dtype=np.float32)
    # Base substances have varied sparse properties (including fuel, insulation, medicine, nutrition)
    for k in range(cfg.n_base):
        p = rng.uniform(0.0, 0.55, size=N_PROPS).astype(np.float32)
        p[k % N_PROPS] = float(rng.uniform(0.5, 0.85))
        chem_props[k] = p
    # Reaction lookup table [n_tot, n_tot] -> product id (-1 if none)
    rxn_prod = np.full((n_tot, n_tot), -1, dtype=np.int64)
    rxn_need_fire = np.zeros((n_tot, n_tot), dtype=bool)
    prod_id = cfg.n_base
    pool_max = cfg.n_base
    for layer_n in cfg.layer_sizes:
        layer_start = prod_id
        for _ in range(layer_n):
            if prod_id >= n_tot:
                break
            for _tries in range(50):
                a = int(rng.integers(0, pool_max))
                b = int(rng.integers(0, pool_max))
                if a > b:
                    a, b = b, a
                if rxn_prod[a, b] < 0:
                    rxn_prod[a, b] = prod_id
                    rxn_prod[b, a] = prod_id
                    need_f = bool(rng.random() < 0.25)
                    rxn_need_fire[a, b] = need_f
                    rxn_need_fire[b, a] = need_f
                    # Product enhances properties
                    base_mix = 0.55 * (chem_props[a] + chem_props[b]) + rng.uniform(-0.05, 0.25, size=N_PROPS)
                    chem_props[prod_id] = np.clip(base_mix, 0.0, 1.0).astype(np.float32)
                    prod_id += 1
                    break
        pool_max = max(pool_max, prod_id)

    # Spawn founding Vel cluster on fertile land near coast/salt (matching vel-world)
    fertile_pts = np.argwhere((cell == LAND) & (fertility > 0.45))
    if len(fertile_pts) == 0:
        fertile_pts = np.argwhere(~water_mask)
    anchor = fertile_pts[rng.integers(len(fertile_pts))]
    vel_y = np.zeros(cfg.max_agents, dtype=np.int64)
    vel_x = np.zeros(cfg.max_agents, dtype=np.int64)
    vel_alive = np.zeros(cfg.max_agents, dtype=bool)
    vel_sex = np.zeros(cfg.max_agents, dtype=np.int64)
    vel_lin = np.zeros(cfg.max_agents, dtype=np.int64)
    vel_age = np.zeros(cfg.max_agents, dtype=np.int64)
    vel_genome = np.full((cfg.max_agents, 32), 0.5, dtype=np.float32)

    n0 = min(cfg.n_init, cfg.max_agents)
    # 4 founding lineages with slight spatial clustering
    for i in range(n0):
        lin = i % cfg.n_lineages
        # Offset per lineage within ~6 cells of anchor so kin interact immediately
        ly = int(np.clip(anchor[0] + (lin // 2 - 0.5) * 4 + rng.integers(-3, 4), 1, n - 2))
        lx = int(np.clip(anchor[1] + (lin % 2 - 0.5) * 4 + rng.integers(-3, 4), 1, n - 2))
        if water_mask[ly, lx]:
            ly, lx = int(anchor[0]), int(anchor[1])
        vel_alive[i] = True
        vel_y[i] = ly
        vel_x[i] = lx
        vel_sex[i] = i % 2
        vel_lin[i] = lin
        # Adults start right past larva stage (matching vel-world founders)
        vel_age[i] = (cfg.egg_days + cfg.larva_days + int(rng.integers(5, 25))) * cfg.ticks_per_day
        vel_genome[i] = np.clip(0.5 + 0.15 * rng.standard_normal(32), 0.0, 1.0).astype(np.float32)

    # Herbivores
    herb_alive = np.zeros(cfg.max_herbs, dtype=bool)
    herb_y = np.zeros(cfg.max_herbs, dtype=np.int64)
    herb_x = np.zeros(cfg.max_herbs, dtype=np.int64)
    herb_e = np.zeros(cfg.max_herbs, dtype=np.float32)
    herb_large = np.zeros(cfg.max_herbs, dtype=bool)
    nh = min(cfg.herb_init, cfg.max_herbs)
    if len(fertile_pts) > 0 and nh > 0:
        pick = fertile_pts[rng.integers(len(fertile_pts), size=nh)]
        herb_alive[:nh] = True
        herb_y[:nh] = pick[:, 0]
        herb_x[:nh] = pick[:, 1]
        herb_e[:nh] = rng.uniform(0.9, 1.8, size=nh).astype(np.float32)
        herb_large[:nh] = rng.random(nh) < cfg.herb_large_fraction

    # Predators (spawn away from initial Vel anchor so founders don't get wiped on tick 1)
    pred_alive = np.zeros(cfg.max_preds, dtype=bool)
    pred_y = np.zeros(cfg.max_preds, dtype=np.int64)
    pred_x = np.zeros(cfg.max_preds, dtype=np.int64)
    pred_e = np.zeros(cfg.max_preds, dtype=np.float32)
    pred_hp = np.ones(cfg.max_preds, dtype=np.float32)
    land_far = fertile_pts[
        ((fertile_pts[:, 0] - anchor[0]) ** 2 + (fertile_pts[:, 1] - anchor[1]) ** 2) > 14 ** 2
    ]
    if len(land_far) == 0:
        land_far = fertile_pts
    np_ = min(cfg.pred_init, cfg.max_preds)
    if len(land_far) > 0 and np_ > 0:
        pick = land_far[rng.integers(len(land_far), size=np_)]
        pred_alive[:np_] = True
        pred_y[:np_] = pick[:, 0]
        pred_x[:np_] = pick[:, 1]
        pred_e[:np_] = rng.uniform(1.2, 2.2, size=np_).astype(np.float32)

    drought_phase = float(rng.uniform(0.0, cfg.drought_period_years))

    return dict(
        elev=elev.astype(np.float32),
        cell=cell,
        water_mask=water_mask,
        fertility=fertility,
        salt_cap=salt_cap,
        mag_angle=mag_angle,
        plants=plants,
        algae=algae,
        sub_cap=sub_cap,
        chem_props=chem_props,
        rxn_prod=rxn_prod,
        rxn_need_fire=rxn_need_fire,
        vel_alive=vel_alive,
        vel_y=vel_y,
        vel_x=vel_x,
        vel_sex=vel_sex,
        vel_lin=vel_lin,
        vel_age=vel_age,
        vel_genome=vel_genome,
        herb_alive=herb_alive,
        herb_y=herb_y,
        herb_x=herb_x,
        herb_e=herb_e,
        herb_large=herb_large,
        pred_alive=pred_alive,
        pred_y=pred_y,
        pred_x=pred_x,
        pred_e=pred_e,
        pred_hp=pred_hp,
        drought_phase=np.array(drought_phase, dtype=np.float32),
    )


class BatchedVelWorldGPU:
    """Vectorized GPU simulation of W independent Vel worlds in parallel."""

    G_CONT_DIM = 36   # global continuous vector size (includes 7 intero + pain/pleasure at [0..8])
    P_CONT_DIM = 8    # per-percept continuous features

    def __init__(self, seeds: Sequence[int], cfg: WorldConfigGPU, device: str | torch.device = "cuda"):
        self.cfg = cfg
        self.W = len(seeds)
        self.seeds = [int(s) for s in seeds]
        self.H = cfg.grid_size
        self.C = cfg.max_agents
        self.device = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")

        # Deterministic per-run GPU RNG derived from seeds
        rng_seed = 0
        for s in self.seeds:
            rng_seed = (rng_seed * 1_000_003 ^ (s + 0x9E3779B9)) & 0x7FFFFFFF
        self.gen = torch.Generator(device=self.device).manual_seed(rng_seed or 1337)

        # Build initial numpy grids/states per world and transfer once to GPU
        raws = [_generate_world_cpu(s, cfg) for s in self.seeds]
        def stack(k: str, dtype: torch.dtype) -> torch.Tensor:
            arr = np.stack([r[k] for r in raws], axis=0)
            return torch.as_tensor(arr, dtype=dtype, device=self.device)

        self.elev = stack("elev", torch.float32)               # [W, H, H]
        self.cell = stack("cell", torch.long)                  # [W, H, H]
        self.water_mask = stack("water_mask", torch.bool)      # [W, H, H]
        self.cave_mask = self.cell == CAVE                     # [W, H, H]
        self.rock_mask = (self.cell == ROCK) | self.cave_mask
        self.pond_river_mask = (self.cell == POND) | (self.cell == RIVER)
        self.fertility = stack("fertility", torch.float32)     # [W, H, H]
        self.salt_cap = stack("salt_cap", torch.float32)       # [W, H, H]
        self.salt_state = self.salt_cap.clone()                # [W, H, H]
        self.mag_angle = stack("mag_angle", torch.float32)     # [W, H, H]
        self.plants = stack("plants", torch.float32)           # [W, H, H]
        self.cultivated = torch.zeros_like(self.plants)        # [W, H, H]
        self.algae = stack("algae", torch.float32)             # [W, H, H]
        self.meat = torch.zeros_like(self.plants)              # [W, H, H]
        self.parasite = torch.zeros_like(self.plants)          # [W, H, H]
        self.shelter = torch.zeros_like(self.plants)           # [W, H, H]
        self.fire = torch.zeros((self.W, self.H, self.H), dtype=torch.int32, device=self.device)
        self.sub_cap = stack("sub_cap", torch.float32)         # [W, 8, H, H]
        self.substances = self.sub_cap.clone()                 # [W, 8, H, H]
        self.chem_props = stack("chem_props", torch.float32)   # [W, 48, 8]
        self.rxn_prod = stack("rxn_prod", torch.long)          # [W, 48, 48]
        self.rxn_need_fire = stack("rxn_need_fire", torch.bool)# [W, 48, 48]
        self.drought_phase = stack("drought_phase", torch.float32)  # [W]

        # Precompute neighbor offsets & 7x7 olfactory kernel offsets
        self.nb_dy = torch.tensor(NEIGHBORS_DY, dtype=torch.long, device=self.device)
        self.nb_dx = torch.tensor(NEIGHBORS_DX, dtype=torch.long, device=self.device)
        self.compass_ang = torch.arange(8, dtype=torch.float32, device=self.device) * (math.pi / 4.0)
        oy, ox = torch.meshgrid(
            torch.arange(-3, 4, device=self.device),
            torch.arange(-3, 4, device=self.device),
            indexing="ij",
        )
        self.patch_dy = oy.reshape(-1)  # [49]
        self.patch_dx = ox.reshape(-1)  # [49]
        self.patch_dist = torch.sqrt(self.patch_dy.float() ** 2 + self.patch_dx.float() ** 2)  # [49]
        self.patch_ang = torch.atan2(-self.patch_dy.float(), self.patch_dx.float())            # [49]
        self.world_arange = torch.arange(self.W, device=self.device)
        self.slot_arange = torch.arange(self.C, device=self.device)

        # Agent tensors [W, C]
        self.alive = stack("vel_alive", torch.bool)
        self.y = stack("vel_y", torch.long)
        self.x = stack("vel_x", torch.long)
        self.heading = torch.randint(0, 8, (self.W, self.C), generator=self.gen, device=self.device, dtype=torch.long)
        self.move_progress = torch.zeros((self.W, self.C), dtype=torch.float32, device=self.device)
        self.energy = torch.full((self.W, self.C), 0.75, dtype=torch.float32, device=self.device)
        self.salt = torch.full((self.W, self.C), 0.70, dtype=torch.float32, device=self.device)
        self.integrity = torch.ones((self.W, self.C), dtype=torch.float32, device=self.device)
        self.core_temp = torch.full((self.W, self.C), cfg.core_temp_set, dtype=torch.float32, device=self.device)
        self.age = stack("vel_age", torch.long)
        self.sex = stack("vel_sex", torch.long)
        self.lineage = stack("vel_lin", torch.long)
        self.generation = torch.zeros((self.W, self.C), dtype=torch.long, device=self.device)
        self.pregnant_until = torch.full((self.W, self.C), -1, dtype=torch.long, device=self.device)
        self.mate_cooldown = torch.zeros((self.W, self.C), dtype=torch.long, device=self.device)
        self.parasite_load = torch.zeros((self.W, self.C), dtype=torch.float32, device=self.device)
        self.calm = torch.zeros((self.W, self.C), dtype=torch.bool, device=self.device)
        self.genome = stack("vel_genome", torch.float32)       # [W, C, 32]
        self.partner_genome = self.genome.clone()              # [W, C, 32]
        self.inventory = torch.full((self.W, self.C, cfg.inventory_slots), -1, dtype=torch.long, device=self.device)

        # Express phenotypes
        self._express_pheno()

        # Lifespan in ticks from genome
        self.lifespan = (self.ph_lifespan * cfg.ticks_per_season).long()

        # Mutual-consent mating proposal timestamps [W, C, C]
        self.mate_props = torch.full((self.W, self.C, self.C), -10**9, dtype=torch.long, device=self.device)

        # Homeostatic drive memory
        self.drive_prev = self._compute_drive_discomfort()
        self.pleasure = torch.zeros((self.W, self.C), dtype=torch.float32, device=self.device)
        self.pain = torch.zeros((self.W, self.C), dtype=torch.float32, device=self.device)

        # Action persistence & last-action outcome
        self.cur_intent = torch.full((self.W, self.C), INTENT_IDX["intent/rest"], dtype=torch.long, device=self.device)
        self.cur_dir = torch.zeros((self.W, self.C), dtype=torch.long, device=self.device)
        self.cur_slot = torch.zeros((self.W, self.C), dtype=torch.long, device=self.device)
        self.cur_slot2 = torch.ones((self.W, self.C), dtype=torch.long, device=self.device)
        self.cur_sub = torch.zeros((self.W, self.C), dtype=torch.long, device=self.device)
        self.cur_target_slot = torch.full((self.W, self.C), -1, dtype=torch.long, device=self.device)
        self.cur_target_stage = torch.full((self.W, self.C), -1, dtype=torch.long, device=self.device)

        self.last_ok = torch.zeros((self.W, self.C), dtype=torch.bool, device=self.device)
        self.last_moved = torch.zeros((self.W, self.C), dtype=torch.bool, device=self.device)
        self.last_feed_amt = torch.zeros((self.W, self.C), dtype=torch.float32, device=self.device)
        self.last_feed_target_larva = torch.zeros((self.W, self.C), dtype=torch.bool, device=self.device)
        self.last_conceived = torch.zeros((self.W, self.C), dtype=torch.bool, device=self.device)
        self.last_gave_birth = torch.zeros((self.W, self.C), dtype=torch.bool, device=self.device)

        # Fauna tensors
        self.herb_alive = stack("herb_alive", torch.bool)
        self.herb_y = stack("herb_y", torch.long)
        self.herb_x = stack("herb_x", torch.long)
        self.herb_e = stack("herb_e", torch.float32)
        self.herb_large = stack("herb_large", torch.bool)

        self.pred_alive = stack("pred_alive", torch.bool)
        self.pred_y = stack("pred_y", torch.long)
        self.pred_x = stack("pred_x", torch.long)
        self.pred_e = stack("pred_e", torch.float32)
        self.pred_hp = stack("pred_hp", torch.float32)

        # Cached observation pointer mapping [W, C, P_max] -> Vel slot (-1 if not a Vel percept)
        self.obs_ref_slot = torch.full((self.W, self.C, cfg.p_max), -1, dtype=torch.long, device=self.device)
        self.obs_ref_stage = torch.full((self.W, self.C, cfg.p_max), -1, dtype=torch.long, device=self.device)

        # Climate & Sky state
        self.tick = 0
        self.temp_field = torch.full((self.W, self.H, self.H), cfg.mean_temp, dtype=torch.float32, device=self.device)
        self.humidity = torch.full((self.W,), cfg.base_humidity, dtype=torch.float32, device=self.device)
        self._refresh_climate()

        # Scientific telemetry counters (per world [W])
        self.agent_ticks_alive = torch.zeros(self.W, dtype=torch.float64, device=self.device)
        self.total_births = torch.zeros(self.W, dtype=torch.long, device=self.device)
        self.total_deaths = torch.zeros(self.W, dtype=torch.long, device=self.device)
        self.death_causes = torch.zeros((self.W, N_CAUSES), dtype=torch.long, device=self.device)
        self.total_conceptions = torch.zeros(self.W, dtype=torch.long, device=self.device)
        self.total_care_larva = torch.zeros(self.W, dtype=torch.long, device=self.device)
        self.total_attacks = torch.zeros(self.W, dtype=torch.long, device=self.device)
        self.total_hunts_ok = torch.zeros(self.W, dtype=torch.long, device=self.device)
        self.total_joint_hunts_ok = torch.zeros(self.W, dtype=torch.long, device=self.device)
        self.total_crafts = torch.zeros(self.W, dtype=torch.long, device=self.device)
        self.total_shelters = torch.zeros(self.W, dtype=torch.long, device=self.device)
        self.total_fires = torch.zeros(self.W, dtype=torch.long, device=self.device)

    # ------------------------------------------------------------------ Phenotype
    def _express_pheno(self) -> None:
        g = self.genome  # [W, C, 32]
        def trait(name: str) -> torch.Tensor:
            lo, hi = TRAIT_RANGES[name]
            return lo + (hi - lo) * g[..., G[name]]

        self.ph_size = trait("size")
        self.ph_speed_land = trait("speed_land")
        self.ph_speed_water = trait("speed_water")
        self.ph_strength = trait("strength")
        self.ph_metabolism = trait("metabolism")
        self.ph_lifespan = trait("lifespan")
        self.ph_fertility = trait("fertility")
        self.ph_cold_tol = trait("cold_tolerance")
        self.ph_para_res = trait("parasite_resistance")
        self.ph_range_chem = trait("range_chem")
        self.ph_range_vib = trait("range_vibration")
        self.ph_field_power = trait("field_power")
        self.ph_emanation = trait("emanation")
        self.ph_w_pain_e = trait("w_pain_energy")
        self.ph_w_pain_s = trait("w_pain_salt")
        self.ph_w_pain_i = trait("w_pain_integrity")
        self.ph_w_pain_t = trait("w_pain_temp")
        self.ph_w_pleasure = trait("w_pleasure")
        self.ph_curiosity = trait("curiosity")
        self.ph_social = trait("social_bond")
        b0 = G["band0"]
        self.ph_band_sens = 0.05 + 0.95 * g[..., b0 : b0 + 8]  # [W, C, 8]
        voice = self.ph_band_sens ** 1.5
        self.ph_voice = voice / voice.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(8.0)

    def stages(self) -> torch.Tensor:
        """Return life stage [W, C] in {EGG=0, LARVA=1, ADULT=2, ELDER=3}."""
        c = self.cfg
        t_egg = c.egg_days * c.ticks_per_day
        t_larva = (c.egg_days + c.larva_days) * c.ticks_per_day
        t_elder = (self.lifespan.float() * c.elder_fraction).long()
        st = torch.full_like(self.age, ADULT)
        st = torch.where(self.age < t_larva, torch.full_like(st, LARVA), st)
        st = torch.where(self.age < t_egg, torch.full_like(st, EGG), st)
        st = torch.where(self.age >= t_elder, torch.full_like(st, ELDER), st)
        return st

    def active_mask(self) -> torch.Tensor:
        """Alive and hatched (stage != EGG) [W, C]."""
        return self.alive & (self.stages() != EGG)

    # ------------------------------------------------------------------ Sky & Climate
    def _sky_scalars(self) -> tuple[float, float, float, float, float, float, int]:
        c = self.cfg
        day_phase = (self.tick % c.ticks_per_day) / float(c.ticks_per_day)
        year_phase = (self.tick % c.ticks_per_year) / float(c.ticks_per_year)
        day_f = self.tick / float(c.ticks_per_day)
        sun_elev = math.sin(2.0 * math.pi * (day_phase - 0.25))
        moon1 = 0.5 * (1.0 - math.cos(2.0 * math.pi * day_f / c.moon_periods_days[0]))
        moon2 = 0.5 * (1.0 - math.cos(2.0 * math.pi * day_f / c.moon_periods_days[1]))
        light = max(0.05, min(1.0, 0.55 * max(0.0, sun_elev) + 0.2 * (moon1 + moon2) + 0.1))
        season = int(year_phase * c.seasons_per_year) % c.seasons_per_year
        return sun_elev, moon1, moon2, light, year_phase, day_phase, season

    def _refresh_climate(self) -> None:
        c = self.cfg
        sun_elev, _, _, _, year_phase, _, season = self._sky_scalars()
        seasonal = -c.seasonal_amplitude * math.cos(2.0 * math.pi * year_phase)
        diurnal = c.diurnal_amplitude * sun_elev
        mod = torch.ones_like(self.elev)
        mod = torch.where(self.water_mask, torch.full_like(mod, 1.0 - c.water_moderation), mod)
        mod = torch.where(self.cave_mask, torch.full_like(mod, 1.0 - c.cave_moderation), mod)
        self.temp_field = c.mean_temp - c.lapse_rate * self.elev + mod * (seasonal + diurnal)
        # Drought cycle
        year_f = self.tick / float(c.ticks_per_year)
        cyc = torch.sin(2.0 * math.pi * (year_f + self.drought_phase) / c.drought_period_years)
        is_summer = 1.0 if season in (1, 2) else 0.0
        drought = torch.clamp((cyc - 0.6) / 0.4, 0.0, 1.0) * is_summer * c.drought_strength
        self.humidity = torch.clamp(c.base_humidity * (1.0 - drought), 0.1, 0.95)

    def _compute_drive_discomfort(self) -> torch.Tensor:
        """Exact `VelWorld.drive_discomfort`: (w * d^1.5).sum() [W, C]."""
        c = self.cfg
        d_e = torch.clamp((ENERGY_SET - self.energy) / ENERGY_SET, min=0.0)
        d_s = torch.clamp((SALT_SET - self.salt) / SALT_SET, min=0.0)
        d_i = torch.clamp(1.0 - self.integrity, min=0.0)
        d_t = (self.core_temp - c.core_temp_set).abs() / 12.0
        D = (
            self.ph_w_pain_e * (d_e ** 1.5)
            + self.ph_w_pain_s * (d_s ** 1.5)
            + self.ph_w_pain_i * (d_i ** 1.5)
            + self.ph_w_pain_t * (d_t ** 1.5)
        )
        return D

    def _fire_near_mask(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """True if any cell within Chebyshev distance 1 of (y, x) has active fire [W, C]."""
        # Dilate fire grid by 1 cell via max_pool2d
        f_any = (self.fire > 0).float().unsqueeze(1)  # [W, 1, H, H]
        f_dil = F.max_pool2d(f_any, kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
        return f_dil[self.world_arange[:, None], y, x]

    # ------------------------------------------------------------------ Observe (100% GPU)
    @torch.no_grad()
    def observe(self) -> dict[str, torch.Tensor]:
        """Build dense numeric observation tensors directly on GPU (zero strings/loops)."""
        c = self.cfg
        W, C, H = self.W, self.C, self.H
        wi = self.world_arange[:, None]  # [W, 1]
        y, x = self.y, self.x            # [W, C]
        st = self.stages()               # [W, C]
        active = self.alive & (st != EGG)
        sun_elev, moon1, moon2, light, year_phase, day_phase, season = self._sky_scalars()

        # --- 1. Global continuous features [W, C, G_CONT_DIM] ---
        # First 7 slots = intero (used by self-prediction head), next 2 = pain/pleasure
        intero_energy = torch.clamp(self.energy / (2.0 * ENERGY_SET), 0.0, 1.0)
        intero_salt = torch.clamp(self.salt / (2.0 * SALT_SET), 0.0, 1.0)
        intero_integ = torch.clamp(self.integrity, 0.0, 1.0)
        intero_temp = torch.clamp(0.5 + (self.core_temp - c.core_temp_set) / 24.0, 0.0, 1.0)
        intero_age = torch.clamp(self.age.float() / self.lifespan.float().clamp_min(1.0), 0.0, 1.0)
        repro = torch.where(
            st < ADULT,
            torch.zeros_like(intero_energy),
            torch.where(
                self.pregnant_until >= 0,
                torch.ones_like(intero_energy),
                torch.where(self.mate_cooldown <= 0, torch.full_like(intero_energy, 0.5), torch.full_like(intero_energy, 0.25)),
            ),
        )
        intero_inf = torch.clamp(self.parasite_load, 0.0, 1.0)

        cell_here = self.cell[wi, y, x]  # [W, C]
        cell_oh = F.one_hot(cell_here, N_CELL_TYPES).float()  # [W, C, 6]
        amb_here = torch.clamp(0.5 + (self.temp_field[wi, y, x] - 12.0) / 40.0, 0.0, 1.0)
        sh_here = (self.shelter[wi, y, x] > 0).float()
        fi_here = self._fire_near_mask(y, x).float()
        pl_here = torch.clamp(self.plants[wi, y, x] / c.plant_capacity, 0.0, 1.0)
        mt_here = torch.clamp(self.meat[wi, y, x] / 3.0, 0.0, 1.0)
        sl_here = torch.clamp(self.salt_state[wi, y, x] / 2.5, 0.0, 1.0)
        inv_fill = (self.inventory >= 0).float().mean(dim=-1)  # [W, C]
        st_larva = (st == LARVA).float()
        st_adult = (st == ADULT).float()
        st_elder = (st == ELDER).float()

        sky_vec = torch.tensor(
            [(sun_elev + 1.0) * 0.5, moon1, moon2, light, season / 4.0, day_phase],
            dtype=torch.float32,
            device=self.device,
        ).view(1, 1, 6).expand(W, C, 6)

        g_cont = torch.cat(
            [
                # [0..6] intero (7)
                intero_energy.unsqueeze(-1),
                intero_salt.unsqueeze(-1),
                intero_integ.unsqueeze(-1),
                intero_temp.unsqueeze(-1),
                intero_age.unsqueeze(-1),
                repro.unsqueeze(-1),
                intero_inf.unsqueeze(-1),
                # [7..8] pain / pleasure (2)
                torch.tanh(self.pain * 0.25).unsqueeze(-1),
                torch.tanh(self.pleasure * 0.25).unsqueeze(-1),
                # [9..14] sky (6)
                sky_vec,
                # [15..20] cell terrain one-hot (6)
                cell_oh,
                # [21..26] local cell state (6)
                amb_here.unsqueeze(-1),
                sh_here.unsqueeze(-1),
                fi_here.unsqueeze(-1),
                pl_here.unsqueeze(-1),
                mt_here.unsqueeze(-1),
                sl_here.unsqueeze(-1),
                # [27..35] traits, sex, stage, inv, last outcome (9)
                ((self.ph_size - 0.6) / 0.8).unsqueeze(-1),
                self.ph_curiosity.unsqueeze(-1),
                self.ph_social.unsqueeze(-1),
                self.sex.float().unsqueeze(-1),
                st_larva.unsqueeze(-1),
                st_adult.unsqueeze(-1),
                st_elder.unsqueeze(-1),
                inv_fill.unsqueeze(-1),
                self.last_ok.float().unsqueeze(-1),
            ],
            dim=-1,
        )  # [W, C, 36]

        # --- 2. Chemical / olfactory percepts (7x7 local patch, zero loops) ---
        py = (y.unsqueeze(-1) + self.patch_dy.view(1, 1, 49)).clamp(0, H - 1)  # [W, C, 49]
        px = (x.unsqueeze(-1) + self.patch_dx.view(1, 1, 49)).clamp(0, H - 1)  # [W, C, 49]
        w3 = self.world_arange[:, None, None]
        in_range = self.patch_dist.view(1, 1, 49) <= self.ph_range_chem.unsqueeze(-1) + 0.5  # [W, C, 49]

        head_ang = self.compass_ang[self.heading]  # [W, C]
        rel_ang = self.patch_ang.view(1, 1, 49) - head_ang.unsqueeze(-1)
        rel_sin = torch.sin(rel_ang)
        rel_cos = torch.cos(rel_ang)
        dist_n = self.patch_dist.view(1, 1, 49).expand(W, C, 49)

        p_pl = self.plants[w3, py, px]
        p_mt = self.meat[w3, py, px]
        p_sl = self.salt_state[w3, py, px]
        p_wt = self.water_mask[w3, py, px].float()

        # Select best cell in 7x7 patch for each of 4 main resource types + top 2 substances + 2nd best plant/meat
        def pick_top(val: torch.Tensor, thr: float, kind_id: int, k: int = 2) -> tuple[torch.Tensor, ...]:
            ok = in_range & (val > thr)
            # Score: higher magnitude and closer distance
            score = torch.where(ok, val * 0.4 - dist_n * 0.5 + 10.0, torch.full_like(val, -1e4))
            top_sc, top_i = torch.topk(score, k=k, dim=-1)  # [W, C, k]
            valid = top_sc > -1e3
            mag = val.gather(-1, top_i)
            d = dist_n.gather(-1, top_i)
            s_a = rel_sin.gather(-1, top_i)
            c_a = rel_cos.gather(-1, top_i)
            kind = torch.where(valid, torch.full_like(top_i, kind_id), torch.full_like(top_i, PK_PAD))
            return valid, kind, mag, d, s_a, c_a

        ch_pl = pick_top(p_pl, 0.3, PK_PLANT, k=2)
        ch_mt = pick_top(p_mt, 0.2, PK_MEAT, k=2)
        ch_sl = pick_top(p_sl, 0.3, PK_SALT, k=2)
        ch_wt = pick_top(p_wt, 0.5, PK_WATER, k=1)
        # Best substance among 8 base substances at current/adjacent cells
        sub_here = self.substances[self.world_arange[:, None], :, y, x]  # [W, C, 8]
        sub_max_v, sub_max_k = sub_here.max(dim=-1, keepdim=True)  # [W, C, 1]
        sub_ok = sub_max_v > 0.35
        ch_sub = (
            sub_ok,
            torch.where(sub_ok, PK_SUB0 + sub_max_k, torch.full_like(sub_max_k, PK_PAD)),
            sub_max_v,
            torch.zeros_like(sub_max_v),
            torch.zeros_like(sub_max_v),
            torch.ones_like(sub_max_v),
        )

        # Concatenate 2+2+2+1+1 = 8 chem percepts
        c_valid = torch.cat([ch_pl[0], ch_mt[0], ch_sl[0], ch_wt[0], ch_sub[0]], dim=-1)  # [W, C, 8]
        c_kind = torch.cat([ch_pl[1], ch_mt[1], ch_sl[1], ch_wt[1], ch_sub[1]], dim=-1)
        c_mag = torch.cat([ch_pl[2], ch_mt[2], ch_sl[2], ch_wt[2], ch_sub[2]], dim=-1)
        c_dist = torch.cat([ch_pl[3], ch_mt[3], ch_sl[3], ch_wt[3], ch_sub[3]], dim=-1)
        c_sin = torch.cat([ch_pl[4], ch_mt[4], ch_sl[4], ch_wt[4], ch_sub[4]], dim=-1)
        c_cos = torch.cat([ch_pl[5], ch_mt[5], ch_sl[5], ch_wt[5], ch_sub[5]], dim=-1)
        c_sense = torch.where(c_valid, torch.full_like(c_kind, SENSE_CHEM), torch.zeros_like(c_kind))
        c_cont = torch.stack(
            [
                torch.tanh(c_mag * 0.5),
                c_dist / 12.0,
                c_sin,
                c_cos,
                torch.zeros_like(c_mag),
                torch.zeros_like(c_mag),
                torch.zeros_like(c_mag),
                torch.zeros_like(c_mag),
            ],
            dim=-1,
        )  # [W, C, 8, 8]

        # --- 3. Vibration / Touch entity percepts (Vel, Herbivores, Predators) ---
        rv = self.ph_range_vib.unsqueeze(-1)  # [W, C, 1]

        # 3a. Other Vel [W, C, C]
        dy_v = (y.unsqueeze(1) - y.unsqueeze(2)).float()  # [W, C_self, C_other]
        dx_v = (x.unsqueeze(1) - x.unsqueeze(2)).float()
        dist_v = torch.sqrt(dy_v * dy_v + dx_v * dx_v + 1e-8)
        not_self = ~torch.eye(C, dtype=torch.bool, device=self.device).unsqueeze(0)
        ok_v = active.unsqueeze(1) & not_self & (dist_v <= rv)  # [W, C, C]
        # Top 4 nearest Vel
        k_vel = 4
        sc_v = torch.where(ok_v, -dist_v, torch.full_like(dist_v, -1e4))
        tv_sc, tv_idx = torch.topk(sc_v, k=k_vel, dim=-1)  # [W, C, 4]
        tv_ok = tv_sc > -1e3
        tv_dist = dist_v.gather(-1, tv_idx)
        tv_dy = dy_v.gather(-1, tv_idx)
        tv_dx = dx_v.gather(-1, tv_idx)
        tv_ang = torch.atan2(-tv_dy, tv_dx) - head_ang.unsqueeze(-1)
        tv_stage = st.unsqueeze(1).expand(W, C, C).gather(-1, tv_idx)
        tv_same_lin = (self.lineage.unsqueeze(1) == self.lineage.unsqueeze(2)).gather(-1, tv_idx).float()
        tv_same_sex = (self.sex.unsqueeze(1) == self.sex.unsqueeze(2)).gather(-1, tv_idx).float()
        tv_integ = self.integrity.unsqueeze(1).expand(W, C, C).gather(-1, tv_idx)
        tv_size = self.ph_size.unsqueeze(1).expand(W, C, C).gather(-1, tv_idx)
        tv_kind = torch.where(tv_ok, torch.full_like(tv_idx, PK_VEL), torch.full_like(tv_idx, PK_PAD))
        tv_sense = torch.where(
            tv_ok,
            torch.where(tv_dist <= 1.5, torch.full_like(tv_idx, SENSE_TOUCH), torch.full_like(tv_idx, SENSE_VIB)),
            torch.zeros_like(tv_idx),
        )
        # Adjacent Vel (Chebyshev <= 1) are valid targets for mate/feed/give/attack!
        tv_adj = tv_ok & (tv_dy.abs() <= 1.0) & (tv_dx.abs() <= 1.0)
        tv_cont = torch.stack(
            [
                tv_size / (1.0 + tv_dist),
                tv_dist / 12.0,
                torch.sin(tv_ang),
                torch.cos(tv_ang),
                tv_stage.float() / 3.0,
                tv_same_lin,
                tv_integ,
                1.0 - tv_same_sex,  # 1.0 if opposite sex (mate-compatible signal)
            ],
            dim=-1,
        )

        # 3b. Nearest 2 herbivores [W, C, H_herb]
        dy_h = (self.herb_y.unsqueeze(1) - y.unsqueeze(2)).float()
        dx_h = (self.herb_x.unsqueeze(1) - x.unsqueeze(2)).float()
        dist_h = torch.sqrt(dy_h * dy_h + dx_h * dx_h + 1e-8)
        ok_h = self.herb_alive.unsqueeze(1) & (dist_h <= rv)
        sc_h = torch.where(ok_h, -dist_h, torch.full_like(dist_h, -1e4))
        th_sc, th_idx = torch.topk(sc_h, k=2, dim=-1)
        th_ok = th_sc > -1e3
        th_dist = dist_h.gather(-1, th_idx)
        th_ang = torch.atan2(-dy_h.gather(-1, th_idx), dx_h.gather(-1, th_idx)) - head_ang.unsqueeze(-1)
        th_large = self.herb_large.unsqueeze(1).expand(W, C, -1).gather(-1, th_idx)
        th_kind = torch.where(
            th_ok,
            torch.where(th_large, torch.full_like(th_idx, PK_HERB_LARGE), torch.full_like(th_idx, PK_HERB_SMALL)),
            torch.full_like(th_idx, PK_PAD),
        )
        th_sense = torch.where(
            th_ok,
            torch.where(th_dist <= 1.5, torch.full_like(th_idx, SENSE_TOUCH), torch.full_like(th_idx, SENSE_VIB)),
            torch.zeros_like(th_idx),
        )
        th_cont = torch.stack(
            [
                1.0 / (1.0 + th_dist),
                th_dist / 12.0,
                torch.sin(th_ang),
                torch.cos(th_ang),
                th_large.float(),
                torch.zeros_like(th_dist),
                torch.zeros_like(th_dist),
                torch.zeros_like(th_dist),
            ],
            dim=-1,
        )

        # 3c. Nearest 1 predator [W, C, P_pred]
        dy_p = (self.pred_y.unsqueeze(1) - y.unsqueeze(2)).float()
        dx_p = (self.pred_x.unsqueeze(1) - x.unsqueeze(2)).float()
        dist_p = torch.sqrt(dy_p * dy_p + dx_p * dx_p + 1e-8)
        ok_p = self.pred_alive.unsqueeze(1) & (dist_p <= rv)
        sc_p = torch.where(ok_p, -dist_p, torch.full_like(dist_p, -1e4))
        tp_sc, tp_idx = torch.topk(sc_p, k=1, dim=-1)
        tp_ok = tp_sc > -1e3
        tp_dist = dist_p.gather(-1, tp_idx)
        tp_ang = torch.atan2(-dy_p.gather(-1, tp_idx), dx_p.gather(-1, tp_idx)) - head_ang.unsqueeze(-1)
        tp_kind = torch.where(tp_ok, torch.full_like(tp_idx, PK_PREDATOR), torch.full_like(tp_idx, PK_PAD))
        tp_sense = torch.where(
            tp_ok,
            torch.where(tp_dist <= 1.5, torch.full_like(tp_idx, SENSE_TOUCH), torch.full_like(tp_idx, SENSE_VIB)),
            torch.zeros_like(tp_idx),
        )
        tp_cont = torch.stack(
            [
                1.0 / (1.0 + tp_dist),
                tp_dist / 12.0,
                torch.sin(tp_ang),
                torch.cos(tp_ang),
                torch.ones_like(tp_dist),
                torch.zeros_like(tp_dist),
                torch.zeros_like(tp_dist),
                torch.zeros_like(tp_dist),
            ],
            dim=-1,
        )

        # --- 4. Orient / North magnetic compass token (1 token) ---
        mag = self.mag_angle[wi, y, x]
        north_bear = (math.pi / 2.0 + mag - head_ang)
        n_ok = torch.ones((W, C, 1), dtype=torch.bool, device=self.device)
        n_kind = torch.full((W, C, 1), PK_NORTH, dtype=torch.long, device=self.device)
        n_sense = torch.full((W, C, 1), SENSE_ORIENT, dtype=torch.long, device=self.device)
        n_cont = torch.stack(
            [
                torch.ones((W, C, 1), device=self.device),
                torch.zeros((W, C, 1), device=self.device),
                torch.sin(north_bear).unsqueeze(-1),
                torch.cos(north_bear).unsqueeze(-1),
                torch.zeros((W, C, 1), device=self.device),
                torch.zeros((W, C, 1), device=self.device),
                torch.zeros((W, C, 1), device=self.device),
                torch.zeros((W, C, 1), device=self.device),
            ],
            dim=-1,
        )

        # Assemble P_max = 8 + 4 + 2 + 1 + 1 = 16 percept tokens
        p_mask = torch.cat([c_valid, tv_ok, th_ok, tp_ok, n_ok], dim=-1)          # [W, C, 16]
        p_kind = torch.cat([c_kind, tv_kind, th_kind, tp_kind, n_kind], dim=-1)   # [W, C, 16]
        p_sense = torch.cat([c_sense, tv_sense, th_sense, tp_sense, n_sense], dim=-1)
        p_cont = torch.cat([c_cont, tv_cont, th_cont, tp_cont, n_cont], dim=-2)   # [W, C, 16, 8]

        # Target mask: only adjacent Vel tokens (positions 8..11) can be targeted by mate/feed/give/attack
        target_mask = torch.zeros_like(p_mask)
        target_mask[..., 8:12] = tv_adj

        # Store pointer resolution mapping [W, C, 16]
        self.obs_ref_slot.fill_(-1)
        self.obs_ref_stage.fill_(-1)
        self.obs_ref_slot[..., 8:12] = torch.where(tv_ok, tv_idx, torch.full_like(tv_idx, -1))
        self.obs_ref_stage[..., 8:12] = torch.where(tv_ok, tv_stage, torch.full_like(tv_stage, -1))

        # Ground-truth salient referent per agent (for linguistic analysis ONLY, never fed to mind!)
        # 0=none, 1=predator, 2=meat, 3=plant, 4=salt, 5=water
        ref_gt = torch.zeros((W, C), dtype=torch.long, device=self.device)
        ref_gt = torch.where(ch_wt[0][..., 0], torch.full_like(ref_gt, 5), ref_gt)
        ref_gt = torch.where(ch_sl[0][..., 0], torch.full_like(ref_gt, 4), ref_gt)
        ref_gt = torch.where(ch_pl[0][..., 0], torch.full_like(ref_gt, 3), ref_gt)
        ref_gt = torch.where(ch_mt[0][..., 0], torch.full_like(ref_gt, 2), ref_gt)
        ref_gt = torch.where(tp_ok[..., 0], torch.full_like(ref_gt, 1), ref_gt)

        return {
            "g_cont": g_cont,
            "p_kind": p_kind,
            "p_sense": p_sense,
            "p_cont": p_cont,
            "p_mask": p_mask,
            "target_mask": target_mask,
            "repro": repro,
            "north_bearing": north_bear,
            "ref_gt": ref_gt,
            "active": active,
        }

    # ------------------------------------------------------------------ Apply new decisions
    def set_decisions(
        self,
        deciding: torch.Tensor,         # [W, C] bool
        intent: torch.Tensor,           # [W, C] long
        arg_dir: torch.Tensor,          # [W, C] long
        arg_slot: torch.Tensor,         # [W, C] long
        arg_slot2: torch.Tensor,        # [W, C] long
        arg_sub: torch.Tensor,          # [W, C] long
        arg_ptr: torch.Tensor,          # [W, C] long
    ) -> None:
        """Update persistent action commands for agents deciding at this tick."""
        self.cur_intent = torch.where(deciding, intent, self.cur_intent)
        self.cur_dir = torch.where(deciding, arg_dir, self.cur_dir)
        self.cur_slot = torch.where(deciding, arg_slot, self.cur_slot)
        self.cur_slot2 = torch.where(deciding, arg_slot2, self.cur_slot2)
        self.cur_sub = torch.where(deciding, arg_sub, self.cur_sub)

        ptr_clamped = arg_ptr.clamp(0, self.cfg.p_max - 1).unsqueeze(-1)
        resolved_slot = self.obs_ref_slot.gather(-1, ptr_clamped).squeeze(-1)
        resolved_stage = self.obs_ref_stage.gather(-1, ptr_clamped).squeeze(-1)
        self.cur_target_slot = torch.where(deciding, resolved_slot, self.cur_target_slot)
        self.cur_target_stage = torch.where(deciding, resolved_stage, self.cur_target_stage)

    # ------------------------------------------------------------------ Step (100% GPU)
    @torch.no_grad()
    def step(self, extra_energy_cost: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Advance all W worlds by one tick entirely on GPU."""
        c = self.cfg
        W, C, H = self.W, self.C, self.H
        wi = self.world_arange[:, None]
        self._refresh_climate()
        st = self.stages()
        active = self.alive & (st != EGG)

        # Reset per-tick event flags
        self.last_ok.zero_()
        self.last_moved.zero_()
        self.last_feed_amt.zero_()
        self.last_feed_target_larva.zero_()
        self.last_conceived.zero_()
        self.last_gave_birth.zero_()

        # Track deaths caused by violence/predator during this tick
        killed_violence = torch.zeros((W, C), dtype=torch.bool, device=self.device)
        killed_predator = torch.zeros((W, C), dtype=torch.bool, device=self.device)

        # 1. Extra energy cost (speech emission / thinking)
        if extra_energy_cost is not None:
            self.energy = torch.where(active, self.energy - extra_energy_cost, self.energy)

        # 2. Execute all 16 intents (vectorized by intent mask)
        it = self.cur_intent
        self.calm = active & (it == INTENT_IDX["intent/calm"])
        self.energy = torch.where(self.calm, self.energy - c.calm_cost_per_tick, self.energy)
        self.last_ok = torch.where(self.calm, torch.ones_like(self.last_ok), self.last_ok)

        # 2a. REST
        m_rest = active & (it == INTENT_IDX["intent/rest"])
        self.energy = torch.where(m_rest, self.energy + 0.00015, self.energy)
        self.last_ok = torch.where(m_rest, torch.ones_like(self.last_ok), self.last_ok)

        # 2b. MOVE
        m_move = active & (it == INTENT_IDX["intent/move"])
        if m_move.any():
            comp = (self.heading - (self.cur_dir % 8)) % 8
            in_w = self.water_mask[wi, self.y, self.x]
            spd = torch.where(in_w, self.ph_speed_water, self.ph_speed_land)
            spd = torch.where(st == LARVA, spd * 0.6, spd)
            prog = torch.where(m_move, self.move_progress + spd, self.move_progress)
            do_step = m_move & (prog >= 1.0)
            ny = (self.y + self.nb_dy[comp]).clamp(0, H - 1)
            nx = (self.x + self.nb_dx[comp]).clamp(0, H - 1)
            blocked = ((ny == self.y) & (nx == self.x)) | (self.fire[wi, ny, nx] > 0)
            moved = do_step & ~blocked
            self.y = torch.where(moved, ny, self.y)
            self.x = torch.where(moved, nx, self.x)
            self.heading = torch.where(m_move & (~do_step | moved), comp, self.heading)
            self.move_progress = torch.where(do_step, prog - 1.0, prog)
            new_w = self.water_mask[wi, self.y, self.x]
            mcost = torch.where(new_w, torch.full_like(spd, c.move_cost_water), torch.full_like(spd, c.move_cost_land)) * self.ph_size
            self.energy = torch.where(moved, self.energy - mcost, self.energy)
            self.last_moved = moved
            self.last_ok = torch.where(m_move & (~do_step | moved), torch.ones_like(self.last_ok), self.last_ok)

        # 2c. EAT (priority: meat -> plants -> algae)
        m_eat = active & (it == INTENT_IDX["intent/eat"])
        if m_eat.any():
            eff = torch.where(st == LARVA, torch.full_like(self.energy, c.larva_self_feed_factor), torch.ones_like(self.energy))
            mt_cell = self.meat[wi, self.y, self.x]
            pl_cell = self.plants[wi, self.y, self.x]
            al_cell = self.algae[wi, self.y, self.x]
            in_w = self.water_mask[wi, self.y, self.x]

            use_mt = m_eat & (mt_cell > 0.05)
            use_pl = m_eat & ~use_mt & (pl_cell > 0.05)
            use_al = m_eat & ~use_mt & ~use_pl & in_w & (al_cell > 0.05)

            take_mt = torch.where(use_mt, torch.minimum(mt_cell, torch.full_like(mt_cell, c.eat_rate)), torch.zeros_like(mt_cell))
            take_pl = torch.where(use_pl, torch.minimum(pl_cell, torch.full_like(pl_cell, c.eat_rate)), torch.zeros_like(pl_cell))
            take_al = torch.where(use_al, torch.minimum(al_cell, torch.full_like(al_cell, c.eat_rate)), torch.zeros_like(al_cell))

            # Scatter-subtract resources safely (clamp at 0)
            flat_idx = self.y * H + self.x
            self.meat.view(W, H * H).scatter_add_(1, flat_idx, -take_mt)
            self.meat.clamp_(min=0.0)
            self.plants.view(W, H * H).scatter_add_(1, flat_idx, -take_pl)
            self.plants.clamp_(min=0.0)
            self.algae.view(W, H * H).scatter_add_(1, flat_idx, -take_al)
            self.algae.clamp_(min=0.0)

            gained = (take_mt * 0.9 + take_pl * 0.45 + take_al * 0.35) * eff
            self.energy = torch.clamp(self.energy + gained, max=c.energy_max)
            self.last_ok = torch.where(gained > 0, torch.ones_like(self.last_ok), self.last_ok)

            # Parasite risk from eating algae in pond/river
            risk_al = use_al & self.pond_river_mask[wi, self.y, self.x]
            if risk_al.any():
                pload = self.parasite[wi, self.y, self.x]
                pinf = c.parasite_infection_rate * 10.0 * pload * (1.0 - self.ph_para_res)
                u = torch.rand((W, C), generator=self.gen, device=self.device)
                inf = risk_al & (pload > 0.02) & (u < pinf)
                self.parasite_load = torch.where(inf, (self.parasite_load + 0.2 + 0.4 * pload).clamp(max=1.0), self.parasite_load)

        # 2d. TAKE SALT
        m_salt = active & (it == INTENT_IDX["intent/take_salt"])
        if m_salt.any():
            sl_cell = self.salt_state[wi, self.y, self.x]
            take_sl = torch.where(m_salt & (sl_cell > 0.01), torch.minimum(sl_cell, torch.full_like(sl_cell, c.salt_rate)), torch.zeros_like(sl_cell))
            flat_idx = self.y * H + self.x
            self.salt_state.view(W, H * H).scatter_add_(1, flat_idx, -take_sl)
            self.salt_state.clamp_(min=0.0)
            self.salt = torch.clamp(self.salt + take_sl * 0.8, max=c.salt_max)
            self.last_ok = torch.where(take_sl > 0, torch.ones_like(self.last_ok), self.last_ok)

        # 2e. SOW
        m_sow = active & (it == INTENT_IDX["intent/sow"])
        if m_sow.any():
            self.energy = torch.where(m_sow, self.energy - 0.003, self.energy)
            ok_sow = m_sow & (self.cell[wi, self.y, self.x] == LAND) & (self.fertility[wi, self.y, self.x] > 0.05)
            if ok_sow.any():
                w_idx, c_idx = ok_sow.nonzero(as_tuple=True)
                self.cultivated[w_idx, self.y[w_idx, c_idx], self.x[w_idx, c_idx]] = c.cultivated_decay_days
                self.last_ok[w_idx, c_idx] = True

        # 2f. GATHER
        m_gath = active & (st >= ADULT) & (it == INTENT_IDX["intent/gather"])
        if m_gath.any():
            k_sub = self.cur_sub.clamp(0, c.n_base - 1)
            avail = self.substances[wi, k_sub, self.y, self.x]
            free_mask = self.inventory < 0  # [W, C, 4]
            has_free = free_mask.any(dim=-1)
            free_slot = free_mask.float().argmax(dim=-1)
            ok_g = m_gath & has_free & (avail >= 0.25)
            if ok_g.any():
                w_idx, c_idx = ok_g.nonzero(as_tuple=True)
                ks = k_sub[w_idx, c_idx]
                ys, xs = self.y[w_idx, c_idx], self.x[w_idx, c_idx]
                fs = free_slot[w_idx, c_idx]
                self.substances[w_idx, ks, ys, xs] = (self.substances[w_idx, ks, ys, xs] - 0.25).clamp(min=0.0)
                self.inventory[w_idx, c_idx, fs] = ks
                self.last_ok[w_idx, c_idx] = True

        # 2g. COMBINE
        m_comb = active & (st >= ADULT) & (it == INTENT_IDX["intent/combine"])
        if m_comb.any():
            self.energy = torch.where(m_comb, self.energy - 0.002, self.energy)
            s1 = self.cur_slot.clamp(0, c.inventory_slots - 1)
            s2 = self.cur_slot2.clamp(0, c.inventory_slots - 1)
            a_item = self.inventory.gather(-1, s1.unsqueeze(-1)).squeeze(-1)
            b_item = self.inventory.gather(-1, s2.unsqueeze(-1)).squeeze(-1)
            ok_pair = m_comb & (s1 != s2) & (a_item >= 0) & (b_item >= 0)
            if ok_pair.any():
                w_idx, c_idx = ok_pair.nonzero(as_tuple=True)
                ai, bi = a_item[w_idx, c_idx], b_item[w_idx, c_idx]
                prod = self.rxn_prod[w_idx, ai, bi]
                need_f = self.rxn_need_fire[w_idx, ai, bi]
                has_f = self._fire_near_mask(self.y, self.x)[w_idx, c_idx]
                ok_rxn = (prod >= 0) & (~need_f | has_f)
                if ok_rxn.any():
                    w2, c2 = w_idx[ok_rxn], c_idx[ok_rxn]
                    self.inventory[w2, c2, s1[w2, c2]] = prod[ok_rxn]
                    self.inventory[w2, c2, s2[w2, c2]] = -1
                    self.last_ok[w2, c2] = True
                    self.total_crafts.scatter_add_(0, w2, torch.ones_like(w2))

        # 2h. USE / SHELTER / FIRE
        m_use = active & (it == INTENT_IDX["intent/use"])
        if m_use.any():
            s1 = self.cur_slot.clamp(0, c.inventory_slots - 1)
            item = self.inventory.gather(-1, s1.unsqueeze(-1)).squeeze(-1)
            ok_u = m_use & (item >= 0)
            if ok_u.any():
                w_idx, c_idx = ok_u.nonzero(as_tuple=True)
                it_id = item[w_idx, c_idx]
                props = self.chem_props[w_idx, it_id]  # [M, 8]
                # Apply nutrition, medicine, salt, toxicity
                self.energy[w_idx, c_idx] = (self.energy[w_idx, c_idx] + 0.18 * props[:, PROP_NUTRITION]).clamp(max=c.energy_max)
                self.salt[w_idx, c_idx] = (self.salt[w_idx, c_idx] + 0.20 * props[:, PROP_SALT]).clamp(max=c.salt_max)
                self.parasite_load[w_idx, c_idx] = (self.parasite_load[w_idx, c_idx] - 0.6 * props[:, PROP_MEDICINE]).clamp(min=0.0)
                self.integrity[w_idx, c_idx] = (self.integrity[w_idx, c_idx] - 0.15 * props[:, PROP_TOXICITY]).clamp(min=-0.5)
                self.inventory[w_idx, c_idx, s1[w_idx, c_idx]] = -1
                self.last_ok[w_idx, c_idx] = True

        m_sh = active & (it == INTENT_IDX["intent/shelter"])
        if m_sh.any():
            self.energy = torch.where(m_sh, self.energy - 0.004, self.energy)
            s1 = self.cur_slot.clamp(0, c.inventory_slots - 1)
            item = self.inventory.gather(-1, s1.unsqueeze(-1)).squeeze(-1)
            dry = ~self.water_mask[wi, self.y, self.x]
            ok_sh = m_sh & dry & (item >= 0)
            if ok_sh.any():
                w_idx, c_idx = ok_sh.nonzero(as_tuple=True)
                ins = self.chem_props[w_idx, item[w_idx, c_idx], PROP_INSULATION]
                good = ins >= 0.4
                if good.any():
                    w2, c2 = w_idx[good], c_idx[good]
                    self.inventory[w2, c2, s1[w2, c2]] = -1
                    self.shelter[w2, self.y[w2, c2], self.x[w2, c2]] = 90.0
                    self.last_ok[w2, c2] = True
                    self.total_shelters.scatter_add_(0, w2, torch.ones_like(w2))

        m_fi = active & (it == INTENT_IDX["intent/fire"])
        if m_fi.any():
            self.energy = torch.where(m_fi, self.energy - 0.002, self.energy)
            s1 = self.cur_slot.clamp(0, c.inventory_slots - 1)
            item = self.inventory.gather(-1, s1.unsqueeze(-1)).squeeze(-1)
            dry = ~self.water_mask[wi, self.y, self.x]
            ok_fi = m_fi & dry & (item >= 0)
            if ok_fi.any():
                w_idx, c_idx = ok_fi.nonzero(as_tuple=True)
                fuel = self.chem_props[w_idx, item[w_idx, c_idx], PROP_FUEL]
                good = fuel >= 0.4
                if good.any():
                    w2, c2 = w_idx[good], c_idx[good]
                    self.inventory[w2, c2, s1[w2, c2]] = -1
                    self.fire[w2, self.y[w2, c2], self.x[w2, c2]] = c.ticks_per_day
                    self.last_ok[w2, c2] = True
                    self.total_fires.scatter_add_(0, w2, torch.ones_like(w2))

        # 2i. SOCIAL TARGETED ACTIONS (mate, feed, give, attack)
        tgt = self.cur_target_slot  # [W, C] (-1 if invalid)
        has_tgt = tgt >= 0
        tgt_safe = tgt.clamp(0, C - 1)
        tgt_alive = has_tgt & self.alive[wi, tgt_safe] & (tgt_safe != self.slot_arange.unsqueeze(0))
        tgt_adj = tgt_alive & ((self.y[wi, tgt_safe] - self.y).abs() <= 1) & ((self.x[wi, tgt_safe] - self.x).abs() <= 1)
        tgt_st = st[wi, tgt_safe]

        # MATE (exact 12-tick mutual consent window)
        m_mate = active & (st >= ADULT) & (it == INTENT_IDX["intent/mate"]) & tgt_adj & (tgt_st >= ADULT)
        m_mate = m_mate & (self.sex != self.sex[wi, tgt_safe])
        if m_mate.any():
            w_idx, c_idx = m_mate.nonzero(as_tuple=True)
            o_idx = tgt_safe[w_idx, c_idx]
            # Check female/male energy, cooldown, pregnancy
            s_is_f = self.sex[w_idx, c_idx] == 0
            f_idx = torch.where(s_is_f, c_idx, o_idx)
            m_idx = torch.where(s_is_f, o_idx, c_idx)
            ready = (
                (self.mate_cooldown[w_idx, f_idx] <= 0)
                & (self.mate_cooldown[w_idx, m_idx] <= 0)
                & (self.pregnant_until[w_idx, f_idx] < 0)
                & (self.energy[w_idx, f_idx] >= 0.4)
                & (self.energy[w_idx, m_idx] >= 0.3)
            )
            if ready.any():
                w_r, c_r, o_r = w_idx[ready], c_idx[ready], o_idx[ready]
                f_r, m_r = f_idx[ready], m_idx[ready]
                # Record proposals first, then check mutual consent within MATE_WINDOW
                rev_t = self.mate_props[w_r, o_r, c_r]
                mutual = (self.tick - rev_t) <= MATE_WINDOW
                # Non-mutual -> store proposal
                if (~mutual).any():
                    self.mate_props[w_r[~mutual], c_r[~mutual], o_r[~mutual]] = self.tick
                    self.last_ok[w_r[~mutual], c_r[~mutual]] = True
                # Mutual -> conceive! (deduplicate per female)
                if mutual.any():
                    wm, fm, mm = w_r[mutual], f_r[mutual], m_r[mutual]
                    # Iterate over small number of conceptions in this tick (typically 0..5)
                    for k in range(wm.numel()):
                        wk, fk, mk = int(wm[k]), int(fm[k]), int(mm[k])
                        if self.pregnant_until[wk, fk] < 0 and self.mate_cooldown[wk, fk] <= 0 and self.mate_cooldown[wk, mk] <= 0:
                            self.pregnant_until[wk, fk] = self.tick + c.gestation_days * c.ticks_per_day
                            self.partner_genome[wk, fk] = self.genome[wk, mk]
                            cd = c.mating_cooldown_days * c.ticks_per_day
                            self.mate_cooldown[wk, fk] = cd
                            self.mate_cooldown[wk, mk] = cd
                            self.energy[wk, fk] -= 0.05
                            self.energy[wk, mk] -= 0.03
                            self.mate_props[wk, fk, mk] = -10**9
                            self.mate_props[wk, mk, fk] = -10**9
                            self.last_conceived[wk, fk] = True
                            self.last_conceived[wk, mk] = True
                            self.last_ok[wk, fk] = True
                            self.last_ok[wk, mk] = True
                            self.total_conceptions[wk] += 1

        # FEED (track exact larva target stage for DriveConfig!)
        m_feed = active & (st >= ADULT) & (it == INTENT_IDX["intent/feed"]) & tgt_adj
        if m_feed.any():
            amt = torch.where(m_feed, torch.clamp(self.energy - 0.25, min=0.0, max=c.larva_feed_rate), torch.zeros_like(self.energy))
            ok_fd = amt > 0
            if ok_fd.any():
                self.energy = self.energy - amt
                # Add 0.9 * amt to target slots via scatter_add
                self.energy.scatter_add_(1, tgt_safe, amt * 0.9)
                self.energy.clamp_(max=c.energy_max)
                self.last_feed_amt = amt
                is_larva = tgt_st == LARVA
                self.last_feed_target_larva = ok_fd & is_larva
                self.last_ok = torch.where(ok_fd, torch.ones_like(self.last_ok), self.last_ok)
                self.total_care_larva += (ok_fd & is_larva).long().sum(dim=1)

        # ATTACK (conspecific violence!)
        m_att = active & (st >= ADULT) & (it == INTENT_IDX["intent/attack"]) & tgt_adj
        if m_att.any():
            dmg = torch.where(
                m_att,
                c.attack_damage * self.ph_strength / self.ph_size[wi, tgt_safe].clamp(min=0.3),
                torch.zeros_like(self.energy),
            )
            self.energy = torch.where(m_att, self.energy - 0.003, self.energy)
            self.integrity.scatter_add_(1, tgt_safe, -dmg)
            self.last_ok = torch.where(m_att, torch.ones_like(self.last_ok), self.last_ok)
            self.total_attacks += m_att.long().sum(dim=1)
            # Flag victims whose integrity dropped <= 0 from attack
            victim_hit = torch.zeros_like(self.alive)
            victim_hit.scatter_(1, tgt_safe, m_att)
            killed_violence = killed_violence | (victim_hit & (self.integrity <= 0))

        # 2j. HUNT (cooperative >=2 Vel required for large herbivores!)
        m_hunt = active & (st >= ADULT) & (it == INTENT_IDX["intent/hunt"])
        if m_hunt.any():
            self.last_ok = torch.where(m_hunt, torch.ones_like(self.last_ok), self.last_ok)
            # Count hunters and sum strength per cell [W, H*H]
            flat_v = self.y * H + self.x
            h_cnt = torch.zeros((W, H * H), dtype=torch.float32, device=self.device)
            h_pow = torch.zeros((W, H * H), dtype=torch.float32, device=self.device)
            h_cnt.scatter_add_(1, flat_v, m_hunt.float())
            h_pow.scatter_add_(1, flat_v, torch.where(m_hunt, self.ph_strength, torch.zeros_like(self.ph_strength)))

            flat_h = self.herb_y * H + self.herb_x  # [W, H_herb]
            cnt_at_h = h_cnt.gather(1, flat_h)
            pow_at_h = h_pow.gather(1, flat_h)
            can_hunt = self.herb_alive & (cnt_at_h >= 1.0) & (~self.herb_large | (cnt_at_h >= 2.0))
            if can_hunt.any():
                p_succ = torch.where(
                    self.herb_large,
                    (0.12 * pow_at_h).clamp(max=0.85),
                    (0.35 * pow_at_h).clamp(max=0.90),
                )
                u = torch.rand(self.herb_alive.shape, generator=self.gen, device=self.device)
                killed_h = can_hunt & (u < p_succ)
                if killed_h.any():
                    self.herb_alive = self.herb_alive & ~killed_h
                    meat_drop = torch.where(killed_h, torch.where(self.herb_large, MEAT_LARGE, MEAT_SMALL), 0.0)
                    self.meat.view(W, H * H).scatter_add_(1, flat_h, meat_drop)
                    self.total_hunts_ok += killed_h.long().sum(dim=1)
                    self.total_joint_hunts_ok += (killed_h & self.herb_large).long().sum(dim=1)

        # 3. Physiology & Homeostasis (exact match to vel-world)
        self.age = torch.where(self.alive, self.age + 1, self.age)
        resting = (it == INTENT_IDX["intent/rest"]) | (it == INTENT_IDX["intent/calm"])
        meta = (
            c.basal_metabolism
            * (self.ph_size ** 0.75)
            * self.ph_metabolism
            * torch.where(resting, 0.7, 1.0)
            * torch.where(st == LARVA, 0.7, 1.0)
        )
        self.energy = torch.where(active, self.energy - meta, self.energy)
        self.salt = torch.where(active, self.salt - c.salt_loss_per_tick * self.ph_size, self.salt)

        amb = self.temp_field[wi, self.y, self.x]
        in_sh = (self.shelter[wi, self.y, self.x] > 0) | self.cave_mask[wi, self.y, self.x]
        fire_near = self._fire_near_mask(self.y, self.x)
        in_w = self.water_mask[wi, self.y, self.x]
        ins = torch.where(in_sh, c.shelter_insulation, 0.0)
        amb_eff = amb + ins * (12.0 - amb) + torch.where(fire_near, c.fire_heat, 0.0) - torch.where(in_w, 4.0, 0.0)
        starve_drop = 8.0 * (1.0 - torch.clamp(self.energy / ENERGY_SET, 0.0, 1.0))
        t_target = c.core_temp_set + 0.5 * (amb_eff - 12.0) - starve_drop
        self.core_temp = torch.where(active, self.core_temp + c.thermal_inertia * (t_target - self.core_temp), self.core_temp)

        low_thr = c.core_temp_lethal_low - self.ph_cold_tol
        cold = torch.clamp((low_thr - self.core_temp) / 6.0, 0.0, 3.0)
        hot = torch.clamp((self.core_temp - c.core_temp_lethal_high) / 6.0, 0.0, 3.0)
        starving = (self.energy <= 0.0).float()
        saltless = (self.salt <= 0.0).float()
        para = self.parasite_load * (1.0 - self.ph_para_res)
        dmg = (
            cold * c.cold_damage
            + hot * c.heat_damage
            + starving * c.starvation_damage
            + saltless * c.salt_damage
            + para * c.parasite_damage_per_tick * 8.0
        )
        regen = torch.where((dmg == 0.0) & (self.energy > 0.3), c.integrity_regen, 0.0)
        self.integrity = torch.where(active, (self.integrity - dmg + regen).clamp(-0.5, 1.0), self.integrity)
        self.energy = torch.where(active, self.energy.clamp(min=0.0), self.energy)
        self.salt = torch.where(active, self.salt.clamp(min=0.0), self.salt)
        self.parasite_load = torch.where(active, (self.parasite_load - c.parasite_clear_per_tick * 12.0).clamp(min=0.0), self.parasite_load)

        # Passive parasite infection in pond/river
        wet_p = active & self.pond_river_mask[wi, self.y, self.x]
        if wet_p.any():
            pload = self.parasite[wi, self.y, self.x]
            pinf = c.parasite_infection_rate * pload * (1.0 - self.ph_para_res)
            u = torch.rand((W, C), generator=self.gen, device=self.device)
            inf = wet_p & (pload > 0.02) & (u < pinf)
            self.parasite_load = torch.where(inf, (self.parasite_load + 0.2 + 0.4 * pload).clamp(max=1.0), self.parasite_load)

        # 4. Fauna step (vectorized herbivores & predators + group defense)
        killed_predator = self._step_fauna(active, st)

        # 5. Homeostatic pleasure & pain (exact vel-world formula)
        D = self._compute_drive_discomfort()
        delta = self.drive_prev - D
        self.pleasure = torch.where(active, torch.clamp(delta, min=0.0) * SCALE_PLEASURE * self.ph_w_pleasure, torch.zeros_like(D))
        self.pain = torch.where(active, D + torch.clamp(-delta, min=0.0) * SCALE_PLEASURE, torch.zeros_like(D))
        self.drive_prev = torch.where(active, D, self.drive_prev)

        # 6. Fires, shelters, daily regeneration, slow ecological update
        self.fire = (self.fire - 1).clamp(min=0)
        if self.tick % c.ticks_per_day == 0:
            self._daily_update()
        if self.tick % c.slow_update_ticks == 0:
            self._slow_ecology_update()

        # 7. Finalize deaths (with exact cause attribution & carcass meat drop)
        died_mask = self._finalize_deaths(active, killed_violence, killed_predator)

        # 8. Births (gestation completion -> crossover + sparse mutation)
        born_mask = self._process_births()

        # Cooldown decrement & alive telemetry
        self.mate_cooldown = torch.where(self.alive, (self.mate_cooldown - 1).clamp(min=0), self.mate_cooldown)
        self.agent_ticks_alive += self.alive.double().sum(dim=1)
        self.tick += 1

        return {
            "died": died_mask,          # [W, C] bool
            "born": born_mask,          # [W, C] bool
            "pleasure": self.pleasure,  # [W, C] float
            "pain": self.pain,          # [W, C] float
            "conceived": self.last_conceived,
            "gave_birth": self.last_gave_birth,
            "feed_amt": self.last_feed_amt,
            "feed_larva": self.last_feed_target_larva,
        }

    # ------------------------------------------------------------------ Fauna (GPU)
    def _step_fauna(self, vel_active: torch.Tensor, vel_st: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        W, C, H = self.W, self.C, self.H
        wi = self.world_arange[:, None]
        killed_pred = torch.zeros((W, C), dtype=torch.bool, device=self.device)

        # --- Herbivores: random/gradient walk + graze plants ---
        if self.herb_alive.any():
            # Move every 2 ticks on average
            mv = self.herb_alive & (torch.rand(self.herb_alive.shape, generator=self.gen, device=self.device) < 0.5)
            d_idx = torch.randint(0, 8, self.herb_alive.shape, generator=self.gen, device=self.device)
            ny = (self.herb_y + self.nb_dy[d_idx]).clamp(0, H - 1)
            nx = (self.herb_x + self.nb_dx[d_idx]).clamp(0, H - 1)
            ok = mv & ~self.water_mask[wi, ny, nx]
            self.herb_y = torch.where(ok, ny, self.herb_y)
            self.herb_x = torch.where(ok, nx, self.herb_x)

            # Graze plants
            pl = self.plants[wi, self.herb_y, self.herb_x]
            bite = torch.where(self.herb_alive, torch.minimum(pl, torch.full_like(pl, c.herb_bite)), torch.zeros_like(pl))
            flat_h = self.herb_y * H + self.herb_x
            self.plants.view(W, H * H).scatter_add_(1, flat_h, -bite)
            self.plants.clamp_(min=0.0)
            self.herb_e = torch.where(
                self.herb_alive,
                (self.herb_e + bite * c.herb_efficiency - c.herb_metabolism).clamp(max=c.herb_energy_cap),
                self.herb_e,
            )
            self.herb_alive = self.herb_alive & (self.herb_e > 0.0)

        # --- Predators: move toward nearest Vel or herbivore, attack Vel with group defense ---
        if self.pred_alive.any():
            # Distance from each predator to each active Vel [W, P, C]
            dy_pv = (self.y.unsqueeze(1) - self.pred_y.unsqueeze(2)).float()
            dx_pv = (self.x.unsqueeze(1) - self.pred_x.unsqueeze(2)).float()
            dist_pv = torch.sqrt(dy_pv * dy_pv + dx_pv * dx_pv + 1e-8)
            in_s = vel_active.unsqueeze(1) & (dist_pv <= c.pred_sense)
            min_d, min_v = torch.where(in_s, dist_pv, torch.full_like(dist_pv, 1e4)).min(dim=-1)  # [W, P]
            has_prey = self.pred_alive & (min_d < 1e3)

            # Move step toward prey or random wander
            ty = self.y.gather(1, min_v)
            tx = self.x.gather(1, min_v)
            step_y = torch.sign(ty - self.pred_y)
            step_x = torch.sign(tx - self.pred_x)
            rand_d = torch.randint(0, 8, self.pred_alive.shape, generator=self.gen, device=self.device)
            dy_m = torch.where(has_prey, step_y, self.nb_dy[rand_d])
            dx_m = torch.where(has_prey, step_x, self.nb_dx[rand_d])
            mv_p = self.pred_alive & (torch.rand(self.pred_alive.shape, generator=self.gen, device=self.device) < 0.65)
            ny = (self.pred_y + dy_m).clamp(0, H - 1)
            nx = (self.pred_x + dx_m).clamp(0, H - 1)
            ok_p = mv_p & ~self.water_mask[wi, ny, nx] & (self.fire[wi, ny, nx] == 0)
            self.pred_y = torch.where(ok_p, ny, self.pred_y)
            self.pred_x = torch.where(ok_p, nx, self.pred_x)

            # Predator attack on adjacent Vel (Chebyshev <= 1)
            adj_p = has_prey & ((ty - self.pred_y).abs() <= 1) & ((tx - self.pred_x).abs() <= 1)
            if adj_p.any():
                # Group defense: count adult Vel within Chebyshev <= 1 of victim
                w_p, p_idx = adj_p.nonzero(as_tuple=True)
                v_idx = min_v[w_p, p_idx]
                vy = self.y[w_p, v_idx].unsqueeze(-1)
                vx = self.x[w_p, v_idx].unsqueeze(-1)
                helpers = (
                    vel_active[w_p]
                    & (vel_st[w_p] >= ADULT)
                    & ((self.y[w_p] - vy).abs() <= 1)
                    & ((self.x[w_p] - vx).abs() <= 1)
                ).float().sum(dim=-1) - 1.0
                helpers = helpers.clamp(min=0.0)
                self.pred_hp[w_p, p_idx] -= 0.2 * helpers * self.ph_strength[w_p, v_idx]
                hit = torch.rand(w_p.shape, generator=self.gen, device=self.device) < 0.55
                if hit.any():
                    wh, vh, ph_ = w_p[hit], v_idx[hit], p_idx[hit]
                    larva_m = torch.where(vel_st[wh, vh] == LARVA, 1.4, 1.0)
                    dmg = c.predator_damage * larva_m / self.ph_size[wh, vh].clamp(min=0.3)
                    self.integrity[wh, vh] -= dmg
                    self.pred_e[wh, ph_] = (self.pred_e[wh, ph_] + c.pred_kill_gain * 0.4).clamp(max=4.0)
                    dead_now = self.integrity[wh, vh] <= 0
                    if dead_now.any():
                        killed_pred[wh[dead_now], vh[dead_now]] = True

            self.pred_e = torch.where(self.pred_alive, self.pred_e - c.pred_metabolism, self.pred_e)
            self.pred_alive = self.pred_alive & (self.pred_e > 0.0) & (self.pred_hp > 0.0)

        return killed_pred

    # ------------------------------------------------------------------ Daily & Slow Ecology
    def _daily_update(self) -> None:
        c = self.cfg
        self.shelter = (self.shelter - 1.0).clamp(min=0.0)
        self.substances = torch.minimum(self.substances + c.regen_per_day * self.sub_cap, self.sub_cap)
        self.salt_state = torch.minimum(self.salt_state + 0.01 * self.salt_cap, self.salt_cap)
        # Predator immigration floor every 12 days
        day = self.tick // c.ticks_per_day
        if c.pred_immigration_floor > 0 and day > 0 and day % c.pred_immigration_interval_days == 0:
            n_pred = self.pred_alive.sum(dim=1)  # [W]
            need = n_pred < c.pred_immigration_floor
            if need.any():
                for w in need.nonzero(as_tuple=True)[0].tolist():
                    dead_slots = (~self.pred_alive[w]).nonzero(as_tuple=True)[0]
                    k = min(c.pred_immigration_n, dead_slots.numel())
                    if k > 0:
                        sl = dead_slots[:k]
                        self.pred_alive[w, sl] = True
                        self.pred_y[w, sl] = torch.randint(0, self.H, (k,), generator=self.gen, device=self.device)
                        self.pred_x[w, sl] = torch.randint(0, self.H, (k,), generator=self.gen, device=self.device)
                        self.pred_e[w, sl] = 1.8
                        self.pred_hp[w, sl] = 1.0

    def _slow_ecology_update(self) -> None:
        c = self.cfg
        dt_days = c.slow_update_ticks / float(c.ticks_per_day)
        _, _, _, _, year_phase, _, _ = self._sky_scalars()
        light_season = max(0.1, min(1.0, 0.55 + 0.45 * math.cos(2.0 * math.pi * (year_phase - 0.375))))
        # Logistic plant growth + cultivated bonus + neighbor seed spread
        cap = self.fertility * c.plant_capacity
        cult_mult = torch.where(self.cultivated > 0, c.cultivated_bonus, 1.0)
        growth = c.plant_growth_per_day * dt_days * light_season * self.humidity[:, None, None] * cult_mult
        pl = self.plants
        pl = pl + growth * pl * (1.0 - pl / cap.clamp(min=1e-4)).clamp(min=0.0)
        # Seed spread via 3x3 average pooling
        nb_pl = F.avg_pool2d(pl.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
        pl = torch.minimum(pl + c.plant_seed_spread * dt_days * nb_pl * (self.fertility > 0.05).float(), cap)
        self.plants = pl.clamp(min=0.0)
        self.cultivated = (self.cultivated - dt_days).clamp(min=0.0)

        # Algae growth
        al_cap = torch.where(self.water_mask, c.algae_capacity, 0.0)
        self.algae = torch.minimum(
            self.algae + c.algae_growth_per_day * dt_days * light_season * (self.algae + 0.05) * (1.0 - self.algae / al_cap.clamp(min=1e-4)).clamp(min=0.0),
            al_cap,
        )
        # Meat spoilage
        self.meat = (self.meat * (1.0 - 0.12 * dt_days)).clamp(min=0.0)
        # Parasite growth in warm stagnant water
        warm_stagnant = self.pond_river_mask & (self.temp_field > c.parasite_temp_threshold)
        self.parasite = torch.where(
            warm_stagnant,
            (self.parasite + c.parasite_growth_per_day * dt_days * (self.parasite + 0.05)).clamp(max=1.0),
            (self.parasite * (1.0 - 0.08 * dt_days)).clamp(min=0.0),
        )

    # ------------------------------------------------------------------ Deaths & Births
    def _finalize_deaths(
        self,
        active: torch.Tensor,
        killed_violence: torch.Tensor,
        killed_predator: torch.Tensor,
    ) -> torch.Tensor:
        c = self.cfg
        W, H = self.W, self.H
        dead_integ = active & (self.integrity <= 0.0)
        dead_age = active & ~dead_integ & (self.age >= self.lifespan)
        died = dead_integ | dead_age
        if not died.any():
            return died

        # Classify exact death cause
        cause = torch.full((W, self.C), CAUSE_IDX["injury"], dtype=torch.long, device=self.device)
        cause = torch.where(self.parasite_load > 0.2, torch.full_like(cause, CAUSE_IDX["disease"]), cause)
        cause = torch.where(self.salt <= 0.0, torch.full_like(cause, CAUSE_IDX["salt"]), cause)
        cause = torch.where(self.energy <= 0.0, torch.full_like(cause, CAUSE_IDX["starvation"]), cause)
        cause = torch.where(self.core_temp > c.core_temp_lethal_high, torch.full_like(cause, CAUSE_IDX["heat"]), cause)
        cause = torch.where(self.core_temp < c.core_temp_lethal_low, torch.full_like(cause, CAUSE_IDX["cold"]), cause)
        cause = torch.where(killed_predator, torch.full_like(cause, CAUSE_IDX["predator"]), cause)
        cause = torch.where(killed_violence, torch.full_like(cause, CAUSE_IDX["violence"]), cause)
        cause = torch.where(dead_age, torch.full_like(cause, CAUSE_IDX["old_age"]), cause)

        # Record counts & drop carcass meat (0.6 * size)
        w_d, c_d = died.nonzero(as_tuple=True)
        self.total_deaths.scatter_add_(0, w_d, torch.ones_like(w_d))
        c_codes = cause[w_d, c_d]
        self.death_causes.index_put_((w_d, c_codes), torch.ones_like(w_d), accumulate=True)
        meat_drop = 0.6 * self.ph_size[w_d, c_d]
        self.meat.index_put_((w_d, self.y[w_d, c_d], self.x[w_d, c_d]), meat_drop, accumulate=True)

        # Clear dead slots
        self.alive[w_d, c_d] = False
        self.pregnant_until[w_d, c_d] = -1
        self.inventory[w_d, c_d] = -1
        return died

    def _process_births(self) -> torch.Tensor:
        c = self.cfg
        born = torch.zeros((self.W, self.C), dtype=torch.bool, device=self.device)
        due = self.alive & (self.pregnant_until >= 0) & (self.tick >= self.pregnant_until)
        if not due.any():
            return born

        w_f, f_idx = due.nonzero(as_tuple=True)
        any_spawned = False
        for k in range(w_f.numel()):
            w, f = int(w_f[k]), int(f_idx[k])
            self.pregnant_until[w, f] = -1
            self.last_gave_birth[w, f] = True
            fert = float(self.ph_fertility[w, f].item())
            u_twin = float(torch.rand((), generator=self.gen, device=self.device).item())
            n_kids = 1 + int(u_twin < 0.35 * fert)
            free_slots = (~self.alive[w]).nonzero(as_tuple=True)[0]
            n_spawn = min(n_kids, free_slots.numel())
            if n_spawn > 0:
                any_spawned = True
                ga = self.genome[w, f]
                gb = self.partner_genome[w, f]
                for ki in range(n_spawn):
                    sl = int(free_slots[ki])
                    # Exact crossover + sparse Gaussian mutation (vel-world/vel/genome.py)
                    mask = torch.rand(32, generator=self.gen, device=self.device) < 0.5
                    mix = torch.rand(32, generator=self.gen, device=self.device) * 0.25
                    child_g = torch.where(mask, ga * (1.0 - mix) + gb * mix, gb * (1.0 - mix) + ga * mix)
                    mut_m = torch.rand(32, generator=self.gen, device=self.device) < c.mutation_rate
                    child_g = (child_g + mut_m.float() * torch.randn(32, generator=self.gen, device=self.device) * c.mutation_sigma).clamp(0.0, 1.0)

                    dy = int(torch.randint(-1, 2, (), generator=self.gen, device=self.device).item())
                    dx = int(torch.randint(-1, 2, (), generator=self.gen, device=self.device).item())
                    ny = max(0, min(self.H - 1, int(self.y[w, f]) + dy))
                    nx = max(0, min(self.H - 1, int(self.x[w, f]) + dx))
                    if bool(self.water_mask[w, ny, nx].item()):
                        ny, nx = int(self.y[w, f]), int(self.x[w, f])

                    self.alive[w, sl] = True
                    self.y[w, sl] = ny
                    self.x[w, sl] = nx
                    self.heading[w, sl] = torch.randint(0, 8, (), generator=self.gen, device=self.device)
                    self.move_progress[w, sl] = 0.0
                    self.energy[w, sl] = 0.55
                    self.salt[w, sl] = 0.55
                    self.integrity[w, sl] = 1.0
                    self.core_temp[w, sl] = c.core_temp_set
                    self.age[w, sl] = 0
                    self.sex[w, sl] = torch.randint(0, 2, (), generator=self.gen, device=self.device)
                    self.lineage[w, sl] = self.lineage[w, f]
                    self.generation[w, sl] = self.generation[w, f] + 1
                    self.pregnant_until[w, sl] = -1
                    self.mate_cooldown[w, sl] = 0
                    self.parasite_load[w, sl] = 0.0
                    self.calm[w, sl] = False
                    self.genome[w, sl] = child_g
                    self.inventory[w, sl] = -1
                    self.cur_intent[w, sl] = INTENT_IDX["intent/rest"]
                    born[w, sl] = True
                    self.total_births[w] += 1
            self.energy[w, f] = max(0.05, float(self.energy[w, f].item()) - 0.25)

        if any_spawned:
            self._express_pheno()
            self.lifespan = torch.where(born, (self.ph_lifespan * c.ticks_per_season).long(), self.lifespan)
            self.drive_prev = torch.where(born, self._compute_drive_discomfort(), self.drive_prev)
        return born

    # ------------------------------------------------------------------ Metrics
    def metrics_per_world(self) -> dict[str, np.ndarray]:
        """Return per-world viability metrics matching emergence_lab / MENTE_V2_RISULTATI.md."""
        days = max(1e-6, self.tick / float(self.cfg.ticks_per_day))
        agent_days = (self.agent_ticks_alive / float(self.cfg.ticks_per_day)).cpu().numpy()
        n_alive_mean = agent_days / days
        n_alive_end = self.alive.long().sum(dim=1).cpu().numpy()
        births = self.total_births.cpu().numpy()
        deaths = self.total_deaths.cpu().numpy()
        births_per_death = births / np.maximum(deaths, 1)
        causes = self.death_causes.cpu().numpy()  # [W, N_CAUSES]
        denom = np.maximum(deaths, 1)
        violence_share = causes[:, CAUSE_IDX["violence"]] / denom
        starvation_share = causes[:, CAUSE_IDX["starvation"]] / denom
        predator_share = causes[:, CAUSE_IDX["predator"]] / denom
        cold_share = causes[:, CAUSE_IDX["cold"]] / denom
        return {
            "agent_days": agent_days,
            "n_alive_mean": n_alive_mean,
            "n_alive_end": n_alive_end.astype(np.float64),
            "births": births.astype(np.float64),
            "deaths": deaths.astype(np.float64),
            "births_per_death": births_per_death,
            "violence_deaths": causes[:, CAUSE_IDX["violence"]].astype(np.float64),
            "violence_share": violence_share,
            "starvation_share": starvation_share,
            "predator_share": predator_share,
            "cold_share": cold_share,
            "conceptions": self.total_conceptions.cpu().numpy().astype(np.float64),
            "care_larva": self.total_care_larva.cpu().numpy().astype(np.float64),
            "hunts_ok": self.total_hunts_ok.cpu().numpy().astype(np.float64),
            "joint_hunts_ok": self.total_joint_hunts_ok.cpu().numpy().astype(np.float64),
            "crafts": self.total_crafts.cpu().numpy().astype(np.float64),
        }
