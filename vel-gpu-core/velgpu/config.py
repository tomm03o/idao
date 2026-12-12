"""Configuration dataclasses faithfully mirroring vel-world and velmind.core.

All physics, homeostasis, ecology, field channel, drive, and PPO defaults match
Claude's `vel-world/vel/config.py` and `vel-mind/src/velmind/core/*`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field


# Terrain cell codes (matching vel-world/vel/terrain.py)
LAND = 0
SEA = 1
RIVER = 2
POND = 3
ROCK = 4
CAVE = 5
N_CELL_TYPES = 6

# Life stage codes (matching vel-world/vel/world.py)
EGG = 0
LARVA = 1
ADULT = 2
ELDER = 3

# Homeostasis constants (exact match to vel-world/vel/world.py)
ENERGY_SET = 0.65
SALT_SET = 0.55
SCALE_PLEASURE = 25.0
MATE_WINDOW = 12
MEAT_SMALL = 1.6
MEAT_LARGE = 4.5

# Intent indices (exact 16 intents from vel-world)
INTENT_NAMES = (
    "intent/move",       # 0: dir (0..7)
    "intent/rest",       # 1
    "intent/eat",        # 2
    "intent/take_salt",  # 3
    "intent/gather",     # 4: substance (0..7)
    "intent/combine",    # 5: slot (0..3), slot2 (0..3)
    "intent/use",        # 6: slot (0..3)
    "intent/shelter",    # 7: slot (0..3)
    "intent/fire",       # 8: slot (0..3)
    "intent/sow",        # 9
    "intent/mate",       # 10: target (percept pointer)
    "intent/feed",       # 11: target (percept pointer)
    "intent/give",       # 12: target (percept pointer), slot (0..3)
    "intent/attack",     # 13: target (percept pointer)
    "intent/hunt",       # 14
    "intent/calm",       # 15
)
INTENT_IDX = {name: i for i, name in enumerate(INTENT_NAMES)}
N_INTENTS = len(INTENT_NAMES)

# Percept kind vocabulary (fixed dense integer IDs, zero string overhead)
PK_PAD = 0
PK_PLANT = 1
PK_MEAT = 2
PK_SALT = 3
PK_WATER = 4
PK_SUB0 = 5  # 5..12 = substances 0..7
PK_VEL = 13
PK_HERB_SMALL = 14
PK_HERB_LARGE = 15
PK_PREDATOR = 16
PK_NORTH = 17
N_PERCEPT_KINDS = 18

# Sense IDs
SENSE_PAD = 0
SENSE_CHEM = 1
SENSE_VIB = 2
SENSE_TOUCH = 3
SENSE_ORIENT = 4
N_SENSES = 5

# Death cause codes
CAUSE_NAMES = (
    "starvation",
    "salt",
    "cold",
    "heat",
    "disease",
    "predator",
    "violence",
    "old_age",
    "injury",
)
CAUSE_IDX = {c: i for i, c in enumerate(CAUSE_NAMES)}
N_CAUSES = len(CAUSE_NAMES)

# Chemistry property indices
PROP_NUTRITION = 0
PROP_FUEL = 1
PROP_PRESERVE = 2
PROP_MEDICINE = 3
PROP_HARDNESS = 4
PROP_INSULATION = 5
PROP_SALT = 6
PROP_TOXICITY = 7
N_PROPS = 8

# Genome gene indices (exact 32 genes from vel-world/vel/genome.py)
GENES = (
    "size", "speed_land", "speed_water", "strength", "metabolism", "lifespan",
    "fertility", "cold_tolerance", "parasite_resistance",
    "range_chem", "range_vibration", "range_light",
    "field_power", "emanation",
    "band0", "band1", "band2", "band3", "band4", "band5", "band6", "band7",
    "w_pain_energy", "w_pain_salt", "w_pain_integrity", "w_pain_temp", "w_pleasure",
    "curiosity", "social_bond",
    "eman_basis0", "eman_basis1", "eman_basis2",
)
G = {name: i for i, name in enumerate(GENES)}

TRAIT_RANGES = {
    "size": (0.6, 1.4),
    "speed_land": (0.30, 0.65),
    "speed_water": (0.60, 1.00),
    "strength": (0.6, 1.4),
    "metabolism": (0.75, 1.25),
    "lifespan": (6.0, 10.0),
    "fertility": (0.5, 1.5),
    "cold_tolerance": (0.0, 5.0),
    "parasite_resistance": (0.0, 0.7),
    "range_chem": (1.0, 3.0),
    "range_vibration": (4.0, 12.0),
    "range_light": (2.0, 4.0),
    "field_power": (0.5, 2.0),
    "emanation": (0.02, 0.25),
    "w_pain_energy": (0.5, 2.0),
    "w_pain_salt": (0.5, 2.0),
    "w_pain_integrity": (0.5, 2.5),
    "w_pain_temp": (0.5, 2.0),
    "w_pleasure": (0.5, 1.5),
    "curiosity": (0.0, 1.0),
    "social_bond": (0.0, 1.0),
}

# 8-neighbor offsets (E, NE, N, NW, W, SW, S, SE) matching compass_angle = k*pi/4
NEIGHBORS_DY = (0, -1, -1, -1, 0, 1, 1, 1)
NEIGHBORS_DX = (1, 1, 0, -1, -1, -1, 0, 1)


@dataclass
class WorldConfigGPU:
    n_worlds: int = 32
    grid_size: int = 128          # 128 default for fast batched GPU (supports 256 too)
    max_agents: int = 64          # slots per world (founders=24, room for population growth)
    n_init: int = 24
    n_lineages: int = 4           # 4 founding lineages (6 agents each -> kin selection meaningful)
    max_herbs: int = 256          # scaled to grid area (128^2 = 1/4 of 256^2 -> ~225 init)
    herb_init: int = 225
    herb_large_fraction: float = 0.25
    max_preds: int = 32
    pred_init: int = 18
    pred_immigration_floor: int = 4
    pred_immigration_interval_days: int = 12
    pred_immigration_n: int = 2

    # Time (exact match to vel-world)
    ticks_per_day: int = 64
    days_per_season: int = 30
    seasons_per_year: int = 4
    moon_periods_days: tuple[int, int] = (17, 29)
    slow_update_ticks: int = 16

    # Terrain & Climate (exact match)
    sea_fraction: float = 0.22
    rock_height_quantile: float = 0.80
    cave_density: float = 0.015
    salt_deposits: int = 14
    salt_deposit_radius: int = 3
    magnetic_anomalies: int = 4
    mean_temp: float = 12.0
    seasonal_amplitude: float = 16.0
    diurnal_amplitude: float = 5.0
    lapse_rate: float = 22.0
    water_moderation: float = 0.45
    cave_moderation: float = 0.80
    drought_period_years: float = 3.7
    drought_strength: float = 0.75
    base_humidity: float = 0.55

    # Chemistry (exact 8 base + 40 reactions)
    n_base: int = 8
    n_reactions: int = 40
    layer_sizes: tuple[int, int, int] = (20, 14, 6)
    base_abundance: float = 1.0
    regen_per_day: float = 0.02

    # Ecology (exact match)
    plant_growth_per_day: float = 0.08
    plant_capacity: float = 4.0
    plant_seed_spread: float = 0.015
    cultivated_bonus: float = 2.2
    cultivated_decay_days: float = 90.0
    algae_capacity: float = 1.6
    algae_growth_per_day: float = 0.06
    herb_metabolism: float = 0.0016
    pred_metabolism: float = 0.0012
    herb_bite: float = 0.012
    herb_efficiency: float = 0.25
    herb_birth_energy: float = 2.4
    pred_birth_energy: float = 3.4
    herb_energy_cap: float = 3.2
    pred_kill_gain: float = 0.7
    pred_sense: int = 9
    herb_sense: int = 6
    parasite_growth_per_day: float = 0.05
    parasite_temp_threshold: float = 14.0
    parasite_infection_rate: float = 0.004
    parasite_damage_per_tick: float = 0.00035
    parasite_clear_per_tick: float = 0.00002

    # Species physiology (exact match)
    mutation_sigma: float = 0.05
    mutation_rate: float = 0.15
    egg_days: int = 6
    larva_days: int = 36
    elder_fraction: float = 0.8
    gestation_days: int = 4
    mating_cooldown_days: int = 24
    energy_max: float = 1.0
    salt_max: float = 1.0
    basal_metabolism: float = 0.00045
    move_cost_land: float = 0.00035
    move_cost_water: float = 0.0002
    salt_loss_per_tick: float = 0.00008
    core_temp_set: float = 30.0
    core_temp_lethal_low: float = 18.0
    core_temp_lethal_high: float = 44.0
    thermal_inertia: float = 0.02
    shelter_insulation: float = 0.85
    fire_heat: float = 14.0
    eat_rate: float = 0.06
    salt_rate: float = 0.05
    larva_feed_rate: float = 0.04
    larva_self_feed_factor: float = 0.15
    integrity_regen: float = 0.0004
    starvation_damage: float = 0.002
    salt_damage: float = 0.0012
    cold_damage: float = 0.004
    heat_damage: float = 0.003
    predator_damage: float = 0.25
    attack_damage: float = 0.12
    calm_cost_per_tick: float = 0.0006
    inventory_slots: int = 4

    # Observation token capacities
    max_chem_percepts: int = 8
    max_ent_percepts: int = 7   # +1 orient/north => P_max = 16
    max_heard: int = 4
    max_mem_tokens: int = 8

    @property
    def ticks_per_season(self) -> int:
        return self.ticks_per_day * self.days_per_season

    @property
    def days_per_year(self) -> int:
        return self.days_per_season * self.seasons_per_year

    @property
    def ticks_per_year(self) -> int:
        return self.ticks_per_day * self.days_per_year

    @property
    def p_max(self) -> int:
        return self.max_chem_percepts + self.max_ent_percepts + 1


@dataclass
class FieldConfigGPU:
    bands: int = 8
    components: int = 4
    say_frames: int = 2
    r0: float = 4.0
    max_range: float = 32.0
    lobe_exponent: float = 4.0
    energy_cost_alpha: float = 0.0004
    noise_sigma: float = 0.05
    water_attenuation: tuple[float, ...] = (0.02, 0.04, 0.08, 0.15, 0.3, 0.5, 0.8, 1.2)
    rock_attenuation: tuple[float, ...] = (0.1, 1.5, 0.1, 1.5, 0.2, 2.0, 0.2, 2.0)
    channel_control: str = "none"   # "none" | "silent" | "scrambled" | "random_speaker"

    @property
    def frame_dim(self) -> int:
        return self.bands * self.components


@dataclass
class CogMapConfigGPU:
    enabled: bool = True
    max_sites: int = 12
    max_tokens: int = 8
    merge_radius: float = 1.5
    negative_radius: float = 1.0
    negative_factor: float = 0.3
    conf_decay: float = 0.9995
    min_conf: float = 0.05
    age_scale: float = 640.0


@dataclass
class DriveConfigGPU:
    enabled: bool = True
    conceive: float = 10.0
    birth: float = 10.0
    care_per_energy: float = 5.0
    larva_only: bool = True  # strictly blocks adult-adult feed exploit


@dataclass
class CoreNetConfigGPU:
    d_model: int = 64
    d_hidden: int = 128
    n_heads: int = 4
    n_layers: int = 1
    ff: int = 128
    say_frames: int = 2
    say_amp: float = 1.0
    say_log_std_init: float = math.log(0.3)
    say_log_std_min: float = math.log(0.05)
    say_log_std_max: float = math.log(1.0)
    speak: bool = True
    listen: bool = True


@dataclass
class PPOConfigGPU:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    value_clip: float = 0.2
    epochs: int = 4
    seq_len: int = 16
    minibatch_seqs: int = 128
    lr: float = 3e-4
    adam_eps: float = 1e-5
    max_grad_norm: float = 0.5
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    pred_coef: float = 0.5
    signal_coef: float = 0.0     # Eccles et al. 2019 positive signalling
    listen_coef: float = 0.0     # Eccles et al. 2019 positive listening
    listen_contrastive: bool = False  # If True, contrast p(a|m_i) vs p(a|m_perm) at h_mask=True (fixes presence-bit collapse!)
    death_pain: float = 1.0      # absorbing death value = -death_pain / (1 - gamma)
    reward_clip: float = 10.0
    target_kl: float | None = 0.03

    @property
    def death_value(self) -> float:
        return -self.death_pain / max(1e-6, 1.0 - self.gamma)


@dataclass
class IteratedConfigGPU:
    enabled: bool = False
    period_updates: int = 10     # PPO updates between generational comm bottlenecks
    n_samples: int = 512
    steps: int = 80
    batch: int = 64
    lr: float = 3e-3
    listener: bool = True


@dataclass
class RunConfigGPU:
    world: WorldConfigGPU = dc_field(default_factory=WorldConfigGPU)
    field: FieldConfigGPU = dc_field(default_factory=FieldConfigGPU)
    cogmap: CogMapConfigGPU = dc_field(default_factory=CogMapConfigGPU)
    drives: DriveConfigGPU = dc_field(default_factory=DriveConfigGPU)
    net: CoreNetConfigGPU = dc_field(default_factory=CoreNetConfigGPU)
    ppo: PPOConfigGPU = dc_field(default_factory=PPOConfigGPU)
    iterated: IteratedConfigGPU = dc_field(default_factory=IteratedConfigGPU)
    act_every: int = 4
    train_every_decisions: int = 32   # 32 decisions * 4 ticks = 128 ticks (2 days) per PPO update
    kin_weight: float = 0.5
    learn: bool = True
    prior_reset_comm: bool = True
    listen_trial_every_decisions: int = 8
    device: str = "cuda"
