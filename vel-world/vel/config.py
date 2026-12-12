"""Configurazione del mondo di Vel.

Tutti i valori di default sono quelli del documento di progetto
("Specie: habitat progettato per l'emergenza"). Sono impostazioni iniziali da
tarare con esperimenti, quindi ogni costante del mondo passa da qui e nessun
modulo contiene numeri magici di dinamica.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field, asdict, fields, is_dataclass
from typing import Any
import json


@dataclass(frozen=True)
class TimeConfig:
    ticks_per_day: int = 64
    days_per_season: int = 30
    seasons_per_year: int = 4
    # Le due lune: periodi sinodici in giorni. Maree massime ogni lcm = 493 giorni.
    moon_periods_days: tuple[int, int] = (17, 29)

    @property
    def ticks_per_season(self) -> int:
        return self.ticks_per_day * self.days_per_season

    @property
    def days_per_year(self) -> int:
        return self.days_per_season * self.seasons_per_year

    @property
    def ticks_per_year(self) -> int:
        return self.ticks_per_day * self.days_per_year


@dataclass(frozen=True)
class TerrainConfig:
    size: int = 256
    noise_octaves: int = 6
    noise_base_cells: int = 8          # celle del reticolo più grossolano
    noise_persistence: float = 0.5
    sea_fraction: float = 0.22         # quota di celle sotto il livello del mare
    rock_height_quantile: float = 0.80 # sopra questa quota il suolo è roccia
    river_accumulation: float = 160.0  # celle drenate oltre cui scorre un fiume
    pond_min_depth: float = 0.004      # profondità minima di una conca per ristagnare
    cave_density: float = 0.010        # frazione delle celle rocciose che sono grotte
    salt_deposits: int = 28            # numero di giacimenti di sale minerale
    salt_deposit_radius: int = 3
    magnetic_anomalies: int = 6        # rocce magnetiche che deviano l'orientamento


@dataclass(frozen=True)
class ClimateConfig:
    # Temperature in gradi "del mondo" (scala Celsius per leggibilità nostra).
    mean_temp: float = 12.0
    seasonal_amplitude: float = 16.0   # inverno a mean - ampiezza
    diurnal_amplitude: float = 5.0
    lapse_rate: float = 22.0           # gradi persi dalla quota 0 alla quota 1
    water_moderation: float = 0.45     # l'acqua smorza escursioni stagionali e diurne
    cave_moderation: float = 0.8       # le grotte quasi annullano le escursioni
    weather_noise: float = 2.5         # rumore giornaliero spazialmente liscio
    # Siccità: ciclo nascosto. Un anno ogni `drought_period_years` (con fase
    # nascosta) le piogge crollano nella stagione calda.
    drought_period_years: float = 3.7
    drought_strength: float = 0.75
    base_humidity: float = 0.55


@dataclass(frozen=True)
class ChemistryConfig:
    n_base: int = 8
    n_reactions: int = 40
    # Profondità dell'albero tecnologico: quante reazioni per livello.
    layer_sizes: tuple[int, int, int] = (20, 14, 6)
    # Quota delle reazioni nel corpus iniziale e quota di queste descritte male.
    known_fraction: float = 0.5
    myth_fraction: float = 0.2
    # Abbondanza ambientale media delle sostanze base (unità per cella).
    base_abundance: float = 1.0
    regen_per_day: float = 0.02


@dataclass(frozen=True)
class EcologyConfig:
    plant_growth_per_day: float = 0.08     # crescita logistica massima
    plant_capacity: float = 4.0            # biomassa massima per cella fertile
    plant_seed_spread: float = 0.015       # diffusione spontanea giornaliera
    cultivated_bonus: float = 2.2          # moltiplicatore su celle seminate
    cultivated_decay_days: float = 90.0    # quanto dura l'effetto della semina
    algae_capacity: float = 1.6            # cibo acquatico per cella d'acqua
    algae_growth_per_day: float = 0.06
    herbivore_init: int = 900
    herbivore_large_fraction: float = 0.25 # grandi erbivori: servono >=2 Vel
    large_herbivore_flees_vel: bool = False # i grandi non scappano dai Vel: si possono accerchiare
    predator_init: int = 70
    herbivore_max: int = 4000
    predator_max: int = 100
    herbivore_sense: int = 6
    predator_sense: int = 9
    herbivore_birth_energy: float = 2.4
    predator_birth_energy: float = 3.4
    herbivore_metabolism: float = 0.0016   # energia per tick
    predator_metabolism: float = 0.0012
    herbivore_bite: float = 0.012
    herbivore_efficiency: float = 0.25     # energia per unità di biomassa mangiata
    herbivore_energy_cap: float = 3.2
    predator_kill_gain: float = 0.7
    # Immigrazione dalla terraferma oltre il mare: se i predatori scendono sotto la
    # soglia, ogni `interval` giorni ne arrivano `n` dal bordo. 0 = isola chiusa (ablazione).
    predator_immigration_floor: int = 12
    predator_immigration_interval_days: int = 12
    predator_immigration_n: int = 3
    predator_scavenge_rate: float = 0.04
    predator_scavenge_efficiency: float = 0.8
    animal_lifespan_days: tuple[int, int] = (600, 900)  # erbivori, predatori
    # Parassita dell'acqua stagnante.
    parasite_growth_per_day: float = 0.05
    parasite_temp_threshold: float = 14.0  # sotto non si moltiplica
    parasite_infection_rate: float = 0.004 # per tick per unità di carica
    parasite_damage_per_tick: float = 0.00035
    parasite_clear_per_tick: float = 0.00002


@dataclass(frozen=True)
class FieldConfig:
    bands: int = 8
    components: int = 4
    max_frames: int = 8                # T
    speed_cells_per_frame: float = 6.0 # v: frame di ritardo per cella = 1/v
    r0: float = 4.0                    # distanza caratteristica di attenuazione
    lobe_exponent: float = 4.0         # p in cos^p
    energy_cost_alpha: float = 0.0004  # E = alpha * sum ||x_t||^2
    focus_cost: float = 1.5            # moltiplicatore di costo per beta=1
    max_range: float = 48.0            # oltre questa distanza il contributo è trascurato
    line_samples: int = 12             # campioni lungo il segmento per tau
    # Attenuazione per banda: l'acqua smorza le bande alte, la roccia blocca alcune bande.
    water_attenuation: tuple[float, ...] = (0.02, 0.04, 0.08, 0.15, 0.3, 0.5, 0.8, 1.2)
    rock_attenuation: tuple[float, ...] = (0.1, 1.5, 0.1, 1.5, 0.2, 2.0, 0.2, 2.0)
    trace_decay_per_day: float = 0.01  # tracce chimiche scritte
    trace_write_cost: float = 0.02
    calm_cost_per_tick: float = 0.0006
    calm_emanation_factor: float = 0.25
    calm_thought_noise: float = 0.15
    contact_noise_factor: float = 0.05 # rumore del contatto rispetto al campo


@dataclass(frozen=True)
class SpeciesConfig:
    n_init: int = 24
    max_population: int = 512
    genome_size: int = 32
    mutation_sigma: float = 0.05
    mutation_rate: float = 0.15
    # Ciclo vitale (in stagioni; vita media ~8 stagioni = 2 anni del mondo).
    egg_days: int = 6
    larva_days: int = 36
    elder_fraction: float = 0.8        # frazione di vita oltre cui si è anziani
    gestation_days: int = 4
    mating_cooldown_days: int = 24
    # Omeostasi
    energy_max: float = 1.0
    salt_max: float = 1.0
    basal_metabolism: float = 0.00045  # per tick, prima dei moltiplicatori genetici
    move_cost_land: float = 0.00035
    move_cost_water: float = 0.0002
    salt_loss_per_tick: float = 0.00008
    core_temp_set: float = 30.0
    core_temp_lethal_low: float = 18.0
    core_temp_lethal_high: float = 44.0
    thermal_inertia: float = 0.02      # frazione dello scarto termico assorbita per tick
    shelter_insulation: float = 0.85
    fire_heat: float = 14.0
    eat_rate: float = 0.06             # energia per tick quando si mangia
    salt_rate: float = 0.05
    larva_feed_rate: float = 0.04      # quanto un adulto trasferisce a una larva
    larva_self_feed_factor: float = 0.15 # le larve mangiano male da sole
    integrity_regen: float = 0.0004
    starvation_damage: float = 0.002
    salt_damage: float = 0.0012
    cold_damage: float = 0.004
    heat_damage: float = 0.003
    predator_damage: float = 0.25
    attack_damage: float = 0.12
    thought_cost_per_call: float = 0.0008  # costo di pensare (chiamata alla mente)
    inventory_slots: int = 4
    care_kin_only: bool = True         # la cura (feed) vale solo verso larve proprie o di parenti


@dataclass(frozen=True)
class InfoConfig:
    """Asimmetria informativa: cio' che serve perche' parlare convenga.

    Senza queste meccaniche ogni Vel sente da se' cibo e predatori e la parola e' puro
    costo. Ogni meccanica ha il suo interruttore (ablazione) ed e' deterministica per seed.
    """
    # (a) depositi nascosti e a vita breve di cibo e sale, percepibili solo da alcuni
    caches_enabled: bool = True
    cache_per_10k_cells: float = 1.2     # depositi contemporanei ogni 10.000 celle (256x256 -> ~8)
    cache_lifetime_days: float = 3.0
    cache_food: float = 6.0              # unita' di cibo per deposito
    cache_salt: float = 1.5
    cache_salt_fraction: float = 0.35    # quota dei depositi che contiene sale
    cache_eat_rate: float = 0.15         # 2,5 volte il cibo normale
    cache_eat_efficiency: float = 0.9    # il doppio della pianta (0,45)
    cache_gene: str = "range_chem"       # gene che decide chi li annusa da lontano
    cache_gene_threshold: float = 0.5    # sotto la soglia: solo sulla cella stessa
    cache_sense_min: float = 2.0
    cache_sense_max: float = 16.0
    # (b) sentinelle: predatori visibili da lontano solo ad alcuni
    sentinel_enabled: bool = True
    sentinel_gene: str = "range_light"
    sentinel_gene_threshold: float = 0.5
    sentinel_blind_range: float = 2.5    # chi sta sotto soglia vede un predatore solo da qui
    sentinel_min: float = 5.0
    sentinel_max: float = 16.0
    # (c) grandi prede: "pincer" = >=2 cacciatori simultanei su celle DIVERSE entro `hunt_reach`;
    # "colocated" = la regola precedente (>=2 nella stessa cella della preda)
    hunt_mode: str = "pincer"
    hunt_reach: int = 2


@dataclass(frozen=True)
class WorldConfig:
    seed: int = 0
    time: TimeConfig = dc_field(default_factory=TimeConfig)
    terrain: TerrainConfig = dc_field(default_factory=TerrainConfig)
    climate: ClimateConfig = dc_field(default_factory=ClimateConfig)
    chemistry: ChemistryConfig = dc_field(default_factory=ChemistryConfig)
    ecology: EcologyConfig = dc_field(default_factory=EcologyConfig)
    field: FieldConfig = dc_field(default_factory=FieldConfig)
    species: SpeciesConfig = dc_field(default_factory=SpeciesConfig)
    info: InfoConfig = dc_field(default_factory=InfoConfig)
    # Ogni quanti tick si aggiornano i processi lenti (piante, clima di cella).
    slow_update_ticks: int = 16

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WorldConfig":
        return _from_dict(cls, d)

    def replace(self, **overrides: Any) -> "WorldConfig":
        """Override annidati con chiavi puntate: replace(**{"ecology.predator_init": 0})."""
        d = self.to_dict()
        for key, value in overrides.items():
            node = d
            parts = key.split(".")
            for p in parts[:-1]:
                if p not in node:
                    raise KeyError(f"sezione di configurazione sconosciuta: {key}")
                node = node[p]
            if parts[-1] not in node:
                raise KeyError(f"parametro di configurazione sconosciuto: {key}")
            node[parts[-1]] = value
        return WorldConfig.from_dict(d)


def _from_dict(cls: Any, d: dict[str, Any]) -> Any:
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        ftype = f.type if not isinstance(f.type, str) else _resolve(cls, f.name)
        if is_dataclass(ftype) and isinstance(v, dict):
            kwargs[f.name] = _from_dict(ftype, v)
        elif isinstance(v, list):
            kwargs[f.name] = tuple(v)
        else:
            kwargs[f.name] = v
    return cls(**kwargs)


def _resolve(cls: Any, name: str) -> Any:
    import typing
    hints = typing.get_type_hints(cls)
    return hints[name]
