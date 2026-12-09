"""Physical configuration of the modified Ender 3 painting machine and of the media.

All lengths are in millimetres, times in seconds, forces in newtons, volumes in
microlitres unless stated otherwise. Default values are those of a stock
Creality Ender 3 running Marlin 2.x (Creality example configuration) plus the
painting modifications described in ``docs/HARDWARE.md``.

Every value tagged ``# calib`` is identified on the real machine by
``painterbot.calibration`` and should be overwritten with the fitted value.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Tuple


# --------------------------------------------------------------------------------------
# Machine (kinematics, firmware limits, structural dynamics)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AxisDynamics:
    """Second-order compliance between commanded (stepper) and actual position.

    Belts + moving mass behave as a damped oscillator. Ender 3 resonances measured
    with ADXL345 by the Klipper community are ~40-55 Hz on X and ~30-40 Hz on Y
    (the Y axis carries the whole bed)."""

    natural_freq_hz: float
    damping_ratio: float


@dataclass(frozen=True)
class MachineConfig:
    bed_size: Tuple[float, float] = (235.0, 235.0)
    travel_max: Tuple[float, float, float] = (235.0, 235.0, 250.0)
    # Hardware mod: the Z endstop is raised 10 mm and Marlin is built with Z_MIN_POS -8, so the
    # G-code Z is the uncompressed tool-tip height above the bed and the spring-loaded tool can be
    # driven below the paper surface to build up contact force.
    z_min: float = -8.0
    steps_per_mm: Tuple[float, float, float] = (80.0, 80.0, 400.0)
    # Marlin DEFAULT_MAX_FEEDRATE (mm/s) X, Y, Z
    # Z raised from the stock 5 mm/s to 15 mm/s (firmware mod; the T8 lead screw handles it) because
    # every stroke needs at least two Z moves and wet-in-wet work is time critical.
    max_feedrate: Tuple[float, float, float] = (500.0, 500.0, 15.0)
    # Marlin DEFAULT_MAX_ACCELERATION (mm/s^2) X, Y, Z
    max_accel: Tuple[float, float, float] = (500.0, 500.0, 200.0)
    default_accel: float = 500.0          # M204 P/T
    junction_deviation: float = 0.013     # M205 J (mm)
    min_planner_speed: float = 0.05       # mm/s
    dynamics_x: AxisDynamics = AxisDynamics(45.0, 0.10)  # calib
    dynamics_y: AxisDynamics = AxisDynamics(34.0, 0.10)  # calib
    # Bed flatness: peak-to-valley of the low-order bed warp (mm). Stock Ender 3
    # glass/magnetic beds are commonly 0.1-0.3 mm out of plane.
    bed_warp_pv: float = 0.20             # calib (from a probed mesh)
    sim_dt: float = 1e-3                  # trajectory sampling period (s)
    tool_change_time: float = 6.0         # seconds spent by the M6 macro
    safe_z: float = 8.0                   # Z (holder) for travel moves above paper


# --------------------------------------------------------------------------------------
# Tool holder and tools
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HolderConfig:
    """Spring-loaded vertical slide that carries the tool on the X carriage.

    Compressing the spring by ``c`` mm produces a contact force
    ``F = preload + stiffness * c`` once the tool touches the surface. Beyond
    ``travel`` the slide bottoms out and the full Z-axis force is transmitted
    (a crash)."""

    stiffness: float = 0.60   # N/mm  calib
    preload: float = 0.05     # N     calib
    travel: float = 8.0       # mm


@dataclass(frozen=True)
class BrushConfig:
    name: str = "round_6"
    hair_length: float = 16.0      # mm, length of the tuft out of the ferrule
    belly_radius: float = 2.2      # mm, max radius of the tuft
    tip_radius: float = 0.15       # mm
    capacity_ul: float = 45.0      # water a saturated tuft holds
    bend_gain: float = 1.6         # contact length per mm of compression
    full_spread_compression: float = 4.0  # mm of compression at which the belly is fully pressed
    tip_relax_tau: float = 0.04    # s, elastic return of the tip when lifted
    bristle_count: int = 90
    stiffness: float = 0.045       # N/mm, bending stiffness of the tuft against the paper
    scrub: float = 0.004           # lifting of non-staining pigment per (mm/s of motion * pressure)
    transfer_rate: float = 2.2     # 1/s, water exchange coefficient brush<->paper per unit pressure
    pickup_rate: float = 0.6       # 1/s, wicking from wet paper back into the tuft


@dataclass(frozen=True)
class PencilConfig:
    name: str = "pencil_HB"
    grade: str = "HB"              # 4H..8B
    tip_radius0: float = 0.20      # mm after sharpening
    max_tip_radius: float = 0.9    # mm, a blunt lead saturates here
    wear_rate: float = 0.015       # mm of radius per unit of deposited graphite
    break_force: float = 3.5       # N, lead snaps above this
    deposit_rate: float = 1.0      # graphite amount per unit tooth penetration at full pressure


# Graphite hardness: (deposit multiplier, tooth compression multiplier, break force)
PENCIL_GRADES: Dict[str, Tuple[float, float, float]] = {
    "4H": (0.30, 0.55, 5.5),
    "2H": (0.45, 0.70, 5.0),
    "H":  (0.60, 0.85, 4.5),
    "HB": (0.80, 1.00, 3.5),
    "2B": (1.05, 1.15, 3.0),
    "4B": (1.35, 1.30, 2.5),
    "6B": (1.70, 1.45, 2.0),
    "8B": (2.10, 1.60, 1.6),
}


@dataclass(frozen=True)
class PenConfig:
    name: str = "fineliner_03"
    nib_radius: float = 0.17       # mm (0.3 mm line + small spread)
    flow_ul_per_s: float = 0.55    # ink flow when nib is in contact
    min_force: float = 0.08        # N for capillary flow to start
    ink_pigment: str = "carbon_black"
    ink_concentration: float = 9.0  # pigment amount per mm^3 of ink (KM areal units * mm^-1)


@dataclass(frozen=True)
class ToolSlot:
    kind: str           # "brush" | "pencil" | "pen"
    config: object
    length_offset: float  # tip height error after mounting (mm, + = tip higher than nominal). calib


# --------------------------------------------------------------------------------------
# Bed layout: paper, palette wells, water cup, towel, tool rack
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Station:
    name: str
    kind: str                    # "well" | "water" | "towel"
    center: Tuple[float, float]  # mm, bed coordinates
    radius: float                # mm
    surface_z: float             # height of the surface the tool tip touches (mm above bed)
    rim_z: float                 # top of the container wall; the tip must stay above it to cross the rim
    pigment: str = ""            # for wells
    liquid_z: float = 0.0        # water level for the rinse cup (tuft is immersed below it)


@dataclass(frozen=True)
class LayoutConfig:
    paper_origin: Tuple[float, float] = (8.0, 38.0)   # lower-left corner of the paper
    paper_size: Tuple[float, float] = (160.0, 160.0)
    paper_thickness: float = 0.30                      # 300 g/m^2 cold-press
    stations: Tuple[Station, ...] = field(default_factory=lambda: default_stations())
    tool_rack_x: Tuple[float, ...] = (20.0, 60.0, 100.0, 140.0)
    tool_rack_y: float = 228.0


def default_stations() -> Tuple[Station, ...]:
    pigments = [
        "hansa_yellow", "cadmium_red", "quinacridone_rose", "french_ultramarine",
        "cerulean_blue", "phthalo_green", "burnt_umber", "indian_red",
    ]
    st: List[Station] = []
    for i, p in enumerate(pigments):
        col, row = i % 2, i // 2
        st.append(Station(name=f"well_{i}", kind="well", center=(186.0 + col * 22.0, 190.0 - row * 22.0),
                          radius=8.0, surface_z=3.0, rim_z=4.0, pigment=p))
    st.append(Station(name="water", kind="water", center=(197.0, 85.0), radius=14.0, surface_z=1.0, rim_z=6.0,
                      liquid_z=4.0))
    st.append(Station(name="towel", kind="towel", center=(197.0, 48.0), radius=14.0, surface_z=2.0, rim_z=2.0))
    return tuple(st)


# --------------------------------------------------------------------------------------
# Media (paper + paint)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PaperConfig:
    tooth_scale_mm: float = 1.4       # dominant grain size of cold-press paper
    tooth_contrast: float = 1.0
    absorbency: float = 0.008         # 1/s; gelatin-sized cotton paper absorbs slowly (washes stay wet ~1 min)
    capacity: float = 0.12            # mm of water the fibres hold when saturated (300 g/m^2 cotton)
    capillary_diffusion: float = 0.35 # mm^2/s lateral wicking inside fibres
    reflectance: Tuple[float, float, float] = (0.93, 0.92, 0.88)


@dataclass(frozen=True)
class FluidConfig:
    """Thin surface water film on the paper, lubrication (overdamped) regime.

    Flux q = -mobility * w * grad(w + tooth_relief * tooth). Contact lines are pinned:
    water only wets a dry cell if the source puddle is deeper than ``spill_depth`` or
    the dry cell's fibres are already damp (capillary saturation > ``spread_threshold``).
    Evaporation is enhanced near the contact line (Deegan et al., Nature 1997),
    which drives the outward flow responsible for edge darkening."""
    mobility: float = 15.0            # mm/s  (D = mobility * depth, mm^2/s)
    tooth_relief: float = 0.03        # mm of surface relief represented by tooth in [0,1]
    evaporation: float = 1.5e-4       # mm/s of surface water at room conditions
    edge_evap_boost: float = 20.0     # extra evaporation factor at the contact line (Deegan divergence)
    capillary_evap: float = 1.2e-4    # mm/s from the fibres
    wet_threshold: float = 0.002      # mm: below this the cell dries and deposits everything
    spill_depth: float = 0.22         # mm: puddles deeper than this overflow the pinned edge
    spread_threshold: float = 0.6     # fraction of fibre capacity that lets water creep onto a cell
    deposition_rate: float = 10.0     # 1/s scale of Curtis' rho (rho=0.02 -> 0.2/s)
    pigment_diffusion: float = 0.25   # mm^2/s effective pigment mixing inside the wet film
    frame_dt: float = 1.0 / 30.0
    max_substep: float = 1.0 / 120.0
    wet_darkening: float = 0.10


@dataclass(frozen=True)
class MediumConfig:
    kind: str = "watercolor"          # "watercolor" | "gouache"
    fluid: FluidConfig = FluidConfig()
    paper: PaperConfig = PaperConfig()
    pan_load_rate: float = 1.5        # 1/s, relaxation of the brush concentration towards the pan saturation
    pan_saturation: float = 10.0      # pigment amount per mm^3 of brush water reachable from a pan
    rinse_tau: float = 0.35           # s to lose 63% of pigment in the water cup (with agitation)
    blot_rate: float = 0.9            # 1/s water removed by the towel per sqrt(mm) of press
    blot_residual: float = 0.22       # fraction of capacity the tuft keeps by capillarity after blotting
    max_layers: int = 4               # glazing layers kept for Kubelka-Munk compositing


def gouache_medium() -> MediumConfig:
    return MediumConfig(
        kind="gouache",
        fluid=replace(FluidConfig(), mobility=0.6, spill_depth=0.6, edge_evap_boost=0.5),
        paper=replace(PaperConfig(), absorbency=0.25),
        pan_load_rate=2.5, pan_saturation=30.0,
    )


@dataclass(frozen=True)
class SimConfig:
    machine: MachineConfig = MachineConfig()
    holder: HolderConfig = HolderConfig()
    layout: LayoutConfig = LayoutConfig()
    medium: MediumConfig = MediumConfig()
    tools: Tuple[ToolSlot, ...] = field(default_factory=lambda: (
        ToolSlot("brush", BrushConfig(), length_offset=0.0),
        ToolSlot("pencil", PencilConfig(), length_offset=0.0),
        ToolSlot("pen", PenConfig(), length_offset=0.0),
        ToolSlot("brush", BrushConfig(name="round_2", hair_length=9.0, belly_radius=1.0, tip_radius=0.08,
                                      capacity_ul=12.0, full_spread_compression=2.2), length_offset=0.0),
    ))
    px_per_mm: float = 2.0            # canvas simulation resolution (0.5 mm / px)
