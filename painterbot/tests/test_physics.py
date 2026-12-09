import numpy as np
import pytest

from painterbot.canvas import Canvas, _fluid_substep
from painterbot.config import MachineConfig, MediumConfig, SimConfig
from painterbot.env import PaintEnv
from painterbot.gcode import GCodeInterpreter, Move
from painterbot.machine import PaintingMachine
from painterbot.motion import MotionSystem, plan_blocks, sample_blocks
from painterbot.optics import PigmentSet, _km_layer, mix_color
from painterbot.strokes import Reload, Stroke, StrokeCompiler, strokes_from_json
from painterbot.targets import SimulatedTargets, fast_config


# ------------------------------------------------------------------ motion
def test_trapezoid_reaches_target_and_respects_limits():
    m = MachineConfig()
    mv = [Move(np.array([100.0, 0.0, 5.0]), 200.0)]
    blocks = plan_blocks(mv, np.array([0.0, 0.0, 5.0]), m, 500.0, 0.013)
    t, p = sample_blocks(blocks, 1e-3, 0.0)
    assert np.allclose(p[-1], [100, 0, 5], atol=1e-6)
    v = np.diff(p[:, 0]) / 1e-3
    assert v.max() <= 200.0 + 1e-6
    a = np.diff(v) / 1e-3
    assert np.abs(a).max() <= 500.0 * 1.01
    # closed form: accelerate to 200 needs 40 mm, so trapezoid duration = 0.4+0.1+0.4... (100-80)/200=0.1
    assert abs(t[-1] - 0.9) < 2e-3


def test_z_moves_obey_z_limits():
    m = MachineConfig()
    blocks = plan_blocks([Move(np.array([0.0, 0.0, 0.0]), 100.0)], np.array([0.0, 0.0, 10.0]), m, 500.0, 0.013)
    assert blocks[0].v_nom == pytest.approx(m.max_feedrate[2])
    assert blocks[0].accel == pytest.approx(m.max_accel[2])


def test_junction_speed_lower_for_sharp_corner():
    m = MachineConfig()
    start = np.array([0.0, 0.0, 5.0])
    straight = plan_blocks([Move(np.array([10.0, 0, 5]), 100), Move(np.array([20.0, 0, 5]), 100)], start, m, 500, 0.013)
    corner = plan_blocks([Move(np.array([10.0, 0, 5]), 100), Move(np.array([10.0, 10, 5]), 100)], start, m, 500, 0.013)
    assert straight[1].v_entry > 50
    assert corner[1].v_entry < 5


def test_compliance_rings_and_settles():
    ms = MotionSystem(MachineConfig())
    ms.reset(np.array([0.0, 0.0, 5.0]))
    traj, _ = ms.execute([Move(np.array([50.0, 0.0, 5.0]), 300.0)], 0)
    err = traj.pos[:, 0] - traj.cmd[:, 0]
    assert np.abs(err).max() > 0.01      # belts stretch during acceleration
    assert abs(err[-1]) < 0.05


# ------------------------------------------------------------------ gcode
def test_gcode_rejects_unsupported_and_clamps():
    gi = GCodeInterpreter(MachineConfig(), 4)
    r = gi.parse("G1 X10 Y10 F3000\nG1 E5\nM104 S200\nG1 X-5\nM6 T9\n")
    assert len(r.errors) == 3
    assert r.endstop_clamps == 1
    assert isinstance(r.ops[0], Move)


def test_gcode_relative_mode():
    gi = GCodeInterpreter(MachineConfig(), 4)
    gi.parse("G1 X10 Y10 Z5 F600\nG91\nG1 X5 Y-2\n")
    assert np.allclose(gi.pos, [15, 8, 5])


# ------------------------------------------------------------------ optics
def test_km_limits():
    R, T = _km_layer(0.0, 0.0)
    assert R == 0.0 and T == 1.0
    R, T = _km_layer(1.0, 0.0)
    assert R == 0.0 and T == pytest.approx(np.exp(-1.0))
    R, T = _km_layer(0.1, 100.0)  # thick white
    assert R > 0.9 and T < 1e-2


def test_subtractive_mixing_yellow_blue_is_green():
    g = mix_color({"hansa_yellow": 1.0, "french_ultramarine": 1.0})
    assert g[1] > g[0] and g[1] > g[2]


# ------------------------------------------------------------------ fluid conservation
def test_fluid_conserves_water_and_pigment_without_sinks():
    med = MediumConfig()
    ps = PigmentSet(["french_ultramarine", "cadmium_red"])
    c = Canvas((20, 20), 2.0, ps, med, np.random.default_rng(0))
    rng = np.random.default_rng(1)
    c.w[10:30, 10:30] = rng.uniform(0.02, 0.3, (20, 20))
    c.wet[10:30, 10:30] = 1
    c.g[0, 10:30, 10:30] = rng.uniform(0, 1, (20, 20))
    c.g[1, 15:25, 15:25] = 0.5
    edge = np.zeros_like(c.w)
    w0, g0 = c.w.sum(), c.g.sum()
    dens = np.zeros(2)  # no deposition
    for _ in range(50):
        _fluid_substep(c.w, c.wet, c.s, c.g, c.dep, c.top, c.tooth_flow, c.tooth, edge, 0, c.H, 0, c.W, 1e-3, c.h,
                       med.fluid.mobility, med.fluid.tooth_relief, 0.0, 0.0, 0.0, med.paper.capacity, 0.0,
                       med.fluid.spill_depth, med.fluid.spread_threshold, dens, np.ones(2), np.zeros(2), 1.0, 0.25)
    assert c.w.sum() == pytest.approx(w0, rel=1e-9)
    assert c.g.sum() == pytest.approx(g0, rel=1e-9)
    assert c.w.min() >= 0 and c.g.min() >= 0


def test_paint_dries_and_keeps_pigment():
    cfg = fast_config()
    m = PaintingMachine(cfg, np.random.default_rng(0))
    comp = StrokeCompiler(cfg, bed_mesh=m.bed_mesh())
    comp.current_tool = 0
    m.run_gcode(comp.compile([Stroke(0, [(10, 10), (60, 40)], [0.7], 30, Reload(rinse=True, wells=[(3, 1.5)]))]))
    total_before = m.canvas.pigment_total()
    assert total_before > 0
    m.idle(1200)
    assert m.canvas.is_dry()
    assert m.canvas.g.sum() == 0
    assert m.canvas.pigment_total() == pytest.approx(total_before, rel=1e-6)


def test_dry_brush_does_not_dissolve_pan():
    cfg = fast_config()
    m = PaintingMachine(cfg, np.random.default_rng(0))
    comp = StrokeCompiler(cfg)
    comp.current_tool = 0
    m.run_gcode(comp.compile([Stroke(0, [(10, 10), (60, 40)], [0.7], 30, Reload(rinse=False, wells=[(3, 1.5)]))]))
    assert m.canvas.pigment_total() == 0.0


def test_pencil_needs_sliding_and_breaks_when_overloaded():
    cfg = fast_config()
    m = PaintingMachine(cfg, np.random.default_rng(0))
    ox, oy = cfg.layout.paper_origin
    # static press: no graphite
    m.run_gcode(f"M6 T1\nG0 X{ox+20} Y{oy+20}\nG1 Z-1.5 F600\nG4 P500\nG1 Z3 F600\n")
    assert m.canvas.dep.sum() == 0
    # slide: graphite
    m.run_gcode(f"G0 X{ox+20} Y{oy+20}\nG1 Z-2 F600\nG1 X{ox+60} F1800\nG1 Z3 F600\n")
    assert m.canvas.dep.sum() > 0
    # over-press: lead snaps
    rep = m.run_gcode(f"G0 X{ox+20} Y{oy+30}\nG1 Z-7.5 F600\nG1 X{ox+40} F1200\nG1 Z3 F600\n")
    assert rep.lead_breaks == 1


def test_crossing_a_rim_low_is_a_crash():
    m = PaintingMachine(SimConfig(), np.random.default_rng(0))
    w = next(s for s in m.stations if s.kind == "water")
    rep = m.run_gcode(f"G0 X{w.center[0]-40} Y{w.center[1]} Z3\nG1 X{w.center[0]} F3000\n")
    assert rep.crashes >= 1


# ------------------------------------------------------------------ language + env
def test_strokes_json_roundtrip_and_prose_tolerance():
    s = [Stroke(0, [(1, 2), (3, 4)], [0.2, 0.5], 30, Reload(True, [(1, 1.0)], 0.5)), Stroke(2, [(5, 5), (6, 7)], [0.4])]
    import json
    txt = "Here is my plan:\n```json\n" + json.dumps([x.to_json() for x in s]) + "\n```"
    back = strokes_from_json(txt)
    assert back[0].reload.wells == [(1, 1.0)] and back[1].tool == 2 and back[1].reload is None


def test_env_deterministic_and_state_restore():
    cfg = fast_config()
    tf = SimulatedTargets(cfg, (2, 3))
    e1 = PaintEnv(cfg, target_fn=tf, obs_size=32, max_steps=3, tools_allowed=[0])
    e2 = PaintEnv(cfg, target_fn=tf, obs_size=32, max_steps=3, tools_allowed=[0])
    a = np.random.default_rng(0).uniform(-1, 1, (3, e1.action_space.shape[0]))
    o1, _ = e1.reset(seed=5)
    o2, _ = e2.reset(seed=5)
    assert np.array_equal(o1["target"], o2["target"])
    r1 = [e1.step(x)[1] for x in a]
    r2 = [e2.step(x)[1] for x in a]
    assert np.allclose(r1, r2)
    # snapshot / restore reproduces the same transition
    e1.reset(seed=7)
    e1.step(a[0])
    st = e1.get_state()
    _, ra, *_ = e1.step(a[1])
    e1.set_state(st)
    _, rb, *_ = e1.step(a[1])
    assert ra == pytest.approx(rb)
