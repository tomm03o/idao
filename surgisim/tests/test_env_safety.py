import numpy as np
import pytest

from surgisim.control.skills import SkillExecutor, force_to_action
from surgisim.envs.retraction import RetractionConfig, TissueRetractionEnv
from surgisim.safety.supervisor import SafetyLimits, SafetySupervisor


@pytest.fixture(scope="module")
def grasped_env():
    env = TissueRetractionEnv(RetractionConfig(randomize_start=False))
    env.reset(seed=11)
    ex = SkillExecutor(env)
    assert ex.approach().status == "success"
    assert ex.grasp(6.0).status == "success"
    return env, ex


def test_spaces_and_determinism():
    a = TissueRetractionEnv(RetractionConfig())
    b = TissueRetractionEnv(RetractionConfig())
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    assert oa.shape == a.observation_space.shape
    np.testing.assert_array_equal(oa, ob)
    act = np.array([0.3, -0.2, 0.1, -1.0], dtype=np.float32)
    for _ in range(5):
        ra = a.step(act)
        rb = b.step(act)
    np.testing.assert_array_equal(ra[0], rb[0])
    assert ra[1] == rb[1]


def test_grasp_requires_proximity():
    env = TissueRetractionEnv(RetractionConfig(randomize_start=False))
    env.reset(seed=2)
    # close the jaws far above the tissue: nothing is grasped
    _, _, _, _, info = env.step(np.array([0, 0, 0, force_to_action(6.0)], dtype=np.float32))
    assert not info["grasped"]


def test_lifting_produces_downward_tension_and_exposure(grasped_env):
    env, ex = grasped_env
    # straight lift: the hanging tissue must pull the jaw down
    assert ex.retreat(height_m=0.03).status == "success"
    assert env.grasped_vid is not None
    assert env.tension[2] < 0.0
    # fold back: the target becomes visible
    assert ex.retract().status == "success"
    info = env._info()
    assert info["grasped"]
    assert info["exposure"] > 0.8


def test_shield_caps_grip_complies_and_halts():
    lim = SafetyLimits(workspace_low=np.full(3, -1.0), workspace_high=np.full(3, 1.0))
    sh = SafetySupervisor(lim, episode_horizon_s=30.0)
    d = sh.filter(np.zeros(3), np.array([0.001, 0, 0]), True, 45.0, True, np.zeros(3), np.zeros(3), 0.0, 0.05)
    assert d.grip_capped and d.grip_force_n < 45.0
    assert d.grip_force_n == pytest.approx(sh.damage_estimate.max_safe_force(30.0, margin=lim.injury_margin))
    tension = np.array([0.0, 3.0, -3.0])
    d = sh.filter(np.zeros(3), np.array([0, -0.005, 0.005]), True, 5.0, True, tension, np.zeros(3), 0.0, 0.05)
    assert d.tension_override
    assert np.dot(d.delta_pos, tension) > 0  # moves with the pull, unloading the tissue
    d = sh.filter(np.zeros(3), np.array([0.004, 0, 0]), True, 5.0, False, np.zeros(3), np.zeros(3), 0.9, 0.05)
    assert d.halted and d.needs_replan and np.allclose(d.delta_pos, 0)


def test_shield_follows_sudden_motion_and_clips_workspace():
    lim = SafetyLimits(workspace_low=np.array([-0.01, -0.01, -0.01]), workspace_high=np.array([0.01, 0.01, 0.01]))
    sh = SafetySupervisor(lim, episode_horizon_s=10.0)
    v = np.array([0.0, 0.0, 0.08])
    d = sh.filter(np.zeros(3), np.array([0.005, 0, 0]), False, 0.0, False, np.zeros(3), v, 0.0, 0.05)
    assert d.motion_event
    assert d.delta_pos[2] > 0 and d.delta_pos[0] == 0
    sh2 = SafetySupervisor(lim, episode_horizon_s=10.0)  # no motion event pending
    d = sh2.filter(np.array([0.009, 0, 0]), np.array([0.005, 0, 0]), False, 0.0, False, np.zeros(3), np.zeros(3), 0.0, 0.05)
    assert d.workspace_clipped
    assert d.delta_pos[0] == pytest.approx(0.001)


def test_disabled_shield_still_enforces_workspace():
    lim = SafetyLimits(workspace_low=np.full(3, -0.01), workspace_high=np.full(3, 0.01))
    sh = SafetySupervisor(lim, 10.0, enabled=False)
    d = sh.filter(np.zeros(3), np.array([0.005, 0, 0]), True, 45.0, True, np.array([0, 0, 5.0]), np.zeros(3), 0.9, 0.05)
    assert not d.grip_capped and not d.halted and d.grip_force_n == 40.0


def test_slip_identifies_friction_and_executor_reopens_jaws():
    import dataclasses

    from surgisim.patient.sampler import DiagnosticProfile, PatientSampler

    case = PatientSampler().sample(DiagnosticProfile(), "colon", np.random.default_rng(4))
    case.tissue = dataclasses.replace(case.tissue, jaw_friction=0.02)  # nothing holds at 2 N
    env = TissueRetractionEnv(RetractionConfig(randomize_start=False))
    env.reset(seed=4, options={"case": case})
    ex = SkillExecutor(env)
    assert ex.approach().status == "success"
    assert ex.grasp(2.0).status == "success"
    r = ex.retract()
    assert r.status == "interrupted" and r.reason == "slip"
    assert ex.grip_force_n == 0.0
    ub = env._info()["friction_upper_bound"]
    assert ub is not None and 0.02 <= ub < 0.05  # slip implies mu < T / (2F), and the bound is tight
