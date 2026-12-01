import numpy as np
import pytest

from surgisim.tissue.constitutive import (
    FungExponential,
    NeoHookean,
    Ogden,
    PronyQLV,
    fit_fung,
    fit_ogden,
    secant_modulus,
    tangent_modulus,
)
from surgisim.tissue.damage import (
    BARRIE_2018_OUTCOMES,
    GraspInjuryAccumulator,
    GraspInjuryParams,
    TensionTearModel,
    TensionTearState,
    barrie_admissible_parameters,
    predicts_injury,
)
from surgisim.tissue.spec import prony_loss_tangent, stiffness_proportional_damping


def test_small_strain_moduli_are_consistent():
    nh = NeoHookean(mu=2000.0)
    assert tangent_modulus(nh, 1.0) == pytest.approx(3 * 2000.0, rel=1e-5)
    og = Ogden(mu=(1000.0, 200.0), alpha=(2.0, 8.0))
    assert tangent_modulus(og, 1.0) == pytest.approx(og.initial_youngs_modulus, rel=1e-5)
    fu = FungExponential(a=500.0, b=10.0)
    assert tangent_modulus(fu, 1.0) == pytest.approx(5000.0, rel=1e-5)


def test_ogden_from_initial_modulus_and_stiffening():
    law = Ogden.from_initial_modulus(10e3, alpha=12.0)
    assert law.initial_youngs_modulus == pytest.approx(10e3)
    assert secant_modulus(law, 1e-7) == pytest.approx(10e3, rel=1e-3)
    # strain stiffening: secant at 30 % strain well above the initial modulus
    assert secant_modulus(law, 0.3) > 3 * 10e3
    # neo-Hookean (alpha = 2) is the special case
    nh_like = Ogden.from_initial_modulus(6e3, alpha=2.0)
    lam = np.linspace(0.8, 1.3, 11)
    np.testing.assert_allclose(nh_like.nominal_stress(lam), NeoHookean(2e3).nominal_stress(lam), rtol=1e-10)


def test_unstable_ogden_rejected():
    with pytest.raises(ValueError):
        Ogden(mu=(1000.0,), alpha=(-2.0,))


def test_fit_ogden_recovers_synthetic_data():
    truth = Ogden(mu=(1500.0, 30.0), alpha=(1.5, 14.0))
    lam = np.linspace(0.85, 1.3, 30)
    rng = np.random.default_rng(1)
    p = truth.nominal_stress(lam) * (1 + 0.005 * rng.standard_normal(lam.size))
    fit = fit_ogden(lam, p, n_terms=2)
    assert fit.r2 > 0.999
    np.testing.assert_allclose(fit.law.nominal_stress(lam), truth.nominal_stress(lam), rtol=0.05, atol=20.0)


def test_fit_fung():
    truth = FungExponential(a=800.0, b=7.0)
    lam = np.linspace(1.0, 1.3, 20)
    fit = fit_fung(lam, truth.nominal_stress(lam))
    assert fit.law.a == pytest.approx(800.0, rel=1e-3)
    assert fit.law.b == pytest.approx(7.0, rel=1e-3)


def test_qlv_step_relaxation_matches_prony():
    law = NeoHookean(mu=1000.0)
    qlv = PronyQLV(law=law, g=(0.3, 0.2), tau=(0.5, 5.0))
    dt = 1e-3
    s0 = qlv.step(1.1, dt)  # near-instant step
    sigma_e = float(law.nominal_stress(1.1))
    assert s0 == pytest.approx(sigma_e, rel=2e-3)
    t = dt
    out = []
    for _ in range(20000):
        out.append(qlv.step(1.1, dt))
        t += dt
    expected = sigma_e * qlv.relaxation_function(t - dt / 2)
    assert out[-1] == pytest.approx(expected, rel=2e-3)
    assert out[-1] < s0


def test_qlv_ramp_equals_numerical_convolution():
    law = NeoHookean(mu=1000.0)
    qlv = PronyQLV(law=law, g=(0.4,), tau=(1.0,))
    dt = 0.01
    n = 300
    lam = 1.0 + 0.2 * np.minimum(np.arange(1, n + 1) * dt, 1.0)
    rec = np.array([qlv.step(float(l), dt) for l in lam])
    se = law.nominal_stress(lam)
    dse = np.diff(np.concatenate([[0.0], se]))
    t = np.arange(1, n + 1) * dt
    conv = np.array([np.sum(qlv.relaxation_function(t[k] - (t[: k + 1] - dt / 2)) * dse[: k + 1]) for k in range(n)])
    np.testing.assert_allclose(rec, conv, rtol=5e-3)


def test_damping_bridge():
    g, tau = (0.2, 0.1), (0.3, 5.0)
    w = 2 * np.pi
    assert stiffness_proportional_damping(g, tau, 1.0) == pytest.approx(prony_loss_tangent(g, tau, w) / w)
    assert prony_loss_tangent((0.0,), (1.0,), w) == 0.0


def test_default_grasp_injury_model_reproduces_barrie_2018():
    p = GraspInjuryParams()
    for force, t, injured in BARRIE_2018_OUTCOMES:
        assert predicts_injury(p, force, t) == injured, (force, t)


def test_admissible_set_contains_default_and_excludes_pure_impulse():
    s = barrie_admissible_parameters()
    assert len(s) > 0
    assert np.any(np.all(np.isclose(s, [12.0, 165.0], atol=[0.25, 5.0]), axis=1))
    assert not np.any(s[:, 0] == 0.0)  # pure force-time product cannot explain the data


def test_max_safe_force_is_safe():
    acc = GraspInjuryAccumulator(GraspInjuryParams())
    f = acc.max_safe_force(30.0, margin=1.0)
    assert not predicts_injury(GraspInjuryParams(), f * 0.999, 30.0)
    assert predicts_injury(GraspInjuryParams(), f * 1.05, 30.0)


def test_tear_fatigue():
    st = TensionTearState(TensionTearModel(tear_force_n=4.0, endurance_fraction=0.6, fatigue_tau_s=10.0))
    # sustained 3 N (above the 2.4 N endurance level): the threshold 4*(0.6 + 0.4*exp(-t/10))
    # falls below 3 N after t = 10*ln(0.4/0.15) = 9.8 s, so the first 5 s are safe
    for _ in range(50):
        assert not st.update(3.0, 0.1)
    assert st.model.effective_threshold(st.time_above_endurance_s) < 4.0
    torn = False
    for _ in range(1000):
        torn = st.update(3.0, 0.1)
        if torn:
            break
    assert torn  # sustained traction above endurance eventually tears
