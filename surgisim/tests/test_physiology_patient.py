import numpy as np
import pytest

from surgisim.params import load_database
from surgisim.patient.population import synthetic_profile
from surgisim.patient.sampler import DiagnosticProfile, LatentModel, PatientSampler
from surgisim.physiology.bleeding import (
    BLOOD_DENSITY,
    MMHG_TO_PA,
    BleedingParams,
    BleedingState,
    VesselInjury,
    bleeding_time_minutes,
)
from surgisim.physiology.respiration import CoughEvent, OrganMotion, RespiratoryParams


def test_database_integrity():
    db = load_database()
    for key, e in db.entries.items():
        if e.status in ("literature", "derived") and e.source is not None:
            assert db.citation(key)
        if e.status == "literature":
            assert e.source is not None, key
            assert db.sources[e.source].get("doi"), f"literature entry {key} needs a DOI"
    assert db.by_status("assumption"), "assumptions must be explicit, never hidden"


def test_lujan_waveform_exhale_reference_and_peak():
    resp = RespiratoryParams(amplitude_si_m=0.01, ap_ratio=0.3, period_s=4.0, shape_n=2, amplitude_cv=0.0, period_cv=0.0)
    m = OrganMotion(resp, None, 1.0, np.random.default_rng(0))
    assert np.allclose(m.displacement(), 0.0)
    xs = []
    for _ in range(400):
        xs.append(m.advance(0.01).copy())
    xs = np.array(xs)
    assert xs[:, 1].min() == pytest.approx(-0.01, abs=2e-5)  # caudal excursion b at peak inhale
    assert xs[:, 2].max() == pytest.approx(0.003, abs=1e-5)
    i_peak = np.argmin(xs[:, 1])
    assert (i_peak + 1) * 0.01 == pytest.approx(2.0, abs=0.02)  # mid-cycle


def test_cough_event_adds_displacement():
    resp = RespiratoryParams(amplitude_si_m=0.0, ap_ratio=0.3, period_s=4.0, amplitude_cv=0.0, period_cv=0.0)
    m = OrganMotion(resp, None, 1.0, np.random.default_rng(0))
    m.add_event(CoughEvent(start_s=0.5, duration_s=0.4, displacement_m=np.array([0.0, 0.0, 0.02])))
    peak = max(m.advance(0.01)[2] for _ in range(150))
    assert peak == pytest.approx(0.02, abs=5e-4)


def test_bleeding_physics():
    assert bleeding_time_minutes(250_000) == 5.0
    assert bleeding_time_minutes(50_000) == pytest.approx(30.5 - 50_000 / 3850)
    inj = VesselInjury(radius_m=5e-4, pressure_pa=90 * MMHG_TO_PA, haemostasis_tau_s=60.0, residual_fraction=0.0)
    q0 = inj.flow_m3_s(0.0)
    expected = 0.6 * np.pi * (5e-4) ** 2 * np.sqrt(2 * 90 * MMHG_TO_PA / BLOOD_DENSITY)
    assert q0 == pytest.approx(expected)
    assert inj.flow_m3_s(60.0) == pytest.approx(q0 * np.exp(-1))
    st = BleedingState(BleedingParams(mean_arterial_pressure_mmhg=90, haemostasis_tau_s=60.0, suction_rate_m3_s=1e-6))
    st.injure(3e-4, arterial=True)
    occ = []
    for _ in range(200):
        st.advance(0.05)
        occ.append(st.occlusion)
    assert np.all(np.diff(occ) >= -1e-12)
    before = st.pooled_volume_m3
    st.advance(1.0, suction=1.0)
    assert st.pooled_volume_m3 < before + st.active_flow_m3_s * 1.0


def test_latent_posterior_conditioning():
    lm = LatentModel.from_database(load_database())
    m0, c0 = lm.posterior({})
    assert np.allclose(m0, 0)
    m, c = lm.posterior({"log_lsm": np.log(20.0)})
    assert m[0] > 1.0  # high stiffness -> fibrosis
    assert m[2] > 0.3  # ... and, through the prior correlation, coagulopathy
    assert np.all(np.diag(c) <= np.diag(c0) + 1e-12)


def test_sampler_uses_observations_and_tracks_provenance():
    ps = PatientSampler()
    prof = DiagnosticProfile(liver_stiffness_kpa=15.0, platelets_per_ul=70_000, inr=1.6, mean_arterial_pressure_mmhg=70)
    rng = np.random.default_rng(0)
    case = ps.sample(prof, "liver", rng)
    assert case.values["platelets_per_ul"] == 70_000
    assert case.values["inr"] == 1.6
    assert case.provenance["lsm_kpa"] == "observed"
    assert case.provenance["map_mmhg"] == "observed"
    assert case.bleeding.mean_arterial_pressure_mmhg == 70
    assert 0.5 * 15e3 <= case.tissue.small_strain_modulus <= 0.9 * 15e3 * 1.0001
    healthy = ps.sample(DiagnosticProfile(liver_stiffness_kpa=4.5, platelets_per_ul=250_000, inr=1.0), "liver", np.random.default_rng(0))
    assert case.bleeding.haemostasis_tau_s > healthy.bleeding.haemostasis_tau_s
    assert case.tissue.small_strain_modulus > healthy.tissue.small_strain_modulus


def test_unobserved_coagulation_shifts_with_stiffness():
    ps = PatientSampler()
    rng = np.random.default_rng(3)
    stiff = [ps.sample(DiagnosticProfile(liver_stiffness_kpa=25.0), "liver", rng).values["platelets_per_ul"] for _ in range(300)]
    soft = [ps.sample(DiagnosticProfile(liver_stiffness_kpa=4.0), "liver", rng).values["platelets_per_ul"] for _ in range(300)]
    assert np.median(stiff) < np.median(soft)


def test_sampling_is_reproducible():
    ps = PatientSampler()
    p = DiagnosticProfile()
    a = ps.sample(p, "colon", np.random.default_rng(42)).summary()
    b = ps.sample(p, "colon", np.random.default_rng(42)).summary()
    assert a == b


def test_synthetic_population_profiles_are_valid():
    lm = LatentModel.from_database(load_database())
    rng = np.random.default_rng(0)
    profiles = [synthetic_profile(lm, rng) for _ in range(200)]
    assert any(p.liver_stiffness_kpa is not None for p in profiles)
    assert any(p.liver_stiffness_kpa is None for p in profiles)
    ps = PatientSampler()
    for p in profiles[:20]:
        case = ps.sample(p, "colon", rng)
        assert 0.0 <= case.patient_specific_fraction() <= 1.0


def test_validation_report_flags_known_inconsistencies():
    from surgisim.validation import run_checks

    checks = {c.name: c for c in run_checks()}
    assert checks["grasp injury model vs Barrie 2018"].status == "ok"
    # these are real, documented gaps in the literature-derived priors
    assert checks["liver modulus across methods"].status == "inconsistent"
    assert checks["liver Ogden alpha vs large-strain data"].status == "inconsistent"
