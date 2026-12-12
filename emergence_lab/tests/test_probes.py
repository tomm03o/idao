"""Test delle sonde lineari (emergence.probes) con dati sintetici PIANTATI e NULL.

Ogni test controlla una proprieta' dichiarata nel docstring del modulo: segnale lineare piantato
recuperato fuori-gruppo, nessun falso positivo sul null (>= 20 seed), sonda troppo espressiva senza
selettivita', nessuna fuga d'identita' tra gruppi, casi degeneri, determinismo.
"""
from __future__ import annotations

import numpy as np
import pytest

from emergence import probes
from emergence.probes import ProbeResult, infer_task, linear_probe

N_SEEDS = 24


# ----------------------------------------------------------------------------------------
# dati sintetici
# ----------------------------------------------------------------------------------------
def make(task="cls", n_agents=20, per=16, d=12, signal=1.0, offset=0.5, k=3, seed=0, within=True):
    """X = rumore + offset d'agente + segnale lineare piantato. Ritorna X, y, gruppi.

    within=True: y varia dentro l'agente; False: y e' una proprieta' costante dell'agente (genotipo)."""
    r = np.random.default_rng(seed)
    n = n_agents * per
    g = np.repeat(np.arange(n_agents), per)
    X = r.normal(size=(n, d)) + r.normal(size=(n_agents, d))[g] * offset
    if task == "cls":
        y = r.integers(0, k, size=n) if within else r.integers(0, k, size=n_agents)[g]
        X = X + signal * r.normal(size=(k, d))[y]
    else:
        y = r.normal(size=n) if within else r.normal(size=n_agents)[g]
        X = X + signal * np.outer(y, r.normal(size=d))
    return X, y, g


def run(X, y, g, seed=1, **kw):
    kw.setdefault("n_perm", 100)
    kw.setdefault("n_control", 5)
    return linear_probe(X, y, g, np.random.default_rng(seed), **kw)


# ----------------------------------------------------------------------------------------
# segnale piantato vs rumore
# ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("task", ["cls", "reg"])
def test_planted_signal_is_recovered_out_of_group(task):
    X, y, g = make(task, signal=1.0, seed=3)
    r = run(X, y, g)
    assert r.ok and r.n_groups == 20 and r.n == len(y)
    assert r.task == ("classification" if task == "cls" else "regression")
    assert r.score > r.baseline + 0.4
    assert r.p <= 0.011 and r.z > 5
    assert r.control_score is not None
    assert r.selectivity == pytest.approx(r.score - r.control_score)
    assert r.selectivity > 0.4
    assert r.null_mean < r.score
    for v in (r.score, r.baseline, r.control_score, r.selectivity, r.p, r.null_mean, r.null_sd, r.z):
        assert v is not None and np.isfinite(v)


def test_signal_strength_is_monotone():
    scores = []
    for sig in (0.0, 0.2, 0.5, 1.0):
        X, y, g = make("cls", signal=sig, seed=5)
        scores.append(run(X, y, g, n_perm=0, n_control=0).score)
    assert scores == sorted(scores) and scores[-1] - scores[0] > 0.4


def test_pure_noise_is_not_significant_single_seed():
    X, y, g = make("cls", signal=0.0, seed=2)
    r = run(X, y, g)
    assert r.ok and r.p > 0.05
    assert r.score < r.baseline + 0.12
    # senza segnale la selettivita' non e' positiva (il controllo sui tipi e' >= caso)
    assert r.selectivity < 0.1


@pytest.mark.parametrize("task,within", [("cls", True), ("reg", True), ("cls", False), ("reg", False)])
def test_false_positive_rate_on_null(task, within):
    """>= 20 seed di null: p < 0.05 al piu' ~15% (anche con y costante per agente: permutazione a blocchi)."""
    ps = []
    for s in range(N_SEEDS):
        X, y, g = make(task, n_agents=16, per=12, signal=0.0, offset=1.0, seed=s, within=within)
        r = run(X, y, g, seed=100 + s, n_control=0)
        assert r.ok
        ps.append(r.p)
    ps = np.array(ps)
    assert np.mean(ps < 0.05) <= 0.15
    assert 0.3 < ps.mean() < 0.75      # p ~ uniforme sotto il null


def test_autocorrelated_labels_within_agent_null():
    """Etichette con deriva interna all'agente (camminata aleatoria): il null a blocchi le conserva."""
    ps = []
    for s in range(N_SEEDS):
        r = np.random.default_rng(s)
        na, per = 16, 12
        g = np.repeat(np.arange(na), per)
        X = r.normal(size=(na * per, 10)) + r.normal(size=(na, 10))[g]
        y = np.concatenate([np.cumsum(r.normal(size=per)) for _ in range(na)])
        ps.append(run(X, y, g, seed=s, n_control=0).p)
    assert np.mean(np.array(ps) < 0.05) <= 0.15


# ----------------------------------------------------------------------------------------
# sonda troppo espressiva e fuga d'identita'
# ----------------------------------------------------------------------------------------
def test_overexpressive_probe_has_no_selectivity_or_significance():
    """n < d e alpha minuscolo: in-sample vincerebbe sempre (interpola), fuori-gruppo e' caso."""
    X, y, g = make("cls", n_agents=10, per=3, d=64, signal=0.0, seed=1)
    assert X.shape[0] < X.shape[1]
    r = run(X, y, g, alphas=(1e-9,))
    assert r.ok and r.alpha == pytest.approx(1e-9)
    assert r.score < r.baseline + 0.2          # nessun punteggio gonfiato
    assert r.selectivity <= 0.1
    assert r.p > 0.05


def test_overexpressive_probe_on_null_never_looks_selective_over_seeds():
    sel, ps = [], []
    for s in range(N_SEEDS):
        X, y, g = make("cls", n_agents=10, per=3, d=48, signal=0.0, seed=s)
        r = run(X, y, g, seed=s, alphas=(1e-9,), n_perm=60, n_control=4)
        sel.append(r.selectivity)
        ps.append(r.p)
    assert np.mean(np.array(ps) < 0.05) <= 0.15
    assert np.mean(sel) < 0.05


def test_regularised_probe_beats_overexpressive_on_planted_signal_with_few_rows():
    X, y, g = make("cls", n_agents=12, per=4, d=40, signal=0.6, offset=0.3, seed=4)
    tight = run(X, y, g, alphas=(1e-9,), n_perm=0, n_control=0)
    grid = run(X, y, g, n_perm=0, n_control=0)
    assert grid.score >= tight.score
    assert grid.alpha > 1e-9


def test_agent_identity_does_not_leak_between_train_and_validation():
    """y e' una proprieta' casuale dell'agente e X identifica fortemente l'agente: una divisione per riga
    darebbe quasi 1.0; la divisione per gruppo deve restare al caso."""
    scores, ps = [], []
    for s in range(N_SEEDS):
        r = np.random.default_rng(s)
        na, per = 16, 10
        g = np.repeat(np.arange(na), per)
        ident = r.normal(size=(na, 20)) * 3.0
        X = ident[g] + 0.1 * r.normal(size=(na * per, 20))
        y = r.integers(0, 2, size=na)[g]
        res = run(X, y, g, seed=s, n_perm=60, n_control=0)
        scores.append(res.score)
        ps.append(res.p)
    assert np.mean(scores) < 0.6
    assert np.mean(np.array(ps) < 0.05) <= 0.15


def test_selectivity_planted_beats_chance_partition_control():
    X, y, g = make("cls", signal=1.0, seed=7)
    r = run(X, y, g, n_control=10)
    assert r.control_sd is not None
    assert r.control_score < r.score - 0.3
    assert r.selectivity > 0.3
    # senza controllo: nessuna selettivita', il resto resta calcolato
    r0 = run(X, y, g, n_control=0)
    assert r0.selectivity is None and r0.control_score is None and r0.p is not None


# ----------------------------------------------------------------------------------------
# etichette, compiti, input anomali
# ----------------------------------------------------------------------------------------
def test_infer_task():
    assert infer_task(np.array([True, False, True])) == "classification"
    assert infer_task(np.array(["a", "b"])) == "classification"
    assert infer_task(np.arange(10) % 3) == "classification"
    assert infer_task(np.arange(500)) == "regression"
    assert infer_task(np.random.default_rng(0).normal(size=100)) == "regression"
    assert infer_task(np.array([0.0, 1.0, 2.0, 1.0])) == "classification"


def test_string_and_bool_labels_and_object_input():
    X, y, g = make("cls", signal=1.0, seed=8)
    names = np.array(["alba", "giorno", "notte"])[y]
    r = run(X, list(names), list(g), n_perm=20, n_control=0)
    assert r.ok and r.task == "classification" and r.n_classes == 3 and r.score > 0.7
    yb = (y == 0)
    rb = run(X, yb, g, n_perm=20, n_control=0)
    assert rb.ok and rb.n_classes == 2 and rb.baseline == pytest.approx(0.5)


def test_missing_labels_and_nonfinite_rows_are_dropped_and_declared():
    X, y, g = make("reg", signal=1.0, seed=9)
    X = X.copy()
    X[5, 0] = np.nan
    yo = np.asarray(y, dtype=object)
    yo[7] = None
    yo[9] = float("nan")
    r = run(X, yo, g, n_perm=20, n_control=0)
    assert r.ok and r.n == len(y) - 3
    assert "3 righe scartate" in r.note


def test_rare_classes_are_dropped_and_declared():
    X, y, g = make("cls", n_agents=20, per=10, signal=1.0, seed=10)
    y = y.astype(object).copy()
    y[0] = "rara"                           # una classe in un solo gruppo
    X = X.copy()
    r = run(X, [str(v) for v in y], g, n_perm=20, n_control=0)
    assert r.ok and r.n_classes == 3
    assert "rara" in r.note and r.n == len(y) - 1


def test_rank_deficient_and_constant_columns_do_not_raise():
    X, y, g = make("cls", signal=1.0, seed=11)
    X2 = np.hstack([X, X[:, :3], np.zeros((X.shape[0], 2)), X[:, :1] * 2.0])
    r = run(X2, y, g, n_perm=20, n_control=2)
    assert r.ok and r.score > 0.7


def test_subsampling_is_declared_and_still_works():
    X, y, g = make("cls", n_agents=30, per=30, signal=1.0, seed=12)
    r = run(X, y, g, max_rows=300, n_perm=20, n_control=2)
    assert r.ok and r.n == 300 and "sottocampionate 300" in r.note and r.score > 0.7


def test_one_dimensional_x_is_accepted():
    r0 = np.random.default_rng(0)
    g = np.repeat(np.arange(10), 6)
    y = r0.normal(size=60)
    x = y + 0.1 * r0.normal(size=60)
    r = run(x, y, g, n_perm=20, n_control=0)
    assert r.ok and r.score > 0.8 and r.meta["d"] == 1


# ----------------------------------------------------------------------------------------
# casi degeneri
# ----------------------------------------------------------------------------------------
def test_degenerate_cases_never_raise_and_never_nan():
    rng = np.random.default_rng(0)
    X, y, g = make("cls", signal=1.0, seed=1)
    cases = {
        "poche righe": (X[:8], y[:8], g[:8], "righe"),
        "pochi gruppi": (X[g < 3], y[g < 3], g[g < 3], "gruppi"),
        "X costante": (np.ones_like(X), y, g, "varianza"),
        "una sola classe": (X, np.zeros_like(y), g, "classi"),
        "y costante reg": (X, np.ones(len(y)) * 3.5, g, "costante"),
        "vuoto": (np.zeros((0, 4)), np.zeros(0), np.zeros(0), "righe"),
    }
    for name, (Xc, yc, gc, frag) in cases.items():
        kw = {"task": "regression"} if name == "y costante reg" else {}
        r = linear_probe(Xc, yc, gc, rng, **kw)
        assert r.status == "degenerate" and not r.ok, name
        assert frag in r.note, (name, r.note)
        assert r.score is None and r.p is None and r.selectivity is None


def test_too_many_classes_is_degenerate():
    X, _, g = make("cls", signal=0.0, seed=1)
    y = np.arange(len(g)) % 80
    r = linear_probe(X, y, g, np.random.default_rng(0), task="classification", min_class_groups=1)
    assert r.status == "degenerate" and "classi" in r.note


def test_constant_nonzero_variance_validation_is_handled():
    """Regressione con y quasi costante ma non costante: nessun NaN silenzioso."""
    X, _, g = make("reg", signal=0.0, seed=1)
    y = np.zeros(len(g))
    y[0] = 1e-6
    r = run(X, y, g, task="regression", n_perm=10, n_control=0)
    assert r.status in ("ok", "degenerate")
    for v in (r.score, r.p):
        assert v is None or np.isfinite(v)


def test_invalid_arguments_raise_value_error():
    X, y, g = make("cls", seed=1)
    with pytest.raises(ValueError):
        linear_probe(X, y, g[:-1], np.random.default_rng(0))
    with pytest.raises(ValueError):
        linear_probe(X, y, g, np.random.default_rng(0), task="clustering")
    with pytest.raises(ValueError):
        linear_probe(X, y, g, np.random.default_rng(0), alphas=(0.0, 1.0))
    with pytest.raises(ValueError):
        linear_probe(X[:, :, None], y, g, np.random.default_rng(0))


# ----------------------------------------------------------------------------------------
# determinismo e proprieta' strutturali
# ----------------------------------------------------------------------------------------
def test_determinism_same_seed_same_numbers_different_seed_changes_null_only():
    X, y, g = make("cls", signal=0.8, seed=13)
    a = run(X, y, g, seed=5)
    b = run(X, y, g, seed=5)
    assert a == b
    c = run(X, y, g, seed=6)
    assert c.ok and abs(c.score - a.score) < 0.1          # il piano dei fold dipende dal seed, poco
    assert (c.null_mean, c.control_score) != (a.null_mean, a.control_score)


def test_observed_score_is_independent_of_permutation_and_control_budget():
    X, y, g = make("cls", signal=0.8, seed=14)
    a = run(X, y, g, seed=3, n_perm=0, n_control=0)
    b = run(X, y, g, seed=3, n_perm=50, n_control=3)
    assert a.score == pytest.approx(b.score) and a.p is None and b.p is not None


def test_score_is_invariant_to_feature_scaling_and_label_renaming():
    X, y, g = make("cls", signal=0.8, seed=15)
    a = run(X, y, g, seed=3, n_perm=0, n_control=0)
    scale = np.random.default_rng(0).uniform(0.01, 100, size=X.shape[1])
    b = run(X * scale + 5.0, y, g, seed=3, n_perm=0, n_control=0)
    c = run(X, (y + 7) * 3, g, seed=3, n_perm=0, n_control=0)
    assert a.score == pytest.approx(b.score, abs=1e-6)
    assert a.score == pytest.approx(c.score, abs=1e-6)


def test_p_value_has_permutation_resolution_and_floor():
    X, y, g = make("cls", signal=2.0, seed=16)
    r = run(X, y, g, n_perm=40, n_control=0)
    assert r.p == pytest.approx(1 / 41)            # correzione +1: mai p = 0
    assert r.meta["n_perm"] == 40


def test_return_type_and_meta():
    X, y, g = make("cls", seed=17)
    r = run(X, y, g, n_perm=10, n_control=2)
    assert isinstance(r, ProbeResult)
    assert r.meta["n_splits"] == 5 and r.meta["d"] == X.shape[1]
    assert probes.MIN_GROUPS >= 2 and probes.MIN_ROWS >= 2
