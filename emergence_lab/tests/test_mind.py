"""Test delle metriche sulla mente (disc.laws, disc.probe, self.model, priv.emanation, leak.concepts)
con log sintetici (RunWriter) PIANTATI (il fenomeno c'e') e NULL (stesse marginali, nessun fenomeno).
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import stats as sps

from emergence.metrics import METRICS, run_family, run_metrics
from emergence.metrics import mind as M
from emergence.runlog import RunReader, RunWriter

N_SEEDS = 24
FPR_MAX = 0.17          # ~15%: al piu' 4 seed su 24 con p < 0.05 (sotto il null ne attesi ~1.2)
D = 10


def mv(res, name):
    for m in res:
        if m.name == name:
            return m
    raise KeyError(f"{name} non in {[m.name for m in res]}")


def fam(path, family, seed=0, **params):
    return run_family(RunReader(path), family, params, seed=seed, fail_fast=True)


def fpr(ps, alpha=0.05):
    ps = np.asarray([p for p in ps if p is not None], dtype=float)
    assert ps.size >= 20
    return float(np.mean(ps < alpha))


# ----------------------------------------------------------------------------------------
# costruttori di log
# ----------------------------------------------------------------------------------------
def write_laws(path, laws, seed=0, n_gens=6):
    """laws: {nome: dict(n=opp per gen, p=p_chance (float o lista per gen), rate=probabilita' di sfruttare
    (float o lista per gen), myth=None | probabilita' di myth_acted (float o lista per gen))}."""
    r = np.random.default_rng(seed)

    def per_gen(v, g):
        return v[g] if isinstance(v, (list, tuple, np.ndarray)) else v

    t = 0
    with RunWriter(path, {"seed": seed}) as w:
        for g in range(n_gens):
            for law, sp in laws.items():
                for _ in range(sp["n"]):
                    p = per_gen(sp["p"], g)
                    kw = dict(law=law, agent=int(r.integers(0, 50)), exploited=bool(r.random() < per_gen(sp["rate"], g)),
                              p_chance=float(p))
                    if sp.get("myth") is not None:
                        kw["myth_acted"] = bool(r.random() < per_gen(sp["myth"], g))
                    w.emit("law_opportunity", t=t, gen=g, **kw)
                    t += 1
    return path


def write_snaps(path, seed=0, gens=range(6), signal=1.0, kind="mind", n_agents=24, per=4, d=D,
                rows_by_gen=None, labels=("phase", "load", "noise"), actions=None, offset=0.5):
    """Snapshot di attivazioni. signal: float o lista per generazione (forza della codifica lineare
    di 'phase' (3 classi) e 'load' (float)); 'noise' e' una etichetta indipendente da X.
    actions: {gen: (secondi_calma, secondi_altro)} per gli eventi `action`."""
    r = np.random.default_rng(seed)
    wp = r.normal(size=(3, d))
    wl = r.normal(size=d)
    gens = list(gens)
    t = 0
    with RunWriter(path, {"seed": seed}) as w:
        for gi, g in enumerate(gens):
            s = signal[gi] if isinstance(signal, (list, tuple, np.ndarray)) else signal
            na = n_agents if rows_by_gen is None else max(2, rows_by_gen[gi] // per)
            off = r.normal(size=(na, d)) * offset
            for a in range(na):
                for _ in range(per):
                    ph = int(r.integers(0, 3))
                    ld = float(r.normal())
                    x = r.normal(size=d) + off[a] + s * (wp[ph] + ld * wl)
                    ref = w.add_array("act", x[None, :])
                    lab = {}
                    if "phase" in labels:
                        lab["phase"] = ph
                    if "load" in labels:
                        lab["load"] = ld
                    if "noise" in labels:
                        lab["noise"] = int(r.integers(0, 3))
                    w.emit("activation_snapshot", t=t, gen=g, agent=g * 1000 + a, kind=kind, vec=ref, labels=lab)
                    t += 1
            if actions is not None and g in actions:
                calm, other = actions[g]
                w.emit("action", t=t, gen=g, agent=g * 1000, task="calm", dur=int(calm))
                w.emit("action", t=t + 1, gen=g, agent=g * 1000, task="forage", dur=int(other))
                t += 2
    return path


def write_actions(path, calm_by_gen, total=1000):
    with RunWriter(path, {}) as w:
        for g, c in enumerate(calm_by_gen):
            w.emit("action", t=2 * g, gen=g, agent=1, task="calm", dur=int(c))
            w.emit("action", t=2 * g + 1, gen=g, agent=1, task="forage", dur=int(total - c))
    return path


def write_selfpred(path, seed=0, mode="skilled", n_gen=4, per_gen=30, horizons=(1,), baseline=True,
                   targets=("energy",), noise_by_h=None, vector=False):
    """mode='skilled': predicted = actual + rumore piccolo, baseline = stima rumorosa del livello;
    mode='null': predicted, actual e baseline indipendenti."""
    r = np.random.default_rng(seed)
    t = 0
    with RunWriter(path, {"seed": seed}) as w:
        for g in range(n_gen):
            for tgt in targets:
                for h in horizons:
                    for _ in range(per_gen):
                        dim = 3 if vector else 1
                        level = r.normal(size=dim)
                        if mode == "skilled":
                            sd = 0.25 if noise_by_h is None else noise_by_h[h]
                            actual = level + 0.3 * r.normal(size=dim)
                            pred = actual + sd * r.normal(size=dim)
                            base = level + 1.0 * r.normal(size=dim)
                        else:
                            actual = r.normal(size=dim)
                            pred = r.normal(size=dim)
                            base = r.normal(size=dim)
                        f = (lambda v: [float(x) for x in v]) if vector else (lambda v: float(v[0]))
                        kw = dict(agent=int(r.integers(0, 40)), target=tgt, horizon=int(h), predicted=f(pred), actual=f(actual))
                        if baseline:
                            kw["baseline"] = f(base)
                        w.emit("self_prediction", t=t, gen=g, **kw)
                        t += 1
    return path


def write_concepts(path, seed=0, n_exp=12, n_ctrl=12, gens=(0, 1, 2, 3), effect=None, drift_exp=0.0,
                   drift_ctrl=0.0, concepts=("tempo", "morte"), layers=(0, 1), sd=0.15, control=True):
    """effect: {concetto: differenza media sperimentale - controllo}; drift_*: aumento per generazione."""
    r = np.random.default_rng(seed)
    effect = effect or {}
    t = 0
    with RunWriter(path, {"seed": seed}) as w:
        pops = [(False, n_exp)] + ([(True, n_ctrl)] if control else [])
        for pop_ctrl, n in pops:
            for a in range(n):
                aid = (5000 if pop_ctrl else 0) + a
                a_eff = 0.1 * r.normal()
                g = gens[a % len(gens)]
                for c in concepts:
                    for ly in layers:
                        base = 0.2 + 0.05 * ly
                        mu = base + (0.0 if pop_ctrl else effect.get(c, 0.0))
                        mu += (drift_ctrl if pop_ctrl else drift_exp) * g
                        w.emit("concept_alignment", t=t, gen=g, agent=aid, concept=c, score=float(mu + a_eff + sd * r.normal()),
                               control=pop_ctrl, layer=ly)
                        t += 1
    return path


# ----------------------------------------------------------------------------------------
# registro
# ----------------------------------------------------------------------------------------
def test_families_are_registered_and_skipped_without_data(tmp_path):
    for f in ("disc.laws", "disc.probe", "self.model", "priv.emanation", "leak.concepts"):
        assert f in METRICS
    p = tmp_path / "vuoto"
    with RunWriter(p, {}) as w:
        w.emit("census", t=0, gen=0, n_alive=3)
    run = RunReader(p)
    for f in ("disc.laws", "disc.probe", "self.model", "leak.concepts"):
        res = run_family(run, f, seed=0)
        assert [m.status for m in res] == ["skipped"], f
    res = run_family(run, "priv.emanation", seed=0)
    assert [m.status for m in res] == ["skipped"]


# ----------------------------------------------------------------------------------------
# Poisson-binomiale esatta
# ----------------------------------------------------------------------------------------
def dp_pmf(p):
    pmf = np.array([1.0])
    for q in p:
        pmf = np.convolve(pmf, [1 - q, q])
    return pmf


def test_poisson_binomial_matches_dynamic_programming_and_scipy():
    r = np.random.default_rng(0)
    for n in (1, 2, 7, 60, 400):
        p = r.uniform(0, 1, size=n)
        pmf, binned = M.poisson_binomial_pmf(p)
        assert not binned and pmf.size == n + 1
        np.testing.assert_allclose(pmf, dp_pmf(p), atol=1e-12)
    # tutti uguali = binomiale
    pmf, _ = M.poisson_binomial_pmf(np.full(100, 0.2))
    np.testing.assert_allclose(pmf, sps.binom.pmf(np.arange(101), 100, 0.2), atol=1e-12)
    # caso limite: p = 0 e 1
    pmf, _ = M.poisson_binomial_pmf(np.array([0.0, 1.0, 1.0, 0.0]))
    np.testing.assert_allclose(pmf, [0, 0, 1, 0, 0], atol=1e-12)
    pmf, _ = M.poisson_binomial_pmf(np.array([]))
    np.testing.assert_allclose(pmf, [1.0])


def test_poisson_binomial_upper_tail_is_exact_far_in_the_tail():
    p = np.full(300, 0.05)
    pmf, _ = M.poisson_binomial_pmf(p)
    sf = M._upper_tail(pmf)
    for k in (0, 10, 15, 30, 40):
        assert sf[k] == pytest.approx(sps.binom.sf(k - 1, 300, 0.05), rel=1e-6, abs=1e-12)


def test_poisson_binomial_binning_is_conservative():
    r = np.random.default_rng(1)
    p = r.uniform(0.05, 0.4, size=1500)
    ex, b0 = M.poisson_binomial_pmf(p, max_groups=4000)
    bn, b1 = M.poisson_binomial_pmf(p, max_groups=8)
    assert not b0 and b1
    k = int(p.sum() + 3 * np.sqrt((p * (1 - p)).sum()))
    assert M._upper_tail(bn)[k] >= M._upper_tail(ex)[k] * 0.999      # mai meno conservativo del vero
    assert M._upper_tail(bn)[k] < 5 * M._upper_tail(ex)[k] + 1e-6


# ----------------------------------------------------------------------------------------
# disc.laws
# ----------------------------------------------------------------------------------------
LAWS_PLANT = {
    "semina": dict(n=40, p=0.2, rate=0.6),
    "marea": dict(n=40, p=0.15, rate=0.5),
    "sale": dict(n=40, p=0.25, rate=0.25),
    "caso": dict(n=40, p=0.2, rate=0.2),
}


def test_law_exploited_above_chance_vs_at_chance(tmp_path):
    res = fam(write_laws(tmp_path / "r", LAWS_PLANT, seed=1), "disc.laws", n_null=300)
    sem = mv(res, "disc.law_ratio.semina")
    assert sem.value > 2.0 and sem.p < 1e-6 and sem.meta["discovered"] and sem.status == "ok"
    assert sem.null_mean == pytest.approx(1.0, abs=1e-6) and sem.z > 4
    assert mv(res, "disc.law_ratio.marea").meta["discovered"]
    assert not mv(res, "disc.law_ratio.caso").meta["discovered"]
    assert not mv(res, "disc.law_ratio.sale").meta["discovered"]
    ld = mv(res, "disc.laws_discovered")
    assert ld.value == 2 and set(ld.meta["discovered"]) == {"semina", "marea"}
    assert ld.meta["fraction"] == pytest.approx(0.5) and ld.meta["n_laws_total"] == 4
    assert ld.p < 0.05 and ld.null_mean < 0.5
    er = mv(res, "disc.exploit_ratio")
    assert er.value > 1.3 and er.p < 0.01 and er.series and len(er.series) == 6


def test_law_p_value_is_the_exact_binomial_tail(tmp_path):
    p = tmp_path / "r"
    with RunWriter(p, {}) as w:
        for i in range(100):
            w.emit("law_opportunity", t=i, gen=0, law="x", agent=1, exploited=i < 40, p_chance=0.2)
    m = mv(fam(p, "disc.laws"), "disc.law_ratio.x")
    assert m.value == pytest.approx(2.0) and m.n == 100
    assert m.p == pytest.approx(sps.binom.sf(39, 100, 0.2), rel=1e-6)
    assert m.null_sd == pytest.approx(np.sqrt(100 * 0.2 * 0.8) / 20.0, rel=1e-6)


def test_law_with_heterogeneous_p_chance_uses_poisson_binomial(tmp_path):
    r = np.random.default_rng(3)
    pc = r.uniform(0.02, 0.9, size=200)
    ex = r.random(200) < pc                       # sfruttamento ESATTAMENTE a livello del caso
    p = tmp_path / "r"
    with RunWriter(p, {}) as w:
        for i in range(200):
            w.emit("law_opportunity", t=i, gen=0, law="x", agent=1, exploited=bool(ex[i]), p_chance=float(pc[i]))
    m = mv(fam(p, "disc.laws"), "disc.law_ratio.x")
    want = dp_pmf(pc)[int(ex.sum()):].sum()
    assert m.p == pytest.approx(want, rel=1e-6)
    assert m.meta["expected"] == pytest.approx(pc.sum())


def test_law_false_positive_rate_at_chance_over_seeds(tmp_path):
    laws = {f"l{i}": dict(n=30, p=0.15 + 0.05 * i, rate=0.15 + 0.05 * i) for i in range(4)}
    p_law, p_disc, p_ratio, any_disc = [], [], [], []
    for s in range(N_SEEDS):
        res = fam(write_laws(tmp_path / f"r{s}", laws, seed=s), "disc.laws", seed=s, n_null=100)
        p_law += [mv(res, f"disc.law_ratio.l{i}").p for i in range(4)]
        p_disc.append(mv(res, "disc.laws_discovered").p)
        p_ratio.append(mv(res, "disc.exploit_ratio").p)
        any_disc.append(mv(res, "disc.laws_discovered").value >= 1)
    assert fpr(p_law) <= FPR_MAX
    assert fpr(p_ratio) <= FPR_MAX
    assert np.mean(any_disc) <= FPR_MAX                     # FWER con Holm
    assert 0.1 < np.mean(p_law) < 0.8


def test_discovery_generation_is_the_first_generation_above_chance(tmp_path):
    laws = {
        "scoperta": dict(n=50, p=0.15, rate=[0.15, 0.15, 0.15, 0.8, 0.8, 0.8]),
        "mai": dict(n=50, p=0.15, rate=0.15),
    }
    res = fam(write_laws(tmp_path / "r", laws, seed=4, n_gens=6), "disc.laws")
    d = mv(res, "disc.discovery_gen.scoperta")
    assert d.value in (3.0, 4.0) and d.series[5] > 0.25 and d.series[0] < 0.15
    m = mv(res, "disc.discovery_gen.mai")
    assert m.value is None and "mai" in m.note and m.status == "ok"
    ser = mv(res, "disc.law_ratio.scoperta").series
    assert ser[5] > 3 * ser[0]


def test_law_discovery_gen_false_positive_rate(tmp_path):
    hits = []
    for s in range(N_SEEDS):
        laws = {"x": dict(n=30, p=0.2, rate=0.2)}
        res = fam(write_laws(tmp_path / f"r{s}", laws, seed=s, n_gens=6), "disc.laws", seed=s, n_null=20)
        hits.append(mv(res, "disc.discovery_gen.x").value is not None)
    assert np.mean(hits) <= FPR_MAX


def test_law_zero_chance_probability_and_degenerate_cases(tmp_path):
    # p_chance = 0: ogni sfruttamento e' sopra il caso, il rapporto non e' definito ma il p esatto si'
    p = tmp_path / "z"
    with RunWriter(p, {}) as w:
        for i in range(20):
            w.emit("law_opportunity", t=i, gen=0, law="z", agent=1, exploited=i < 5, p_chance=0.0)
            w.emit("law_opportunity", t=i, gen=0, law="poche", agent=1, exploited=True, p_chance=0.1) if i < 3 else None
    res = fam(p, "disc.laws")
    z = mv(res, "disc.law_ratio.z")
    assert z.value is None and z.p is not None and z.p < 1e-9 and z.meta["discovered"]
    assert mv(res, "disc.law_ratio.poche").status == "degenerate"
    assert mv(res, "disc.laws_discovered").meta["tested"] == ["z"]
    assert mv(res, "disc.laws_discovered").meta["n_laws_total"] == 2
    assert mv(res, "disc.exploit_ratio").status == "degenerate"
    # nessuna legge testabile
    q = tmp_path / "q"
    with RunWriter(q, {}) as w:
        for i in range(3):
            w.emit("law_opportunity", t=i, gen=0, law="a", agent=1, exploited=True, p_chance=0.5)
    res = fam(q, "disc.laws")
    assert mv(res, "disc.laws_discovered").status == "degenerate"
    assert mv(res, "disc.exploit_ratio").status == "degenerate"


def test_myth_abandonment_declining_vs_constant(tmp_path):
    laws = {"a": dict(n=40, p=0.2, rate=0.3, myth=[0.8, 0.65, 0.5, 0.35, 0.2, 0.08])}
    res = fam(write_laws(tmp_path / "dec", laws, seed=2), "disc.laws")
    m = mv(res, "disc.myth_abandonment")
    assert m.status == "ok" and m.value < -0.05
    assert m.p < 0.05 and m.meta["p_perm_events"] < 0.05 and m.z < -3
    assert m.series[0] > m.series[5] and m.n == 240
    # costante: nessun trend
    laws = {"a": dict(n=40, p=0.2, rate=0.3, myth=0.5)}
    ps, pe = [], []
    for s in range(N_SEEDS):
        m = mv(fam(write_laws(tmp_path / f"c{s}", laws, seed=s), "disc.laws", seed=s, n_null=100), "disc.myth_abandonment")
        ps.append(m.p)
        pe.append(m.meta["p_perm_events"])
    assert fpr(ps) <= FPR_MAX and fpr(pe) <= FPR_MAX
    # miti che crescono: pendenza positiva
    laws = {"a": dict(n=40, p=0.2, rate=0.3, myth=[0.1, 0.2, 0.3, 0.5, 0.6, 0.8])}
    assert mv(fam(write_laws(tmp_path / "up", laws, seed=3), "disc.laws"), "disc.myth_abandonment").value > 0.05


def test_myth_skipped_without_myth_events_and_few_generations(tmp_path):
    res = fam(write_laws(tmp_path / "a", {"a": dict(n=20, p=0.2, rate=0.2)}, seed=1), "disc.laws")
    assert mv(res, "disc.myth_abandonment").status == "skipped"
    res = fam(write_laws(tmp_path / "b", {"a": dict(n=20, p=0.2, rate=0.2, myth=0.5)}, seed=1, n_gens=2), "disc.laws")
    assert mv(res, "disc.myth_abandonment").status == "degenerate"


def test_disc_laws_determinism_and_serialisable(tmp_path):
    path = write_laws(tmp_path / "r", LAWS_PLANT, seed=5)
    a = [m.to_dict() for m in fam(path, "disc.laws", seed=7)]
    b = [m.to_dict() for m in fam(path, "disc.laws", seed=7)]
    assert a == b
    json.dumps(a, allow_nan=False)
    c = [m.to_dict() for m in fam(path, "disc.laws", seed=8)]
    assert mv(fam(path, "disc.laws", seed=8), "disc.law_ratio.semina").p == mv(fam(path, "disc.laws", seed=7), "disc.law_ratio.semina").p
    assert a != c            # il null Monte Carlo di laws_discovered dipende dal seed


def test_disc_laws_scales_to_many_events(tmp_path):
    import time
    r = np.random.default_rng(0)
    p = tmp_path / "big"
    pc = r.uniform(0.01, 0.6, size=60000)
    ex = r.random(60000) < pc * 1.1
    with RunWriter(p, {}) as w:
        for i in range(60000):
            w.emit("law_opportunity", t=i, gen=i // 10000, law=f"l{i % 3}", agent=int(i % 30), exploited=bool(ex[i]),
                   p_chance=float(pc[i]))
    t0 = time.time()
    res = fam(p, "disc.laws", n_null=50)
    assert time.time() - t0 < 40
    assert mv(res, "disc.law_ratio.l0").meta["binned"] is True
    assert mv(res, "disc.law_ratio.l0").p < 1e-6


# ----------------------------------------------------------------------------------------
# disc.probe
# ----------------------------------------------------------------------------------------
def test_probe_planted_label_readable_and_noise_label_not(tmp_path):
    path = write_snaps(tmp_path / "r", seed=1, signal=1.0)
    res = fam(path, "disc.probe", n_perm=100, n_control=5, gen_n_control=2)
    ph = mv(res, "disc.probe.phase")
    ld = mv(res, "disc.probe.load")
    no = mv(res, "disc.probe.noise")
    assert ph.status == "ok" and ph.value > 0.4 and ph.p < 0.011 and ph.z > 5
    assert ph.meta["task"] == "classification" and ld.meta["task"] == "regression"
    assert ld.value > 0.3 and ld.p < 0.011
    assert no.p > 0.05 and no.value < 0.15
    assert len(ph.series) == 6 and all(v > 0.2 for v in ph.series.values())
    assert ph.meta["score"] > ph.meta["control_score"] and ph.meta["baseline"] == pytest.approx(1 / 3)


def test_probe_value_null_and_z_share_units(tmp_path):
    """value = selettivita'; null_mean e z devono essere nelle stesse unita': z = (value - null_mean)/null_sd."""
    path = write_snaps(tmp_path / "r", seed=2, signal=0.7)
    m = mv(fam(path, "disc.probe", n_perm=100, n_control=5, label_keys=["phase"]), "disc.probe.phase")
    assert m.z == pytest.approx((m.value - m.null_mean) / m.null_sd, rel=1e-6)
    assert m.excess == pytest.approx(m.meta["score"] - np.nan_to_num(m.meta["control_score"]) - m.null_mean)
    # senza controllo: value = score - baseline, null spostato di -baseline, z invariato
    m0 = mv(fam(path, "disc.probe", n_perm=100, n_control=0, label_keys=["phase"]), "disc.probe.phase")
    assert m0.value == pytest.approx(m0.meta["score"] - m0.meta["baseline"])
    assert m0.z == pytest.approx((m0.value - m0.null_mean) / m0.null_sd, rel=1e-6)
    assert "controllo non calcolato" in m0.note


def test_probe_false_positive_rate_on_null_labels(tmp_path):
    ps = []
    for s in range(N_SEEDS):
        path = write_snaps(tmp_path / f"r{s}", seed=s, signal=0.0, n_agents=16, per=4, gens=range(2), labels=("phase",),
                           offset=1.0)
        m = mv(fam(path, "disc.probe", seed=s, n_perm=60, n_control=0, gen_n_control=0), "disc.probe.phase")
        ps.append(m.p)
    assert fpr(ps) <= FPR_MAX


def test_probe_series_follows_per_generation_signal(tmp_path):
    path = write_snaps(tmp_path / "r", seed=3, signal=[0.0, 0.0, 0.0, 1.0, 1.0, 1.0], labels=("phase",))
    m = mv(fam(path, "disc.probe", n_perm=40, n_control=3, gen_n_control=3), "disc.probe.phase")
    lo = np.mean([m.series[g] for g in (0, 1, 2)])
    hi = np.mean([m.series[g] for g in (3, 4, 5)])
    assert hi > lo + 0.3
    assert m.meta["series_rows_per_gen"] == 96


def test_probe_ignores_emanation_snapshots_and_degenerate_labels(tmp_path):
    p = write_snaps(tmp_path / "e", seed=1, kind="emanation")
    res = fam(p, "disc.probe")
    assert res[0].status == "skipped"
    # etichetta costante e pochi agenti
    q = tmp_path / "c"
    r = np.random.default_rng(0)
    with RunWriter(q, {}) as w:
        for i in range(40):
            ref = w.add_array("act", r.normal(size=(1, 4)))
            w.emit("activation_snapshot", t=i, gen=0, agent=i % 3, kind="mind", vec=ref,
                   labels={"k": "a", "few": int(i % 2)})
    res = fam(q, "disc.probe")
    assert mv(res, "disc.probe.k").status == "degenerate"
    f = mv(res, "disc.probe.few")
    assert f.status == "degenerate" and f.value is None and "gruppi" in f.note


def test_probe_array_row_vectors_are_averaged_and_missing_labels_tolerated(tmp_path):
    r = np.random.default_rng(0)
    q = tmp_path / "m"
    with RunWriter(q, {}) as w:
        for i in range(120):
            ph = int(r.integers(0, 2))
            ref = w.add_array("act", r.normal(size=(3, 6)) + 2.0 * ph)
            lab = {"ph": ph}
            if i % 10 == 0:
                lab = {}
            w.emit("activation_snapshot", t=i, gen=i % 2, agent=i % 20, kind="mind", vec=ref, labels=lab)
    m = mv(fam(q, "disc.probe", n_perm=40, n_control=2, gen_n_control=0), "disc.probe.ph")
    assert m.status == "ok" and m.value > 0.3 and m.n == 108


def test_probe_determinism(tmp_path):
    path = write_snaps(tmp_path / "r", seed=4, signal=0.8, labels=("phase",), gens=range(3))
    a = [m.to_dict() for m in fam(path, "disc.probe", seed=3, n_perm=30, n_control=3)]
    b = [m.to_dict() for m in fam(path, "disc.probe", seed=3, n_perm=30, n_control=3)]
    assert a == b


# ----------------------------------------------------------------------------------------
# self.model
# ----------------------------------------------------------------------------------------
def test_self_model_skilled_vs_null(tmp_path):
    res = fam(write_selfpred(tmp_path / "s", seed=1, mode="skilled", per_gen=40), "self.model", n_perm=200)
    sk = mv(res, "self.skill.energy")
    assert sk.value > 0.5 and sk.p < 0.01 and sk.z > 5 and sk.status == "ok"
    assert sk.meta["baseline_source"] == "evento" and sk.meta["n_loo_baseline"] == 0
    assert set(sk.series) == {0, 1, 2, 3}
    mean = mv(res, "self.skill_mean")
    assert mean.value == pytest.approx(sk.value) and mean.p < 0.01
    assert mean.null_mean < mean.value - 0.3      # il null NON e' zero: un predittore piu' stabile della baseline vince anche senza info


def test_self_model_pure_noise_is_not_skilled_and_has_no_false_positives(tmp_path):
    ps_t, ps_m = [], []
    for s in range(N_SEEDS):
        res = fam(write_selfpred(tmp_path / f"n{s}", seed=s, mode="null", per_gen=10, targets=("a", "b")),
                  "self.model", seed=s, n_perm=100)
        ps_t += [mv(res, "self.skill.a").p, mv(res, "self.skill.b").p]
        ps_m.append(mv(res, "self.skill_mean").p)
    assert fpr(ps_t) <= FPR_MAX and fpr(ps_m) <= FPR_MAX
    assert 0.25 < np.mean(ps_m) < 0.8
    # e la skill osservata e' attorno al valore atteso dal null, non a 1
    res = fam(write_selfpred(tmp_path / "n", seed=0, mode="null", per_gen=200), "self.model", n_perm=100)
    assert mv(res, "self.skill.energy").value < 0.15


def test_self_model_loo_baseline_when_event_baseline_is_missing(tmp_path):
    path = write_selfpred(tmp_path / "s", seed=2, mode="skilled", baseline=False, per_gen=40)
    sk = mv(fam(path, "self.model", n_perm=100), "self.skill.energy")
    assert sk.meta["baseline_source"] == "media LOO" and sk.meta["n_loo_baseline"] == sk.n
    assert 0.5 < sk.value < 1.0 and sk.p < 0.02
    # una predizione CONOSCENZA-ZERO uguale alla media non batte la media LOO (skill ~ 0, mai gonfiata a >0.1)
    p = tmp_path / "m"
    r = np.random.default_rng(0)
    with RunWriter(p, {}) as w:
        for i in range(300):
            w.emit("self_prediction", t=i, gen=i % 3, agent=1, target="x", horizon=1, predicted=0.0, actual=float(r.normal()))
    s0 = mv(fam(p, "self.model", n_perm=100), "self.skill.x")
    assert s0.value < 0.02 and s0.p > 0.05


def test_self_model_persistence_baseline_gives_zero_skill(tmp_path):
    p = tmp_path / "pers"
    r = np.random.default_rng(1)
    with RunWriter(p, {}) as w:
        for i in range(100):
            a = float(r.normal())
            w.emit("self_prediction", t=i, gen=0, agent=1, target="x", horizon=1, predicted=a + 0.5, actual=a,
                   baseline=a + 0.5)
    s = mv(fam(p, "self.model", n_perm=50), "self.skill.x")
    assert s.value == pytest.approx(0.0, abs=1e-12) and s.p > 0.05


def test_self_model_horizon_decay(tmp_path):
    noise = {1: 0.1, 2: 0.4, 4: 0.8, 8: 1.2}
    path = write_selfpred(tmp_path / "d", seed=3, mode="skilled", horizons=(1, 2, 4, 8), noise_by_h=noise,
                          per_gen=40, n_gen=3)
    res = fam(path, "self.model", n_perm=300)
    hd = mv(res, "self.horizon_decay")
    assert hd.value < 0 and hd.p < 0.05 and hd.meta["horizons"] == [1, 2, 4, 8]
    assert hd.series[1] > hd.series[8]
    sk = mv(res, "self.skill.energy")
    assert sk.meta["by_horizon"][1] > sk.meta["by_horizon"][8]
    # senza decadimento: pendenza non significativa
    ps = []
    for s in range(N_SEEDS):
        pth = write_selfpred(tmp_path / f"f{s}", seed=s, mode="null", horizons=(1, 2, 3, 4), per_gen=8, n_gen=2)
        ps.append(mv(fam(pth, "self.model", seed=s, n_perm=100), "self.horizon_decay").p)
    assert fpr(ps) <= FPR_MAX


def test_self_model_vector_targets_and_categorical_one_hot(tmp_path):
    res = fam(write_selfpred(tmp_path / "v", seed=4, vector=True, per_gen=30), "self.model", n_perm=100)
    assert mv(res, "self.skill.energy").value > 0.5
    # categorico: one-hot / probabilita' (Brier) contro la frequenza di classe LOO
    p = tmp_path / "cat"
    r = np.random.default_rng(0)
    with RunWriter(p, {}) as w:
        for i in range(200):
            c = int(r.integers(0, 3))
            oh = [1.0 if k == c else 0.0 for k in range(3)]
            pr = [0.8 if k == c else 0.1 for k in range(3)]
            w.emit("self_prediction", t=i, gen=i % 2, agent=1, target="azione", horizon=1, predicted=pr, actual=oh)
    s = mv(fam(p, "self.model", n_perm=100), "self.skill.azione")
    assert s.value > 0.7 and s.p < 0.02 and s.meta["baseline_source"] == "media LOO"


def test_self_model_degenerate_cases(tmp_path):
    # troppi pochi eventi
    p = tmp_path / "few"
    with RunWriter(p, {}) as w:
        for i in range(4):
            w.emit("self_prediction", t=i, gen=0, agent=1, target="x", horizon=1, predicted=0.0, actual=float(i))
    res = fam(p, "self.model")
    assert mv(res, "self.skill.x").status == "degenerate"
    assert mv(res, "self.skill_mean").status == "degenerate" and mv(res, "self.horizon_decay").status == "degenerate"
    # actual costante con baseline esatta: denominatore nullo
    q = tmp_path / "const"
    with RunWriter(q, {}) as w:
        for i in range(30):
            w.emit("self_prediction", t=i, gen=0, agent=1, target="x", horizon=1, predicted=1.0, actual=1.0, baseline=1.0)
    res = fam(q, "self.model")
    assert mv(res, "self.skill.x").status == "degenerate" and mv(res, "self.skill_mean").status == "degenerate"
    # forma incoerente tra eventi
    r = tmp_path / "shape"
    with RunWriter(r, {}) as w:
        for i in range(30):
            v = [1.0] * (2 + i % 2)
            w.emit("self_prediction", t=i, gen=0, agent=1, target="x", horizon=1, predicted=v, actual=v)
    assert mv(fam(r, "self.model"), "self.skill.x").status == "degenerate"
    # meno di 3 horizon
    s = write_selfpred(tmp_path / "h2", seed=1, horizons=(1, 2), per_gen=20)
    assert mv(fam(s, "self.model", n_perm=20), "self.horizon_decay").status == "degenerate"


def test_self_model_single_event_strata_without_baseline_do_not_corrupt_skill(tmp_path):
    p = tmp_path / "one"
    r = np.random.default_rng(0)
    with RunWriter(p, {}) as w:
        t = 0
        for h in (1, 2, 3, 4, 5, 6):
            for _ in range(15 if h < 4 else 1):
                a = float(r.normal())
                w.emit("self_prediction", t=t, gen=0, agent=1, target="x", horizon=h, predicted=a, actual=a)
                t += 1
    res = fam(p, "self.model", n_perm=50)
    sk = mv(res, "self.skill.x")
    assert sk.status == "ok" and sk.value == pytest.approx(1.0, abs=1e-9)    # predizione perfetta
    for m in res:
        for v in (m.value, m.p):
            assert v is None or np.isfinite(v)


def test_self_model_determinism(tmp_path):
    path = write_selfpred(tmp_path / "s", seed=6, per_gen=15, horizons=(1, 2, 3))
    a = [m.to_dict() for m in fam(path, "self.model", seed=2, n_perm=60)]
    b = [m.to_dict() for m in fam(path, "self.model", seed=2, n_perm=60)]
    assert a == b
    json.dumps(a, allow_nan=False)


# ----------------------------------------------------------------------------------------
# priv.emanation
# ----------------------------------------------------------------------------------------
def test_emanation_decreasing_signal_gives_negative_trend(tmp_path):
    sig = [1.6, 1.3, 1.0, 0.7, 0.45, 0.25, 0.1]
    path = write_snaps(tmp_path / "r", seed=1, kind="emanation", signal=sig, gens=range(7), labels=("phase",))
    res = fam(path, "priv.emanation", gen_n_perm=30, gen_n_control=2)
    tr = mv(res, "priv.probe_trend.phase")
    assert tr.status == "ok" and tr.value < -0.03 and tr.p < 0.02 and tr.z < -2
    pr = mv(res, "priv.probe.phase")
    assert pr.series[0] > pr.series[6] + 0.2 and pr.value > 0.4
    assert pr.null_mean is not None and pr.p < 0.01 and pr.z == pytest.approx((pr.value - pr.null_mean) / pr.null_sd)
    assert pr.meta["equalized"] and pr.meta["rows_per_gen"] == 96 and not pr.meta["baseline_varies"]


def test_emanation_constant_signal_has_no_trend_over_seeds(tmp_path):
    ps, slopes = [], []
    for s in range(N_SEEDS):
        path = write_snaps(tmp_path / f"r{s}", seed=s, kind="emanation", signal=0.7, gens=range(7), labels=("phase",),
                           n_agents=14, per=4)
        tr = mv(fam(path, "priv.emanation", seed=s, gen_n_perm=0, gen_n_control=0, n_trend_perm=200),
                "priv.probe_trend.phase")
        ps.append(tr.p)
        slopes.append(tr.value)
    assert fpr(ps) <= FPR_MAX
    assert abs(np.mean(slopes)) < 0.02


def test_emanation_increasing_signal_has_positive_trend(tmp_path):
    path = write_snaps(tmp_path / "r", seed=2, kind="emanation", signal=[0.1, 0.25, 0.45, 0.7, 1.0, 1.3, 1.6],
                       gens=range(7), labels=("phase",))
    tr = mv(fam(path, "priv.emanation", gen_n_perm=0, gen_n_control=0), "priv.probe_trend.phase")
    assert tr.value > 0.03 and tr.p < 0.02


def test_emanation_equalisation_prevents_less_data_artifact(tmp_path):
    """Segnale COSTANTE ma righe per generazione decrescenti: con equalize il trend sparisce."""
    rows = [240, 200, 160, 130, 100, 80, 60]
    ps_eq, ps_raw = [], []
    for s in range(N_SEEDS):
        path = write_snaps(tmp_path / f"r{s}", seed=s, kind="emanation", signal=0.4, gens=range(7), labels=("phase",),
                           rows_by_gen=rows)
        ps_eq.append(mv(fam(path, "priv.emanation", seed=s, gen_n_perm=0, gen_n_control=0, n_trend_perm=100),
                        "priv.probe_trend.phase").p)
    assert fpr(ps_eq) <= FPR_MAX
    path = write_snaps(tmp_path / "chk", seed=1, kind="emanation", signal=0.4, gens=range(7), labels=("phase",),
                       rows_by_gen=rows)
    m = mv(fam(path, "priv.emanation", gen_n_perm=0, gen_n_control=0), "priv.probe.phase")
    assert m.meta["rows_per_gen"] == 60 and m.meta["equalized"] is True
    m2 = mv(fam(path, "priv.emanation", gen_n_perm=0, gen_n_control=0, equalize=False), "priv.probe.phase")
    assert m2.meta["rows_per_gen"] is None and m2.meta["equalized"] is False


def test_emanation_skips_generations_with_too_few_rows(tmp_path):
    path = write_snaps(tmp_path / "r", seed=1, kind="emanation", signal=1.0, gens=range(5), labels=("phase",),
                       rows_by_gen=[120, 120, 12, 120, 120])
    m = mv(fam(path, "priv.emanation", gen_n_perm=0, gen_n_control=0, min_rows_gen=30), "priv.probe.phase")
    assert m.meta["skipped_gens"] == [2] and sorted(m.series) == [0, 1, 3, 4]


def test_emanation_calm_rate_and_trend(tmp_path):
    p = write_actions(tmp_path / "a", [50, 80, 120, 170, 230, 300, 380])
    res = fam(p, "priv.emanation")
    cr, ct = mv(res, "priv.defense_calm_rate"), mv(res, "priv.defense_calm_trend")
    tot = sum([50, 80, 120, 170, 230, 300, 380]) / 7000
    assert cr.value == pytest.approx(tot) and cr.series[0] == pytest.approx(0.05) and cr.series[6] == pytest.approx(0.38)
    assert cr.p is None and cr.null_mean is None            # descrittiva: nessun null fasullo
    assert ct.value > 0.03 and ct.p < 0.02 and cr.meta["slope"] == pytest.approx(ct.value)
    # nessun snapshot ma azioni: le altre metriche sono 'skipped', la calma c'e'
    assert mv(res, "priv.probe").status == "skipped"
    # calma costante: nessun trend
    ps = []
    r = np.random.default_rng(0)
    for s in range(N_SEEDS):
        c = list(np.clip(r.normal(200, 30, size=7), 0, 1000))
        ps.append(mv(fam(write_actions(tmp_path / f"c{s}", c), "priv.emanation", seed=s), "priv.defense_calm_trend").p)
    assert fpr(ps) <= FPR_MAX


def test_emanation_calm_and_probe_together_and_custom_calm_task(tmp_path):
    path = write_snaps(tmp_path / "r", seed=1, kind="emanation", signal=1.0, gens=range(4), labels=("phase",),
                       actions={0: (10, 90), 1: (20, 80), 2: (40, 60), 3: (80, 20)})
    res = fam(path, "priv.emanation", gen_n_perm=0, gen_n_control=0)
    assert mv(res, "priv.defense_calm_rate").value == pytest.approx(150 / 400)
    assert mv(res, "priv.probe.phase").status == "ok"
    res = fam(path, "priv.emanation", gen_n_perm=0, gen_n_control=0, calm_task="nessuna")
    assert mv(res, "priv.defense_calm_rate").value == 0.0
    assert mv(res, "priv.defense_calm_trend").status == "ok"      # serie costante: pendenza 0, p = 1
    assert mv(res, "priv.defense_calm_trend").value == 0.0 and mv(res, "priv.defense_calm_trend").p == 1.0


def test_emanation_degenerate_cases(tmp_path):
    # solo snapshot 'mind': la parte sonda e' skipped
    p = write_snaps(tmp_path / "m", seed=1, kind="mind", gens=range(2))
    res = fam(p, "priv.emanation")
    assert mv(res, "priv.probe").status == "skipped"
    # etichetta costante
    q = tmp_path / "c"
    r = np.random.default_rng(0)
    with RunWriter(q, {}) as w:
        for i in range(60):
            ref = w.add_array("act", r.normal(size=(1, 4)))
            w.emit("activation_snapshot", t=i, gen=i % 3, agent=i, kind="emanation", vec=ref, labels={"k": "a"})
    res = fam(q, "priv.emanation")
    assert mv(res, "priv.probe.k").status == "degenerate" and mv(res, "priv.probe_trend.k").status == "degenerate"
    # meno di 3 generazioni: sonda ok ma trend non definito
    s = write_snaps(tmp_path / "two", seed=1, kind="emanation", signal=1.0, gens=range(2), labels=("phase",))
    res = fam(s, "priv.emanation", gen_n_perm=0, gen_n_control=0)
    assert mv(res, "priv.probe.phase").status == "ok"
    assert mv(res, "priv.probe_trend.phase").status == "degenerate"
    # nessuna generazione con righe sufficienti
    res = fam(s, "priv.emanation", gen_n_perm=0, gen_n_control=0, min_rows_gen=10_000)
    assert mv(res, "priv.probe.phase").status == "degenerate"


def test_emanation_determinism(tmp_path):
    path = write_snaps(tmp_path / "r", seed=3, kind="emanation", signal=[1.0, 0.7, 0.4, 0.2], gens=range(4),
                       labels=("phase",), actions={0: (1, 9), 1: (2, 8), 2: (3, 7), 3: (4, 6)})
    a = [m.to_dict() for m in fam(path, "priv.emanation", seed=4, gen_n_perm=10, gen_n_control=2)]
    b = [m.to_dict() for m in fam(path, "priv.emanation", seed=4, gen_n_perm=10, gen_n_control=2)]
    assert a == b
    json.dumps(a, allow_nan=False)


# ----------------------------------------------------------------------------------------
# leak.concepts
# ----------------------------------------------------------------------------------------
def test_leak_planted_difference_vs_none(tmp_path):
    path = write_concepts(tmp_path / "p", seed=1, effect={"tempo": 0.25, "morte": 0.2})
    res = fam(path, "leak.concepts", n_perm=1000)
    ex = mv(res, "leak.excess.tempo")
    assert ex.value == pytest.approx(0.25, abs=0.1) and ex.p < 0.01 and ex.z > 3
    assert ex.null_mean == pytest.approx(0.0, abs=0.03) and ex.meta["n_exp"] == 12 and ex.meta["n_ctrl"] == 12
    assert mv(res, "leak.excess.morte").p < 0.01
    em = mv(res, "leak.excess_mean")
    assert em.p < 0.005 and em.value == pytest.approx(0.225, abs=0.1)
    assert mv(res, "leak.score.tempo").value == pytest.approx(0.2 + 0.025 + 0.25, abs=0.08)
    # nessuna differenza: eccesso ~ 0
    null = write_concepts(tmp_path / "n", seed=1, effect={})
    res = fam(null, "leak.concepts", n_perm=1000)
    assert abs(mv(res, "leak.excess.tempo").value) < 0.1 and mv(res, "leak.excess_mean").p > 0.05


def test_leak_false_positive_rate_on_null_over_seeds(tmp_path):
    p_c, p_m = [], []
    for s in range(N_SEEDS):
        res = fam(write_concepts(tmp_path / f"n{s}", seed=s, n_exp=8, n_ctrl=8), "leak.concepts", seed=s, n_perm=300)
        p_c += [mv(res, "leak.excess.tempo").p, mv(res, "leak.excess.morte").p]
        p_m.append(mv(res, "leak.excess_mean").p)
    assert fpr(p_c) <= FPR_MAX and fpr(p_m) <= FPR_MAX
    assert 0.3 < np.mean(p_m) < 0.75


def test_leak_negative_excess_is_not_flagged(tmp_path):
    """Sperimentale MENO allineata del controllo: p unilaterale vicino a 1, p bilaterale piccolo in meta."""
    path = write_concepts(tmp_path / "n", seed=2, effect={"tempo": -0.4, "morte": -0.4})
    m = mv(fam(path, "leak.concepts", n_perm=500), "leak.excess.tempo")
    assert m.value < -0.2 and m.p > 0.9 and m.meta["p_two_sided"] < 0.02


def test_leak_control_removes_common_drift_but_not_experimental_trend(tmp_path):
    gens = tuple(range(6))
    common = write_concepts(tmp_path / "c", seed=3, n_exp=24, n_ctrl=24, gens=gens, drift_exp=0.05, drift_ctrl=0.05,
                            effect={"tempo": 0.0, "morte": 0.0})
    res = fam(common, "leak.concepts", n_perm=200)
    assert mv(res, "leak.score.tempo").series[5] > mv(res, "leak.score.tempo").series[0] + 0.15   # lo score assoluto sale
    tr = mv(res, "leak.trend.tempo")
    assert abs(tr.value) < 0.03 and tr.p > 0.05                        # l'eccesso no: deriva comune
    only = write_concepts(tmp_path / "o", seed=3, n_exp=24, n_ctrl=24, gens=gens, drift_exp=0.06, drift_ctrl=0.0,
                          effect={"tempo": 0.0, "morte": 0.0})
    tr = mv(fam(only, "leak.concepts", n_perm=200), "leak.trend.tempo")
    assert tr.value > 0.03 and tr.p < 0.05 and tr.series[5] > tr.series[0]


def test_leak_without_control_population_is_degenerate_but_keeps_absolute_score(tmp_path):
    path = write_concepts(tmp_path / "nc", seed=1, control=False, gens=tuple(range(5)), drift_exp=0.05)
    res = fam(path, "leak.concepts")
    assert mv(res, "leak.excess.tempo").status == "degenerate" and "control=True" in mv(res, "leak.excess.tempo").note
    assert mv(res, "leak.excess_mean").status == "degenerate"
    assert mv(res, "leak.score.tempo").status == "ok"
    tr = mv(res, "leak.trend.tempo")
    assert tr.value > 0.02 and "ASSOLUTO" in tr.note


def test_leak_degenerate_populations(tmp_path):
    # troppo pochi agenti
    path = write_concepts(tmp_path / "few", seed=1, n_exp=1, n_ctrl=1)
    res = fam(path, "leak.concepts")
    assert mv(res, "leak.excess.tempo").status == "degenerate" and mv(res, "leak.excess_mean").status == "degenerate"
    # agente con control sia True sia False
    q = tmp_path / "mixed"
    with RunWriter(q, {}) as w:
        w.emit("concept_alignment", t=0, gen=0, agent=1, concept="a", score=0.1, control=True)
        w.emit("concept_alignment", t=1, gen=0, agent=1, concept="a", score=0.2, control=False)
    res = fam(q, "leak.concepts")
    assert len(res) == 1 and res[0].status == "degenerate" and "control" in res[0].note
    # un concetto presente solo nei controlli
    r = tmp_path / "partial"
    rng = np.random.default_rng(0)
    with RunWriter(r, {}) as w:
        t = 0
        for a in range(8):
            for ctrl in (False, True):
                w.emit("concept_alignment", t=t, gen=0, agent=a + (100 if ctrl else 0), concept="x",
                       score=float(rng.normal()), control=ctrl)
                t += 1
        for a in range(8):
            w.emit("concept_alignment", t=t, gen=0, agent=200 + a, concept="solo_ctrl", score=0.5, control=True)
            t += 1
    res = fam(r, "leak.concepts", n_perm=100)
    assert mv(res, "leak.score.solo_ctrl").status == "degenerate"
    assert mv(res, "leak.excess.solo_ctrl").status == "degenerate"
    assert mv(res, "leak.excess.x").status == "ok"
    assert mv(res, "leak.excess_mean").status == "ok" and mv(res, "leak.excess_mean").meta["concepts"] == ["x"]


def test_leak_permutation_resolution_is_declared(tmp_path):
    path = write_concepts(tmp_path / "s", seed=1, n_exp=3, n_ctrl=3, effect={"tempo": 0.5, "morte": 0.5}, sd=0.01)
    m = mv(fam(path, "leak.concepts", n_perm=2000, min_agents=3), "leak.excess.tempo")
    assert m.meta["n_labelings"] == 20
    assert m.p >= 1 / 21 and m.p < 0.12             # con 3+3 agenti il minimo p e' ~1/20: non si puo' dire di piu'


def test_leak_without_layer_field_and_determinism(tmp_path):
    p = tmp_path / "nl"
    rng = np.random.default_rng(0)
    with RunWriter(p, {}) as w:
        t = 0
        for ctrl in (False, True):
            for a in range(10):
                w.emit("concept_alignment", t=t, gen=a % 2, agent=a + (50 if ctrl else 0), concept="c",
                       score=float(rng.normal() + (0.0 if ctrl else 1.0)), control=ctrl)
                t += 1
    res = fam(p, "leak.concepts", n_perm=300)
    assert mv(res, "leak.excess.c").value > 0.3 and mv(res, "leak.excess.c").p < 0.05
    path = write_concepts(tmp_path / "d", seed=2, effect={"tempo": 0.1})
    a = [m.to_dict() for m in fam(path, "leak.concepts", seed=3, n_perm=200)]
    b = [m.to_dict() for m in fam(path, "leak.concepts", seed=3, n_perm=200)]
    assert a == b
    json.dumps(a, allow_nan=False)


# ----------------------------------------------------------------------------------------
# tutte insieme
# ----------------------------------------------------------------------------------------
def test_run_metrics_end_to_end_all_mind_families(tmp_path):
    path = tmp_path / "all"
    r = np.random.default_rng(0)
    with RunWriter(path, {"seed": 0}) as w:
        for i in range(60):
            w.emit("law_opportunity", t=i, gen=i % 3, law="a", agent=1, exploited=bool(r.random() < 0.6), p_chance=0.2)
        for i in range(30):
            a = float(r.normal())
            w.emit("self_prediction", t=i, gen=i % 3, agent=1, target="e", horizon=1 + i % 3, predicted=a, actual=a + 0.1,
                   baseline=0.0)
        for a in range(8):
            for ctrl in (False, True):
                w.emit("concept_alignment", t=a, gen=0, agent=a + (50 if ctrl else 0), concept="c",
                       score=float(r.normal()), control=ctrl)
        for i in range(40):
            ref = w.add_array("act", r.normal(size=(1, 5)))
            w.emit("activation_snapshot", t=i, gen=i % 2, agent=i % 10, kind="mind", vec=ref, labels={"k": int(i % 2)})
            w.emit("activation_snapshot", t=i, gen=i % 2, agent=i % 10, kind="emanation", vec=ref, labels={"k": int(i % 2)})
    out = run_metrics(RunReader(path), families=["disc.laws", "disc.probe", "self.model", "priv.emanation", "leak.concepts"],
                      params={"disc.probe": {"n_perm": 20, "n_control": 2}, "priv.emanation": {"gen_n_perm": 5}}, seed=1)
    assert out and all(m.status in ("ok", "degenerate", "skipped") for m in out.values()), \
        {k: (m.status, m.note) for k, m in out.items() if m.status == "error"}
    json.dumps({k: m.to_dict() for k, m in out.items()}, allow_nan=False)
