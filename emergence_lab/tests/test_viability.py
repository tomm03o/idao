import numpy as np
import pytest

import emergence.metrics  # noqa: F401  (registra le famiglie)
from emergence.metrics import METRICS, run_metrics
from emergence.metrics.base import DEGENERATE, OK
from emergence.runlog import RunReader, RunWriter


def _by_name(res):
    return res


def _birth_death_run(path, n0=20, ticks=2000, p_birth=0.01, p_death=0.01, seed=0,
                     census_every=100, lifespan_cap=None, collapse_at=None, gen_len=500):
    """Popolazione a nascite/morti casuali; census opzionale; collapse_at -> tutti muoiono."""
    rng = np.random.default_rng(seed)
    alive = {}
    nxt = 0
    with RunWriter(path, {"seed": seed}) as w:
        for _ in range(n0):
            w.emit("birth", t=0, gen=0, agent=nxt, parents=[])
            alive[nxt] = 0
            nxt += 1
        for t in range(1, ticks):
            gen = t // gen_len
            if collapse_at is not None and t >= collapse_at:
                for a in list(alive):
                    w.emit("death", t=t, gen=gen, agent=a, cause="starvation", age_ticks=t - alive[a])
                    del alive[a]
                if census_every:
                    w.emit("census", t=t, gen=gen, n_alive=0)
                break
            for a in list(alive):
                if rng.random() < p_death:
                    cause = rng.choice(["starvation", "age", "predator"], p=[0.5, 0.3, 0.2])
                    w.emit("death", t=t, gen=gen, agent=a, cause=str(cause), age_ticks=t - alive[a])
                    del alive[a]
            nb = rng.binomial(max(len(alive), 1), p_birth)
            for _ in range(nb):
                w.emit("birth", t=t, gen=gen, agent=nxt, parents=[0, 1])
                alive[nxt] = t
                nxt += 1
            if census_every and t % census_every == 0:
                w.emit("census", t=t, gen=gen, n_alive=len(alive))
    return RunReader(path)


def test_registered_and_healthy_run(tmp_path):
    assert "viab" in METRICS
    run = _birth_death_run(tmp_path / "r", n0=40, p_birth=0.01, p_death=0.01, seed=1)
    res = run_metrics(run, ["viab"], seed=0)
    assert res["viab.extinct"].value == 0.0
    assert res["viab.n_alive_min"].value >= 10
    assert 10 < res["viab.n_alive_mean"].value < 90
    assert res["viab.n_alive_mean"].series is not None
    assert res["viab.n_alive_final"].value == pytest.approx(
        run.events("census")[-1]["n_alive"])
    assert res["viab.last_tick"].value >= 1900
    assert res["viab.generations_reached"].value == 4
    assert res["viab.run_stopped"].value == 0.0
    shares = sum(res[f"viab.cause_share.{c}"].value for c in
                 ("starvation", "salt", "cold", "predator", "disease", "age", "violence", "other"))
    assert shares == pytest.approx(1.0)
    assert res["viab.cause_share.starvation"].value > res["viab.cause_share.predator"].value
    assert res["viab.cause_share.salt"].value == 0.0
    assert res["viab.births_per_death"].value == pytest.approx(1.0, abs=0.25)
    assert res["viab.stability"].value < 0.5
    for mv in res.values():
        assert mv.status in (OK, DEGENERATE)
        mv.to_dict()


def test_extinction_detected_with_census_and_without(tmp_path):
    run = _birth_death_run(tmp_path / "a", n0=15, ticks=1500, collapse_at=800, seed=2)
    res = run_metrics(run, ["viab"])
    assert res["viab.extinct"].value == 1.0
    assert res["viab.extinct"].meta["tick"] <= 800
    assert res["viab.n_alive_min"].value == 0.0
    assert res["viab.n_alive_final"].value == 0.0
    assert res["viab.stability"].status == DEGENERATE
    # senza census: ricostruzione da birth/death, stesso esito
    run2 = _birth_death_run(tmp_path / "b", n0=15, ticks=1500, collapse_at=800, seed=2,
                            census_every=0)
    res2 = run_metrics(run2, ["viab"])
    assert res2["viab.extinct"].value == 1.0
    assert res2["viab.extinct"].meta["source"] == "events"
    assert res2["viab.n_alive_final"].value == 0.0


def test_events_reconstruction_matches_census(tmp_path):
    run = _birth_death_run(tmp_path / "r", seed=3)
    r_cen = run_metrics(run, ["viab"], params={"viab": {"source": "census"}})
    r_ev = run_metrics(run, ["viab"], params={"viab": {"source": "events"}})
    last_census_t = run.events("census")[-1]["t"]
    # al tick del census la ricostruzione da eventi deve coincidere
    n_ev = 0
    for ty, d in (("birth", 1), ("death", -1)):
        n_ev += d * sum(1 for e in run.events(ty) if e["t"] <= last_census_t)
    assert n_ev == r_cen["viab.n_alive_final"].value
    assert r_ev["viab.n_alive_min"].value <= r_cen["viab.n_alive_min"].value


def test_lifespan_and_kaplan_meier_with_censoring(tmp_path):
    # 10 agenti nati a t=0: 6 muoiono a eta' 100, 4 sopravvivono fino a t=300 (run lungo 300)
    d = tmp_path / "r"
    with RunWriter(d) as w:
        for a in range(10):
            w.emit("birth", t=0, gen=0, agent=a, parents=[])
        for a in range(6):
            w.emit("death", t=100, gen=0, agent=a, cause="age", age_ticks=100)
        w.emit("census", t=300, gen=0, n_alive=4)
    res = run_metrics(RunReader(d), ["viab"])
    ml = res["viab.mean_lifespan"]
    assert ml.value == pytest.approx(100.0)
    assert ml.meta["n_censored"] == 4 and ml.meta["n_deaths"] == 6
    # KM: S(100) = 1 - 6/10 = 0.4 <= 0.5 -> mediana 100
    assert res["viab.lifespan_median_km"].value == pytest.approx(100.0)
    # rmst: 100 (S=1) + 200 (S=0.4)
    assert ml.meta["rmst"] == pytest.approx(100 + 0.4 * 200)

    # solo 3 morti su 10: la curva KM non scende sotto 0.5 -> mediana degenere
    d2 = tmp_path / "r2"
    with RunWriter(d2) as w:
        for a in range(10):
            w.emit("birth", t=0, gen=0, agent=a, parents=[])
        for a in range(3):
            w.emit("death", t=50, gen=0, agent=a, cause="cold", age_ticks=50)
        w.emit("census", t=300, gen=0, n_alive=7)
    res2 = run_metrics(RunReader(d2), ["viab"])
    assert res2["viab.lifespan_median_km"].status == DEGENERATE
    assert res2["viab.mean_lifespan"].value == pytest.approx(50.0)


def test_stability_constant_vs_boom_bust(tmp_path):
    d1 = tmp_path / "flat"
    d2 = tmp_path / "bust"
    with RunWriter(d1) as w:
        for t in range(0, 1000, 10):
            w.emit("census", t=t, gen=t // 250, n_alive=24)
    with RunWriter(d2) as w:
        for i, t in enumerate(range(0, 1000, 10)):
            w.emit("census", t=t, gen=t // 250, n_alive=60 if (i // 5) % 2 == 0 else 4)
    r1 = run_metrics(RunReader(d1), ["viab"])
    r2 = run_metrics(RunReader(d2), ["viab"])
    assert r1["viab.stability"].value == pytest.approx(0.0, abs=1e-9)
    assert r1["viab.stability"].meta["stable"] is True
    assert r2["viab.stability"].value > 0.5
    assert r2["viab.stability"].meta["stable"] is False


def test_run_stop_and_degenerate_cases(tmp_path):
    d = tmp_path / "r"
    with RunWriter(d) as w:
        w.emit("action", t=3, gen=1, agent=1, task="forage", dur=2)
        w.emit("run_stop", t=7, gen=1, reason="pain_ceiling", detail="p95>thr")
    res = run_metrics(RunReader(d), ["viab"])
    assert res["viab.run_stopped"].value == 1.0
    assert res["viab.run_stopped"].meta["reason"] == "pain_ceiling"
    assert res["viab.extinct"].status == DEGENERATE
    assert res["viab.n_alive_mean"].status == DEGENERATE
    assert res["viab.mean_lifespan"].status == DEGENERATE
    assert res["viab.births_per_death"].status == DEGENERATE
    assert res["viab.last_tick"].value == 7.0
    assert res["viab.generations_reached"].value == 2.0
    # nessun valore NaN
    for mv in res.values():
        dd = mv.to_dict()
        assert dd["value"] is None or np.isfinite(dd["value"])


def test_births_per_death_growth_and_census_fallback(tmp_path):
    run = _birth_death_run(tmp_path / "g", n0=20, p_birth=0.03, p_death=0.005, seed=5, ticks=120, gen_len=60)
    res = run_metrics(run, ["viab"])
    assert res["viab.births_per_death"].value > 1.5
    d = tmp_path / "c"
    with RunWriter(d) as w:
        w.emit("census", t=10, gen=0, n_alive=20, n_births=0, n_deaths=2)
        w.emit("census", t=20, gen=0, n_alive=18, n_births=1, n_deaths=3)
    r = run_metrics(RunReader(d), ["viab"])
    assert r["viab.births_per_death"].value == pytest.approx(1 / 5)
    assert r["viab.births_per_death"].meta["source"] == "census"


def test_determinism(tmp_path):
    run = _birth_death_run(tmp_path / "r", seed=7)
    a = {k: v.to_dict() for k, v in run_metrics(run, ["viab"], seed=1).items()}
    b = {k: v.to_dict() for k, v in run_metrics(run, ["viab"], seed=1).items()}
    assert a == b
