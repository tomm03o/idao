import numpy as np
import pytest

from emergence import info, stats
from emergence.runlog import RunReader, RunWriter, SchemaError
from emergence.schema import describe_schema_markdown, validate_event


def test_schema_validation_accepts_and_rejects():
    ok = {"type": "death", "t": 3, "gen": 0, "agent": 1, "cause": "age", "age_ticks": 10}
    assert validate_event(ok) == []
    bad = dict(ok, cause="boredom")
    assert any("cause" in e for e in validate_event(bad))
    assert any("sconosciuto" in e for e in validate_event({"type": "x", "t": 0, "gen": 0}))
    assert any("non previsto" in e for e in validate_event(dict(ok, extra=1)))
    assert any("mancante" in e for e in validate_event({"type": "death", "t": 0, "gen": 0}))
    # bool non e' int
    assert validate_event(dict(ok, agent=True))
    lt = {"type": "listen_trial", "t": 0, "gen": 0, "context": 1, "listener": 2, "utterance": 3,
          "condition": "factual", "p_action": [0.5, 0.5]}
    assert validate_event(lt) == []
    assert validate_event(dict(lt, p_action=[0.9, 0.9]))


def test_describe_schema_lists_every_type():
    md = describe_schema_markdown()
    for name in ("utterance", "item", "listen_trial", "run_stop"):
        assert f"`{name}`" in md


def test_writer_reader_roundtrip_with_shards(tmp_path):
    d = tmp_path / "run"
    rng = np.random.default_rng(0)
    refs = []
    with RunWriter(d, {"seed": 1}, events_per_shard=7, rows_per_shard=10) as w:
        for i in range(30):
            frames = rng.normal(size=(1 + i % 4, 32))
            ref = w.add_array("frames", frames)
            refs.append((ref, frames.astype(np.float32)))
            w.emit("utterance", t=i, gen=i // 10, id=i, speaker=0, listeners=[1],
                   frames=ref, cost=0.1, referent={"k": i % 3})
    r = RunReader(d)
    assert r.status == "complete" and r.is_final
    assert r.count("utterance") == 30
    assert r.manifest["n_events"] == 30
    assert r.generations() == [0, 1, 2]
    for ref, fr in refs:  # include letture a cavallo di shard
        np.testing.assert_allclose(r.array(ref), fr)
    assert len(list((d / "events").glob("*.gz"))) == 5
    assert set(r.by_gen("utterance")) == {0, 1, 2}


def test_writer_strict_and_overwrite(tmp_path):
    d = tmp_path / "r"
    w = RunWriter(d)
    with pytest.raises(SchemaError):
        w.emit("death", t=0, gen=0, agent=1, cause="nope", age_ticks=1)
    w.close()
    with pytest.raises(FileExistsError):
        RunWriter(d)
    RunWriter(d, overwrite=True).close()


def test_writer_rejects_nonfinite_array(tmp_path):
    w = RunWriter(tmp_path / "r")
    with pytest.raises(ValueError):
        w.add_array("frames", np.array([[np.nan, 1.0]]))
    w.close()


def test_failed_run_status(tmp_path):
    d = tmp_path / "r"
    with pytest.raises(RuntimeError):
        with RunWriter(d):
            raise RuntimeError("boom")
    assert RunReader(d).status == "failed"


def test_mutual_info_known_values():
    x = np.array([0, 0, 1, 1])
    assert info.mutual_info(x, x) == pytest.approx(1.0)
    assert info.mutual_info(x, [0, 1, 0, 1]) == pytest.approx(0.0)
    assert info.entropy([0, 1, 2, 3]) == pytest.approx(2.0)
    assert info.nmi(x, x) == pytest.approx(1.0)


def test_perm_mi_corrects_bias():
    rng = np.random.default_rng(1)
    n = 300
    x = rng.integers(0, 40, n)   # molti cluster, pochi campioni: MI plug-in alta per puro caso
    y = rng.integers(0, 40, n)
    res = info.perm_mi(x, y, rng, n_perm=100)
    assert res["mi"] > 1.0                      # distorta verso l'alto
    assert abs(res["excess"]) < 0.3             # dopo correzione ~0
    assert res["p"] > 0.05
    y2 = x % 5
    res2 = info.perm_mi(x, y2, rng, n_perm=100)
    assert res2["p"] < 0.02 and res2["excess"] > 1.0


def test_mixture_mi():
    assert info.mutual_info_mixture(np.array([[1, 0], [0, 1]])) == pytest.approx(1.0)
    assert info.mutual_info_mixture(np.array([[.5, .5], [.5, .5]])) == pytest.approx(0.0)
    assert info.js_div(np.array([1, 0.0]), np.array([0, 1.0])) == pytest.approx(1.0)


def test_effect_sizes_and_corrections():
    a, b = [5, 6, 7, 8, 9], [1, 2, 3, 4, 5]
    assert stats.cliffs_delta(a, b) > 0.9
    assert stats.hedges_g(a, b) > 2
    assert stats.cliffs_delta(a, a) == 0
    p = np.array([0.001, 0.01, 0.04, 0.5])
    h = stats.holm(p)
    assert h[0] == pytest.approx(0.004) and np.all(np.diff(h) >= 0)
    q = stats.benjamini_hochberg(p)
    assert np.all(q >= p) and q[-1] == pytest.approx(0.5)
    assert np.isnan(stats.holm([np.nan])[0])


def test_bootstrap_ci_covers_mean():
    rng = np.random.default_rng(2)
    x = rng.normal(3.0, 1.0, 40)
    lo, hi = stats.bootstrap_ci(x, rng=rng)
    assert lo < x.mean() < hi and hi - lo < 1.5
    lo2, hi2 = stats.bootstrap_diff_ci(x, x - 1.0, rng=rng, paired=True)
    assert lo2 == pytest.approx(1.0) and hi2 == pytest.approx(1.0)


def test_mann_kendall_detects_trend():
    tau, p, slope = stats.mann_kendall(np.arange(10) + np.random.default_rng(0).normal(0, .1, 10))
    assert tau > 0.9 and p < 0.01 and slope == pytest.approx(1.0, abs=0.2)
    assert stats.mann_kendall([1, 1, 1, 1])[1] == 1.0


def test_power_helper():
    n = stats.n_seeds_for_power(1.0)
    assert 15 <= n <= 20
    assert stats.n_seeds_for_power(0.5) > n


def test_permutation_p_never_zero():
    assert stats.permutation_p(10.0, np.zeros(99)) == pytest.approx(0.01)
