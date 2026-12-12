import json
import time

from helpers import small_world, write_run
from veldash.config import Settings
from veldash.runs import Registry, RunHandle


def make_exp(root, conds=("core", "ctl"), seeds=3):
    for c in conds:
        for i in range(seeds):
            d = root / "exp1" / c / f"seed_{i:03d}"
            write_run(d, small_world(ticks=200), manifest={"experiment": "exp1", "condition": c, "seed_index": i, "seed": 100 + i,
                                                          "spec": {"seed": 100 + i, "params": {"generations": 1, "ticks_per_gen": 200}}})
            metrics = {"seed": 100 + i, "condition": c, "seed_index": i, "metrics": {
                "lang.cic": {"name": "lang.cic", "value": 0.5 + 0.1 * i + (0.3 if c == "core" else 0), "n": 10, "null_mean": 0.2, "null_sd": 0.05,
                             "z": 3.0, "p": 0.01, "status": "ok", "note": ""},
                "lang.bad": {"name": "lang.bad", "value": None, "status": "skipped", "note": "dati mancanti"}}}
            (d / "metrics.json").write_text(json.dumps(metrics))
    (root / "exp1" / "analysis.json").write_text(json.dumps({"claims": [{"name": "c", "metric": "lang.cic", "verdict": "confirmed", "n_seeds": 3}], "gates": [], "contrasts": []}))


def run_all(reg, s):
    for h in reg.runs():
        h.advance(30, s.cache_dir)


def test_scan_groups_experiments_and_progress(tmp_path):
    make_exp(tmp_path / "runs")
    s = Settings(roots=[tmp_path / "runs"], cache_dir=tmp_path / "cache", kaggle=False)
    reg = Registry(s)
    reg.scan()
    run_all(reg, s)
    groups = reg.experiments()
    assert len(groups) == 1
    g = next(iter(groups.values()))
    sm = reg.experiment_summary(g)
    assert sm["name"] == "exp1" and sm["n_runs"] == 6 and sm["n_done"] == 6
    assert sm["conditions"] == ["core", "ctl"] and sm["seeds"] == [0, 1, 2] and sm["has_analysis"]
    runs = [h.summary() for h in reg.runs()]
    assert all(r["progress"] == 1.0 and r["index_done"] for r in runs)


def test_metrics_table_keeps_seeds_and_chance_level(tmp_path):
    make_exp(tmp_path / "runs")
    s = Settings(roots=[tmp_path / "runs"], cache_dir=tmp_path / "cache", kaggle=False)
    reg = Registry(s)
    reg.scan()
    gid = next(iter(reg.experiments()))
    t = reg.metrics_table(gid)
    names = [m["name"] for m in t["metrics"]]
    assert names == ["lang.cic"], "le metriche skipped non diventano punti"
    core = t["metrics"][0]["conditions"]["core"]
    assert core["n"] == 3 and [p["seed_index"] for p in core["points"]] == [0, 1, 2]
    assert abs(core["null_mean"] - 0.2) < 1e-9 and core["frac_p05"] == 1.0
    assert abs(core["mean"] - 0.9) < 1e-9


def test_condition_series_common_grid(tmp_path):
    make_exp(tmp_path / "runs")
    s = Settings(roots=[tmp_path / "runs"], cache_dir=tmp_path / "cache", kaggle=False)
    reg = Registry(s)
    reg.scan()
    run_all(reg, s)
    gid = next(iter(reg.experiments()))
    d = reg.condition_series(gid, "pop.alive", points=20)
    assert set(d["conditions"]) == {"core", "ctl"} and d["pending_runs"] == 0
    assert d["conditions"]["core"]["seeds"] == 3 and len(d["t"]) == 20
    assert d["conditions"]["core"]["mean"][-1] == 6.0


def test_running_stale_and_final_cache(tmp_path):
    d = tmp_path / "r" / "run"
    write_run(d, small_world(ticks=100), status="running", truncate=0.5)
    h = RunHandle(d, "s0", stale_s=10_000)
    h.advance(10, tmp_path / "cache")
    assert h.effective_status() == "running" and h.summary()["indexed"] and not h.summary()["index_done"]
    h2 = RunHandle(d, "s0", stale_s=0.0)
    time.sleep(0.05)
    assert h2.effective_status() == "stale"
    # il run si conclude: stato finale + cache su disco
    write_run(d, small_world(ticks=100), status="complete")
    h.advance(10, tmp_path / "cache")
    assert h.summary()["index_done"] and (tmp_path / "cache" / "runs" / f"{h.id}.json").exists()
    # un nuovo handle riusa la cache senza rileggere gli eventi
    h3 = RunHandle(d, "s0", 900)
    assert h3.advance(10, tmp_path / "cache") == 0 and h3.final_snap is not None and h3.final_snap["n_events"] == h.final_snap["n_events"]


def test_manifest_without_status_infers_activity(tmp_path):
    d = tmp_path / "run"
    write_run(d, small_world(ticks=50), manifest={"status": None})
    m = json.loads((d / "manifest.json").read_text())
    m.pop("status")
    (d / "manifest.json").write_text(json.dumps(m))
    h = RunHandle(d, "s0", 900)
    assert h.effective_status() == "running"  # scritto da pochi secondi
    assert not h.is_final()
