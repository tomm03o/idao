import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from emergence import analysis, cli
from emergence.config import ConfigError, Experiment, deep_merge, derive_seeds, validate_config
from emergence.ethics import StopMonitor, StopRun
from emergence.runlog import RunReader, RunWriter
from emergence.runner import compute_metrics, run_experiment
from emergence.validate import validate_run

SMALL = {"n_agents": 8, "generations": 3, "ticks_per_gen": 200}


def cfg(**over):
    base = {
        "experiment": "t1",
        "world": {"adapter": "emergence.synth:run", "params": dict(SMALL)},
        "seeds": {"base": 7, "n": 3},
        "conditions": {"core": {"params": {"lang_strength": 1.0, "listen_dependence": 1.0}},
                       "flat": {}},
        "control": "core",
        "metrics": {"families": ["viab", "lang.channel"]},
    }
    base.update(over)
    return base


# ------------------------------------------------------------------ config
def test_seeds_are_stable_prefix_and_disjoint_offset():
    a, b = derive_seeds(5, 4), derive_seeds(5, 8)
    assert a == b[:4] and len(set(b)) == 8
    off = derive_seeds(5, 4, offset=8)
    assert not set(off) & set(b)


def test_deep_merge_does_not_mutate():
    base = {"a": {"x": 1, "y": 2}, "b": 1}
    out = deep_merge(base, {"a": {"y": 3}})
    assert out == {"a": {"x": 1, "y": 3}, "b": 1} and base["a"]["y"] == 2


def test_config_validation_catches_mistakes():
    assert validate_config(cfg()) == []
    assert any("sconosciuta" in e for e in validate_config(cfg(bogus=1)))
    bad = cfg()
    bad["world"] = {"adapter": "a:b", "command": ["x"]}
    assert any("esattamente uno" in e for e in validate_config(bad))
    # `null:` come chiave YAML diventa None: va intercettato
    y = yaml.safe_load("conditions:\n  null: {}\n")
    c = cfg(conditions=y["conditions"])
    assert any("non stringa" in e for e in validate_config(c))
    assert any("stop.zzz" in e for e in validate_config(cfg(stop={"zzz": 1})))
    with pytest.raises(ConfigError):
        Experiment(cfg(control="nope"))


def test_plan_pairs_seeds_across_conditions_and_hashes_params(tmp_path):
    exp = Experiment(cfg(), root=tmp_path)
    plan = exp.plan()
    assert len(plan) == 6
    by = {(r.condition, r.seed_index): r for r in plan}
    for i in range(3):
        assert by[("core", i)].seed == by[("flat", i)].seed
    assert by[("core", 0)].config_hash != by[("flat", 0)].config_hash
    assert by[("core", 0)].spec["n_agents"] == 8 and by[("core", 0)].spec["lang_strength"] == 1.0
    assert by[("core", 0)].run_dir == tmp_path / "t1" / "core" / "seed_000"


# ------------------------------------------------------------------ ethics
def ev(typ, t, **kw):
    return {"type": typ, "t": t, "gen": 0, **kw}


def state(t, a, pain):
    return ev("state", t, agent=a, energy=1.0, integrity=1.0, pain=pain, pleasure=0.0, reward=0.0)


def test_stop_pain_max_and_cumulative():
    m = StopMonitor({"pain_max": 2.0})
    m.observe(state(1, 0, 1.9))
    with pytest.raises(StopRun) as e:
        m.observe(state(2, 0, 2.1))
    assert e.value.reason == "pain_max"
    m = StopMonitor({"pain_cum_per_agent_max": 10.0})
    with pytest.raises(StopRun) as e:
        for t in range(0, 100, 10):
            m.observe(state(t, 3, 1.0))
    assert e.value.reason == "pain_cum_per_agent_max"


def test_stop_pain_time_above_needs_min_agent_ticks():
    m = StopMonitor({"pain_time_above": {"threshold": 1.0, "max_fraction": 0.5, "window_ticks": 1000,
                                         "min_agent_ticks": 100}})
    for t in range(0, 50, 10):          # poco campione: non scatta
        m.observe(state(t, 0, 5.0))
    with pytest.raises(StopRun):
        for t in range(50, 400, 10):
            m.observe(state(t, 0, 5.0))
    ok = StopMonitor({"pain_time_above": {"threshold": 1.0, "max_fraction": 0.5, "min_agent_ticks": 50}})
    for t in range(0, 1000, 10):        # 20% del tempo sopra soglia: non scatta
        ok.observe(state(t, 0, 5.0 if t % 50 == 0 else 0.1))


def test_stop_extinction_population_and_budgets():
    m = StopMonitor({})
    m.observe(ev("birth", 0, agent=1, parents=[]))
    m.observe(ev("birth", 0, agent=2, parents=[]))
    m.observe(ev("death", 5, agent=1, cause="age", age_ticks=5))
    with pytest.raises(StopRun) as e:
        m.observe(ev("death", 6, agent=2, cause="age", age_ticks=6))
    assert e.value.reason == "extinction"
    # popolazione che non e' mai nata non e' estinzione
    StopMonitor({}).observe(ev("census", 0, n_alive=5))
    with pytest.raises(StopRun):
        StopMonitor({}).observe(ev("census", 10, n_alive=0))
    mp = StopMonitor({"min_population": 3, "grace_ticks": 100})
    mp.observe(ev("census", 10, n_alive=2))   # in grazia
    with pytest.raises(StopRun) as e:
        mp.observe(ev("census", 200, n_alive=2))
    assert e.value.reason == "min_population"
    with pytest.raises(StopRun):
        StopMonitor({"max_ticks": 50}).observe(ev("census", 60, n_alive=1))
    me = StopMonitor({"max_events": 2})
    me.observe(ev("census", 0, n_alive=1))
    me.observe(ev("census", 1, n_alive=1))
    with pytest.raises(StopRun):
        me.observe(ev("census", 2, n_alive=1))


# ------------------------------------------------------------------ runner
def test_run_resume_and_hash_invalidation(tmp_path):
    exp = Experiment(cfg(), root=tmp_path)
    r1 = run_experiment(exp, progress=None)
    assert {r["status"] for r in r1} == {"complete"}
    r2 = run_experiment(exp, progress=None)
    assert {r["status"] for r in r2} == {"skipped_done"}
    c2 = cfg()
    c2["conditions"]["flat"] = {"params": {"cooperation": 0.5}}
    r3 = run_experiment(Experiment(c2, root=tmp_path), progress=None)
    st = {(r["condition"]): r["status"] for r in r3}
    assert st["core"] == "skipped_done" and st["flat"] == "complete"
    m = json.loads((tmp_path / "t1" / "core" / "seed_000" / "manifest.json").read_text())
    assert m["status"] == "complete" and m["condition"] == "core" and m["validation"]["n_errors"] == 0
    assert m["env"]["numpy"] and "spec" in m


def test_stop_criteria_stop_the_run_and_log_reason(tmp_path):
    c = cfg(stop={"pain_max": 0.0001})
    exp = Experiment(c, root=tmp_path)
    res = run_experiment(exp, progress=None)
    assert {r["status"] for r in res} == {"stopped"}
    run = RunReader(tmp_path / "t1" / "core" / "seed_000")
    assert run.status == "stopped"
    stop = run.events("run_stop")
    assert stop and stop[0]["reason"] == "pain_max"
    assert run.manifest["stop"]["reason"] == "pain_max"
    assert validate_run(run.dir).ok


def test_failing_adapter_is_reported_not_raised(tmp_path):
    c = cfg()
    c["world"]["params"]["bogus_param"] = 1
    res = run_experiment(Experiment(c, root=tmp_path), progress=None)
    assert {r["status"] for r in res} == {"failed"}
    assert "bogus_param" in res[0]["error"]
    assert RunReader(tmp_path / "t1" / "core" / "seed_000").status == "failed"


def test_invalid_log_is_flagged(tmp_path):
    # adapter che scrive un log incoerente: id duplicati
    c = cfg()
    c["world"]["adapter"] = "tests.helpers:bad_run"
    res = run_experiment(Experiment(c, root=tmp_path), progress=None)
    assert {r["status"] for r in res} == {"invalid"}


def test_command_adapter_and_stop_violation(tmp_path):
    script = (
        "import sys; from emergence.runlog import RunWriter; "
        "w = RunWriter(sys.argv[1], {'seed': int(sys.argv[2]), 'action_vocab': ['a','b']}); "
        "w.emit('birth', 0, 0, agent=1, parents=[]); "
        "[w.emit('state', t, 0, agent=1, energy=1.0, integrity=1.0, pain=9.0, pleasure=0.0, reward=0.0) for t in range(1, 30)]; "
        "w.close()"
    )
    c = cfg(stop={"pain_max": 5.0})
    c["world"] = {"command": [sys.executable, "-c", script, "{run_dir}", "{seed}"], "params": {}}
    c["conditions"] = {"core": {}}
    exp = Experiment(c, root=tmp_path)
    res = run_experiment(exp, progress=None)
    assert {r["status"] for r in res} == {"complete"}
    m = json.loads((tmp_path / "t1" / "core" / "seed_000" / "manifest.json").read_text())
    assert m["stop_violation"]["reason"] == "pain_max"      # il processo esterno l'ha ignorato: resta in manifest
    assert m["seed"] == exp.seeds()[0] and m["config_hash"]


def test_command_adapter_nonzero_exit_fails(tmp_path):
    c = cfg()
    c["world"] = {"command": [sys.executable, "-c", "import sys; sys.exit(3)"], "params": {}}
    c["conditions"] = {"core": {}}
    res = run_experiment(Experiment(c, root=tmp_path), progress=None)
    assert {r["status"] for r in res} == {"failed"} and "exit code 3" in res[0]["error"]


def test_parallel_matches_serial(tmp_path):
    a = Experiment(cfg(), root=tmp_path / "a")
    b = Experiment(cfg(), root=tmp_path / "b")
    run_experiment(a, workers=1, progress=None)
    run_experiment(b, workers=2, progress=None)
    for cond in ("core", "flat"):
        ra = RunReader(tmp_path / "a" / "t1" / cond / "seed_001")
        rb = RunReader(tmp_path / "b" / "t1" / cond / "seed_001")
        assert ra.manifest["event_counts"] == rb.manifest["event_counts"]
        assert [e["t"] for e in ra.events("utterance")] == [e["t"] for e in rb.events("utterance")]


# ------------------------------------------------------------------ validate
def test_validate_detects_incoherence(tmp_path):
    d = tmp_path / "r"
    with RunWriter(d, {"seed": 1}) as w:
        w.emit("birth", 0, 0, agent=1, parents=[])
        ref = w.add_array("frames", np.zeros((2, 32)))
        w.emit("utterance", 1, 0, id=5, speaker=1, listeners=[], frames=ref, cost=0.1)
        w.emit("utterance", 2, 0, id=5, speaker=1, listeners=[], frames={"arr": "frames", "row": 1, "n": 5}, cost=0.1)
        w.emit("action", 3, 0, agent=99, task="forage", dur=1)
        w.emit("item", 4, 0, id=1, kind="artifact", creator=1, parents=[77])
        w.emit("action", 2, 0, agent=1, task="forage", dur=1)     # t decrescente
    rep = validate_run(d)
    text = " | ".join(rep.errors + rep.warnings)
    assert "utterance.id duplicato" in text
    assert "oltre le 2 righe" in text
    assert "non ancora nati" in text
    assert "genitori di item inesistenti" in text
    assert "t decrescente" in text
    assert not rep.ok


# ------------------------------------------------------------------ analysis
def mk_table(core, abl, p_core=None, z_core=None, n=None):
    n = n or len(core)
    t = analysis.ResultTable("x", n, ["core", "abl"])
    t.values = {"core": {"m": np.array(core, float)}, "abl": {"m": np.array(abl, float)}}
    t.p = {"core": {"m": np.array(p_core if p_core is not None else [np.nan] * n, float)}, "abl": {}}
    t.z = {"core": {"m": np.array(z_core if z_core is not None else [np.nan] * n, float)}, "abl": {}}
    t.excess = {"core": {}, "abl": {}}
    return t


def test_claim_verdict_logic():
    rng = np.random.default_rng(0)
    n = 24
    core = 1.0 + rng.normal(0, 0.1, n)
    abl = rng.normal(0, 0.1, n)
    good = mk_table(core, abl, p_core=[0.001] * n, z_core=[5.0] * n)
    claim = {"name": "c", "metric": "m", "condition": "core", "ablations": ["abl"]}
    assert analysis.evaluate_claim(good, claim).verdict == "confirmed"
    # stesso effetto ma pochi seed => solo suggestivo
    small = mk_table(core[:8], abl[:8], p_core=[0.001] * 8, z_core=[5.0] * 8)
    assert analysis.evaluate_claim(small, claim).verdict == "suggestive"
    assert analysis.evaluate_claim(mk_table(core[:3], abl[:3]), claim).verdict == "underpowered"
    # ablazione che NON rimuove l'effetto => non confermato
    same = mk_table(core, core + rng.normal(0, 0.05, n), p_core=[0.001] * n, z_core=[5.0] * n)
    assert analysis.evaluate_claim(same, claim).verdict == "suggestive"
    # null non battuto e ablazione senza differenza => nessuna evidenza
    flat = mk_table(rng.normal(0, 1, n), rng.normal(0, 1, n), p_core=rng.uniform(0.3, 1, n), z_core=[0.1] * n)
    assert analysis.evaluate_claim(flat, claim).verdict == "no_evidence"
    # segno sbagliato: effetto significativo ma nella direzione opposta
    wrong = mk_table(core, abl, p_core=[0.001] * n, z_core=[-5.0] * n)
    v = analysis.evaluate_claim(wrong, claim)
    assert v.null_support == 0.0 and v.verdict == "suggestive"      # resta solo l'ablazione
    # senza ablazioni non si conferma mai
    assert analysis.evaluate_claim(good, {"name": "c", "metric": "m", "condition": "core"}).verdict == "suggestive"
    with pytest.raises(ValueError):
        analysis.evaluate_claim(good, {"metric": "m", "typo": 1})


def test_gates():
    n = 12
    t = mk_table([1.0] * n, [0.0] * n)
    g = analysis.evaluate_gates(t, [
        {"name": "a", "metric": "m", "condition": "core", "op": ">=", "value": 0.5, "fraction_of_seeds": 0.9},
        {"name": "b", "metric": "m", "condition": "core", "op": "<", "value": 0.5},
        {"name": "c", "metric": "m", "condition": "core", "vs": "abl", "min_effect_g": 0.5, "required": False},
        {"name": "d", "metric": "missing", "condition": "core", "op": ">", "value": 0},
    ], "core")
    assert [x.passed for x in g] == [True, False, True, False]   # c: separazione perfetta (g=inf) passa
    assert not analysis.phase_passed(g)
    assert analysis.phase_passed(g[:1])
    with pytest.raises(ValueError):
        analysis.evaluate_gates(t, [{"name": "x", "metric": "m", "oops": 1}], "core")


# ------------------------------------------------------------------ end to end
def test_end_to_end_report_and_verdicts(tmp_path):
    c = cfg()
    c["seeds"]["n"] = 8     # con n<8 il Wilcoxon appaiato non puo' scendere sotto p=0.03: Holm su 2 ablazioni non passa mai
    c["conditions"] = {
        "core": {"params": {"lang_strength": 1.0, "listen_dependence": 1.0, "specialization": 1.0}},
        "no_comm": {"params": {"specialization": 1.0}},
        "no_effects": {},
    }
    c["metrics"] = {"families": ["viab", "lang.channel", "dol.index"]}
    c["claims"] = [
        {"name": "canale", "metric": "lang.cic", "condition": "core", "ablations": ["no_comm", "no_effects"], "min_seeds": 8},
        {"name": "dol_in_no_comm_e_vero", "metric": "dol.gorelick_excess", "condition": "no_comm", "ablations": ["no_effects"],
         "min_seeds": 8},
        {"name": "canale_nel_mondo_vuoto", "metric": "lang.cic", "condition": "no_effects", "ablations": ["core"], "min_seeds": 8},
    ]
    c["exit_criteria"] = [{"name": "vitale", "metric": "viab.extinct", "condition": "core", "op": "==", "value": 0}]
    exp = Experiment(c, root=tmp_path)
    run_experiment(exp, progress=None)
    out = compute_metrics(exp, progress=None)
    assert all(o["status"] == "computed" and not o.get("n_error") for o in out)
    again = compute_metrics(exp, progress=None)
    assert {o["status"] for o in again} == {"cached"}
    from emergence.report import write_report
    p = write_report(exp, plots=False)
    text = p.read_text()
    assert "## Criteri di uscita della fase: SUPERATI" in text
    a = json.loads((p.parent / "analysis.json").read_text())
    verdicts = {v["name"]: v["verdict"] for v in a["claims"]}
    assert verdicts["canale"] == "confirmed"
    assert verdicts["dol_in_no_comm_e_vero"] == "confirmed"
    assert verdicts["canale_nel_mondo_vuoto"] != "confirmed"        # il null non deve mai essere "confermato"
    assert "Stato dei run" in text and "no_comm" in text


def test_calibrate_smoke():
    from emergence.calibrate import calibrate, to_markdown
    tab = calibrate(n_seeds=3, families=["dol.index"], workers=1, base_seed=11)
    assert tab["dol.gorelick_excess"]["tpr"] == 1.0
    assert tab["dol.gorelick_excess"]["fp"] == 0.0
    assert "dol.gorelick_excess" in to_markdown(tab, 3)


def test_cli_basics(tmp_path, capsys):
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump(cfg()))
    assert cli.main(["plan", str(f), "--root", str(tmp_path / "r")]) == 0
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) == 6
    assert cli.main(["power", "--effect", "0.8"]) == 0
    assert '"seeds_per_condition"' in capsys.readouterr().out
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg(bogus=1)))
    assert cli.main(["plan", str(bad)]) == 2
    assert cli.main(["schema", "--out", str(tmp_path / "s.md")]) == 0 and "listen_trial" in (tmp_path / "s.md").read_text()


def test_shipped_configs_validate_and_plan(tmp_path):
    root = Path(__file__).resolve().parent.parent / "configs"
    files = sorted(root.glob("*.yaml"))
    assert len(files) >= 3
    for f in files:
        exp = Experiment.from_file(f, root=tmp_path)
        plan = exp.plan()
        assert len(plan) == len(exp.conditions) * exp.cfg["seeds"]["n"]
        # i claim e i gate nominano solo condizioni esistenti
        names = set(exp.conditions)
        for c in exp.cfg.get("claims") or []:
            assert c.get("condition", exp.control) in names
            for a in c.get("ablations") or []:
                assert (a if isinstance(a, str) else a["condition"]) in names
        for g in exp.cfg.get("exit_criteria") or []:
            assert g.get("condition", exp.control) in names and g.get("vs", exp.control) in names


def test_budget_model_properties(capsys):
    from emergence.budget import BudgetParams, run_hours
    base = run_hours(BudgetParams())
    # raggruppare i sonni in meno eventi cambia solo l'overhead, non il costo dei token
    often = run_hours(BudgetParams(sleep_every_days=1))
    rare = run_hours(BudgetParams(sleep_every_days=30))
    assert often["sleep_h"] > base["sleep_h"] > rare["sleep_h"]
    assert often["sleep_tokens"] == rare["sleep_tokens"]
    assert run_hours(BudgetParams(sleeping=False))["sleep_h"] == 0.0
    assert run_hours(BudgetParams(calls_per_s=200))["inference_h"] == pytest.approx(base["inference_h"] / 2)
    assert cli.main(["budget", "--seeds", "2"]) == 0
    assert "program_hours_by_arm" in capsys.readouterr().out
