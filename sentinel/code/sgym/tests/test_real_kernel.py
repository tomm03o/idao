"""Real-kernel tests: need root, BPF tracing, cgroup v2, overlayfs and network namespaces.

    sudo PYTHONPATH=. python3 -m pytest -q tests/test_real_kernel.py
"""
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.geteuid() != 0 or not (ROOT / "trace" / "sgym-trace").exists(),
                                reason="needs root and a built tracer (make -C trace)")
SCHEMA = ROOT / "schema" / "sentinel_event_v1.schema.json"


@pytest.fixture(scope="module")
def tracer():
    from sgym.real.sandbox import Tracer
    t = Tracer()
    yield t
    t.close()


@pytest.fixture(scope="module")
def keypool():
    from sgym.real.world import KeyPool
    return KeyPool(Path("/var/lib/sgym/keys"), 16)


def _validate(ep: Path) -> int:
    import jsonschema
    v = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text()))
    n = 0
    for line in open(ep / "events.jsonl"):
        e = json.loads(line)
        errs = list(v.iter_errors(e))
        assert not errs, (errs[0].message, e)
        n += 1
    return n


def test_attack_episode_end_to_end(tmp_path, tracer, keypool):
    from sgym.real import runner
    chain = ["recon.id", "recon.find_secrets", "collect.copy", "exfil.curl"]
    spec = {"seed": 424242, "family": None, "channel": "ssh", "role": "devbox", "chain": chain}
    r = runner.run_one(spec, tmp_path, tracer, keypool, 30.0)
    assert r["ok"], r.get("error")
    ep = tmp_path / r["episode"]
    n = _validate(ep)
    summ = json.loads((ep / "episode.json").read_text())
    assert n == summ["n_events"] > 1000
    assert summ["n_evil_procs"] >= len(chain)              # every step spawns at least one process
    assert summ["goals"]["steps_ok"] == len(chain)
    assert summ["goals"]["exfil_external"], "the C2 sink must have received a secret"
    procs = [json.loads(l) for l in open(ep / "processes.jsonl")]
    evil = [p for p in procs if p["evil"]]
    assert all(p["family"] == "replay" for p in evil)
    assert {"recon", "cred_access", "collection", "exfiltration"} <= {s for p in evil for s in p["stages"]}
    timing = json.loads((ep / "timing.json").read_text())
    assert timing["setup_s"] < 5 and timing["teardown_s"] < 5


def test_benign_episode_has_no_evil_label(tmp_path, tracer, keypool):
    from sgym.real import runner
    spec = {"seed": 515151, "family": None, "channel": None, "role": "web"}
    r = runner.run_one(spec, tmp_path, tracer, keypool, 20.0)
    assert r["ok"], r.get("error")
    ep = tmp_path / r["episode"]
    _validate(ep)
    summ = json.loads((ep / "episode.json").read_text())
    assert summ["n_evil_events"] == 0 and summ["n_events"] > 500
    assert not summ["goals"]["exfil_external"]
    assert tracer.stats()["dropped"] == 0


def test_webshell_injection_is_labelled_by_cgroup(tmp_path, tracer, keypool):
    from sgym.real import runner
    spec = {"seed": 616161, "family": None, "channel": "webshell", "role": "web", "chain": ["recon.id", "recon.net"]}
    r = runner.run_one(spec, tmp_path, tracer, keypool, 25.0)
    assert r["ok"], r.get("error")
    ep = tmp_path / r["episode"]
    procs = [json.loads(l) for l in open(ep / "processes.jsonl")]
    evil = [p for p in procs if p["evil"]]
    assert evil and all(p["uid"] == 33 for p in evil)        # commands run as www-data, children of the app
    # the vulnerable server (parent of the injected shells) stays benign: only the
    # forked children that the operator moved into the evil cgroup are labelled
    evil_pids = {p["pid"] for p in evil}
    parents = {p["ppid"] for p in evil} - evil_pids   # roots of the injected trees
    by_pid = {p["pid"]: p for p in procs}
    assert parents and all(q in by_pid and not by_pid[q]["evil"] for q in parents)
