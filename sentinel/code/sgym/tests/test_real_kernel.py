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


def test_server_background_and_dns_exfil(tmp_path, tracer, keypool):
    """Stock-server background that dominates false positives on real hosts (pam_motd at every ssh
    session, periodic apt, internet ssh guessing) runs and stays benign, and a DNS-tunnel exfil is
    reassembled from its datagrams and verified by content."""
    from sgym.real import runner
    from sgym.real.scenarios import ssh_noise_plan
    from sgym.real.world import generate
    seed = next(s for s in range(770000, 771000)
                if (w := generate(s, keypool)).ssh_pam and w.apt_period_min and
                any(b["kind"] == "password" for b in ssh_noise_plan({"seed": s, "users": [{"name": u.name} for u in w.users]}, 45)))
    spec = {"seed": seed, "family": None, "channel": "ssh", "role": generate(seed, keypool).role,
            "chain": ["recon.find_secrets", "collect.copy", "collect.archive", "exfil.dns"]}
    r = runner.run_one(spec, tmp_path, tracer, keypool, 45.0)
    assert r["ok"], r.get("error")
    ep = tmp_path / r["episode"]
    _validate(ep)
    execs = {}
    for line in open(ep / "events.jsonl"):
        e = json.loads(line)
        if e["event_name"] == "execve":
            execs.setdefault(e["args"].get("path"), set()).add(e["labels"]["evil"])
    assert 0 in execs.get("/usr/bin/run-parts", set()) or 0 in execs.get("/usr/sbin/run-parts", set())  # pam_motd
    assert execs.get("/usr/lib/apt/methods/http") == {0}                                                  # apt
    op = json.loads((ep / "operator.json").read_text())
    assert any(n["kind"] == "password" and n["tries"] > 0 for n in op["ssh_noise"])
    assert "Connection closed by" in (ep / "sandbox-var-log" / "auth.log").read_text()
    assert r["goals"]["exfil_external"], op["steps"]
