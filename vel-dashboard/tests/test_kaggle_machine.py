import json
import os
import sys

import pytest

from helpers import fake_kaggle
from veldash.config import Settings
from veldash.kaggle import KagglePoller, parse_status
from veldash.machine import MachineSampler

CSV = "ref,title,totalVotes,lastRunTime\nme/vel-tpu,vel-tpu,0,2026-12-12 10:00:00\nme/vel-t4,vel-t4,0,2026-12-12 09:00:00\nme/altro,altro,0,2026-01-01 00:00:00\n"


def settings(tmp_path, **kw):
    return Settings(roots=[tmp_path], kaggle_out=[tmp_path / "kaggle_out"], cache_dir=tmp_path / "cache", **kw)


def test_parse_status_variants():
    assert parse_status('me/vel-tpu has status "KernelWorkerStatus.RUNNING"') == ("running", None)
    assert parse_status('me/k has status "complete"') == ("complete", None)
    st, fail = parse_status('me/k has status "KernelWorkerStatus.ERROR"\nFailure message: "OOM in cell 4"')
    assert st == "error" and fail == "OOM in cell 4"


def test_poll_lists_only_vel_kernels_and_pulls_complete_once(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    fake_kaggle(bin_dir, CSV, {"me/vel-tpu": "complete", "me/vel-t4": "running"})
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    p = KagglePoller(settings(tmp_path))
    p.poll()
    snap = p.snapshot()
    by = {k["ref"]: k for k in snap["kernels"]}
    assert set(by) == {"me/vel-tpu", "me/vel-t4"}, "il filtro 'vel-' esclude gli altri kernel"
    assert by["me/vel-t4"]["status"] == "running" and by["me/vel-t4"]["running_since"]
    assert (tmp_path / "kaggle_out" / "tpu" / "vel_results" / "summary.json").exists(), "output del kernel concluso scaricato"
    calls = (bin_dir / "calls.log").read_text().splitlines()
    assert sum(1 for c in calls if c.startswith("kernels output")) == 1
    p.poll()  # stesso run: nessun secondo scarico
    calls = (bin_dir / "calls.log").read_text().splitlines()
    assert sum(1 for c in calls if c.startswith("kernels output")) == 1
    assert snap["outputs"] and snap["outputs"][0]["target"] == "vel_results"


def test_pull_off_never_downloads(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    fake_kaggle(bin_dir, CSV, {})
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    p = KagglePoller(settings(tmp_path, kaggle_pull="off"))
    p.poll()
    assert not any(c.startswith("kernels output") for c in (bin_dir / "calls.log").read_text().splitlines())


def test_cli_errors_never_leak_tokens(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    fake_kaggle(bin_dir, CSV, {}, fail="403 Forbidden: token KGAT_" + "q" * 24 + " rejected")
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    p = KagglePoller(settings(tmp_path))
    with pytest.raises(RuntimeError) as e:
        p.poll()
    msg = str(e.value)
    assert "KGAT_" not in msg and "403" in msg and "non raggiungibile" in msg


def test_missing_cli_is_reported_not_fatal(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    p = KagglePoller(settings(tmp_path))
    assert p.cli is None and p.snapshot()["cli"] is None


def test_gpu_lock_detects_dead_holder(tmp_path):
    pytest.importorskip("psutil")
    lock = tmp_path / "GPU_LOCK"
    lock.write_text(json.dumps({"pid": 2 ** 22 + 12345, "job": "x"}))
    m = MachineSampler(Settings(roots=[tmp_path], gpu_lock=[lock], cache_dir=tmp_path / "c"))
    info = m.gpu_lock()
    assert info["locks"][0]["holder_pid"] == 2 ** 22 + 12345 and info["locks"][0]["stale"] is True and info["held"] is False
    lock.write_text(str(os.getpid()))
    assert m.gpu_lock()["locks"][0]["stale"] is False and m.gpu_lock()["held"] is True


def test_nvidia_smi_parsing(tmp_path, monkeypatch):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!{sys.executable}\nimport sys\nif any('compute-apps' in a for a in sys.argv):\n    print('4242, 1500')\nelse:\n    print('0, NVIDIA GeForce RTX 4060 Laptop GPU, 87, 41, 6100, 8188, 71, 63.5, 80.0, 2100, [N/A]')\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    m = MachineSampler(Settings(roots=[tmp_path], cache_dir=tmp_path / "c"))
    g = m._gpus()
    assert g[0]["name"].startswith("NVIDIA GeForce RTX 4060") and g[0]["util"] == 87 and g[0]["mem_total_mb"] == 8188 and g[0]["fan"] is None
    assert m._gpu_apps() == {4242: 1500.0}


def test_absent_gpu_lock_reports_free_and_where_it_looked(tmp_path):
    lock = tmp_path / "GPU_LOCK"
    m = MachineSampler(Settings(roots=[tmp_path], gpu_lock=[lock], cache_dir=tmp_path / "c"))
    info = m.gpu_lock()
    assert info["locks"] == [] and info["held"] is False and info["explicit"] == [str(lock)]


def test_gpu_process_list_is_limited_to_jobs_unless_asked(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    me = os.getpid()
    for show_all, expected in ((False, False), (True, True)):
        m = MachineSampler(Settings(roots=[tmp_path], cache_dir=tmp_path / "c", all_gpu_procs=show_all, proc_patterns=[]))
        m.patterns = ["nessun-job-con-questo-testo"]  # il processo di test non e' un job
        monkeypatch.setattr(m, "_gpu_apps", lambda: {me: 123.0})
        assert (me in [p["pid"] for p in m._processes()]) is expected
    m = MachineSampler(Settings(roots=[tmp_path], cache_dir=tmp_path / "c"))
    m.patterns = ["pytest"]  # un job riconosciuto dal testo della riga di comando compare sempre
    monkeypatch.setattr(m, "_gpu_apps", lambda: {})
    assert me in [p["pid"] for p in m._processes()]
