"""Proprietà dello scorer v3: e-value, calibrazione per host, sessioni, controlli host-only."""
import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from stpu.metrics import auroc
from stpu.tokenizer import Tokenizer
from stpu.v3.corpus import build_corpus
from stpu.v3.scoring import (
    CalibRef, EventTable, acat, cusum_by_seq, host_controls, log_e_mix, proc_stats, session_ids, upper_tail_p,
)
from tests.test_corpus_v3 import synth_frame


def test_mixture_calibrator_is_an_e_value():
    umax = -np.log(1e-12)
    f = lambda u: np.exp(log_e_mix(np.array([np.exp(-u)]))[0] - u)
    val, _ = integrate.quad(f, 0, umax, limit=500)
    assert abs(val + 1.0 / umax - 1.0) < 2e-3


def test_conformal_pvalues_are_superuniform_and_acat_controls_size():
    rng = np.random.default_rng(0)
    fp = {a: [] for a in (0.01, 0.05)}
    for _ in range(300):
        cal, te = np.sort(rng.exponential(size=199)), rng.exponential(size=2000)
        p = upper_tail_p(te, cal)
        for a in fp:
            fp[a].append((p <= a).mean())
    for a, r in fp.items():
        assert np.mean(r) <= a + 0.003
    # ACAT di 4 p-value indipendenti: P(p_acat <= 0.01) ~ 0.01
    P = rng.uniform(size=(200000, 4))
    T = acat(P)
    thr = np.tan((0.5 - 0.01) * np.pi)
    assert (T > thr).mean() < 0.0125


def test_cusum_detects_burst_and_ignores_benign_drift():
    rng = np.random.default_rng(1)
    seq = np.repeat([0, 1], 500)
    p = rng.uniform(size=1000)
    p[500 + 200: 500 + 215] = 1e-5            # raffica di 15 eventi sorprendenti nella sequenza 1
    c = cusum_by_seq(log_e_mix(p), seq, 2)
    assert c[1] > c[0] + 5


def _events(rng, host_scale, n_seq=60, n_ev=80, host_key=0, etype_n=3):
    seq = np.repeat(np.arange(n_seq), n_ev)
    n = len(seq)
    x = rng.exponential(host_scale, size=n)
    return EventTable(seq=seq, host=np.full(n, host_key), etype=rng.integers(0, etype_n, size=n), x=x,
                      xf=x[:, None] * rng.uniform(0.5, 1.5, size=(n, 2)), s2=np.ones(n),
                      evil=np.zeros(n, np.int8), sus=np.zeros(n, np.int8))


def test_per_host_calibration_equalizes_fpr_across_hosts():
    """Pool unico: l'host 'rumoroso' (scala 3x) sfora l'FPR, quello quieto la sotto-usa. Per host: entrambi ~ alpha."""
    rng = np.random.default_rng(2)
    quiet_cal, noisy_cal = _events(rng, 1.0, n_seq=400, host_key=1), _events(rng, 3.0, n_seq=400, host_key=2)
    cat = lambda a, b: EventTable(*[np.concatenate([getattr(a, f), getattr(b, f)]) for f in
                                    ("seq", "host", "etype", "x", "xf", "s2", "evil", "sus")])
    b2 = _events(rng, 3.0, n_seq=400, host_key=2); b2.seq = b2.seq + 400
    cal = cat(quiet_cal, b2)
    pool_only = CalibRef(cal.x, cal.etype, None)
    per_host = CalibRef(cal.x, cal.etype, cal.host)
    res = {}
    for name, ev, h in (("quiet", _events(rng, 1.0, n_seq=300, host_key=1), 1), ("noisy", _events(rng, 3.0, n_seq=300, host_key=2), 2)):
        res[name] = ((pool_only.pvalues(ev.x, ev.etype) <= 0.01).mean(), (per_host.pvalues(ev.x, ev.etype, ev.host) <= 0.01).mean())
    assert res["noisy"][0] > 0.02 and res["quiet"][0] < 0.006          # il pool sbilancia gli host
    assert abs(res["noisy"][1] - 0.01) < 0.004 and abs(res["quiet"][1] - 0.01) < 0.004


def test_burnin_refines_unseen_host():
    rng = np.random.default_rng(3)
    cal = _events(rng, 1.0, n_seq=300, host_key=1)
    ref = CalibRef(cal.x, cal.etype, cal.host)
    burn = _events(rng, 3.0, n_seq=100, host_key=77)
    test = _events(rng, 3.0, n_seq=300, host_key=77)
    fp_pool = (ref.pvalues(test.x, test.etype, test.host) <= 0.01).mean()
    fp_burn = (ref.with_host_burnin(burn.x, burn.etype, burn.host).pvalues(test.x, test.etype, test.host) <= 0.01).mean()
    assert fp_pool > 0.03 and fp_burn < 0.016


def test_host_controls_flag_a_score_that_only_knows_the_host():
    rng = np.random.default_rng(4)
    host = np.repeat(np.arange(8), 200)
    attack_host = host < 3
    y = attack_host & (rng.uniform(size=len(host)) < 0.5)
    only_host = attack_host.astype(float) + rng.normal(0, 0.01, len(host))       # distingue host, non attacchi
    rep = host_controls(only_host, y, host)
    assert rep["auroc_global"] > 0.7 and abs(rep["auroc_within_host"] - 0.5) < 0.08
    real = y.astype(float) + rng.normal(0, 0.4, len(host))                       # distingue davvero
    rep2 = host_controls(real, y, host)
    assert rep2["auroc_within_host"] > 0.85 and rep2["auroc_host_only"] < rep2["auroc_global"] - 0.1
    assert rep2["auroc_within_host"] > rep["auroc_within_host"] + 0.3


def test_session_cut_at_servers():
    rows = []
    t = 10**12

    def ev(pid, ppid, comm, n=3):
        nonlocal t
        for _ in range(n):
            t += 1000
            rows.append({"source": "s", "host": "h", "ts_ns": t, "seq_key": None, "cgroup": "/", "pid": pid, "tid": pid,
                         "ppid": ppid, "uid": 0, "mnt_ns": 4026531840, "comm": comm, "exe_identity": None,
                         "event_name": "openat", "return_value": 0, "arg_path": "/etc/x", "arg_addr_family": None,
                         "arg_addr": None, "arg_port": None, "arg_flags": None, "arg_target_pid": None,
                         "arg_signal": None, "arg_argv0": None, "verdict": None, "taint": None, "label_sus": 0,
                         "label_evil": 0, "label_attack_family": None, "meta_json": None})

    ev(1, 0, "init", n=3)
    # server pid 2 con 10 figli (sessioni), ciascuno con un nipote
    for k in range(10):
        ev(10 + k, 2, "sshd")
        ev(100 + k, 10 + k, "bash")
    ev(2, 1, "sshd", n=3)
    df = pd.DataFrame(rows)
    from stpu.schema import COLUMNS
    df = df.astype({k: v for k, v in COLUMNS.items() if k in df.columns})
    c = build_corpus(df, Tokenizer().fit(df), "sgym", L=16)
    root = session_ids(c, K=8, daemon_frac=0.0)
    names = {n: i for i, n in enumerate(c.seq_names)}
    for k in range(10):
        assert root[names[f"h|{100 + k}"]] == names[f"h|{10 + k}"], "il nipote sta nella sessione del figlio"
    assert len({root[names[f"h|{10 + k}"]] for k in range(10)}) == 10, "figli del server = sessioni distinte"
