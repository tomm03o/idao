"""Test del corpus v3: equivalenza della codifica veloce, finestre con contesto, mix per host."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stpu.schema import COLUMNS
from stpu.tokenizer import BASE, FIELDS, NONE, Tokenizer
from stpu.v3.corpus import (
    Corpus, MixtureSampler, SOURCE_IDS, build_corpus, fast_encode_frame, independence_report, registry_from_sgym,
)


def synth_frame(n_hosts=4, procs=6, n=120, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    t = 10**12
    events = ["openat", "read", "write", "execve", "connect", "clone", "close", "kill", "bind"]
    comms = ["bash", "sshd", "python3", "cron", "apt", None]
    paths = ["/etc/passwd", "/usr/bin/ls", "/tmp/x1234567890abcdef", "/var/log/auth.log", None, "rel/dir/f"]
    for h in range(n_hosts):
        for p in range(procs):
            pid = 100 + p
            for _ in range(int(rng.integers(5, n))):
                t += int(rng.integers(1, 10**7))
                ev = events[int(rng.integers(len(events)))]
                rows.append({
                    "source": "synth", "host": f"h{h}", "ts_ns": t, "seq_key": None, "cgroup": "/", "pid": pid,
                    "tid": pid, "ppid": 100 if p else 1, "uid": [0, 5, 1000, 70000, None][int(rng.integers(5))],
                    "mnt_ns": [4026531840, 4026532000, None][int(rng.integers(3))],
                    "comm": comms[int(rng.integers(len(comms)))], "exe_identity": None, "event_name": ev,
                    "return_value": [0, -2, -13, 5, 4096, None, -999][int(rng.integers(7))],
                    "arg_path": paths[int(rng.integers(len(paths)))],
                    "arg_addr_family": [None, "AF_INET", "AF_UNIX", "AF_INET6", "AF_X"][int(rng.integers(5))],
                    "arg_addr": None, "arg_port": [None, 22, 443, 123, 8080, 60000, 1024, 3306][int(rng.integers(8))],
                    "arg_flags": [None, "O_RDONLY|O_CLOEXEC", "O_WRONLY", ""][int(rng.integers(4))],
                    "arg_target_pid": [None, pid, 100, 1, -1, 7777][int(rng.integers(6))],
                    "arg_signal": [None, 9, 15][int(rng.integers(3))], "arg_argv0": None, "verdict": None, "taint": None,
                    "label_sus": 0, "label_evil": int(h == 3 and p == 5), "label_attack_family": None, "meta_json": None,
                })
    df = pd.DataFrame(rows)
    return df.astype({k: v for k, v in COLUMNS.items() if k in df.columns})


def fit_tok(df):
    return Tokenizer().fit(df)


def test_fast_encode_equals_reference_on_synthetic():
    df = synth_frame()
    tok = fit_tok(df)
    ref = tok.encode_frame(df)
    fast = fast_encode_frame(tok, df)
    for i, f in enumerate(FIELDS):
        assert (ref[:, i] == fast[:, i]).all(), f"campo {f}: {(ref[:, i] != fast[:, i]).sum()} differenze"


REAL = [Path("/mnt/user-data/uploads/data_sentinel/gym2/canon/val.parquet"),
        Path("/mnt/user-data/uploads/data_sentinel/theia_sub/val.parquet"),
        Path("/mnt/user-data/uploads/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run/data/beth_canonical/val.parquet")]


@pytest.mark.parametrize("path", [p for p in REAL if p.exists()])
def test_fast_encode_equals_reference_on_real_data(path):
    df = pd.read_parquet(path).iloc[:60000]
    tok = Tokenizer().fit(df)
    ref = tok.encode_frame(df)
    fast = fast_encode_frame(tok, df)
    for i, f in enumerate(FIELDS):
        assert (ref[:, i] == fast[:, i]).all(), f"{path.name} campo {f}"


def test_overlapping_windows_score_every_event_once_and_keep_context():
    df = synth_frame(n_hosts=1, procs=1, n=400, seed=3)
    # forza una sola sequenza lunga
    df = pd.concat([df] * 3, ignore_index=True)
    df["ts_ns"] = np.arange(len(df)) * 1000 + 10**12
    df["pid"] = 100
    tok = fit_tok(df)
    L, stride = 64, 32
    c = build_corpus(df, tok, "beth", L=L, stride=stride)
    n_events = len(df)
    assert int(c.score.sum()) == n_events, "ogni evento va scorato esattamente una volta"
    # ogni finestra dopo la prima ha >= L - stride eventi di contesto non scorati (tranne l'ultima corta)
    ctx_counts = (c.valid & ~c.score).sum(1)
    assert ctx_counts[0] == 0
    assert (ctx_counts[1:-1] >= L - stride).all()
    # i token delle posizioni scorate coincidono con la codifica diretta
    direct = fast_encode_frame(tok, df.sort_values(["ts_ns"]).reset_index(drop=True))
    flat = c.tokens[c.score]
    assert flat.shape[0] == n_events
    assert (flat[:, 0] == direct[:, 0]).all()


def test_parent_context_and_missing_parent():
    df = synth_frame(n_hosts=2, procs=3, n=30, seed=5)
    tok = fit_tok(df)
    c = build_corpus(df, tok, "sgym", L=64)
    assert c.ctx.shape[0] == len(c)
    assert (c.ctx[c.seq_index >= 0] >= NONE).all()
    df2 = df.copy(); df2["ppid"] = pd.NA
    c2 = build_corpus(df2, tok, "theia", L=64)
    assert (c2.ctx == NONE).all()


def test_mixture_sampler_respects_source_weights_and_host_temperature():
    a = build_corpus(synth_frame(n_hosts=3, seed=1), fit_tok(synth_frame(n_hosts=3, seed=1)), "beth", L=32)
    dfb = synth_frame(n_hosts=6, seed=2)
    dfb["host"] = "sg_" + dfb["host"].astype(str)
    dfb["host"] = dfb["host"].astype("string")
    tok = fit_tok(dfb)
    b = build_corpus(dfb, tok, "sgym", L=32)
    cor = Corpus.concat([a, b])
    s = MixtureSampler(cor, {"beth": 0.25, "sgym": 0.75}, alpha=0.5, seed=0)
    idx = s.sample(4000)
    src = cor.win_source[idx]
    assert abs((src == SOURCE_IDS["sgym"]).mean() - 0.75) < 0.03
    hosts, counts = np.unique(cor.win_host[idx][src == SOURCE_IDS["sgym"]], return_counts=True)
    assert len(hosts) == 6 and counts.min() > 0.05 * counts.sum()      # nessun host sparisce


def test_independence_report_counts_families_not_episodes():
    man = {f"e{i}": {"family": "db_dump" if i % 2 else "ransomware", "evil": True} for i in range(100)}
    man.update({f"b{i}": {"family": None, "evil": False} for i in range(10)})
    rows = registry_from_sgym([man])
    rep = independence_report(rows)
    assert rep["sgym_attack_episodes"] == 100 and rep["sgym_independent_units"] == 2
    assert rep["effective_independent_total"] == 2 + 3 + 1
    assert all(r.split == "test" for r in rows if r.family)


def test_concat_merges_same_host_across_chunks():
    from stpu.v3.corpus import build_corpus_chunked
    df = synth_frame(n_hosts=2, procs=8, n=60, seed=7)
    tok = fit_tok(df)
    whole = build_corpus(df, tok, "beth", L=32)
    chunked = build_corpus_chunked(df, tok, "beth", L=32, max_rows=300)
    assert sorted(chunked.hosts) == sorted(whole.hosts) and len(chunked.hosts) == 2
    assert int(chunked.score.sum()) == int(whole.score.sum())
    assert len(chunked.host_source) == len(chunked.hosts)
