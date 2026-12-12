"""Test del benchmark (``velmind.bench``) contro ``FakeCompletionServer``.

Il server finto ha latenza fissa configurata e una prefix cache simulata a livello
di parola: le cifre attese sono quindi calcolabili a priori, non solo "plausibili".
"""
from __future__ import annotations

import json
import math
import random
import time

import pytest

from velmind import bench
from velmind.backends.base import Constraint, GenRequest, GenResult
from velmind.backends.fake_server import FakeCompletionServer
from velmind.backends.regex_gbnf import sample

LAT = 0.03  # latenza fissa per richiesta
ANSWER = "ko ta 1"  # 3 parole = 3 token di completamento per il server finto
PREFIX_ID_WORDS = 4  # "[vita di individuo N]" = 4 parole che il server conta nel prefisso


def fn(req):
    c = req.constraint
    if c is not None and c.kind == "regex":
        return sample(c.pattern, random.Random(len(req.prompt)))
    if c is not None and c.kind == "choice":
        return c.choices[0]
    return ANSWER


def server(**kw):
    kw.setdefault("latency_s", LAT)
    return FakeCompletionServer(fn, **kw)


def bench_bodies(srv):
    """Corpi delle richieste del benchmark, senza quella di calibrazione (la prima)."""
    assert srv.requests[0]["max_tokens"] == 1  # calibrazione
    return srv.requests[1:]


# ------------------------------------------------------------------------------------
# JSON in uscita: completo e coerente
# ------------------------------------------------------------------------------------
ROW_KEYS = {
    "concurrency", "phase", "requests", "errors", "wall_s", "req_per_s", "gen_tok_per_s", "prefill_tok_per_s",
    "prompt_tok_per_s", "p50_s", "p95_s", "p99_s", "cache_hit_rate", "mean_prompt_tokens", "mean_completion_tokens",
    "sustainable_agents",
}


def test_cli_json_complete_and_consistent(tmp_path, capsys):
    prefix, tail, n, k, rate = 80, 16, 12, 8, 2.0
    with server() as srv:
        out_path = tmp_path / "out.json"
        out = bench.main([
            "--base-url", srv.url, "--model", "base", "--concurrency", "1,4", "--shared-prefix-tokens", str(prefix),
            "--tail-tokens", str(tail), "--max-tokens", "8", "--requests-per-level", str(n), "--k", str(k),
            "--ticks-per-sec", str(rate), "--agents", "40", "--json-out", str(out_path),
        ])
        stdout = capsys.readouterr().out
        n_completed = srv.completed
    # il file è JSON rigoroso (niente NaN/Infinity) ed uguale al risultato restituito
    disk = json.loads(out_path.read_text(), parse_constant=lambda c: pytest.fail(f"costante non JSON: {c}"))
    assert disk == json.loads(json.dumps(out))
    # lo stdout contiene tabella e lo stesso JSON in coda
    assert json.loads(stdout[stdout.index("\n{\n"):]) == disk
    assert "p50 s" in stdout and "agenti sostenibili" in stdout and "OK" in stdout.split("agenti richiedono")[1]

    assert disk["flavor"] == "vllm" and disk["model"] == "base" and disk["k"] == k and disk["ticks_per_sec"] == rate
    assert disk["shape"] == {"shared_prefix_tokens": prefix, "tail_tokens": tail, "max_tokens": 8, "constraint": "none"}
    assert disk["tokens_per_word"] == 1.0  # il server conta una parola = un token
    rows = disk["rows"]
    assert [(r["concurrency"], r["phase"]) for r in rows] == [(1, "cold"), (1, "warm"), (4, "cold"), (4, "warm")]
    # 1 richiesta di calibrazione + livelli x (freddo + caldo) x n: nessuna richiesta persa o duplicata
    assert n_completed == 1 + 2 * 2 * n

    prompt_words = PREFIX_ID_WORDS + prefix + tail + 1  # identità + prefisso + coda + ">"
    for r in rows:
        assert set(r) == ROW_KEYS
        assert r["requests"] == n and r["errors"] == 0
        assert all(isinstance(v, (int, float)) and math.isfinite(v) for key, v in r.items() if key != "phase")
        # req/s e tok/s sono quantità / tempo di parete del round
        assert r["req_per_s"] == pytest.approx(n / r["wall_s"])
        assert r["mean_completion_tokens"] == 3 and r["mean_prompt_tokens"] == prompt_words
        assert r["gen_tok_per_s"] == pytest.approx(3 * n / r["wall_s"])
        assert r["prompt_tok_per_s"] == pytest.approx(prompt_words * n / r["wall_s"])
        assert r["prefill_tok_per_s"] == pytest.approx(r["prompt_tok_per_s"] * (1 - r["cache_hit_rate"]))
        # percentili ordinati; la latenza non può essere inferiore a quella configurata né superare il round
        assert LAT <= r["p50_s"] <= r["p95_s"] <= r["p99_s"] <= r["wall_s"] + 1e-3
        assert r["p50_s"] < LAT + 0.05  # server senza coda: latenza ~ configurata
        # capacità: agenti sostenibili = req/s * K / (tick/s)
        assert r["sustainable_agents"] == pytest.approx(r["req_per_s"] * k / rate)
        # il tempo di parete non può essere inferiore a ceil(n / concorrenza) ondate da LAT
        assert r["wall_s"] >= math.ceil(n / r["concurrency"]) * LAT
    # prefix cache: il round caldo riusa tutta l'identità + il prefisso (la coda è nuova)
    shared = (PREFIX_ID_WORDS + prefix) / prompt_words
    for r in rows:
        if r["phase"] == "warm":
            assert r["cache_hit_rate"] == pytest.approx(shared, abs=0.03)
        else:  # freddo: solo le 3 parole comuni "[vita di individuo" (nessun agente già visto, anche ai livelli successivi)
            assert r["cache_hit_rate"] < 0.06
    # migliore round caldo e verifica di capacità (formule documentate in bench.__doc__)
    warm = [r for r in rows if r["phase"] == "warm"]
    best = max(warm, key=lambda r: r["req_per_s"])
    assert disk["best_warm"] == {
        "concurrency": best["concurrency"], "req_per_s": best["req_per_s"], "sustainable_agents": best["sustainable_agents"]
    }
    cc = disk["capacity_check"]
    need = 40 * rate / k  # N·R/K decisioni/s
    assert cc["agents"] == 40 and cc["required_req_per_s"] == pytest.approx(need)
    assert cc["measured_req_per_s"] == best["req_per_s"] and cc["feasible"] == (best["req_per_s"] >= need)
    assert cc["headroom"] == pytest.approx(best["req_per_s"] / need)
    assert cc["max_k_for_agents"] == pytest.approx(40 * rate / best["req_per_s"])  # K minimo che il server regge


def test_capacity_check_flags_insufficient_throughput():
    with server(latency_s=0.05) as srv:
        out = bench.run(srv.url, "base", [1], 20, 5, 4, agents=100000, k=2, ticks_per_sec=10.0, requests_per_level=8)
    cc = out["capacity_check"]
    assert cc["required_req_per_s"] == pytest.approx(100000 * 10 / 2)
    assert cc["feasible"] is False and cc["headroom"] < 1e-3
    assert cc["max_k_for_agents"] > 2
    # senza --agents non c'è verifica di capacità ma c'è il numero di agenti sostenibili
    with server() as srv:
        out = bench.run(srv.url, "base", [2], 20, 5, 4, k=4, ticks_per_sec=1.0, requests_per_level=4)
    assert "capacity_check" not in out and out["best_warm"]["sustainable_agents"] > 0


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        bench.run("http://127.0.0.1:1", "base", [1], constraint="boh")
    with pytest.raises(ValueError):
        bench.run("http://127.0.0.1:1", "base", [1], ticks_per_sec=0.0)
    with pytest.raises(ValueError):
        bench.run("http://127.0.0.1:1", "base", [1], k=0)
    for bad in (["--concurrency", "0"], ["--concurrency", "a,b"], ["--k", "0"], ["--ticks-per-sec", "0"]):
        with pytest.raises(SystemExit):
            bench.main(["--base-url", "http://127.0.0.1:1", "--model", "m", *bad])


# ------------------------------------------------------------------------------------
# Aritmetica dei round con latenze note (backend a risultati prefissati)
# ------------------------------------------------------------------------------------
class StubBackend:
    def __init__(self, results):
        self.results = results

    def generate_batch(self, reqs):
        time.sleep(0.01)
        return list(self.results)


def test_row_percentiles_errors_and_rates_with_known_latencies():
    lat = [0.01 * i for i in range(1, 101)]  # 0.01 .. 1.00
    res = [GenResult(f"r{i}", "x", prompt_tokens=100, completion_tokens=5, cached_tokens=40 if i % 2 else 0, latency_s=l) for i, l in enumerate(lat)]
    res += [GenResult("e1", finish_reason="error", error="boom", latency_s=99.0)]  # errore: fuori da latenze e token
    row = bench.run_round(StubBackend(res), [None] * 101, 8, "warm", k=16, rate=4.0)  # type: ignore[list-item]
    assert (row.requests, row.errors) == (101, 1)
    assert row.p50_s == pytest.approx(0.50) and row.p95_s == pytest.approx(0.95) and row.p99_s == pytest.approx(0.99)
    assert row.cache_hit_rate == pytest.approx(0.2)  # 50 richieste su 100 con 40/100 token in cache
    assert row.mean_prompt_tokens == 100 and row.mean_completion_tokens == 5
    assert row.req_per_s == pytest.approx(100 / row.wall_s)  # solo le richieste riuscite
    assert row.gen_tok_per_s == pytest.approx(500 / row.wall_s)
    assert row.prompt_tok_per_s == pytest.approx(10000 / row.wall_s)
    assert row.prefill_tok_per_s == pytest.approx((10000 - 2000) / row.wall_s)
    assert row.sustainable_agents == pytest.approx(row.req_per_s * 16 / 4.0)
    assert bench.percentile([], 50) != bench.percentile([], 50)  # NaN
    assert bench.percentile([3.0], 99) == 3.0


def test_json_never_contains_nan_even_if_every_request_fails(tmp_path):
    # fn viola sempre il vincolo: il server stretto risponde 500, quindi non ci sono latenze valide
    with FakeCompletionServer(lambda r: "zzz", latency_s=0.0) as srv:
        out_path = tmp_path / "o.json"
        out = bench.main(["--base-url", srv.url, "--model", "base", "--concurrency", "2", "--constraint", "regex",
                          "--requests-per-level", "4", "--shared-prefix-tokens", "10", "--tail-tokens", "4", "--json-out", str(out_path)])
    assert all(r["errors"] == r["requests"] == 4 for r in out["rows"])
    assert "best_warm" not in out
    d = json.loads(out_path.read_text(), parse_constant=lambda c: pytest.fail(c))
    assert d["rows"][0]["p50_s"] is None and d["rows"][0]["req_per_s"] == 0.0


def test_calibration_scales_prompt_length_to_server_tokenizer():
    class TwoTokPerWord:
        def generate_batch(self, reqs):
            return [GenResult(r.request_id, "x", prompt_tokens=2 * len(r.prompt.split())) for r in reqs]

    tpw = bench.calibrate(TwoTokPerWord(), random.Random(0))  # type: ignore[arg-type]
    assert tpw == pytest.approx(2.0)
    reqs = bench.make_requests(3, 6, prefix_tokens=100, tail_tokens=20, tok_per_word=tpw, max_tokens=4, constraint=None, round_seed=1, base_seed=0)
    for r in reqs:
        n_words = len(r.prompt.split()) - PREFIX_ID_WORDS - 1  # tolti identità e ">"
        assert n_words == 50 + 10  # (100 + 20) token / 2 token per parola
    class Broken:
        def generate_batch(self, reqs):
            return [GenResult(r.request_id, finish_reason="error", error="x") for r in reqs]

    assert bench.calibrate(Broken(), random.Random(0)) == 1.0  # type: ignore[arg-type]


def test_request_shapes_are_deterministic_and_agent_prefix_is_stable():
    a = bench.make_requests(4, 8, 30, 10, 1.0, 4, None, round_seed=1, base_seed=5)
    b = bench.make_requests(4, 8, 30, 10, 1.0, 4, None, round_seed=1, base_seed=5)
    assert [(r.prompt, r.seed) for r in a] == [(r.prompt, r.seed) for r in b]
    warm = bench.make_requests(4, 8, 30, 10, 1.0, 4, None, round_seed=2, base_seed=5)
    head = lambda r: r.prompt.split("\n")[0]  # noqa: E731
    tail = lambda r: r.prompt.split("\n")[1]  # noqa: E731
    for x, y in zip(a, warm):
        assert head(x) == head(y) and tail(x) != tail(y) and x.cache_key == y.cache_key
    assert len({head(r) for r in a}) == 4 and a[0].cache_key == a[4].cache_key == "agent0"  # 4 agenti, richieste in giro
    assert head(a[0]) == head(a[4])
    other = bench.make_requests(4, 8, 30, 10, 1.0, 4, None, round_seed=1, base_seed=6)
    assert {head(r) for r in a}.isdisjoint({head(r) for r in other})


# ------------------------------------------------------------------------------------
# Concorrenza e throughput
# ------------------------------------------------------------------------------------
def run_levels(levels, n=24, lat=0.04):
    with server(latency_s=lat) as srv:
        out = bench.run(srv.url, "base", levels, 40, 8, 4, requests_per_level=n, k=16, ticks_per_sec=1.0)
        return out, srv.max_inflight


def test_higher_concurrency_increases_throughput_against_fixed_latency_server():
    out, max_inflight = run_levels([1, 4, 16])
    rows = {(r["concurrency"], r["phase"]): r for r in out["rows"]}
    for phase in ("cold", "warm"):
        t1, t4, t16 = (rows[(c, phase)]["req_per_s"] for c in (1, 4, 16))
        assert t1 < t4 < t16, (phase, t1, t4, t16)
        # con latenza fissa e server senza coda il throughput è ~ concorrenza / latenza
        assert t1 == pytest.approx(1 / 0.04, rel=0.25)
        assert t4 / t1 > 2.8
        assert t16 / t4 > 1.5  # 24 richieste a 16 = due ondate invece di 6
    # gli agenti sostenibili seguono il throughput
    assert rows[(16, "warm")]["sustainable_agents"] > 2.8 * rows[(4, "warm")]["sustainable_agents"] / 2
    assert out["best_warm"]["concurrency"] == 16
    # a parità di server la latenza per richiesta non peggiora (non c'è coda): è la concorrenza a dare throughput
    assert rows[(16, "warm")]["p50_s"] < 2 * rows[(1, "warm")]["p50_s"]
    assert max_inflight <= 16


@pytest.mark.parametrize("c", [1, 6])
def test_concurrency_level_is_respected_by_the_client(c):
    with server(latency_s=0.03) as srv:
        bench.run(srv.url, "base", [c], 20, 5, 4, requests_per_level=3 * c + 6, k=4, ticks_per_sec=1.0)
        assert srv.max_inflight <= c
        if c > 1:
            assert srv.max_inflight >= c - 1  # il carico riempie davvero i canali richiesti
        else:
            assert srv.max_inflight == 1


# ------------------------------------------------------------------------------------
# Vincoli
# ------------------------------------------------------------------------------------
def seen_constraints(**kw):
    seen = []

    def f(req):
        seen.append(req.constraint)
        return fn(req)

    with FakeCompletionServer(f, latency_s=0.0, **kw.pop("server_kw", {})) as srv:
        out = bench.run(srv.url, "base", [3], 20, 5, 8, requests_per_level=6, **kw)
        return out, seen, srv.requests


def test_constraint_regex_is_sent_to_the_server_and_satisfied():
    pattern = bench.CONSTRAINTS["regex"].pattern
    out, seen, bodies = seen_constraints(constraint="regex")
    assert seen[0] is None  # calibrazione: senza vincolo
    assert len(seen) == 1 + 2 * 6 and all(c == Constraint("regex", pattern=pattern) for c in seen[1:])
    assert all(b["structured_outputs"] == {"regex": pattern} for b in bodies[1:])
    assert all(r["errors"] == 0 for r in out["rows"])  # server stretto: l'uscita rispetta il vincolo
    assert out["shape"]["constraint"] == "regex"
    # versione vLLM vecchia: stile guided_regex
    _, seen, bodies = seen_constraints(constraint="regex", server_kw={"version": "0.10.2"})
    assert all(b["guided_regex"] == pattern and "structured_outputs" not in b for b in bodies[1:])
    # llama.cpp: grammatica GBNF che il server finto riconverte in una regex equivalente
    _, seen, bodies = seen_constraints(constraint="regex", server_kw={"flavor": "llamacpp"})
    assert all("grammar" in b for b in bodies[1:])
    assert all(c is not None and c.kind == "regex" and __import__("re").fullmatch(c.pattern, "ko ki 12 abc") for c in seen[1:])
    assert not __import__("re").fullmatch(seen[1].pattern, "ko xx 1")


def test_constraint_choice_and_none():
    ch = bench.CONSTRAINTS["choice"].choices
    out, seen, bodies = seen_constraints(constraint="choice")
    assert all(b["structured_outputs"] == {"choice": list(ch)} for b in bodies[1:])
    assert all(r["errors"] == 0 for r in out["rows"])
    out, seen, bodies = seen_constraints(constraint="none")
    assert all(c is None for c in seen)
    assert all(not ({"structured_outputs", "guided_regex", "guided_choice", "grammar"} & set(b)) for b in bodies)


def test_constraint_not_passed_would_be_detected_by_strict_server():
    # il server stretto restituisce 500 se l'uscita viola il vincolo: una funzione che
    # ignora il vincolo (qui sempre "ko ta 1 zzzzzz") manda in errore TUTTE le richieste con --constraint regex
    with FakeCompletionServer(lambda r: "ko ta 1 zzzzzz", latency_s=0.0) as srv:
        bad = bench.run(srv.url, "base", [2], 10, 4, 8, constraint="regex", requests_per_level=4)
        ok = bench.run(srv.url, "base", [2], 10, 4, 8, constraint="none", requests_per_level=4)
    assert all(r["errors"] == r["requests"] for r in bad["rows"])
    assert all(r["errors"] == 0 for r in ok["rows"])
