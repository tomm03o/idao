import re
import threading
import time

import pytest

from velmind.backends import Constraint, GenRequest
from velmind.backends.anthropic_api import AnthropicBackend
from velmind.backends.fake_server import FakeCompletionServer, Fault
from velmind.backends.openai_compat import OpenAICompatBackend
from velmind.backends.regex_gbnf import sample
import random


def default_fn(req):
    c = req.constraint
    if c is None:
        return "ko ta ki"
    if c.kind == "choice":
        return c.choices[-1]
    return sample(c.pattern, random.Random(len(req.prompt)))


def mk(server, **kw):
    kw.setdefault("backoff_s", 0.01)
    kw.setdefault("backoff_max_s", 0.05)
    kw.setdefault("timeout_s", 5.0)
    return OpenAICompatBackend(server.url, "base", **kw)


def R(i, **kw):
    kw.setdefault("prompt", f"agent {i} life log " + "w " * 30 + f"tail {i}")
    return GenRequest(request_id=f"r{i}", **kw)


# ------------------------------------------------------------------ probe ----
@pytest.mark.parametrize(
    "flavor,expect",
    [
        ("vllm", dict(guided_regex=True, lora=True, prefix_cache=True)),
        ("llamacpp", dict(guided_regex=True, lora=False, prefix_cache=True)),
        ("ollama", dict(guided_regex=False, logprobs=False)),
        ("openai", dict(guided_regex=False, logprobs=True)),
    ],
)
def test_probe_detects_flavor_and_capabilities(flavor, expect):
    with FakeCompletionServer(default_fn, flavor=flavor, context_window=2048, total_slots=3) as srv:
        b = mk(srv, max_concurrency=16)
        info = b.probe()
        assert info.flavor == flavor
        want_ctx = 2048 if flavor in ("vllm", "llamacpp") else 4096  # ollama/openai non lo dichiarano
        assert b.capabilities.context_window == want_ctx
        for k, v in expect.items():
            assert getattr(b.capabilities, k) == v, k
        if flavor == "llamacpp":
            assert info.total_slots == 3
            assert b.capabilities.max_concurrency == 3
        else:
            assert b.capabilities.max_concurrency == 16
        b.close()


def test_probe_on_dead_server_does_not_raise():
    b = OpenAICompatBackend("http://127.0.0.1:9", "m", timeout_s=0.5, retries=0)
    info = b.probe()
    assert info.flavor == "openai" and not info.healthy
    out = b.generate_batch([R(0)])
    assert out[0].error and not out[0].ok
    b.close()


def test_base_url_with_v1_suffix():
    with FakeCompletionServer(default_fn) as srv:
        b = OpenAICompatBackend(srv.url + "/v1", "base", backoff_s=0.01)
        assert b.probe().flavor == "vllm"
        assert b.generate_batch([R(0)])[0].text == "ko ta ki"
        b.close()


# -------------------------------------------------------------- constraints ----
def test_vllm_new_uses_structured_outputs():
    with FakeCompletionServer(default_fn, version="0.14.0") as srv:
        b = mk(srv)
        reqs = [
            R(0, constraint=Constraint("regex", pattern=r"ko (ta|ki) [0-9]{1,2}")),
            R(1, constraint=Constraint("choice", choices=("intent/move", "intent/rest"))),
        ]
        res = b.generate_batch(reqs)
        assert all(r.ok for r in res), [r.error for r in res]
        assert re.fullmatch(r"ko (ta|ki) [0-9]{1,2}", res[0].text)
        assert res[1].text in ("intent/move", "intent/rest")
        bodies = {x["prompt"]: x for x in srv.requests}
        assert "structured_outputs" in bodies[reqs[0].prompt] and "guided_regex" not in bodies[reqs[0].prompt]
        assert bodies[reqs[1].prompt]["structured_outputs"] == {"choice": ["intent/move", "intent/rest"]}
        b.close()


def test_vllm_old_uses_guided_fields():
    with FakeCompletionServer(default_fn, version="0.11.2") as srv:
        b = mk(srv)
        res = b.generate_batch([R(0, constraint=Constraint("regex", pattern=r"[a-z]{3}")), R(1, constraint=Constraint("choice", choices=("a", "b")))])
        assert all(r.ok for r in res), [r.error for r in res]
        assert re.fullmatch("[a-z]{3}", res[0].text)
        assert any("guided_regex" in x for x in srv.requests) and any("guided_choice" in x for x in srv.requests)
        assert not any("structured_outputs" in x for x in srv.requests)
        b.close()


def test_llamacpp_grammar_slots_and_cache_from_timings():
    with FakeCompletionServer(default_fn, flavor="llamacpp", total_slots=4) as srv:
        b = mk(srv)
        reqs = [R(i, cache_key=f"a{i}", constraint=Constraint("regex", pattern=r"(ko|ta)( [0-9]+)?")) for i in range(6)]
        res = b.generate_batch(reqs)
        assert all(r.ok for r in res), [r.error for r in res]
        assert all(re.fullmatch(r"(ko|ta)( [0-9]+)?", r.text) for r in res)
        for body in srv.requests:
            assert "grammar" in body and body["cache_prompt"] is True and 0 <= body["id_slot"] < 4
        slots = {x["prompt"]: x["id_slot"] for x in srv.requests}
        res2 = b.generate_batch(reqs)
        assert all(r.cached_tokens > 0 for r in res2)  # timings.cache_n
        assert {x["prompt"]: x["id_slot"] for x in srv.requests[6:]} == slots  # affinità stabile
        b.close()


def test_ollama_ignores_constraints_without_error():
    seen = []

    def fn(req):
        seen.append(req.constraint)
        return "free text"

    with FakeCompletionServer(fn, flavor="ollama") as srv:
        b = mk(srv)
        res = b.generate_batch([R(0, constraint=Constraint("choice", choices=("x", "y")))])
        assert res[0].ok and res[0].text == "free text" and seen == [None]
        assert res[0].cached_tokens == 0
        b.close()


def test_unconvertible_regex_on_llamacpp_degrades_to_unconstrained():
    with FakeCompletionServer(lambda r: "ok", flavor="llamacpp") as srv:
        b = mk(srv)
        res = b.generate_batch([R(0, constraint=Constraint("regex", pattern=r"^a$"))])
        assert res[0].ok and "grammar" not in srv.requests[0]
        b.close()


# ------------------------------------------------------------ batching/cache ----
def test_order_preserved_and_concurrency_bounded():
    def fn(req):
        return "r:" + req.prompt.split("tail ")[-1]

    with FakeCompletionServer(fn, latency_s=0.03) as srv:
        b = mk(srv, max_concurrency=4)
        reqs = [R(i, cache_key=f"agent{(i * 7) % 5}") for i in range(40)]
        res = b.generate_batch(reqs)
        assert [r.request_id for r in res] == [f"r{i}" for i in range(40)]
        assert [r.text for r in res] == [f"r:{i}" for i in range(40)]
        assert 2 <= srv.max_inflight <= 4
        # keep-alive: poche connessioni, non una per richiesta
        assert srv.connections <= 8, srv.connections
        assert b.meter.requests == 40 and b.meter.batches == 1
        b.close()


def test_prefix_cache_hits_and_meter():
    with FakeCompletionServer(default_fn, cache_block=1) as srv:
        b = mk(srv, max_concurrency=1)
        long_prefix = "identity " * 100
        b.generate_batch([GenRequest("a", long_prefix + "obs one", cache_key="x")])
        r = b.generate_batch([GenRequest("b", long_prefix + "obs two", cache_key="x")])[0]
        assert r.cached_tokens >= 100 and r.prompt_tokens == 102
        assert 0.4 < b.meter.cache_hit_rate < 0.6
        b.close()


def test_logprobs_parsed_and_lora_routing():
    with FakeCompletionServer(default_fn, models=("base", "lin-3")) as srv:
        b = mk(srv)
        res = b.generate_batch([R(0, logprobs=2), R(1, lora="lin-3"), R(2, lora="ghost")])
        assert res[0].token_logprobs and set(res[0].token_logprobs[0]).issuperset({"ko"})
        assert res[1].ok and "lin-3" in [q["model"] for q in srv.requests]
        assert not res[2].ok and "404" in res[2].error
        assert len(srv.requests) == 3  # 404 non ritentato
        b.close()


# ------------------------------------------------------------------ retry ----
@pytest.mark.parametrize("fault", [Fault("500"), Fault("429", retry_after=0.01), Fault("drop"), Fault("timeout", sleep_s=0.6)])
def test_retry_recovers_from_transient_faults(fault):
    with FakeCompletionServer(default_fn) as srv:
        b = mk(srv, timeout_s=0.3, retries=3)
        srv.inject(fault, count=2)
        res = b.generate_batch([R(0)])
        assert res[0].ok, res[0].error
        assert len(srv.requests) >= 2 if fault.kind != "drop" else True
        b.close()


def test_retry_exhaustion_returns_error_not_exception():
    with FakeCompletionServer(default_fn) as srv:
        b = mk(srv, retries=2)
        srv.inject(Fault("500"), count=10)
        res = b.generate_batch([R(0), R(1)])
        assert all(not r.ok and "500" in r.error for r in res)
        assert b.meter.errors == 2
        b.close()


def test_backoff_is_exponential_and_honors_retry_after():
    delays = []
    with FakeCompletionServer(default_fn) as srv:
        b = OpenAICompatBackend(srv.url, "base", flavor="vllm", backoff_s=0.1, backoff_max_s=10.0, retries=4, sleep=delays.append)
        srv.inject(Fault("500"), count=2)
        srv.inject(Fault("429", retry_after=5.0), count=1)
        assert b.generate_batch([R(0)])[0].ok
        assert len(delays) == 3
        assert 0.05 <= delays[0] <= 0.15 and 0.1 <= delays[1] <= 0.3 and delays[2] >= 5.0
        b.close()


def test_auth_header_sent():
    with FakeCompletionServer(default_fn, api_key="sekret") as srv:
        ok = OpenAICompatBackend(srv.url, "base", api_key="sekret", flavor="vllm").generate_batch([R(0)])
        bad = OpenAICompatBackend(srv.url, "base", api_key="no", flavor="vllm", retries=0).generate_batch([R(0)])
        assert ok[0].ok and not bad[0].ok and "401" in bad[0].error


def test_stop_and_length_finish_reasons():
    with FakeCompletionServer(lambda r: "one two three four five") as srv:
        b = mk(srv)
        res = b.generate_batch([R(0, max_tokens=2), R(1, stop=("three",), max_tokens=50)])
        assert res[0].finish_reason == "length" and res[0].text == "one two"
        assert res[1].finish_reason == "stop" and res[1].text == "one two "
        b.close()


def test_empty_batch():
    with FakeCompletionServer(default_fn) as srv:
        assert mk(srv).generate_batch([]) == []


# -------------------------------------------------------------- anthropic ----
def test_anthropic_requires_key_and_model(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError):
        AnthropicBackend(model="m")
    with pytest.raises(ValueError):
        AnthropicBackend(model="", api_key="k")


def test_anthropic_roundtrip_stops_usage_and_retry(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k-test")
    with FakeCompletionServer(lambda r: "alpha beta\ngamma delta", api_key="k-test") as srv:
        b = AnthropicBackend(model="some-model", base_url=srv.url, retries=3, backoff_s=0.01, backoff_max_s=0.02, timeout_s=3)
        srv.inject(Fault("429", retry_after=0.01))
        p = "doc " * 50
        r1 = b.generate_batch([GenRequest("a", p + "x", stop=("\n", " "), constraint=Constraint("choice", choices=("alpha", "beta")))])[0]
        assert r1.ok, r1.error
        assert r1.text == "alpha"  # stop applicati anche lato client
        body = srv.requests[-1]
        assert body["model"] == "some-model" and "top_p" not in body
        assert "stop_sequences" not in body  # le stop fatte di soli spazi non vanno all'API: applicate lato client
        assert "alpha" in body["system"] and "ONLY" in body["system"]
        assert srv.headers_seen[-1]["x-api-key"] == "k-test" and srv.headers_seen[-1]["anthropic-version"]
        r2 = b.generate_batch([GenRequest("b", p + "y", max_tokens=1)])[0]
        assert r2.cached_tokens >= 50 and r2.finish_reason == "length"
        assert b.meter.requests == 2
        b.close()


def test_anthropic_error_is_reported():
    with FakeCompletionServer(lambda r: "x", api_key="right") as srv:
        b = AnthropicBackend(model="m", api_key="wrong", base_url=srv.url, retries=0)
        r = b.generate_batch([GenRequest("a", "hi")])[0]
        assert not r.ok and "401" in r.error
        b.close()
