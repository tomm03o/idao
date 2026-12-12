"""Benchmark di throughput di un endpoint LLM con carico sagomato come quello dei Vel.

Uso (sulla RTX con vLLM / llama-server / Ollama già in esecuzione)::

    python -m velmind.bench --base-url http://localhost:8000 --model Qwen/Qwen2.5-0.5B \\
        --concurrency 1,8,32,128 --shared-prefix-tokens 600 --tail-tokens 80 --max-tokens 24 \\
        --constraint regex --agents 2000 --k 16 --ticks-per-sec 4

Forma del carico: ogni richiesta è ``prefisso stabile dell'agente`` (identità,
memoria consolidata: ``--shared-prefix-tokens``) + ``coda variabile`` (osservazioni
recenti: ``--tail-tokens``). Per ogni livello di concorrenza si eseguono due round
sugli stessi agenti: *freddo* (prefissi mai visti) e *caldo* (stessi prefissi, code
nuove) così si misura l'effetto della prefix cache.

I conteggi di token sono calibrati sul tokenizer del server: una richiesta di prova
misura quanti token per parola produce il testo sintetico e il generatore scala la
lunghezza di conseguenza.

Capacità: un agente consulta la mente ogni ``K`` tick; a ``R`` tick/s servono
``N·R/K`` decisioni/s. ``agenti sostenibili = req/s_misurati · K / R``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np

from .backends.base import Constraint, GenRequest, GenResult
from .backends.openai_compat import OpenAICompatBackend

CONSTRAINTS = {
    "regex": Constraint("regex", pattern=r"ko (ta|ki|mu|ne) [0-9]{1,2}( [a-z]{2,4})?"),
    "choice": Constraint("choice", choices=("ko ta 1", "ko ki 2", "ko mu 3", "ko ne 4")),
}

_SYL = ["ka", "ko", "ta", "ti", "mu", "ne", "vel", "ro", "sa", "li", "do", "fe", "mi", "ba", "zu", "ha"]


def _words(rng: random.Random, n: int) -> str:
    return " ".join("".join(rng.choice(_SYL) for _ in range(rng.randint(1, 2))) for _ in range(n))


def percentile(xs: Sequence[float], q: float) -> float:
    """Percentile per rango più vicino (metodo standard per le latenze): il più piccolo valore
    tale che almeno il ``q``% delle osservazioni gli è minore o uguale; sempre un valore osservato."""
    if not len(xs):
        return float("nan")
    return float(np.percentile(np.asarray(xs, dtype=float), q, method="inverted_cdf"))


@dataclass
class Row:
    concurrency: int
    phase: str  # "cold" | "warm"
    requests: int
    errors: int
    wall_s: float
    req_per_s: float
    gen_tok_per_s: float
    prefill_tok_per_s: float  # token di prompt realmente elaborati (esclusi quelli in cache)
    prompt_tok_per_s: float  # token di prompt totali serviti
    p50_s: float
    p95_s: float
    p99_s: float
    cache_hit_rate: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    sustainable_agents: float


def calibrate(backend: OpenAICompatBackend, rng: random.Random, probe_words: int = 200) -> float:
    """Token per parola del testo sintetico, misurati sul server (mai < 0.5)."""
    text = _words(rng, probe_words)
    r = backend.generate_batch([GenRequest("calib", text, max_tokens=1, temperature=0.0)])[0]
    if not r.ok or r.prompt_tokens <= 0:
        return 1.0
    return max(0.5, r.prompt_tokens / probe_words)


def make_requests(
    n_agents: int,
    n_requests: int,
    prefix_tokens: int,
    tail_tokens: int,
    tok_per_word: float,
    max_tokens: int,
    constraint: Constraint | None,
    round_seed: int,
    base_seed: int,
    temperature: float = 0.8,
) -> list[GenRequest]:
    prefix_words = max(1, int(prefix_tokens / tok_per_word))
    tail_words = max(1, int(tail_tokens / tok_per_word))
    prefixes = {a: f"[vita di individuo {a}] " + _words(random.Random(base_seed * 100003 + a), prefix_words) for a in range(n_agents)}
    rng = random.Random(base_seed * 7919 + round_seed)
    out = []
    for i in range(n_requests):
        a = i % n_agents
        prompt = prefixes[a] + "\n" + _words(rng, tail_words) + "\n>"
        out.append(
            GenRequest(
                request_id=f"b{round_seed}-{i}",
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                constraint=constraint,
                cache_key=f"agent{a}",
                seed=rng.randrange(1 << 30),
            )
        )
    return out


def run_round(backend: OpenAICompatBackend, reqs: list[GenRequest], concurrency: int, phase: str, k: int, rate: float) -> Row:
    t0 = time.perf_counter()
    res: list[GenResult] = backend.generate_batch(reqs)
    wall = max(1e-9, time.perf_counter() - t0)
    ok = [r for r in res if r.ok]
    lat = [r.latency_s for r in ok]
    prompt = sum(r.prompt_tokens for r in ok)
    cached = sum(r.cached_tokens for r in ok)
    comp = sum(r.completion_tokens for r in ok)
    rps = len(ok) / wall
    return Row(
        concurrency=concurrency,
        phase=phase,
        requests=len(res),
        errors=len(res) - len(ok),
        wall_s=wall,
        req_per_s=rps,
        gen_tok_per_s=comp / wall,
        prefill_tok_per_s=(prompt - cached) / wall,
        prompt_tok_per_s=prompt / wall,
        p50_s=percentile(lat, 50),
        p95_s=percentile(lat, 95),
        p99_s=percentile(lat, 99),
        cache_hit_rate=(cached / prompt) if prompt else 0.0,
        mean_prompt_tokens=(prompt / len(ok)) if ok else 0.0,
        mean_completion_tokens=(comp / len(ok)) if ok else 0.0,
        sustainable_agents=rps * k / rate,
    )


def _json_safe(o):
    """Sostituisce NaN/inf con ``None``: ``json.dumps`` altrimenti emette ``NaN``/``Infinity``, che non è JSON valido."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    return o


def format_table(rows: list[Row]) -> str:
    hdr = f"{'conc':>5} {'fase':<5} {'req':>5} {'err':>4} {'req/s':>8} {'gen t/s':>9} {'prefill t/s':>12} {'p50 s':>7} {'p95 s':>7} {'p99 s':>7} {'cache':>6} {'agenti':>8}"
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(
            f"{r.concurrency:>5} {r.phase:<5} {r.requests:>5} {r.errors:>4} {r.req_per_s:>8.2f} {r.gen_tok_per_s:>9.1f} {r.prefill_tok_per_s:>12.1f} "
            f"{r.p50_s:>7.3f} {r.p95_s:>7.3f} {r.p99_s:>7.3f} {r.cache_hit_rate:>6.2f} {r.sustainable_agents:>8.0f}"
        )
    return "\n".join(lines)


def run(
    base_url: str,
    model: str,
    concurrency: Sequence[int] = (1, 8, 32),
    shared_prefix_tokens: int = 600,
    tail_tokens: int = 80,
    max_tokens: int = 24,
    constraint: str = "none",
    agents: int | None = None,
    k: int = 16,
    ticks_per_sec: float = 1.0,
    requests_per_level: int | None = None,
    flavor: str = "auto",
    api_key: str | None = None,
    seed: int = 0,
    timeout_s: float = 120.0,
) -> dict:
    if k < 1 or ticks_per_sec <= 0:
        raise ValueError("k >= 1 e ticks_per_sec > 0")
    rng = random.Random(seed)
    cons = CONSTRAINTS.get(constraint) if constraint != "none" else None
    if constraint != "none" and cons is None:
        raise ValueError(f"constraint sconosciuto: {constraint}")
    rows: list[Row] = []
    info = None
    tpw = 1.0
    for ci, c in enumerate(concurrency):
        be = OpenAICompatBackend(base_url, model, api_key=api_key, flavor=flavor, max_concurrency=c, timeout_s=timeout_s, retries=1)
        try:
            if info is None:
                info = be.probe()
                tpw = calibrate(be, rng)
            else:
                be.probe()
            n_req = requests_per_level or max(16, 4 * c)
            n_agents = min(agents, n_req) if agents else n_req
            cap_c = be.capabilities.max_concurrency  # il backend può ridurre (slot llama.cpp)
            if cons is not None and not (be.capabilities.guided_regex if cons.kind == "regex" else be.capabilities.guided_choice):
                print(f"[bench] attenzione: il server ({be.name}) non supporta vincoli {cons.kind}; richieste senza vincolo", file=sys.stderr)
            for phase, rs in (("cold", 1), ("warm", 2)):
                # prefissi diversi per ogni livello: la cache del server sopravvive tra i livelli, e con gli
                # stessi prefissi il round "freddo" dei livelli successivi sarebbe in realtà caldo
                reqs = make_requests(n_agents, n_req, shared_prefix_tokens, tail_tokens, tpw, max_tokens, cons, rs + 10 * ci, seed * 1009 + ci)
                rows.append(run_round(be, reqs, cap_c, phase, k, ticks_per_sec))
        finally:
            be.close()
    warm = [r for r in rows if r.phase == "warm" and r.errors < r.requests]
    best = max(warm, key=lambda r: r.req_per_s) if warm else None
    summary: dict = {
        "base_url": base_url,
        "model": model,
        "flavor": info.flavor if info else None,
        "tokens_per_word": tpw,
        "shape": {"shared_prefix_tokens": shared_prefix_tokens, "tail_tokens": tail_tokens, "max_tokens": max_tokens, "constraint": constraint},
        "k": k,
        "ticks_per_sec": ticks_per_sec,
        "rows": [asdict(r) for r in rows],
    }
    if best is not None:
        summary["best_warm"] = {"concurrency": best.concurrency, "req_per_s": best.req_per_s, "sustainable_agents": best.sustainable_agents}
        if agents:
            need = agents * ticks_per_sec / k
            summary["capacity_check"] = {
                "agents": agents,
                "required_req_per_s": need,
                "measured_req_per_s": best.req_per_s,
                "feasible": best.req_per_s >= need,
                "headroom": best.req_per_s / need if need > 0 else float("inf"),
                "max_k_for_agents": None if best.req_per_s <= 0 else agents * ticks_per_sec / best.req_per_s,
            }
    return summary


def main(argv: Sequence[str] | None = None) -> dict:
    p = argparse.ArgumentParser(prog="python -m velmind.bench", description=__doc__.split("\n\n")[0])
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--concurrency", default="1,8,32", help="lista separata da virgole")
    p.add_argument("--shared-prefix-tokens", type=int, default=600)
    p.add_argument("--tail-tokens", type=int, default=80)
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--constraint", choices=["none", "regex", "choice"], default="none")
    p.add_argument("--agents", type=int, default=None, help="numero di agenti simulati (default: uno per richiesta)")
    p.add_argument("--k", type=int, default=16, help="tick tra due consultazioni della mente")
    p.add_argument("--ticks-per-sec", type=float, default=1.0)
    p.add_argument("--requests-per-level", type=int, default=None)
    p.add_argument("--flavor", default="auto", choices=["auto", "vllm", "llamacpp", "ollama", "openai"])
    p.add_argument("--api-key", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--json-out", default=None)
    a = p.parse_args(argv)
    if a.k < 1 or a.ticks_per_sec <= 0:
        p.error("--k richiede un intero >= 1 e --ticks-per-sec un numero > 0")
    try:
        levels = [int(x) for x in a.concurrency.split(",") if x.strip()]
    except ValueError:
        p.error("--concurrency richiede interi separati da virgole")
    if not levels or min(levels) < 1:
        p.error("--concurrency richiede interi >= 1")
    out = run(
        a.base_url, a.model, levels, a.shared_prefix_tokens, a.tail_tokens, a.max_tokens, a.constraint, a.agents, a.k, a.ticks_per_sec,
        a.requests_per_level, a.flavor, a.api_key, a.seed, a.timeout,
    )
    rows = [Row(**r) for r in out["rows"]]
    print(f"server: {out['flavor']}  modello: {out['model']}  token/parola: {out['tokens_per_word']:.2f}")
    print(format_table(rows))
    if "best_warm" in out:
        b = out["best_warm"]
        print(f"\nmigliore (caldo): concorrenza {b['concurrency']}, {b['req_per_s']:.1f} req/s -> ~{b['sustainable_agents']:.0f} agenti sostenibili a K={a.k}, {a.ticks_per_sec} tick/s")
    if "capacity_check" in out:
        c = out["capacity_check"]
        print(f"{c['agents']} agenti richiedono {c['required_req_per_s']:.1f} req/s: {'OK' if c['feasible'] else 'INSUFFICIENTE'} (margine x{c['headroom']:.2f}; K minimo = {c['max_k_for_agents']:.1f})")
    safe = _json_safe(out)
    print("\n" + json.dumps(safe, indent=2, allow_nan=False))
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(safe, f, indent=2, allow_nan=False)
    return out


if __name__ == "__main__":  # pragma: no cover
    main()
