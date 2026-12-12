"""Backend per l'API Anthropic Messages.

**Uso previsto: esperimenti di confronto**, non la popolazione principale.
I modelli dell'API sono *instruct*: il prompt (una continuazione di documento
per un modello base) viene incapsulato come messaggio utente con un system
prompt che chiede di restituire soltanto la continuazione. Non c'è
decodifica vincolata, né logprobs, né LoRA: i vincoli (regex/choice) sono
solo descritti nel system prompt e il decoder client deve convalidare l'uscita.
Le stop sequence vengono applicate anche lato client (l'API rifiuta quelle
fatte di soli spazi). Il modello va passato esplicitamente: nessun default.
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Sequence

from .base import Capabilities, GenRequest, GenResult, UsageMeter
from .openai_compat import HttpError, HttpPool, post_with_retry

ANTHROPIC_VERSION = "2023-06-01"

_SYSTEM = (
    "You are a text-continuation engine. The user message is a document that stops mid-way. "
    "Reply with ONLY the text that continues it, exactly as it would appear next: no preamble, "
    "no commentary, no quotation marks, no markdown fences, no repetition of the document."
)


def _system_for(r: GenRequest) -> str:
    c = r.constraint
    if c is None:
        return _SYSTEM
    if c.kind == "choice":
        return _SYSTEM + " Your continuation must be exactly one of these strings: " + " | ".join(repr(x) for x in c.choices) + "."
    return _SYSTEM + f" Your continuation must match this regular expression in full: {c.pattern}"


def _apply_stops(text: str, stops: Sequence[str]) -> tuple[str, bool]:
    cut = len(text)
    hit = False
    for s in stops:
        if not s:
            continue
        i = text.find(s)
        if 0 <= i < cut:
            cut, hit = i, True
    return text[:cut], hit


class AnthropicBackend:
    name = "anthropic"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        max_concurrency: int = 8,
        timeout_s: float = 120.0,
        retries: int = 4,
        backoff_s: float = 1.0,
        backoff_max_s: float = 30.0,
        context_window: int = 200_000,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not model:
            raise ValueError("model è obbligatorio: nessun default")
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("manca la chiave API: passa api_key o imposta ANTHROPIC_API_KEY")
        self.model = model
        self.retries = retries
        self.backoff_s = backoff_s
        self.backoff_max_s = backoff_max_s
        self._sleep = sleep
        self.capabilities = Capabilities(
            guided_regex=False,
            guided_choice=False,
            logprobs=False,
            lora=False,
            prefix_cache=True,  # prompt caching lato server esiste, ma qui non lo richiediamo esplicitamente
            soft_tokens=False,
            hidden_capture=False,
            max_concurrency=max_concurrency,
            context_window=context_window,
        )
        self.pool = HttpPool(base_url, timeout_s, {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION})
        self.meter = UsageMeter()
        self._executor = ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="velmind-anthropic")
        self._lock = threading.Lock()

    def build_body(self, r: GenRequest) -> dict:
        body: dict = {
            "model": self.model,
            "max_tokens": max(1, r.max_tokens),
            "system": _system_for(r),
            "messages": [{"role": "user", "content": r.prompt}],
            "temperature": min(1.0, max(0.0, r.temperature)),
        }
        # niente top_p: alcuni modelli rifiutano temperature e top_p insieme
        stops = [s for s in r.stop if s and s.strip()]
        if stops:
            body["stop_sequences"] = stops
        return body

    @staticmethod
    def parse_response(r: GenRequest, j: dict, latency: float) -> GenResult:
        text = "".join(b.get("text", "") for b in j.get("content", []) if isinstance(b, dict) and b.get("type") == "text")
        u = j.get("usage") or {}
        cache_read = int(u.get("cache_read_input_tokens") or 0)
        cache_create = int(u.get("cache_creation_input_tokens") or 0)
        prompt_tokens = int(u.get("input_tokens") or 0) + cache_read + cache_create
        text, hit = _apply_stops(text, r.stop)
        sr = j.get("stop_reason")
        finish = "length" if sr == "max_tokens" and not hit else "stop"
        return GenResult(
            request_id=r.request_id,
            text=text,
            finish_reason=finish,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(u.get("output_tokens") or 0),
            cached_tokens=cache_read,
            latency_s=latency,
        )

    def _one(self, r: GenRequest) -> GenResult:
        t0 = time.perf_counter()
        try:
            j = post_with_retry(
                self.pool,
                "/v1/messages",
                self.build_body(r),
                retries=self.retries,
                backoff_s=self.backoff_s,
                backoff_max_s=self.backoff_max_s,
                sleep=self._sleep,
            )
            return self.parse_response(r, j, time.perf_counter() - t0)
        except HttpError as e:
            return GenResult(request_id=r.request_id, finish_reason="error", error=str(e), latency_s=time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001
            return GenResult(request_id=r.request_id, finish_reason="error", error=f"{type(e).__name__}: {e}", latency_s=time.perf_counter() - t0)

    def generate_batch(self, requests: Sequence[GenRequest]) -> list[GenResult]:
        if not requests:
            return []
        futs = [self._executor.submit(self._one, r) for r in requests]
        res = [f.result() for f in futs]
        self.meter.batches += 1
        for r in res:
            self.meter.add(r)
        return res

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        self.pool.close()


__all__ = ["AnthropicBackend"]
