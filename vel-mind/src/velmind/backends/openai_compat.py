"""Backend per server compatibili con l'API OpenAI ``/v1/completions``.

Server supportati (rilevati da ``probe()`` o forzati con ``flavor``):

``vllm``
    vLLM ``vllm serve``. Output strutturato: dalla v0.12.0 i campi ``guided_*``
    sono stati **rimossi** a favore di ``structured_outputs`` (``{"regex": ...}``,
    ``{"choice": [...]}``); sotto la 0.12 si usano ancora ``guided_regex`` /
    ``guided_choice``. Il backend sceglie in base a ``/version`` (se ignota usa il
    formato nuovo). Multi-LoRA: ``model`` = nome dell'adapter (``--lora-modules``).
    ``cached_tokens`` da ``usage.prompt_tokens_details.cached_tokens``.
``llamacpp``
    ``llama-server``. Vincoli tramite ``grammar`` (GBNF; le regex sono convertite
    con :mod:`velmind.backends.regex_gbnf`), ``cache_prompt`` sempre attivo,
    affinità di slot best-effort con ``id_slot``. ``cached_tokens`` da
    ``timings.cache_n``. Nota: nessuna verifica contro un server reale è stata
    possibile nel container di sviluppo; i nomi dei campi seguono la
    documentazione ufficiale (``grammar``, ``cache_prompt``, ``timings``).
``ollama``
    Endpoint ``/v1/completions`` di Ollama: nessun vincolo di decodifica, nessuna
    metrica di cache. Il decoder client convalida l'uscita.
``openai``
    API OpenAI o server generico: solo logprobs.

Tutto il traffico HTTP usa ``http.client`` con una connessione keep-alive per
thread. Gli errori per-richiesta finiscono in ``GenResult.error``.
"""
from __future__ import annotations

import http.client
import json
import os
import random
import socket
import ssl
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .base import Capabilities, GenRequest, GenResult, UsageMeter
from .regex_gbnf import RegexSyntaxError, choices_to_gbnf, to_gbnf

RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504, 529})


# ---------------------------------------------------------------------------
# Infrastruttura HTTP condivisa (usata anche da anthropic_api)
# ---------------------------------------------------------------------------
class HttpError(Exception):
    def __init__(self, status: int, message: str, retry_after: float | None = None):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.retry_after = retry_after


def _ssl_context() -> ssl.SSLContext:
    cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if cafile and os.path.exists(cafile):
        return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


def _parse_version(v: str) -> tuple[int, ...]:
    out = []
    for part in v.split("+")[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


class HttpPool:
    """Una connessione keep-alive per thread, con supporto proxy HTTP(S) da ambiente."""

    def __init__(self, base_url: str, timeout_s: float, headers: dict[str, str] | None = None):
        u = urllib.parse.urlsplit(base_url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"base_url non valido: {base_url!r}")
        self.scheme = u.scheme
        self.host = u.hostname
        self.port = u.port or (443 if u.scheme == "https" else 80)
        self.prefix = u.path.rstrip("/")
        self.timeout_s = timeout_s
        self.headers = {"Content-Type": "application/json", "Accept": "application/json", **(headers or {})}
        self._local = threading.local()
        self._all: list[http.client.HTTPConnection] = []
        self._lock = threading.Lock()
        self._ctx = _ssl_context() if self.scheme == "https" else None
        self._proxy = self._find_proxy()

    def _find_proxy(self) -> urllib.parse.SplitResult | None:
        if self.host in ("localhost", "127.0.0.1", "::1") or self.host.startswith("127."):
            return None  # il loopback non passa mai da un proxy
        try:
            if urllib.request.proxy_bypass(self.host):
                return None
        except Exception:  # noqa: BLE001
            pass
        proxies = urllib.request.getproxies()
        p = proxies.get(self.scheme)
        if not p:
            return None
        if "://" not in p:
            p = "http://" + p
        return urllib.parse.urlsplit(p)

    def _new_conn(self) -> http.client.HTTPConnection:
        if self._proxy is not None:
            ph, pp = self._proxy.hostname, self._proxy.port or 8080
            if self.scheme == "https":
                conn: http.client.HTTPConnection = http.client.HTTPSConnection(ph, pp, timeout=self.timeout_s, context=self._ctx)
                th: dict[str, str] = {}
                if self._proxy.username:
                    import base64

                    cred = f"{urllib.parse.unquote(self._proxy.username)}:{urllib.parse.unquote(self._proxy.password or '')}"
                    th["Proxy-Authorization"] = "Basic " + base64.b64encode(cred.encode()).decode()
                conn.set_tunnel(self.host, self.port, headers=th)
            else:
                conn = http.client.HTTPConnection(ph, pp, timeout=self.timeout_s)
        elif self.scheme == "https":
            conn = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout_s, context=self._ctx)
        else:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        with self._lock:
            self._all.append(conn)
        return conn

    def _conn(self) -> http.client.HTTPConnection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = self._new_conn()
            self._local.conn = c
        return c

    def _drop(self) -> None:
        c = getattr(self._local, "conn", None)
        if c is not None:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
            self._local.conn = None

    def _target(self, path: str) -> str:
        t = self.prefix + path
        if self._proxy is not None and self.scheme == "http":
            return f"http://{self.host}:{self.port}{t}"
        return t

    def request(self, method: str, path: str, body: dict | None = None, extra_headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
        """Una singola richiesta (senza retry). Solleva OSError/HTTPException per errori di trasporto."""
        data = json.dumps(body).encode() if body is not None else None
        headers = dict(self.headers)
        if extra_headers:
            headers.update(extra_headers)
        for attempt in (0, 1):
            conn = self._conn()
            try:
                conn.request(method, self._target(path), body=data, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                if hdrs.get("connection", "").lower() == "close":
                    self._drop()
                return resp.status, hdrs, raw
            except (http.client.RemoteDisconnected, http.client.BadStatusLine, ConnectionResetError, BrokenPipeError):
                # connessione keep-alive scaduta lato server: riprova subito una volta su connessione nuova
                self._drop()
                if attempt == 1:
                    raise
            except BaseException:
                self._drop()
                raise
        raise AssertionError("unreachable")

    def close(self) -> None:
        with self._lock:
            conns, self._all = self._all, []
        for c in conns:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass


def error_message(raw: bytes) -> str:
    try:
        j = json.loads(raw)
    except Exception:  # noqa: BLE001
        return raw[:300].decode("utf-8", "replace")
    if isinstance(j, dict):
        e = j.get("error", j)
        if isinstance(e, dict):
            return str(e.get("message") or e)[:500]
        return str(e)[:500]
    return str(j)[:300]


def post_with_retry(
    pool: HttpPool,
    path: str,
    body: dict,
    *,
    retries: int,
    backoff_s: float,
    backoff_max_s: float,
    sleep: Callable[[float], None] = time.sleep,
    extra_headers: dict[str, str] | None = None,
) -> dict:
    """POST JSON con retry esponenziale+jitter su 429/5xx/timeout/errori di rete.

    Solleva ``HttpError`` (status>0 per errori HTTP, 0 per trasporto) se esaurisce i tentativi.
    """
    last: HttpError | None = None
    for attempt in range(retries + 1):
        retry_after: float | None = None
        try:
            status, hdrs, raw = pool.request("POST", path, body, extra_headers)
            if 200 <= status < 300:
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as e:
                    raise HttpError(status, f"risposta non JSON: {e}") from e
            ra = hdrs.get("retry-after")
            if ra:
                try:
                    retry_after = float(ra)
                except ValueError:
                    retry_after = None
            last = HttpError(status, error_message(raw), retry_after)
            if status not in RETRY_STATUS:
                raise last
        except HttpError as e:
            if e.status not in RETRY_STATUS:
                raise
            last = e
        except (socket.timeout, TimeoutError) as e:
            last = HttpError(0, f"timeout: {e}")
        except (OSError, http.client.HTTPException) as e:
            last = HttpError(0, f"errore di rete: {type(e).__name__}: {e}")
        if attempt >= retries:
            break
        delay = min(backoff_max_s, backoff_s * (2**attempt)) * random.uniform(0.5, 1.5)
        if retry_after is not None:
            delay = max(delay, min(retry_after, backoff_max_s * 4))
        sleep(delay)
    assert last is not None
    raise last


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------
@dataclass
class ProbeInfo:
    flavor: str
    version: str | None = None
    models: tuple[str, ...] = ()
    context_window: int | None = None
    total_slots: int | None = None
    healthy: bool = False


_FLAVOR_CAPS: dict[str, dict[str, Any]] = {
    "vllm": dict(guided_regex=True, guided_choice=True, logprobs=True, lora=True, prefix_cache=True),
    "llamacpp": dict(guided_regex=True, guided_choice=True, logprobs=True, lora=False, prefix_cache=True),
    "ollama": dict(guided_regex=False, guided_choice=False, logprobs=False, lora=False, prefix_cache=False),
    "openai": dict(guided_regex=False, guided_choice=False, logprobs=True, lora=False, prefix_cache=False),
}


class OpenAICompatBackend:
    """Backend per ``/v1/completions`` con pool di thread e connessioni keep-alive.

    ``flavor='auto'`` interroga il server alla prima chiamata (o con ``probe()``).
    ``structured_style``: ``'auto' | 'structured_outputs' | 'guided'`` (solo vLLM).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        flavor: str = "auto",
        max_concurrency: int = 32,
        timeout_s: float = 60.0,
        retries: int = 3,
        backoff_s: float = 0.25,
        backoff_max_s: float = 8.0,
        structured_style: str = "auto",
        context_window: int | None = None,
        slot_affinity: bool = True,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if flavor not in ("auto", "vllm", "llamacpp", "ollama", "openai"):
            raise ValueError(f"flavor sconosciuto: {flavor}")
        if structured_style not in ("auto", "structured_outputs", "guided"):
            raise ValueError(structured_style)
        if max_concurrency < 1:
            raise ValueError("max_concurrency >= 1")
        self.name = f"openai_compat[{flavor}]"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.flavor = flavor
        self.max_concurrency = max_concurrency
        self.retries = retries
        self.backoff_s = backoff_s
        self.backoff_max_s = backoff_max_s
        self.structured_style = structured_style
        self.slot_affinity = slot_affinity
        self._sleep = sleep
        self._ctx_override = context_window
        key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        # I path /props, /version, /health stanno alla radice: togliamo un eventuale /v1 finale.
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self._v1 = "/v1"
        self.pool = HttpPool(root, timeout_s, headers)
        self.meter = UsageMeter()
        self.probe_info: ProbeInfo | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._executor_n = 0
        self._lock = threading.Lock()
        self._probed = False
        self._set_caps(flavor if flavor != "auto" else "openai", None)

    # ------------------------------------------------------------ probe ----
    def _get_json(self, path: str) -> Any | None:
        try:
            status, _, raw = self.pool.request("GET", path)
        except (OSError, http.client.HTTPException):
            return None
        if status != 200:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw.decode("utf-8", "replace")

    def probe(self) -> ProbeInfo:
        """Rileva flavor, versione, modelli, finestra di contesto, slot. Non solleva mai."""
        models_j = self._get_json(f"{self._v1}/models")
        models: list[str] = []
        ctx: int | None = None
        owned: set[str] = set()
        if isinstance(models_j, dict):
            for m in models_j.get("data", []) or []:
                if isinstance(m, dict) and "id" in m:
                    models.append(str(m["id"]))
                    owned.add(str(m.get("owned_by", "")).lower())
                    if ctx is None and isinstance(m.get("max_model_len"), int):
                        ctx = m["max_model_len"]
                    meta = m.get("meta")
                    if ctx is None and isinstance(meta, dict) and isinstance(meta.get("n_ctx_train"), int):
                        ctx = meta["n_ctx_train"]
        props = self._get_json("/props")
        version_j = self._get_json("/version")
        ollama_v = self._get_json("/api/version")
        health = self._get_json("/health")
        flavor = "openai"
        version: str | None = None
        slots: int | None = None
        if isinstance(props, dict) and ("default_generation_settings" in props or "total_slots" in props):
            flavor = "llamacpp"
            slots = props.get("total_slots") if isinstance(props.get("total_slots"), int) else None
            dgs = props.get("default_generation_settings")
            if isinstance(dgs, dict):
                n_ctx = dgs.get("n_ctx") or (dgs.get("params") or {}).get("n_ctx")
                if isinstance(n_ctx, int):
                    ctx = n_ctx
            bi = props.get("build_info")
            version = str(bi) if bi else None
        elif isinstance(version_j, dict) and "version" in version_j and ("vllm" in owned or ollama_v is None):
            flavor = "vllm"
            version = str(version_j["version"])
        elif isinstance(ollama_v, dict) and "version" in ollama_v:
            flavor = "ollama"
            version = str(ollama_v["version"])
        elif "vllm" in owned:
            flavor = "vllm"
        info = ProbeInfo(
            flavor=flavor,
            version=version,
            models=tuple(models),
            context_window=ctx,
            total_slots=slots,
            healthy=health is not None or bool(models),
        )
        self.probe_info = info
        self._probed = True
        if self.flavor == "auto":
            self._set_caps(flavor, info)
        else:
            self._set_caps(self.flavor, info)
        return info

    def _set_caps(self, flavor: str, info: ProbeInfo | None) -> None:
        base = dict(_FLAVOR_CAPS[flavor])
        conc = self.max_concurrency
        if flavor == "llamacpp" and info and info.total_slots:
            conc = min(conc, max(1, info.total_slots))
        ctx = self._ctx_override or (info.context_window if info and info.context_window else 4096)
        if flavor == "vllm" and info and len(info.models) <= 1:
            base["lora"] = True  # multi-LoRA si attiva con --enable-lora; non rilevabile con certezza
        self._effective_flavor = flavor
        self.capabilities = Capabilities(
            guided_regex=base["guided_regex"],
            guided_choice=base["guided_choice"],
            logprobs=base["logprobs"],
            lora=base["lora"],
            prefix_cache=base["prefix_cache"],
            soft_tokens=False,
            hidden_capture=False,
            max_concurrency=conc,
            context_window=ctx,
        )
        self.name = f"openai_compat[{flavor}]"

    # ---------------------------------------------------------- request ----
    def _use_guided_style(self) -> bool:
        if self.structured_style == "guided":
            return True
        if self.structured_style == "structured_outputs":
            return False
        v = _parse_version(self.probe_info.version) if self.probe_info and self.probe_info.version else ()
        return bool(v) and v < (0, 12)

    def build_body(self, r: GenRequest) -> dict:
        """Costruisce il corpo JSON per ``/v1/completions`` (pubblico per i test)."""
        flavor = self._effective_flavor
        body: dict[str, Any] = {
            "model": r.lora or self.model,
            "prompt": r.prompt,
            "max_tokens": r.max_tokens,
            "temperature": r.temperature,
            "top_p": r.top_p,
            "n": 1,
            "stream": False,
        }
        if r.stop:
            body["stop"] = list(r.stop)
        if r.seed is not None:
            body["seed"] = r.seed
        if r.logprobs > 0 and self.capabilities.logprobs:
            body["logprobs"] = r.logprobs
        c = r.constraint
        if c is not None:
            if flavor == "vllm":
                if self._use_guided_style():
                    if c.kind == "regex":
                        body["guided_regex"] = c.pattern
                    else:
                        body["guided_choice"] = list(c.choices)
                else:
                    body["structured_outputs"] = {"regex": c.pattern} if c.kind == "regex" else {"choice": list(c.choices)}
            elif flavor == "llamacpp":
                try:
                    body["grammar"] = to_gbnf(c.pattern) if c.kind == "regex" else choices_to_gbnf(c.choices)
                except RegexSyntaxError:
                    pass  # regex fuori sottoinsieme: nessun vincolo lato server, il decoder valida
            # ollama/openai: ignorato, il decoder client convalida
        if flavor == "llamacpp":
            body["cache_prompt"] = True
            slots = self.probe_info.total_slots if self.probe_info else None
            if self.slot_affinity and slots and r.cache_key is not None:
                body["id_slot"] = _stable_hash(r.cache_key) % slots
        return body

    @staticmethod
    def parse_response(r: GenRequest, j: dict, latency: float) -> GenResult:
        ch = (j.get("choices") or [{}])[0]
        usage = j.get("usage") or {}
        timings = j.get("timings") or {}
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        if cached is None:
            cached = timings.get("cache_n")
        if cached is None:
            cached = usage.get("cached_tokens", 0)
        prompt_tokens = usage.get("prompt_tokens")
        if prompt_tokens is None:
            prompt_tokens = (timings.get("prompt_n") or 0) + (timings.get("cache_n") or 0)
        completion_tokens = usage.get("completion_tokens")
        if completion_tokens is None:
            completion_tokens = timings.get("predicted_n") or 0
        lp = ch.get("logprobs")
        token_lps = None
        if isinstance(lp, dict) and lp.get("tokens"):
            toks = lp["tokens"]
            tl = lp.get("token_logprobs") or [None] * len(toks)
            top = lp.get("top_logprobs") or [None] * len(toks)
            token_lps = []
            for t, l, d in zip(toks, tl, top):
                entry = dict(d) if isinstance(d, dict) else {}
                if l is not None and t not in entry:
                    entry[t] = l
                token_lps.append(entry)
        fr = ch.get("finish_reason") or "stop"
        return GenResult(
            request_id=r.request_id,
            text=ch.get("text", ""),
            finish_reason=fr if fr in ("stop", "length") else "stop",
            prompt_tokens=int(prompt_tokens or 0),
            completion_tokens=int(completion_tokens or 0),
            cached_tokens=int(cached or 0),
            token_logprobs=token_lps,
            latency_s=latency,
        )

    def _one(self, r: GenRequest) -> GenResult:
        t0 = time.perf_counter()
        try:
            j = post_with_retry(
                self.pool,
                f"{self._v1}/completions",
                self.build_body(r),
                retries=self.retries,
                backoff_s=self.backoff_s,
                backoff_max_s=self.backoff_max_s,
                sleep=self._sleep,
            )
            return self.parse_response(r, j, time.perf_counter() - t0)
        except HttpError as e:
            return GenResult(request_id=r.request_id, finish_reason="error", error=str(e), latency_s=time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001 - mai eccezioni per-richiesta
            return GenResult(request_id=r.request_id, finish_reason="error", error=f"{type(e).__name__}: {e}", latency_s=time.perf_counter() - t0)

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            n = self.capabilities.max_concurrency
            if self._executor is None or self._executor_n != n:
                if self._executor is not None:
                    self._executor.shutdown(wait=True)
                self._executor = ThreadPoolExecutor(max_workers=n, thread_name_prefix="velmind-http")
                self._executor_n = n
            return self._executor

    def generate_batch(self, requests: Sequence[GenRequest]) -> list[GenResult]:
        if not requests:
            return []
        if self.flavor == "auto" and not self._probed:
            self.probe()
        # Ordina per (cache_key, prefisso) così le richieste con prefisso comune partono adiacenti
        order = sorted(range(len(requests)), key=lambda i: (requests[i].cache_key or "", requests[i].prompt[:256]))
        ex = self._get_executor()
        futures = {i: ex.submit(self._one, requests[i]) for i in order}
        results: list[GenResult] = [futures[i].result() for i in range(len(requests))]
        self.meter.batches += 1
        for r in results:
            self.meter.add(r)
        return results

    def close(self) -> None:
        with self._lock:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
        self.pool.close()


def _stable_hash(s: str) -> int:
    h = 1469598103934665603
    for ch in s.encode():
        h = ((h ^ ch) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


__all__ = ["OpenAICompatBackend", "ProbeInfo", "HttpPool", "HttpError", "post_with_retry", "error_message"]
