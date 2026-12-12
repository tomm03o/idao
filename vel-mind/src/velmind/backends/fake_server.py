"""Server HTTP reale per testare i backend senza un modello.

È **infrastruttura di test**, non un backend di produzione: parla davvero HTTP/1.1
con keep-alive (``ThreadingHTTPServer``), espone gli endpoint di vLLM, llama.cpp,
Ollama o OpenAI (``flavor``) e calcola la risposta con una funzione iniettata.
Simula ciò che i backend devono saper gestire: prefix cache con ``cached_tokens``
(LRU di prefissi a livello di parola, a blocchi), vincoli di decodifica
(``structured_outputs``/``guided_*`` per vLLM, ``grammar`` GBNF per llama.cpp),
LoRA come nomi di modello, latenza configurabile e iniezione di guasti
(429 con Retry-After, 500, timeout, connessione chiusa).

Con ``strict_constraints=True`` (default) il server risponde 500 se la funzione
viola il vincolo ricevuto: così un test fallisce se la funzione o il backend
trasmettono male il vincolo, invece di passare per caso.
"""
from __future__ import annotations

import json
import re
import socket
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from .base import Constraint


# ---------------------------------------------------------------------------
# GBNF (sottoinsieme emesso da regex_gbnf) -> regex Python, per validare ``grammar``
# ---------------------------------------------------------------------------
def gbnf_to_regex(gbnf: str) -> str:
    """Traduce una grammatica ``root ::= ...`` del sottoinsieme di regex_gbnf in regex ``re``."""
    line = gbnf.strip().splitlines()[0]
    if "::=" not in line:
        raise ValueError("GBNF senza '::='")
    src = line.split("::=", 1)[1].strip()
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < len(src) and src[pos] == " ":
            pos += 1

    def parse_alt() -> str:
        nonlocal pos
        opts = [parse_seq()]
        skip_ws()
        while pos < len(src) and src[pos] == "|":
            pos += 1
            opts.append(parse_seq())
            skip_ws()
        return "|".join(opts)

    def parse_seq() -> str:
        nonlocal pos
        out = []
        skip_ws()
        while pos < len(src) and src[pos] not in "|)":
            out.append(parse_item())
            skip_ws()
        return "".join(out)

    def parse_item() -> str:
        nonlocal pos
        c = src[pos]
        if c == '"':
            pos += 1
            lit = []
            while src[pos] != '"':
                if src[pos] == "\\":
                    pos += 1
                    e = src[pos]
                    if e == "x":
                        lit.append(chr(int(src[pos + 1 : pos + 3], 16)))
                        pos += 3
                        continue
                    lit.append({"n": "\n", "r": "\r", "t": "\t"}.get(e, e))
                else:
                    lit.append(src[pos])
                pos += 1
            pos += 1
            atom = "(?:" + re.escape("".join(lit)) + ")"
        elif c == "[":
            pos += 1
            neg = src[pos] == "^"
            if neg:
                pos += 1
            body = []
            while src[pos] != "]":
                if src[pos] == "\\":
                    pos += 1
                    e = src[pos]
                    if e == "x":
                        body.append(re.escape(chr(int(src[pos + 1 : pos + 3], 16))))
                        pos += 3
                        continue
                    body.append(re.escape({"n": "\n", "r": "\r", "t": "\t"}.get(e, e)))
                elif src[pos] == "-":
                    body.append("-")
                else:
                    body.append(re.escape(src[pos]))
                pos += 1
            pos += 1
            atom = "[" + ("^" if neg else "") + "".join(body) + "]"
        elif c == "(":
            pos += 1
            inner = parse_alt()
            skip_ws()
            assert src[pos] == ")"
            pos += 1
            atom = "(?:" + inner + ")"
        else:
            raise ValueError(f"GBNF non riconosciuto in posizione {pos}: {src[pos:pos+10]!r}")
        while pos < len(src) and src[pos] in "*+?":
            atom = atom + src[pos]
            pos += 1
        return atom

    out = parse_alt()
    if pos != len(src):
        raise ValueError(f"GBNF non consumato: {src[pos:]!r}")
    return out


# ---------------------------------------------------------------------------
@dataclass
class FakeRequest:
    """Ciò che la funzione di risposta riceve."""

    body: dict
    prompt: str
    model: str
    max_tokens: int
    constraint: Constraint | None
    stop: tuple[str, ...]
    system: str | None = None  # solo endpoint /v1/messages


@dataclass
class Fault:
    kind: str  # "429" | "500" | "timeout" | "drop"
    retry_after: float | None = None
    sleep_s: float = 0.0


class PrefixCache:
    """LRU di sequenze di parole; ``lookup`` restituisce il prefisso comune più lungo in blocchi."""

    def __init__(self, capacity: int = 256, block: int = 1):
        self.capacity = capacity
        self.block = max(1, block)
        self._seqs: OrderedDict[tuple[str, ...], None] = OrderedDict()
        self._lock = threading.Lock()

    def lookup_and_store(self, words: list[str]) -> int:
        t = tuple(words)
        best = 0
        with self._lock:
            for s in self._seqs:
                n = 0
                for a, b in zip(s, t):
                    if a != b:
                        break
                    n += 1
                if n > best:
                    best = n
            self._seqs[t] = None
            self._seqs.move_to_end(t)
            while len(self._seqs) > self.capacity:
                self._seqs.popitem(last=False)
        return (best // self.block) * self.block


class _Httpd(ThreadingHTTPServer):
    # il default (5) fa scartare i SYN quando un client apre decine di connessioni insieme:
    # la richiesta riparte dopo la ritrasmissione (~1 s) e la coda della latenza è tutta artefatto
    request_queue_size = 1024
    daemon_threads = True


class FakeCompletionServer:
    def __init__(
        self,
        fn: Callable[[FakeRequest], str],
        *,
        flavor: str = "vllm",
        version: str = "0.14.0",
        models: tuple[str, ...] = ("base",),
        latency_s: float = 0.0,
        per_token_s: float = 0.0,
        cache_block: int = 1,
        cache_capacity: int = 256,
        strict_constraints: bool = True,
        context_window: int = 4096,
        total_slots: int = 4,
        host: str = "127.0.0.1",
        port: int = 0,
        api_key: str | None = None,
    ):
        if flavor not in ("vllm", "llamacpp", "ollama", "openai"):
            raise ValueError(flavor)
        self.fn = fn
        self.flavor = flavor
        self.version = version
        self.models = models
        self.latency_s = latency_s
        self.per_token_s = per_token_s
        self.cache = PrefixCache(cache_capacity, cache_block)
        self.strict = strict_constraints
        self.context_window = context_window
        self.total_slots = total_slots
        self.api_key = api_key
        self._faults: deque[Fault] = deque()
        self._lock = threading.Lock()
        self.requests: list[dict] = []  # corpi ricevuti
        self.headers_seen: list[dict[str, str]] = []
        self.completed = 0
        self._inflight = 0
        self.max_inflight = 0
        self.connections = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            # intestazioni e corpo escono in due write: senza TCP_NODELAY Nagle + ACK ritardato del
            # client aggiungono ~40 ms a ogni risposta su connessione keep-alive, falsando la latenza configurata
            disable_nagle_algorithm = True

            def log_message(self, *a: Any) -> None:  # silenzioso
                return

            def setup(self) -> None:
                super().setup()
                with outer._lock:
                    outer.connections += 1

            def _send(self, status: int, payload: Any, headers: dict[str, str] | None = None) -> None:
                raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                outer._get(self)

            def do_POST(self) -> None:  # noqa: N802
                outer._post(self)

        self._httpd = _Httpd((host, port), Handler)
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------ control ----
    @property
    def url(self) -> str:
        h, p = self._httpd.server_address[:2]
        return f"http://{h}:{p}"

    def start(self) -> "FakeCompletionServer":
        self._thread = threading.Thread(target=lambda: self._httpd.serve_forever(poll_interval=0.02), daemon=True, name="fake-llm-server")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread:
            self._thread.join(timeout=5)

    def __enter__(self) -> "FakeCompletionServer":
        return self.start()

    def __exit__(self, *a: Any) -> None:
        self.stop()

    def inject(self, fault: Fault, count: int = 1) -> None:
        with self._lock:
            for _ in range(count):
                self._faults.append(fault)

    # ------------------------------------------------------------- routes ----
    def _owned_by(self) -> str:
        return {"vllm": "vllm", "llamacpp": "llamacpp", "ollama": "library", "openai": "openai"}[self.flavor]

    def _get(self, h: BaseHTTPRequestHandler) -> None:
        path = h.path.split("?")[0]
        send = h._send  # type: ignore[attr-defined]
        if path == "/v1/models":
            data = []
            for m in self.models:
                e: dict[str, Any] = {"id": m, "object": "model", "owned_by": self._owned_by()}
                if self.flavor == "vllm":
                    e["max_model_len"] = self.context_window
                if self.flavor == "llamacpp":
                    e["meta"] = {"n_ctx_train": self.context_window}
                data.append(e)
            return send(200, {"object": "list", "data": data})
        if path == "/health" and self.flavor in ("vllm", "llamacpp"):
            return send(200, {"status": "ok"})
        if path == "/version" and self.flavor == "vllm":
            return send(200, {"version": self.version})
        if path == "/props" and self.flavor == "llamacpp":
            return send(
                200,
                {"total_slots": self.total_slots, "default_generation_settings": {"n_ctx": self.context_window}, "build_info": f"b{self.version}"},
            )
        if path == "/api/version" and self.flavor == "ollama":
            return send(200, {"version": self.version})
        send(404, {"error": {"message": f"not found: {path}"}})

    def _extract_constraint(self, body: dict) -> Constraint | None:
        try:
            if self.flavor == "vllm":
                v_new = tuple(int(x) for x in self.version.split(".")[:2]) >= (0, 12)
                if v_new:
                    so = body.get("structured_outputs")
                    if isinstance(so, dict):
                        if "regex" in so:
                            return Constraint("regex", pattern=so["regex"])
                        if "choice" in so:
                            return Constraint("choice", choices=tuple(so["choice"]))
                else:
                    if "guided_regex" in body:
                        return Constraint("regex", pattern=body["guided_regex"])
                    if "guided_choice" in body:
                        return Constraint("choice", choices=tuple(body["guided_choice"]))
            elif self.flavor == "llamacpp" and body.get("grammar"):
                g = body["grammar"]
                return Constraint("regex", pattern=gbnf_to_regex(g))
        except Exception:  # noqa: BLE001
            return None
        return None

    def _post(self, h: BaseHTTPRequestHandler) -> None:
        send = h._send  # type: ignore[attr-defined]
        n = int(h.headers.get("Content-Length", "0"))
        raw = h.rfile.read(n)
        path = h.path.split("?")[0]
        with self._lock:
            self._inflight += 1
            self.max_inflight = max(self.max_inflight, self._inflight)
            fault = self._faults.popleft() if self._faults else None
        try:
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                return send(400, {"error": {"message": "invalid json"}})
            with self._lock:
                self.requests.append(body)
                self.headers_seen.append({k.lower(): v for k, v in h.headers.items()})
            if self.api_key is not None:
                auth = h.headers.get("Authorization", "")
                if auth != f"Bearer {self.api_key}" and h.headers.get("x-api-key") != self.api_key:
                    return send(401, {"error": {"message": "bad key"}})
            if fault is not None:
                if fault.kind == "429":
                    return send(429, {"error": {"message": "rate limited"}}, {"Retry-After": str(fault.retry_after if fault.retry_after is not None else 0)})
                if fault.kind == "500":
                    return send(500, {"error": {"message": "injected failure"}})
                if fault.kind == "timeout":
                    time.sleep(fault.sleep_s)
                if fault.kind == "drop":
                    h.close_connection = True
                    try:
                        h.connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    return
            if path == "/v1/completions":
                return self._completions(h, body)
            if path == "/v1/messages":
                return self._messages(h, body)
            send(404, {"error": {"message": f"not found: {path}"}})
        finally:
            with self._lock:
                self._inflight -= 1

    def _run(self, req: FakeRequest) -> tuple[str, str, int]:
        """Esegue fn, applica vincoli/stop/max_tokens. Ritorna (testo, finish_reason, n_token)."""
        text = self.fn(req)
        c = req.constraint
        if c is not None and self.strict:
            ok = (re.fullmatch(c.pattern, text, flags=re.DOTALL) is not None) if c.kind == "regex" else (text in c.choices)
            if not ok:
                raise ValueError(f"la funzione ha violato il vincolo {c.kind}: {text!r}")
        finish = "stop"
        cut = len(text)
        for s in req.stop:
            i = text.find(s)
            if s and 0 <= i < cut:
                cut = i
        text = text[:cut]
        words = text.split(" ")
        if len(text.split()) > req.max_tokens:
            text = " ".join(words[: req.max_tokens])
            finish = "length"
        return text, finish, max(1, len(text.split())) if text else 0

    def _completions(self, h: BaseHTTPRequestHandler, body: dict) -> None:
        send = h._send  # type: ignore[attr-defined]
        model = body.get("model")
        if model not in self.models:
            return send(404, {"error": {"message": f"The model `{model}` does not exist."}})
        prompt = body.get("prompt", "")
        if not isinstance(prompt, str):
            return send(400, {"error": {"message": "prompt must be a string"}})
        stop = body.get("stop") or ()
        if isinstance(stop, str):
            stop = (stop,)
        req = FakeRequest(
            body=body,
            prompt=prompt,
            model=model,
            max_tokens=int(body.get("max_tokens", 16)),
            constraint=self._extract_constraint(body),
            stop=tuple(stop),
        )
        try:
            text, finish, ntok = self._run(req)
        except Exception as e:  # noqa: BLE001
            return send(500, {"error": {"message": str(e)}})
        words = prompt.split()
        if len(words) > self.context_window:
            return send(400, {"error": {"message": "prompt too long"}})
        cached = self.cache.lookup_and_store(words)
        delay = self.latency_s + self.per_token_s * ntok
        if delay > 0:
            time.sleep(delay)
        choice: dict[str, Any] = {"index": 0, "text": text, "finish_reason": finish, "logprobs": None}
        k = body.get("logprobs")
        if k:
            toks = text.split(" ") if text else []
            choice["logprobs"] = {
                "tokens": toks,
                "token_logprobs": [-0.1] * len(toks),
                "top_logprobs": [{t: -0.1, f"~{t}": -2.5} for t in toks],
                "text_offset": [0] * len(toks),
            }
        resp: dict[str, Any] = {
            "id": "cmpl-fake",
            "object": "text_completion",
            "created": int(time.time()),
            "model": model,
            "choices": [choice],
        }
        usage = {"prompt_tokens": len(words), "completion_tokens": ntok, "total_tokens": len(words) + ntok}
        if self.flavor == "vllm":
            usage["prompt_tokens_details"] = {"cached_tokens": cached}  # type: ignore[assignment]
        resp["usage"] = usage
        if self.flavor == "llamacpp":
            resp["timings"] = {"cache_n": cached, "prompt_n": len(words) - cached, "predicted_n": ntok}
        with self._lock:
            self.completed += 1
        send(200, resp)

    def _messages(self, h: BaseHTTPRequestHandler, body: dict) -> None:
        send = h._send  # type: ignore[attr-defined]
        msgs = body.get("messages") or []
        prompt = msgs[0]["content"] if msgs and isinstance(msgs[0].get("content"), str) else ""
        stops = tuple(body.get("stop_sequences") or ())
        req = FakeRequest(
            body=body, prompt=prompt, model=body.get("model", ""), max_tokens=int(body.get("max_tokens", 16)), constraint=None, stop=stops, system=body.get("system")
        )
        try:
            text, finish, ntok = self._run(req)
        except Exception as e:  # noqa: BLE001
            return send(500, {"error": {"type": "api_error", "message": str(e)}})
        words = prompt.split()
        cached = self.cache.lookup_and_store(words)
        if self.latency_s:
            time.sleep(self.latency_s)
        with self._lock:
            self.completed += 1
        send(
            200,
            {
                "id": "msg_fake",
                "type": "message",
                "role": "assistant",
                "model": req.model,
                "content": [{"type": "text", "text": text}],
                "stop_reason": "max_tokens" if finish == "length" else "end_turn",
                "usage": {
                    "input_tokens": len(words) - cached,
                    "output_tokens": ntok,
                    "cache_read_input_tokens": cached,
                    "cache_creation_input_tokens": 0,
                },
            },
        )


__all__ = ["FakeCompletionServer", "FakeRequest", "Fault", "PrefixCache", "gbnf_to_regex"]
