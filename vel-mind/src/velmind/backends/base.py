"""Interfaccia unica dei backend di generazione.

Tre famiglie, stessa interfaccia:

* server OpenAI-compatibili (vLLM, llama.cpp server, Ollama /v1, LM Studio,
  API OpenAI): ``backends.openai_compat.OpenAICompatBackend``
* API Anthropic Messages: ``backends.anthropic_api.AnthropicBackend``
* locale in-process con accesso ai pesi (soft token, attivazioni, LoRA per
  individuo): ``backends.hf_local.HFLocalBackend`` — l'unico che supporta la
  modalità *latente* del documento (iniezione di vettori nel flusso interno).

Il batching è responsabilità del backend: ``generate_batch`` riceve molte
richieste e le esegue con la massima concorrenza supportata, restituendo i
risultati nello stesso ordine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class Constraint:
    """Vincolo di decodifica.

    * ``kind="regex"``: l'uscita deve soddisfare ``pattern`` (vLLM
      ``guided_regex``; llama.cpp via GBNF generata da regex semplice).
    * ``kind="choice"``: l'uscita è una delle ``choices`` (vLLM
      ``guided_choice``; altrimenti scoring per logprob).
    Un backend che non supporta il vincolo lo ignora e lo segnala in
    ``Capabilities``: il decoder lato client convalida comunque l'uscita.
    """

    kind: str
    pattern: str | None = None
    choices: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("regex", "choice"):
            raise ValueError(self.kind)
        if self.kind == "regex" and not self.pattern:
            raise ValueError("regex richiede pattern")
        if self.kind == "choice" and not self.choices:
            raise ValueError("choice richiede choices")


@dataclass
class GenRequest:
    """Una richiesta di completamento (modello base: continuazione di testo)."""

    request_id: str
    prompt: str
    max_tokens: int = 32
    temperature: float = 0.8
    top_p: float = 1.0
    stop: tuple[str, ...] = ()
    seed: int | None = None
    constraint: Constraint | None = None
    logprobs: int = 0  # top-k logprob per token generato (0 = off)
    lora: str | None = None  # nome dell'adapter (lignaggio) se supportato
    cache_key: str | None = None  # id agente: affinità per prefix cache
    # solo backend locale latente: vettori iniettati ([n, d]) e posizione di inserimento
    soft_tokens: "object | None" = None
    soft_positions: tuple[int, ...] = ()
    capture_layer: int | None = None  # se settato, restituisce gli stati nascosti
    capture_positions: tuple[int, ...] = ()


@dataclass
class GenResult:
    request_id: str
    text: str = ""
    finish_reason: str = "stop"  # "stop" | "length" | "error"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    token_logprobs: list[dict[str, float]] | None = None  # per token generato: {token: logprob}
    hidden: "object | None" = None  # [n_pos, d] se capture_layer
    latency_s: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.finish_reason != "error"


@dataclass(frozen=True)
class Capabilities:
    guided_regex: bool = False
    guided_choice: bool = False
    logprobs: bool = False
    lora: bool = False
    prefix_cache: bool = False
    soft_tokens: bool = False
    hidden_capture: bool = False
    max_concurrency: int = 32
    context_window: int = 4096


@runtime_checkable
class Backend(Protocol):
    name: str
    capabilities: Capabilities

    def generate_batch(self, requests: Sequence[GenRequest]) -> list[GenResult]:
        """Esegue le richieste (ordine preservato). Non solleva per errori
        per-richiesta: li riporta in ``GenResult.error``."""
        ...

    def close(self) -> None: ...


@dataclass
class UsageMeter:
    """Contabilità cumulativa dei token e della latenza (per costo e benchmark)."""

    requests: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    latency_s: float = 0.0
    batches: int = 0
    by_tag: dict[str, int] = field(default_factory=dict)

    def add(self, r: GenResult) -> None:
        self.requests += 1
        self.errors += 0 if r.ok else 1
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.cached_tokens += r.cached_tokens
        self.latency_s += r.latency_s

    @property
    def cache_hit_rate(self) -> float:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens else 0.0
