"""Backend deterministici per test ed esperimenti senza modello."""
from __future__ import annotations

from typing import Callable, Sequence

from .base import Capabilities, GenRequest, GenResult


class ScriptedBackend:
    """Risponde con ``fn(request) -> str``. Conta i token a parole (stima)."""

    name = "scripted"
    capabilities = Capabilities(
        guided_regex=True, guided_choice=True, logprobs=False, lora=True, prefix_cache=True, max_concurrency=10_000, context_window=1 << 20
    )

    def __init__(self, fn: Callable[[GenRequest], str]):
        self.fn = fn
        self.calls: list[GenRequest] = []

    def generate_batch(self, requests: Sequence[GenRequest]) -> list[GenResult]:
        out = []
        for r in requests:
            self.calls.append(r)
            text = self.fn(r)
            out.append(
                GenResult(
                    request_id=r.request_id,
                    text=text,
                    finish_reason="stop",
                    prompt_tokens=max(1, len(r.prompt.split())),
                    completion_tokens=max(1, len(text.split())),
                )
            )
        return out

    def close(self) -> None:  # noqa: D401
        return None
