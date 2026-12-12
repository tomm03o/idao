"""Conteggio dei token per il bilancio del contesto.

Il budget del prompt si decide in token. Finché il tokenizer della lingua
inventata non esiste (fase 1) si usa ``ByteEstimator``, deterministico e
additivo per concatenazione di righe; con il modello vero si passa a
``HFTokenizer`` (conteggio esatto).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

_WORD = re.compile(r"[A-Za-z]+")
_SYMBOL = re.compile(r"[^\sA-Za-z]")


@runtime_checkable
class Tokenizer(Protocol):
    def count(self, text: str) -> int: ...


@dataclass(frozen=True)
class ByteEstimator:
    """Stima: per ogni parola ``per_word + len/chars_per_token`` token, 1 token
    per simbolo non alfabetico (punteggiatura, cifre) e ``per_newline`` per
    ogni a-capo. Tutti i termini sono additivi sul testo, quindi
    ``count(a + b) ≈ count(a) + count(b)`` (esatto se si taglia su spazi o
    a-capo); la stima per parola è arrotondata per eccesso sul totale.

    I default (0.5 token fissi + 1 token ogni 3.5 caratteri) approssimano un
    BPE di ~2k vocaboli su pseudo-parole CV(C): "kamitu" ≈ 2.2 token.
    """

    per_word: float = 0.5
    chars_per_token: float = 3.5
    per_symbol: float = 1.0
    per_newline: float = 1.0

    def count(self, text: str) -> int:
        if not text:
            return 0
        total = 0.0
        for m in _WORD.finditer(text):
            total += self.per_word + len(m.group()) / self.chars_per_token
        total += self.per_symbol * len(_SYMBOL.findall(text))
        total += self.per_newline * text.count("\n")
        return int(math.ceil(total - 1e-9))

    @classmethod
    def calibrate(cls, samples: Sequence[tuple[str, int]]) -> "ByteEstimator":
        """Stima ai minimi quadrati non negativi i coefficienti da coppie
        ``(testo, conteggio vero)`` misurate con il tokenizer reale."""
        import numpy as np

        if len(samples) < 4:
            raise ValueError("servono almeno 4 campioni")
        X = np.zeros((len(samples), 4))
        y = np.zeros(len(samples))
        for i, (t, n) in enumerate(samples):
            words = _WORD.findall(t)
            X[i] = (len(words), sum(map(len, words)), len(_SYMBOL.findall(t)), t.count("\n"))
            y[i] = n
        coef = _nnls(X, y)
        per_word, per_char, per_sym, per_nl = (float(c) for c in coef)
        return cls(
            per_word=per_word,
            chars_per_token=1.0 / per_char if per_char > 1e-9 else 1e9,
            per_symbol=per_sym,
            per_newline=per_nl,
        )


def _nnls(A: "Any", b: "Any", iters: int = 2000) -> "Any":
    """Minimi quadrati non negativi per proiezione sul gradiente (4 variabili)."""
    import numpy as np

    x = np.linalg.lstsq(A, b, rcond=None)[0].clip(min=0.0)
    L = float(np.linalg.norm(A, 2) ** 2) or 1.0
    for _ in range(iters):
        g = A.T @ (A @ x - b)
        x = (x - g / L).clip(min=0.0)
    return x


class HFTokenizer:
    """Avvolge un tokenizer HuggingFace (``encode``) per conteggi esatti.

    ``source`` è un oggetto tokenizer già costruito (qualsiasi cosa con
    ``encode(text) -> list[int]``) oppure un nome/percorso da caricare con
    ``transformers.AutoTokenizer`` (import pigro: ``transformers`` serve solo
    in questo caso).
    """

    def __init__(self, source: Any, add_special_tokens: bool = False):
        if isinstance(source, str):
            try:
                from transformers import AutoTokenizer  # import pigro
            except ImportError as e:  # pragma: no cover
                raise ImportError("HFTokenizer(str) richiede il pacchetto transformers") from e
            source = AutoTokenizer.from_pretrained(source)
        if not hasattr(source, "encode"):
            raise TypeError("il tokenizer deve avere encode(text)")
        self.tok = source
        self.add_special_tokens = add_special_tokens

    def encode(self, text: str) -> list[int]:
        try:
            ids = self.tok.encode(text, add_special_tokens=self.add_special_tokens)
        except TypeError:
            ids = self.tok.encode(text)
        return list(ids)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids))

    def count(self, text: str) -> int:
        return len(self.encode(text)) if text else 0
