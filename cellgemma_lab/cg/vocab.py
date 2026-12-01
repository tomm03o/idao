"""Gene-token vocabulary of CellGemma (20K HGNC symbols appended as single tokens)."""
from __future__ import annotations

from functools import lru_cache

from transformers import AutoTokenizer

from .paths import MODEL_DIR

BASE_VOCAB = 262144  # Gemma 4 base vocabulary; everything above was added by CellGemma


@lru_cache(maxsize=1)
def tokenizer():
    return AutoTokenizer.from_pretrained(str(MODEL_DIR))


@lru_cache(maxsize=1)
def gene_tokens() -> dict[str, int]:
    """symbol -> token id for every added (non-special, non-'unused') token above the base vocab."""
    vocab = tokenizer().get_vocab()
    out = {}
    for tok, i in vocab.items():
        if i >= BASE_VOCAB and not tok.startswith("<"):
            out[tok] = i
    return out


def sign_token_ids() -> dict[str, list[int]]:
    v = tokenizer().get_vocab()
    return {"+": [v["+"], v["▁+"]], "-": [v["-"], v["▁-"]]}
