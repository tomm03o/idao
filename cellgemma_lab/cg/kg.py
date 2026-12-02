"""Parse kg_sentences.json into the gene-gene functional network it encodes.

Each value is '<GENE>\n' followed by lines 'A functional B' that describe the local
neighbourhood (ego network + edges among neighbours) of GENE. Union over all genes gives
the full undirected functional-interaction graph the model was conditioned on.
"""
from __future__ import annotations

import json
from functools import lru_cache

from .paths import MODEL_DIR


@lru_cache(maxsize=1)
def sentences() -> dict[str, str]:
    return json.loads((MODEL_DIR / "kg_sentences.json").read_text())


@lru_cache(maxsize=1)
def edges() -> set[tuple[str, str]]:
    E: set[tuple[str, str]] = set()
    for text in sentences().values():
        for line in text.splitlines()[1:]:
            parts = line.split()
            if len(parts) == 3 and parts[1] == "functional":
                a, b = parts[0].upper(), parts[2].upper()
                if a != b:
                    E.add((a, b) if a < b else (b, a))
    return E


@lru_cache(maxsize=1)
def adjacency() -> dict[str, set[str]]:
    adj: dict[str, set[str]] = {}
    for a, b in edges():
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj
