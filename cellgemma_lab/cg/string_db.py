"""STRING v12 (human) as an independent, channel-resolved prior-knowledge graph.

Channels: neighborhood, fusion, cooccurence, coexpression, experimental, database, textmining, combined.
`graph(channel, min_score)` returns {approved symbol: {neighbour: score}}. Symbols harmonised through HGNC.
Used (1) to audit where CellGemma's KG comes from, (2) as leak-controlled views: 'database' (curated complexes
and pathways) and 'experimental' (physical interaction assays) cannot contain Perturb-seq response similarity.
"""
from __future__ import annotations

import gzip
from functools import lru_cache

from .genes import to_approved
from .paths import DATA_DIR

ROOT = DATA_DIR / "string"
CHANNELS = ["neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database", "textmining", "combined_score"]


@lru_cache(maxsize=1)
def _names() -> dict[str, str]:
    out = {}
    with gzip.open(ROOT / "info.txt.gz", "rt") as f:
        next(f)
        for line in f:
            pid, name = line.split("\t")[:2]
            a = to_approved(name)
            if a:
                out[pid] = a
    return out


@lru_cache(maxsize=1)
def _table():
    """One pass over the 140 MB file: symbol pairs + all channel scores (cached as npz)."""
    import numpy as np

    f = ROOT / "parsed.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return list(z["names"]), z["a"], z["b"], z["S"]
    names = _names()
    sym, ia, ib, rows = {}, [], [], []
    with gzip.open(ROOT / "links_detailed.txt.gz", "rt") as fh:
        next(fh)
        for line in fh:
            parts = line.split()
            x, y = names.get(parts[0]), names.get(parts[1])
            if not x or not y or x == y:
                continue
            ia.append(sym.setdefault(x, len(sym)))
            ib.append(sym.setdefault(y, len(sym)))
            rows.append([int(v) for v in parts[2:]])
    inv = [None] * len(sym)
    for k, v in sym.items():
        inv[v] = k
    a, b, S = np.array(ia, np.int32), np.array(ib, np.int32), np.array(rows, np.int16)
    np.savez(f, names=np.array(inv), a=a, b=b, S=S)
    return inv, a, b, S


@lru_cache(maxsize=16)
def graph(channel: str = "combined_score", min_score: int = 400) -> dict[str, dict[str, int]]:
    names, a, b, S = _table()
    col = S[:, CHANNELS.index(channel)]
    keep = col >= max(min_score, 1)
    g: dict[str, dict[str, int]] = {}
    for x, y, s in zip(a[keep], b[keep], col[keep]):
        g.setdefault(names[x], {})[names[y]] = int(s)
    return g
