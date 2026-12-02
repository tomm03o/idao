"""Canonical, leakage-safe splits used by every SRL experiment.

Fixed BEFORE looking at any result. Two families:
  * unseen-perturbation: stable hash of the perturbed gene symbol -> train 80 / val 10 / test 10. A gene is in
    the same split in every dataset and cell line, so information about a test gene can never enter training
    through another dataset (the cross-context task T2 is evaluated separately and says so).
  * unseen-module: perturbed genes are clustered into functional modules (connected components of the KG
    restricted to strongly connected perturbed genes, via label propagation); whole modules go to test.
    This is the hard split: no complex partner of a test gene is ever trained on.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache


def gene_split(gene: str) -> str:
    h = int(hashlib.md5(("cellgemma-srl:" + gene.upper()).encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else ("val" if h == 1 else "train")


@lru_cache(maxsize=4)
def module_split(genes: tuple[str, ...], min_shared: int = 3, seed: int = 0) -> dict[str, str]:
    """Label-propagation modules on the KG among `genes`; ~10% of modules (by gene count) go to test, ~10% to val."""
    import numpy as np

    from cg import kg

    adj = kg.adjacency()
    gs = [g for g in genes]
    idx = {g: i for i, g in enumerate(gs)}
    nb = [[idx[x] for x in adj.get(g, ()) if x in idx] for g in gs]
    label = list(range(len(gs)))
    rng = np.random.default_rng(seed)
    for _ in range(30):
        changed = 0
        for i in rng.permutation(len(gs)):
            if len(nb[i]) < 1:
                continue
            counts: dict[int, int] = {}
            for j in nb[i]:
                counts[label[j]] = counts.get(label[j], 0) + 1
            best = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))
            if best[1] >= min(min_shared, len(nb[i])) and best[0] != label[i]:
                label[i] = best[0]
                changed += 1
        if not changed:
            break
    mods: dict[int, list[int]] = {}
    for i, l in enumerate(label):
        mods.setdefault(l, []).append(i)
    order = sorted(mods, key=lambda l: int(hashlib.md5(f"mod{l}:{gs[mods[l][0]]}".encode()).hexdigest(), 16))
    out, n, tot = {}, 0, len(gs)
    for l in order:
        frac = n / tot
        s = "test" if frac < 0.10 else ("val" if frac < 0.20 else "train")
        for i in mods[l]:
            out[gs[i]] = s
        n += len(mods[l])
    return out
