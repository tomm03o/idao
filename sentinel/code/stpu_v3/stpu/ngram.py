"""Baseline n-gram (Kneser-Ney interpolato, ordine 3) sul campo ``event``.

Criterio di passaggio dello stadio A (documento Sentinel v5): la perplexity del modello sul
prossimo event_name, su host mai visti, deve battere questa baseline sugli STESSI target:
posizioni 1..len-1 di ogni finestra, contesto limitato alla finestra.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class KneserNeyTrigram:
    def __init__(self, vocab_size: int, discount: float = 0.75):
        self.V = vocab_size
        self.D = discount

    def fit(self, events: np.ndarray, valid: np.ndarray) -> "KneserNeyTrigram":
        tri, bi = Counter(), Counter()
        for seq, v in zip(events, valid):
            s = seq[v].tolist()
            for j in range(1, len(s)):
                bi[(s[j - 1], s[j])] += 1
                if j >= 2:
                    tri[(s[j - 2], s[j - 1], s[j])] += 1
        self.tri, self.bi = tri, bi
        self.tri_ctx = Counter()
        self.tri_types = Counter()
        for (a, b, _), c in tri.items():
            self.tri_ctx[(a, b)] += c
            self.tri_types[(a, b)] += 1
        self.bi_ctx = Counter()
        self.bi_types = Counter()
        for (a, _), c in bi.items():
            self.bi_ctx[a] += c
            self.bi_types[a] += 1
        # probabilità di continuazione KN per l'unigramma
        cont = Counter(w for (_, w) in bi)
        total = sum(cont.values())
        self.p_cont = defaultdict(float, {w: c / total for w, c in cont.items()})
        self.p_floor = 1.0 / self.V
        return self

    def _p_uni(self, w: int) -> float:
        # interpolazione con l'uniforme per non dare mai probabilità zero
        return 0.99 * self.p_cont[w] + 0.01 * self.p_floor

    def _p_bi(self, a: int, w: int) -> float:
        n = self.bi_ctx.get(a, 0)
        if n == 0:
            return self._p_uni(w)
        c = self.bi.get((a, w), 0)
        lam = self.D * self.bi_types[a] / n
        return max(c - self.D, 0.0) / n + lam * self._p_uni(w)

    def prob(self, a: int | None, b: int, w: int) -> float:
        if a is None:
            return self._p_bi(b, w)
        n = self.tri_ctx.get((a, b), 0)
        if n == 0:
            return self._p_bi(b, w)
        c = self.tri.get((a, b, w), 0)
        lam = self.D * self.tri_types[(a, b)] / n
        return max(c - self.D, 0.0) / n + lam * self._p_bi(b, w)

    def nll(self, events: np.ndarray, valid: np.ndarray) -> tuple[float, int]:
        """Somma della NLL (nat) e numero di target, sulle posizioni 1..len-1 di ogni finestra."""
        tot, n = 0.0, 0
        for seq, v in zip(events, valid):
            s = seq[v].tolist()
            for j in range(1, len(s)):
                p = self.prob(s[j - 2] if j >= 2 else None, s[j - 1], s[j])
                tot -= math.log(p)
                n += 1
        return tot, n

    def perplexity(self, events: np.ndarray, valid: np.ndarray) -> float:
        tot, n = self.nll(events, valid)
        return math.exp(tot / max(n, 1))
