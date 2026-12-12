"""Teoria dell'informazione su etichette discrete, con correzione per permutazione.

L'MI plug-in e' distorta verso l'alto con molti cluster e pochi campioni
(bias ~ (|M|-1)(|R|-1)/(2 N ln 2) bit): ogni valore riportato qui accompagna
un null per permutazione, mai l'MI grezza da sola.
"""
from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np

from .stats import permutation_p, z_vs_null


def encode(labels: Sequence[Hashable]) -> np.ndarray:
    """Etichette qualsiasi (anche tuple) -> interi 0..K-1."""
    lab = list(labels)
    if lab and isinstance(lab[0], (int, np.integer)) and not isinstance(lab[0], bool):
        _, inv = np.unique(np.asarray(lab), return_inverse=True)
        return inv.astype(np.int64)
    table: dict[Hashable, int] = {}
    out = np.empty(len(lab), dtype=np.int64)
    for i, v in enumerate(lab):
        out[i] = table.setdefault(v, len(table))
    return out


def joint(*cols: Sequence[Hashable]) -> np.ndarray:
    """Etichetta congiunta di piu' colonne."""
    n = len(cols[0])
    return encode([tuple(c[i] for c in cols) for i in range(n)])


def contingency(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x, y = encode(x), encode(y)
    kx, ky = int(x.max()) + 1, int(y.max()) + 1
    return np.bincount(x * ky + y, minlength=kx * ky).reshape(kx, ky).astype(float)


def entropy_counts(c: np.ndarray) -> float:
    c = np.asarray(c, dtype=float).ravel()
    s = c.sum()
    if s <= 0:
        return 0.0
    p = c[c > 0] / s
    return float(-(p * np.log2(p)).sum())


def entropy(labels: Sequence[Hashable]) -> float:
    x = encode(labels)
    return entropy_counts(np.bincount(x))


def mutual_info(x: Sequence[Hashable], y: Sequence[Hashable]) -> float:
    """MI plug-in in bit."""
    c = contingency(np.asarray(x) if not isinstance(x, np.ndarray) else x,
                    np.asarray(y) if not isinstance(y, np.ndarray) else y)
    return mi_from_table(c)


def mi_from_table(c: np.ndarray) -> float:
    n = c.sum()
    if n <= 0:
        return 0.0
    pxy = c / n
    px = pxy.sum(1, keepdims=True)
    py = pxy.sum(0, keepdims=True)
    nz = pxy > 0
    return float((pxy[nz] * np.log2(pxy[nz] / (px @ py)[nz])).sum())


def nmi(x: Sequence[Hashable], y: Sequence[Hashable], how: str = "sqrt") -> float:
    """MI normalizzata. how: 'sqrt' = I/sqrt(H(x)H(y)), 'min', 'mean'."""
    hx, hy = entropy(x), entropy(y)
    mi = mutual_info(x, y)
    den = {"sqrt": np.sqrt(hx * hy), "min": min(hx, hy), "mean": 0.5 * (hx + hy)}[how]
    return float(mi / den) if den > 1e-12 else 0.0


def perm_mi(
    x: Sequence[Hashable],
    y: Sequence[Hashable],
    rng: np.random.Generator,
    n_perm: int = 200,
) -> dict[str, float]:
    """MI osservata contro il null ottenuto permutando y. Ritorna mi, null_mean, null_sd, z, p,
    excess = mi - null_mean (la quantita' da riportare), nmi_excess normalizzata."""
    xe, ye = encode(x), encode(y)
    mi = mutual_info(xe, ye)
    null = np.empty(n_perm)
    for b in range(n_perm):
        null[b] = mutual_info(xe, rng.permutation(ye))
    hx, hy = entropy(xe), entropy(ye)
    den = np.sqrt(hx * hy)
    excess = mi - float(null.mean())
    return {
        "mi": mi,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)) if n_perm > 1 else 0.0,
        "z": z_vs_null(mi, null),
        "p": permutation_p(mi, null),
        "excess": excess,
        "nmi_excess": float(excess / den) if den > 1e-12 else 0.0,
        "h_x": hx,
        "h_y": hy,
    }


def kl_div(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(p, float), eps, None)
    q = np.clip(np.asarray(q, float), eps, None)
    p, q = p / p.sum(), q / q.sum()
    return float((p * np.log2(p / q)).sum())


def js_div(p: np.ndarray, q: np.ndarray) -> float:
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)


def shannon(p: np.ndarray) -> float:
    p = np.asarray(p, float)
    p = p[p > 0]
    p = p / p.sum()
    return float(-(p * np.log2(p)).sum())


def mutual_info_mixture(ps: np.ndarray) -> float:
    """I(M;A) con M uniforme sulle righe di ps (n_msg x n_actions): H(media) - media(H).
    E' la forma del CIC di Lowe et al. per un singolo contesto."""
    ps = np.asarray(ps, float)
    ps = ps / ps.sum(axis=1, keepdims=True)
    return shannon(ps.mean(axis=0)) - float(np.mean([shannon(r) for r in ps]))
