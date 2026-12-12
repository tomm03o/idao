"""Strumenti spaziali vettorizzati: densità su griglia, tabelle a somma
cumulata (integral image) per somme in finestra O(1) per entità, scelta di
direzione lungo un gradiente, mappe cella -> un'entità presente.
"""
from __future__ import annotations

import numpy as np

from .terrain import NEIGHBORS

# Mosse: 0 = ferma, 1..8 = i vicini nell'ordine di NEIGHBORS.
MOVES = np.vstack([np.zeros((1, 2), dtype=np.int64), NEIGHBORS])


def density(ys: np.ndarray, xs: np.ndarray, size: int, weights: np.ndarray | None = None) -> np.ndarray:
    d = np.zeros(size * size, dtype=np.float64)
    if len(ys):
        np.add.at(d, ys * size + xs, 1.0 if weights is None else weights)
    return d.reshape(size, size)


def integral(grid: np.ndarray) -> np.ndarray:
    """Tabella (H+1, W+1) con zero in testa: S[y, x] = somma grid[:y, :x]."""
    s = np.zeros((grid.shape[0] + 1, grid.shape[1] + 1), dtype=np.float64)
    np.cumsum(np.cumsum(grid, axis=0), axis=1, out=s[1:, 1:])
    return s


def box_sum(S: np.ndarray, ys: np.ndarray, xs: np.ndarray, r: np.ndarray | int) -> np.ndarray:
    """Somma della griglia nella finestra quadrata di raggio r centrata in (ys, xs),
    tagliata ai bordi."""
    n = S.shape[0] - 1
    y0 = np.clip(ys - r, 0, n)
    y1 = np.clip(ys + r + 1, 0, n)
    x0 = np.clip(xs - r, 0, n)
    x1 = np.clip(xs + r + 1, 0, n)
    return S[y1, x1] - S[y0, x1] - S[y1, x0] + S[y0, x0]


def directional_sums(S: np.ndarray, ys: np.ndarray, xs: np.ndarray, r: np.ndarray | int,
                     reach: int | None = None) -> np.ndarray:
    """Per ogni entità, somma in finestra centrata a `reach` celle in ciascuna delle
    9 mosse (0 = sul posto). Restituisce (N, 9): un gradiente discreto."""
    if reach is None:
        reach = np.maximum(np.asarray(r) // 2, 1)
    reach = np.asarray(reach)
    out = np.empty((len(ys), 9), dtype=np.float64)
    for k, (dy, dx) in enumerate(MOVES):
        out[:, k] = box_sum(S, ys + dy * reach, xs + dx * reach, r)
    return out


def one_per_cell(ys: np.ndarray, xs: np.ndarray, size: int, candidates: np.ndarray | None = None) -> np.ndarray:
    """Griglia piatta con l'indice di un'entità per cella (-1 se vuota).
    Con `candidates` (mask) si considerano solo quelle entità."""
    g = np.full(size * size, -1, dtype=np.int64)
    idx = np.arange(len(ys))
    if candidates is not None:
        idx = idx[candidates]
    if len(idx):
        g[ys[idx] * size + xs[idx]] = idx
    return g


def clip_move(ys: np.ndarray, xs: np.ndarray, moves: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    ny = np.clip(ys + MOVES[moves, 0], 0, size - 1)
    nx = np.clip(xs + MOVES[moves, 1], 0, size - 1)
    return ny, nx


def gather_patch(grid: np.ndarray, ys: np.ndarray, xs: np.ndarray, radius: int,
                 fill: float = 0.0) -> np.ndarray:
    """Finestre (N, 2r+1, 2r+1) di una griglia 2D, con `fill` fuori dai bordi."""
    n = grid.shape[0]
    off = np.arange(-radius, radius + 1)
    py = ys[:, None, None] + off[None, :, None]
    px = xs[:, None, None] + off[None, None, :]
    valid = (py >= 0) & (py < n) & (px >= 0) & (px < n)
    vals = grid[np.clip(py, 0, n - 1), np.clip(px, 0, n - 1)]
    return np.where(valid, vals, fill)
