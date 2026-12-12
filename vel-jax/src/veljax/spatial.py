"""Strumenti spaziali in JAX, equivalenti a `vel.spatial` (stessa semantica ai bordi).

Le somme in finestra usano differenze di cumulate *separabili* su una griglia con
bordo di zeri: niente tabella integrale 2D, quindi niente cancellazione numerica
in float32 su somme di grandezza ~1e5.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from vel.terrain import NEIGHBORS as _NB

NEIGHBORS = jnp.asarray(_NB, jnp.int32)                      # (8, 2) N, NE, E, SE, S, SW, W, NW
MOVES = jnp.asarray(np.vstack([np.zeros((1, 2), np.int64), _NB]), jnp.int32)  # (9, 2)
# angolo bussola di ciascuna direzione: atan2(-dy, dx)
COMPASS = jnp.asarray(np.arctan2(-_NB[:, 0], _NB[:, 1]), jnp.float32)


def flat(y, x, n: int):
    return y * n + x


def density(y, x, mask, n: int, weights=None):
    """Conteggio (o somma di pesi) per cella delle entità con mask vero."""
    idx = jnp.where(mask, flat(y, x, n), n * n)
    w = jnp.ones(y.shape, jnp.float32) if weights is None else weights.astype(jnp.float32)
    return jnp.zeros(n * n, jnp.float32).at[idx].add(w, mode="drop").reshape(n, n)


def one_per_cell(y, x, mask, n: int):
    """Griglia piatta con l'indice di un'entità per cella (-1 se vuota). A parità di
    cella vince l'indice più alto, come l'assegnazione con indici ripetuti di numpy."""
    idx = jnp.where(mask, flat(y, x, n), n * n)
    return jnp.full(n * n, -1, jnp.int32).at[idx].max(jnp.arange(y.shape[0], dtype=jnp.int32), mode="drop")


def _window_sum_axis(a, k: int, axis: int):
    c = jnp.cumsum(a, axis=axis)
    zero = jnp.zeros_like(jnp.take(c, jnp.arange(1), axis=axis))
    c = jnp.concatenate([zero, c], axis=axis)
    m = a.shape[axis]
    return jnp.take(c, jnp.arange(k, m + 1), axis=axis) - jnp.take(c, jnp.arange(0, m + 1 - k), axis=axis)


def box_grid(grid, r: int, reach: int):
    """G[y+reach, x+reach] = somma di grid nella finestra (2r+1)^2 centrata in (y, x),
    tagliata ai bordi, per y, x in [-reach, n-1+reach]."""
    g = jnp.pad(grid.astype(jnp.float32), r + reach)
    k = 2 * r + 1
    return _window_sum_axis(_window_sum_axis(g, k, 0), k, 1)


def directional_sums(G, y, x, reach: int):
    """(M, 9): somma in finestra centrata a `reach` celle in ciascuna delle 9 mosse."""
    yy = y[:, None] + MOVES[None, :, 0] * reach + reach
    xx = x[:, None] + MOVES[None, :, 1] * reach + reach
    return G[yy, xx]


def walkable_argmax(walk, y, x, score):
    n = walk.shape[0]
    ny = jnp.clip(y[:, None] + MOVES[None, :, 0], 0, n - 1)
    nx = jnp.clip(x[:, None] + MOVES[None, :, 1], 0, n - 1)
    s = jnp.where(walk[ny, nx], score, -jnp.inf)
    return jnp.argmax(s, axis=1)


def clip_move(y, x, moves, n: int):
    return (jnp.clip(y + MOVES[moves, 0], 0, n - 1), jnp.clip(x + MOVES[moves, 1], 0, n - 1))


def box_mean3(grid):
    """`vel.terrain.blur(grid, 1, 1)`: media 3x3 separabile con bordo di zeri."""
    return box_grid(grid, 1, 0) / 9.0


def max3(mask):
    """Vero se una cella del vicinato 3x3 (tagliato ai bordi) è vera."""
    return box_grid(mask.astype(jnp.float32), 1, 0) > 0


def wrap_angle(a):
    return (a + jnp.pi) % (2 * jnp.pi) - jnp.pi


def rank_within_groups(group, prio, active, n_groups: int):
    """Rango (0, 1, ...) di ciascun attivo tra gli attivi dello stesso gruppo,
    in ordine di priorità crescente. Riproduce l'ordine casuale sequenziale del
    mondo numpy: chi ha rango r agisce dopo r compagni nella stessa cella."""
    N = group.shape[0]
    g = jnp.where(active, group, n_groups)
    key = g.astype(jnp.int32) * N + prio.astype(jnp.int32)
    order = jnp.argsort(key)
    gs = g[order]
    pos = jnp.arange(N, dtype=jnp.int32)
    new = jnp.concatenate([jnp.array([True]), gs[1:] != gs[:-1]])
    start = jnp.maximum.accumulate(jnp.where(new, pos, 0))
    rank_sorted = pos - start
    return jnp.zeros(N, jnp.int32).at[order].set(rank_sorted)
