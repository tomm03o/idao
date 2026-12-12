"""Generazione del terreno: quota, mare, fiumi, stagni, roccia, grotte,
giacimenti di sale, anomalie magnetiche, distribuzione delle sostanze base.

Tutto è deterministico dato il generatore. Il terreno statico viene generato
una volta; maree e piene modificano solo il livello del mare effettivo (vedi
`sky.py`) senza toccare queste mappe.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .config import TerrainConfig, ChemistryConfig

# Tipi di cella (uint8)
LAND, ROCK, CAVE, SEA, RIVER, POND = 0, 1, 2, 3, 4, 5
CELL_NAMES = ("land", "rock", "cave", "sea", "river", "pond")

# 8 vicini in ordine fisso (dy, dx): N, NE, E, SE, S, SW, W, NW
NEIGHBORS = np.array(
    [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)], dtype=np.int64
)


def smooth_noise(rng: np.random.Generator, size: int, base_cells: int, octaves: int,
                 persistence: float) -> np.ndarray:
    """Rumore frattale di valore con interpolazione smoothstep, normalizzato in [0,1]."""
    out = np.zeros((size, size), dtype=np.float64)
    amp, total = 1.0, 0.0
    coords = np.linspace(0.0, 1.0, size, endpoint=False) + 0.5 / size
    for o in range(octaves):
        cells = base_cells * (2 ** o)
        if cells > size:
            break
        lattice = rng.random((cells + 1, cells + 1))
        p = coords * cells
        i0 = np.floor(p).astype(np.int64)
        t = p - i0
        t = t * t * (3.0 - 2.0 * t)
        i1 = i0 + 1
        # bilineare separabile: prima righe poi colonne
        a = lattice[i0][:, i0] * (1 - t)[None, :] + lattice[i0][:, i1] * t[None, :]
        b = lattice[i1][:, i0] * (1 - t)[None, :] + lattice[i1][:, i1] * t[None, :]
        layer = a * (1 - t)[:, None] + b * t[:, None]
        out += amp * layer
        total += amp
        amp *= persistence
    out /= total
    out -= out.min()
    rng_ = out.max()
    if rng_ > 0:
        out /= rng_
    return out


def priority_flood(height: np.ndarray, ocean: np.ndarray) -> np.ndarray:
    """Riempie le depressioni (Barnes et al. 2014). Le celle oceano e il bordo
    sono le sorgenti di drenaggio. Restituisce la quota riempita."""
    h, w = height.shape
    filled = height.copy()
    closed = np.zeros_like(ocean, dtype=bool)
    heap: list[tuple[float, int, int]] = []
    border = np.zeros_like(ocean)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    seeds = np.argwhere(ocean | border)
    for y, x in seeds:
        closed[y, x] = True
        heapq.heappush(heap, (float(filled[y, x]), int(y), int(x)))
    eps = 1e-7
    while heap:
        z, y, x = heapq.heappop(heap)
        for dy, dx in NEIGHBORS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not closed[ny, nx]:
                closed[ny, nx] = True
                if filled[ny, nx] <= z:
                    filled[ny, nx] = z + eps
                heapq.heappush(heap, (float(filled[ny, nx]), int(ny), int(nx)))
    return filled


def flow_accumulation(filled: np.ndarray, ocean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """D8 sul DEM riempito. Restituisce (accumulo, indice del ricevente piatto, -1 se pozzo)."""
    h, w = filled.shape
    n = h * w
    flat = filled.ravel()
    best_drop = np.zeros(n)
    receiver = np.full(n, -1, dtype=np.int64)
    ys, xs = np.divmod(np.arange(n), w)
    for k, (dy, dx) in enumerate(NEIGHBORS):
        ny, nx = ys + dy, xs + dx
        valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        nidx = np.where(valid, ny * w + nx, 0)
        dist = np.sqrt(dy * dy + dx * dx)
        drop = np.where(valid, (flat - flat[nidx]) / dist, -np.inf)
        better = drop > best_drop
        best_drop = np.where(better, drop, best_drop)
        receiver = np.where(better, nidx, receiver)
    receiver[ocean.ravel()] = -1
    order = np.argsort(-flat, kind="stable")
    acc = np.ones(n)
    for i in order:
        r = receiver[i]
        if r >= 0:
            acc[r] += acc[i]
    return acc.reshape(h, w), receiver


@dataclass
class Terrain:
    size: int
    height: np.ndarray        # float32 [0,1]
    sea_level: float
    cell: np.ndarray          # uint8 tipi di cella (a livello medio del mare)
    flow: np.ndarray          # accumulo di drenaggio
    stagnation: np.ndarray    # [0,1] solo sulle celle d'acqua dolce ferma
    fertility: np.ndarray     # [0,1] suolo coltivabile
    salt: np.ndarray          # giacimenti di sale minerale (unità per cella)
    salt_capacity: np.ndarray
    magnetic_angle: np.ndarray  # radianti, direzione del campo magnetico locale
    substances: np.ndarray    # (n_base, H, W) concentrazioni delle sostanze base
    substance_capacity: np.ndarray
    water_mask: np.ndarray    # bool, acqua a livello medio
    rock_mask: np.ndarray     # bool, roccia o grotta (per il canale del campo)
    anomaly_centers: np.ndarray

    def in_bounds(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        return (y >= 0) & (y < self.size) & (x >= 0) & (x < self.size)


def generate_terrain(cfg: TerrainConfig, chem: ChemistryConfig,
                     rng: np.random.Generator) -> Terrain:
    n = cfg.size
    base = smooth_noise(rng, n, cfg.noise_base_cells, cfg.noise_octaves, cfg.noise_persistence)
    # Profilo continentale: abbassa i bordi così il mare circonda una massa di terra.
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1)
    edge = np.minimum.reduce([yy, 1 - yy, xx, 1 - xx])
    continental = np.clip(edge * 4.0, 0.0, 1.0) ** 0.6
    height = 0.65 * base + 0.35 * continental * base + 0.15 * continental
    height = (height - height.min()) / (height.max() - height.min())

    sea_level = float(np.quantile(height, cfg.sea_fraction))
    ocean = height <= sea_level

    filled = priority_flood(height, ocean)
    depth = filled - height
    acc, _ = flow_accumulation(filled, ocean)

    rock_level = float(np.quantile(height[~ocean], cfg.rock_height_quantile))
    cell = np.full((n, n), LAND, dtype=np.uint8)
    cell[height >= rock_level] = ROCK
    pond = (~ocean) & (depth > cfg.pond_min_depth)
    river = (~ocean) & (~pond) & (acc >= cfg.river_accumulation)
    cell[pond] = POND
    cell[river] = RIVER
    cell[ocean] = SEA

    # Grotte: celle rocciose con quota localmente concava, campionate.
    rock_cells = np.argwhere(cell == ROCK)
    n_caves = int(len(rock_cells) * cfg.cave_density)
    if n_caves > 0:
        idx = rng.choice(len(rock_cells), size=n_caves, replace=False)
        cy, cx = rock_cells[idx].T
        cell[cy, cx] = CAVE

    # Ristagno: stagni poco attraversati dal drenaggio ristagnano di più.
    stagnation = np.zeros((n, n), dtype=np.float32)
    stagnation[pond] = (1.0 / (1.0 + acc[pond] / cfg.river_accumulation)).astype(np.float32)

    water = (cell == SEA) | (cell == RIVER) | (cell == POND)
    rockm = (cell == ROCK) | (cell == CAVE)

    # Fertilità: suolo con umidità (vicinanza all'acqua dolce) e quota moderata.
    fresh = (cell == RIVER) | (cell == POND)
    wet = _blur(fresh.astype(np.float64), radius=6, iterations=3)
    wet = wet / max(wet.max(), 1e-9)
    fert_noise = smooth_noise(rng, n, 16, 4, 0.5)
    fertility = np.clip(0.35 * fert_noise + 0.85 * wet + 0.15 * (1 - height), 0, 1)
    fertility[(cell != LAND)] = 0.0
    fertility = fertility.astype(np.float32)

    # Sale: giacimenti su roccia o costa, lontani dalle zone più fertili.
    salt_cap = np.zeros((n, n), dtype=np.float32)
    coast = (_blur(ocean.astype(np.float64), 1, 1) > 0) & ~ocean
    candidates = np.argwhere((rockm | coast) & (fertility < 0.4))
    if len(candidates) == 0:
        candidates = np.argwhere(~water)
    centers = candidates[rng.choice(len(candidates), size=min(cfg.salt_deposits, len(candidates)),
                                    replace=False)]
    r = cfg.salt_deposit_radius
    for cy, cx in centers:
        y0, y1 = max(0, cy - r), min(n, cy + r + 1)
        x0, x1 = max(0, cx - r), min(n, cx + r + 1)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        d = np.sqrt((gy - cy) ** 2 + (gx - cx) ** 2)
        salt_cap[y0:y1, x0:x1] = np.maximum(salt_cap[y0:y1, x0:x1],
                                            np.clip(1.0 - d / (r + 1), 0, 1) * 3.0)
    salt_cap[water] = 0.0

    # Campo magnetico: nord globale (angolo 0) deviato dalle rocce magnetiche.
    anomalies_idx = np.argwhere(rockm)
    if len(anomalies_idx) >= cfg.magnetic_anomalies:
        anomaly_centers = anomalies_idx[rng.choice(len(anomalies_idx), cfg.magnetic_anomalies,
                                                   replace=False)]
    else:
        anomaly_centers = np.zeros((0, 2), dtype=np.int64)
    mag = np.zeros((n, n))
    gy, gx = np.mgrid[0:n, 0:n]
    for (ay, ax) in anomaly_centers:
        strength = rng.uniform(0.6, 1.4) * rng.choice([-1, 1])
        d2 = (gy - ay) ** 2 + (gx - ax) ** 2
        mag += strength * (np.pi / 2) * np.exp(-d2 / (2 * 10.0 ** 2))
    magnetic_angle = np.mod(mag + np.pi, 2 * np.pi) - np.pi

    # Sostanze base: ogni sostanza ha un'affinità per tipo di cella e una
    # distribuzione spaziale liscia propria. Le affinità sono leggi nascoste.
    nb = chem.n_base
    affinity = rng.dirichlet(np.ones(6) * 0.6, size=nb)  # (nb, 6 tipi di cella)
    subs = np.zeros((nb, n, n), dtype=np.float32)
    for s in range(nb):
        field = smooth_noise(rng, n, 8, 5, 0.55)
        field = np.clip((field - 0.35) / 0.65, 0, 1) ** 1.5
        aff = affinity[s][cell]
        subs[s] = (chem.base_abundance * 2.0 * field * aff * 3.0).astype(np.float32)

    return Terrain(
        size=n, height=height.astype(np.float32), sea_level=sea_level, cell=cell,
        flow=acc.astype(np.float32), stagnation=stagnation, fertility=fertility,
        salt=salt_cap.copy(), salt_capacity=salt_cap, magnetic_angle=magnetic_angle.astype(np.float32),
        substances=subs, substance_capacity=subs.copy(), water_mask=water, rock_mask=rockm,
        anomaly_centers=anomaly_centers,
    )


def _blur(a: np.ndarray, radius: int, iterations: int) -> np.ndarray:
    """Box blur separabile ripetuto (approssima un gaussiano), bordi a zero."""
    out = a.astype(np.float64)
    k = 2 * radius + 1
    for _ in range(iterations):
        pad = np.pad(out, ((radius, radius), (0, 0)))
        c = np.cumsum(pad, axis=0)
        c = np.vstack([np.zeros((1, c.shape[1])), c])
        out = (c[k:] - c[:-k]) / k
        pad = np.pad(out, ((0, 0), (radius, radius)))
        c = np.cumsum(pad, axis=1)
        c = np.hstack([np.zeros((c.shape[0], 1)), c])
        out = (c[:, k:] - c[:, :-k]) / k
    return out


blur = _blur
