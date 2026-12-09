"""Kubelka-Munk optics for layered, mixed pigments.

Absorption K and scattering S per unit pigment amount in RGB. Watercolor values
are the ones published by Curtis, Anderson, Seims, Fleischer & Salesin,
"Computer-Generated Watercolor", SIGGRAPH 1997 (Fig. 5). Graphite, carbon ink
and titanium white are initial estimates to be refined by
``painterbot.calibration.fit_pigments`` from photographs of swatches painted by
the real machine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from numba import njit, prange


@dataclass(frozen=True)
class Pigment:
    name: str
    K: Tuple[float, float, float]
    S: Tuple[float, float, float]
    density: float = 0.02      # rho: deposition rate (Curtis)
    staining: float = 3.0      # omega: resistance to lifting (Curtis)
    granulation: float = 0.3   # gamma: settles into paper valleys (Curtis)


PIGMENTS: Dict[str, Pigment] = {p.name: p for p in [
    Pigment("quinacridone_rose", (0.22, 1.47, 0.57), (0.05, 0.003, 0.03), 0.02, 5.5, 0.1),
    Pigment("indian_red", (0.46, 1.07, 1.50), (1.28, 0.38, 0.21), 0.05, 7.0, 0.6),
    Pigment("cadmium_yellow", (0.10, 0.36, 3.45), (0.97, 0.65, 0.007), 0.05, 3.0, 0.4),
    Pigment("hookers_green", (1.62, 0.61, 1.64), (0.01, 0.012, 0.003), 0.09, 1.0, 0.3),
    Pigment("cerulean_blue", (1.52, 0.32, 0.25), (0.06, 0.26, 0.40), 0.01, 1.0, 0.8),
    Pigment("burnt_umber", (0.74, 1.54, 2.10), (0.09, 0.09, 0.004), 0.09, 9.3, 0.9),
    Pigment("cadmium_red", (0.14, 1.08, 1.68), (0.77, 0.015, 0.018), 0.02, 1.0, 0.4),
    Pigment("brilliant_orange", (0.13, 0.81, 3.45), (0.005, 0.009, 0.007), 0.01, 1.0, 0.1),
    Pigment("hansa_yellow", (0.06, 0.21, 1.78), (0.50, 0.88, 0.009), 0.06, 1.0, 0.1),
    Pigment("phthalo_green", (1.55, 0.47, 0.63), (0.01, 0.05, 0.035), 0.02, 1.0, 0.1),
    Pigment("french_ultramarine", (0.86, 0.86, 0.06), (0.005, 0.005, 0.09), 0.01, 1.0, 0.9),
    Pigment("interference_lilac", (0.08, 0.11, 0.07), (1.25, 0.42, 1.43), 0.08, 1.0, 0.1),
    # non-Curtis media (initial estimates, calibrate):
    Pigment("graphite", (1.10, 1.10, 1.12), (0.30, 0.30, 0.30), 1.0, 1e6, 0.0),
    Pigment("carbon_black", (4.0, 4.0, 4.1), (0.02, 0.02, 0.02), 0.08, 20.0, 0.0),
    Pigment("titanium_white", (0.02, 0.025, 0.04), (4.5, 4.5, 4.4), 0.05, 1.0, 0.2),
]}


class PigmentSet:
    """The ordered set of pigments that exist in one simulation (paint wells + tool media)."""

    def __init__(self, names: Sequence[str]):
        seen: List[str] = []
        for n in names:
            if n not in PIGMENTS:
                raise KeyError(f"unknown pigment {n}")
            if n not in seen:
                seen.append(n)
        self.names = seen
        self.index = {n: i for i, n in enumerate(seen)}
        P = [PIGMENTS[n] for n in seen]
        self.K = np.array([p.K for p in P], dtype=np.float64)          # (P,3)
        self.S = np.array([p.S for p in P], dtype=np.float64)          # (P,3)
        self.density = np.array([p.density for p in P])
        self.staining = np.array([p.staining for p in P])
        self.granulation = np.array([p.granulation for p in P])

    def __len__(self) -> int:
        return len(self.names)


@njit(cache=True, fastmath=True)
def _km_layer(Kx, Sx):
    """Reflectance and transmittance of a layer with total absorption Kx and scattering Sx."""
    if Sx < 1e-6:
        return 0.0, np.exp(-Kx)
    a = 1.0 + Kx / Sx
    b = np.sqrt(a * a - 1.0)
    bs = b * Sx
    if bs > 30.0:  # optically thick: T -> 0, R -> R_inf
        return 1.0 / (a + b), 0.0
    sh = np.sinh(bs)
    ch = np.cosh(bs)
    c = a * sh + b * ch
    return sh / c, b / c


@njit(cache=True, parallel=True, fastmath=True)
def render_km(deposit, layer_top, suspended, water, K, S, paper_rgb, wet_darkening):
    """Composite the per-pixel layer stack over the paper.

    deposit:   (L,P,H,W) pigment amount per glazing layer
    layer_top: (H,W) index of the current (top) layer
    suspended: (P,H,W) pigment still carried by surface water (rendered as the top layer)
    water:     (H,W) surface water depth (wet paper is slightly darker)
    """
    L, P, H, W = deposit.shape
    out = np.empty((H, W, 3))
    for y in prange(H):
        for x in range(W):
            top = layer_top[y, x]
            for c in range(3):
                R = paper_rgb[c]
                for l in range(top + 2):
                    Kx = 0.0
                    Sx = 0.0
                    if l <= top:
                        for p in range(P):
                            d = deposit[l, p, y, x]
                            if d > 0.0:
                                Kx += d * K[p, c]
                                Sx += d * S[p, c]
                    else:
                        for p in range(P):
                            g = suspended[p, y, x]
                            if g > 0.0:
                                Kx += g * K[p, c]
                                Sx += g * S[p, c]
                    if Kx + Sx < 1e-7:
                        continue
                    R1, T1 = _km_layer(Kx, Sx)
                    R = R1 + T1 * T1 * R / (1.0 - R1 * R)
                wd = water[y, x]
                if wd > 0.0:
                    R *= 1.0 - wet_darkening * min(wd, 1.0)
                out[y, x, c] = R
    return out


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1 / 2.4) - 0.055)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    srgb = np.clip(srgb, 0.0, 1.0)
    return np.where(srgb <= 0.04045, srgb / 12.92, np.power((srgb + 0.055) / 1.055, 2.4))


def to_uint8(linear_rgb: np.ndarray) -> np.ndarray:
    return (linear_to_srgb(linear_rgb) * 255.0 + 0.5).astype(np.uint8)


_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def linear_rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    xyz = rgb @ _M_RGB2XYZ.T / _WHITE
    eps = 216 / 24389
    kap = 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kap * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def mix_color(amounts: Dict[str, float], paper_rgb=(0.93, 0.92, 0.88)) -> np.ndarray:
    """Linear RGB of a single uniform layer of the given pigment amounts over paper (palette preview)."""
    ps = PigmentSet(list(amounts))
    d = np.array([amounts[n] for n in ps.names])
    out = np.empty(3)
    for c in range(3):
        R1, T1 = _km_layer(float(d @ ps.K[:, c]), float(d @ ps.S[:, c]))
        out[c] = R1 + T1 * T1 * paper_rgb[c] / (1 - R1 * paper_rgb[c])
    return out
