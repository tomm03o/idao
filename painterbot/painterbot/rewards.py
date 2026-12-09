"""Image-space objectives used as rewards.

Target reproduction uses a perceptual colour distance (CIE76 in Lab, linear-light input)
over an image pyramid plus a structure term on luminance gradients, so the agent is paid
both for blocking in the right colour masses and for getting edges where they belong.
Open-ended art rewards (aesthetics, text alignment, VLM judges) need GPU models and live
in ``painterbot.vlm.rewards``; they all plug into the same ``ImageObjective`` interface.
"""
from __future__ import annotations

from typing import Optional, Protocol

import numpy as np

from .optics import linear_rgb_to_lab, srgb_to_linear


class ImageObjective(Protocol):
    def __call__(self, canvas_linear: np.ndarray) -> float:  # lower is better
        ...


def _down2(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    img = img[:h, :w]
    return 0.25 * (img[0::2, 0::2] + img[1::2, 0::2] + img[0::2, 1::2] + img[1::2, 1::2])


def resize_linear(img: np.ndarray, size: int) -> np.ndarray:
    """Area-averaging resize of a linear-light image to (size, size) (exact for integer ratios)."""
    H, W = img.shape[:2]
    if H == size and W == size:
        return img
    ys = (np.arange(size + 1) * H / size).astype(int)
    xs = (np.arange(size + 1) * W / size).astype(int)
    c = np.cumsum(np.cumsum(np.pad(img, ((1, 0), (1, 0), (0, 0))), 0), 1)
    A = c[ys[1:]][:, xs[1:]] - c[ys[:-1]][:, xs[1:]] - c[ys[1:]][:, xs[:-1]] + c[ys[:-1]][:, xs[:-1]]
    area = (ys[1:] - ys[:-1])[:, None, None] * (xs[1:] - xs[:-1])[None, :, None]
    return A / np.maximum(area, 1)


class LabPyramidLoss:
    """Mean ΔE76 over 4 pyramid levels + gradient-structure term. Units: ΔE (≈1 = just noticeable)."""

    def __init__(self, target_srgb_u8: np.ndarray, size: int = 128, levels: int = 4, w_grad: float = 0.5):
        self.size = size
        self.levels = levels
        self.w_grad = w_grad
        t = srgb_to_linear(target_srgb_u8.astype(np.float64) / 255.0)
        self.t_pyr = self._pyramid(linear_rgb_to_lab(resize_linear(t, size)))
        self.t_grad = self._grad(self.t_pyr[0][..., 0])

    def _pyramid(self, lab):
        out = [lab]
        for _ in range(self.levels - 1):
            out.append(_down2(out[-1]))
        return out

    @staticmethod
    def _grad(L):
        gx = np.zeros_like(L)
        gy = np.zeros_like(L)
        gx[:, 1:] = L[:, 1:] - L[:, :-1]
        gy[1:, :] = L[1:, :] - L[:-1, :]
        return np.stack([gx, gy], -1)

    def __call__(self, canvas_linear: np.ndarray) -> float:
        lab = linear_rgb_to_lab(resize_linear(canvas_linear, self.size))
        pyr = self._pyramid(lab)
        de = 0.0
        for a, b in zip(pyr, self.t_pyr):
            de += float(np.mean(np.linalg.norm(a - b, axis=-1)))
        de /= self.levels
        g = self._grad(pyr[0][..., 0])
        dg = float(np.mean(np.abs(g - self.t_grad)))
        return de + self.w_grad * dg


class BlankCanvasPenalty:
    """For open-ended art episodes without a target: discourages leaving the sheet empty when no
    external aesthetic scorer is attached (used only as a fallback)."""

    def __init__(self, paper_rgb_linear: np.ndarray):
        self.paper = linear_rgb_to_lab(paper_rgb_linear[None, None, :])[0, 0]

    def __call__(self, canvas_linear: np.ndarray) -> float:
        lab = linear_rgb_to_lab(resize_linear(canvas_linear, 64))
        coverage = float(np.mean(np.linalg.norm(lab - self.paper, axis=-1) > 6.0))
        return 1.0 - coverage
