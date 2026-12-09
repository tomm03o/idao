"""Target images for the reproduction task.

``SimulatedTargets`` paints random stroke programs in a separate simulator instance and uses
the dried result as the target: every target is physically reachable by construction, which
makes it the right curriculum for RL before moving to photographs / artworks
(``ImageFolderTargets``), where the reachable set is unknown.
"""
from __future__ import annotations

import glob
import os
from dataclasses import replace
from typing import List, Optional

import numpy as np
from PIL import Image

from .config import SimConfig
from .optics import to_uint8


def random_stroke(rng: np.random.Generator, cfg: SimConfig, n_wells: int, tools=(0,), max_len: float = 0.6):
    from .strokes import Reload, Stroke
    pw, ph = cfg.layout.paper_size
    tool = int(rng.choice(tools))
    c = rng.uniform([0.1 * pw, 0.1 * ph], [0.9 * pw, 0.9 * ph])
    n = int(rng.integers(2, 5))
    step = rng.normal(0, max_len * min(pw, ph) / n, size=(n - 1, 2))
    pts = np.vstack([c, c + np.cumsum(step, 0)])
    pts = np.clip(pts, 2.0, [pw - 2.0, ph - 2.0])
    pressure = list(np.clip(rng.uniform(0.1, 1.0, size=rng.integers(1, 4)), 0, 1))
    kind = cfg.tools[tool].kind
    reload = None
    if kind == "brush":
        wells = [(int(rng.integers(n_wells)), float(rng.uniform(0.6, 2.0)))]
        if rng.random() < 0.3:
            wells.append((int(rng.integers(n_wells)), float(rng.uniform(0.3, 1.0))))
        reload = Reload(rinse=True, wells=wells, blot=float(rng.choice([0.0, 0.0, 0.5, 1.5])))
    return Stroke(tool, [tuple(p) for p in pts], pressure, float(rng.uniform(10, 80)), reload)


class SimulatedTargets:
    def __init__(self, cfg: SimConfig, n_strokes=(3, 10), tools=(0,), dry: bool = True):
        self.cfg = cfg
        self.n_strokes = n_strokes
        self.tools = tools
        self.dry = dry

    def __call__(self, rng: np.random.Generator) -> np.ndarray:
        from .machine import PaintingMachine
        from .strokes import StrokeCompiler
        m = PaintingMachine(self.cfg, rng)
        comp = StrokeCompiler(self.cfg, bed_mesh=m.bed_mesh())
        comp.current_tool = m.tool
        n_wells = sum(1 for s in self.cfg.layout.stations if s.kind == "well")
        k = int(rng.integers(self.n_strokes[0], self.n_strokes[1] + 1))
        strokes = [random_stroke(rng, self.cfg, n_wells, self.tools) for _ in range(k)]
        m.run_gcode(comp.compile(strokes))
        if self.dry:
            m.idle(600.0)
        return to_uint8(m.canvas.render_linear())[::-1].copy()


class ImageFolderTargets:
    """Photos / artworks from a folder, center-cropped to the paper aspect ratio."""

    def __init__(self, folder: str, size: int = 256, cfg: Optional[SimConfig] = None):
        exts = ("*.png", "*.jpg", "*.jpeg", "*.webp")
        self.files: List[str] = sorted(sum((glob.glob(os.path.join(folder, "**", e), recursive=True) for e in exts), []))
        if not self.files:
            raise FileNotFoundError(f"no images in {folder}")
        self.size = size
        cfg = cfg or SimConfig()
        self.aspect = cfg.layout.paper_size[0] / cfg.layout.paper_size[1]

    def __call__(self, rng: np.random.Generator) -> np.ndarray:
        img = Image.open(self.files[int(rng.integers(len(self.files)))]).convert("RGB")
        W, H = img.size
        if W / H > self.aspect:
            nw = int(H * self.aspect)
            img = img.crop(((W - nw) // 2, 0, (W - nw) // 2 + nw, H))
        else:
            nh = int(W / self.aspect)
            img = img.crop((0, (H - nh) // 2, W, (H - nh) // 2 + nh))
        h = self.size
        w = int(round(h * self.aspect))
        return np.asarray(img.resize((w, h), Image.LANCZOS))


def fast_config(paper_mm: float = 80.0, px_per_mm: float = 1.0) -> SimConfig:
    """Smaller, coarser sheet for CPU reinforcement learning (same physics, ~16x cheaper)."""
    base = SimConfig()
    lay = replace(base.layout, paper_size=(paper_mm, paper_mm), paper_origin=(40.0, 70.0))
    return replace(base, layout=lay, px_per_mm=px_per_mm)
