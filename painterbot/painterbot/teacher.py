"""Search-based teacher painter: produces demonstrations for supervised warm-start of the VLM.

At every step it proposes N candidate strokes guided by the target:
  * start points sampled proportionally to the current perceptual error,
  * stroke direction along the target's isophotes (perpendicular to the luminance gradient),
    so strokes follow forms the way a painter's do,
  * paint chosen by Kubelka-Munk prediction: the single pigment or two-pigment brush mix whose
    predicted glaze over the current canvas colour is closest (ΔE) to the target colour,
  * pressure (= footprint width) from the size of the error blob;
then simulates every candidate from the same saved machine state with the full physics and keeps
the best one if it lowers the objective. No privileged information is used beyond the target
image and the simulator itself, so the demonstrations are executable on the real machine.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from .env import PaintEnv
from .optics import PIGMENTS, linear_rgb_to_lab, srgb_to_linear, _km_layer
from .rewards import resize_linear
from .strokes import Reload, Stroke


@dataclass
class PaletteEntry:
    wells: List[Tuple[int, float]]
    K: np.ndarray
    S: np.ndarray


def build_palette(env: PaintEnv, densities=(0.25, 0.6, 1.2)) -> List[PaletteEntry]:
    wells = [s for s in env.base_cfg.layout.stations if s.kind == "well"]
    out: List[PaletteEntry] = []
    for i, w in enumerate(wells):
        p = PIGMENTS[w.pigment]
        for d in densities:
            secs = 0.6 + 1.2 * d
            out.append(PaletteEntry([(i, secs)], np.array(p.K) * d, np.array(p.S) * d))
    for (i, a), (j, b) in itertools.combinations(list(enumerate(wells)), 2):
        pa, pb = PIGMENTS[a.pigment], PIGMENTS[b.pigment]
        for ra in (0.35, 0.65):
            d = 0.7
            out.append(PaletteEntry([(i, 0.6 + 1.6 * ra), (j, 0.6 + 1.6 * (1 - ra))],
                                    (np.array(pa.K) * ra + np.array(pb.K) * (1 - ra)) * d,
                                    (np.array(pa.S) * ra + np.array(pb.S) * (1 - ra)) * d))
    return out


def calibrate_palette(env: PaintEnv, palette: List[PaletteEntry], brush_tool: int = 0,
                      rng: Optional[np.random.Generator] = None) -> List[PaletteEntry]:
    """Paint one swatch per palette entry in a clean, non-randomised machine and rescale the
    entry's K,S so that the KM prediction over paper matches the swatch actually produced.
    Same procedure as the real-machine pigment calibration, run against the simulator."""
    from .machine import PaintingMachine
    from .strokes import StrokeCompiler
    rng = rng or np.random.default_rng(0)
    cfg = env.base_cfg
    pw, ph = cfg.layout.paper_size
    out = []
    m = PaintingMachine(cfg, rng)
    comp = StrokeCompiler(cfg, bed_mesh=m.bed_mesh())
    paper = m.canvas.paper_rgb
    snap = m.state_dict()
    y = 0.5 * ph
    for e in palette:
        m.load_state(snap)
        comp.current_tool = m.tool
        m.run_gcode(comp.compile([Stroke(brush_tool, [(0.2 * pw, y), (0.8 * pw, y)], [0.5], 30.0,
                                         Reload(rinse=True, wells=e.wells))]))
        m.idle(900.0)
        img = m.canvas.render_linear()
        r0 = int(y * m.canvas.ppm)
        band = img[r0 - 1:r0 + 2, int(0.3 * m.canvas.W):int(0.7 * m.canvas.W)].reshape(-1, 3)
        meas = np.median(band, 0)
        best_a, best_d = 1.0, np.inf
        for a in np.geomspace(0.05, 8.0, 60):
            pred = glaze(paper, PaletteEntry(e.wells, e.K * a, e.S * a))
            d = float(np.abs(np.log(pred + 1e-4) - np.log(meas + 1e-4)).sum())
            if d < best_d:
                best_a, best_d = a, d
        out.append(PaletteEntry(e.wells, e.K * best_a, e.S * best_a))
    return out


def glaze(under_rgb: np.ndarray, e: PaletteEntry) -> np.ndarray:
    out = np.empty(3)
    for c in range(3):
        R1, T1 = _km_layer(float(e.K[c]), float(e.S[c]))
        out[c] = R1 + T1 * T1 * under_rgb[c] / (1 - R1 * under_rgb[c])
    return out


class TeacherPainter:
    def __init__(self, env: PaintEnv, n_candidates: int = 16, rng: Optional[np.random.Generator] = None,
                 brush_tool: int = 0, detail_tool: Optional[int] = 3, pencil_tool: Optional[int] = None):
        self.env = env
        self.n = n_candidates
        self.rng = rng or np.random.default_rng(0)
        self.palette = calibrate_palette(env, build_palette(env), brush_tool)
        self.brush_tool = brush_tool
        self.detail_tool = detail_tool if detail_tool is not None and detail_tool < env.n_tools else None
        self.pencil_tool = pencil_tool

    # ------------------------------------------------------------------ analysis
    def _maps(self):
        env = self.env
        tgt = srgb_to_linear(env.target.astype(np.float64) / 255.0)
        cv = env._canvas_img()
        H = 96
        t = resize_linear(tgt, H)
        c = resize_linear(cv, H)
        err = np.linalg.norm(linear_rgb_to_lab(t) - linear_rgb_to_lab(c), axis=-1)
        # only reward places where adding paint can help (target darker than canvas in some channel)
        darker = np.clip((c - t).max(-1), 0, None) > 0.01
        err = gaussian_filter(err * darker, 1.0)
        Lt = gaussian_filter(linear_rgb_to_lab(t)[..., 0], 1.5)
        gx, gy = sobel(Lt, 1), sobel(Lt, 0)
        return t, c, err, gx, gy, H

    def propose(self) -> List[Stroke]:
        env = self.env
        t, c, err, gx, gy, H = self._maps()
        pw, ph = env.machine.cfg.layout.paper_size
        p = err.ravel() ** 1.5
        if p.sum() <= 0:
            return []
        p = p / p.sum()
        cands: List[Stroke] = []
        idx = self.rng.choice(len(p), size=self.n, p=p)
        for k in idx:
            v, u = divmod(int(k), H)
            # isophote direction (image coords: u right, v down)
            g = np.array([gx[v, u], gy[v, u]])
            if np.linalg.norm(g) > 1e-3:
                d = np.array([-g[1], g[0]]) / np.linalg.norm(g)
            else:
                a = self.rng.uniform(0, 2 * np.pi)
                d = np.array([np.cos(a), np.sin(a)])
            # error blob size -> stroke length and pressure
            blob = float(np.sqrt((err > 0.5 * err[v, u]).sum() / (H * H)))
            length = float(np.clip(self.rng.normal(0.45, 0.15) * blob * pw * 1.5, 3.0, 0.6 * pw))
            fine = blob < 0.08 and self.detail_tool is not None
            tool = self.detail_tool if fine else self.brush_tool
            pressure = float(np.clip(self.rng.normal(0.25 + 1.5 * blob, 0.15), 0.05, 1.0))
            # paint: best predicted glaze over the current local colour
            tc = t[v, u]
            cc = c[v, u]
            lab_t = linear_rgb_to_lab(tc[None])[0]
            des = np.array([np.linalg.norm(linear_rgb_to_lab(glaze(cc, e)[None])[0] - lab_t) for e in self.palette])
            top = np.argsort(des)[:3]
            best = self.palette[int(self.rng.choice(top, p=[0.6, 0.25, 0.15]))]
            # path: gently curved, centred on the sample, following the isophote
            ctr_img = np.array([u + 0.5, v + 0.5]) / H
            bend = self.rng.normal(0, 0.15)
            n = np.array([-d[1], d[0]])
            pts_img = [ctr_img + (s * length / pw) * d + bend * (1 - 4 * s * s) * (length / pw) * n
                       for s in (-0.5, -0.17, 0.17, 0.5)]
            path = [(float(np.clip(q[0], 0, 1) * pw), float(np.clip(1 - q[1], 0, 1) * ph)) for q in pts_img]
            pr = [pressure * 0.6, pressure, pressure, pressure * 0.4]
            speed = float(np.clip(self.rng.normal(35, 10), 10, 80))
            reload = Reload(rinse=True, wells=best.wells, blot=float(self.rng.choice([0.0, 0.5])))
            cands.append(Stroke(tool, path, pr, speed, reload))
        return cands

    # ------------------------------------------------------------------ search
    def step(self) -> Tuple[Optional[Stroke], float]:
        env = self.env
        st = env.get_state()
        base = env.loss
        best, best_val = None, base
        for s in self.propose():
            env.set_state(st)
            try:
                prog = env.compiler.compile([s])
            except ValueError:
                continue
            rep = env.machine.run_gcode(prog)
            val = float(env.objective(env._canvas_img())) + 0.5 * env.loss0 * env._penalty(rep)
            if val < best_val:
                best, best_val = s, val
        env.set_state(st)
        return best, base - best_val

    def paint(self, n_strokes: int, record: bool = True):
        """Run the teacher for n strokes in the env. Returns a list of
        (canvas_uint8_before, stroke, reward) demonstrations."""
        demos = []
        for _ in range(n_strokes):
            before = self.env.render()[::1].copy()
            s, gain = self.step()
            if s is None:
                continue
            obs, r, term, trunc, info = self.env.step_stroke(s)
            if record:
                demos.append((before, s, r))
            if term or trunc:
                break
        return demos
