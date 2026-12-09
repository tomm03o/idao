"""Sim-to-real calibration: identify the simulator parameters from a photo of a calibration
sheet painted by the real machine.

Workflow
  1. python -m painterbot.calibration program --out calib.gcode
     -> stream calib.gcode to the printer (painterbot.hardware), let it dry, photograph or scan
        it flat under even light, with the four pen fiducials visible.
  2. python -m painterbot.calibration fit --photo scan.jpg --out calibrated.pkl
        [--fiducials x1,y1,x2,y2,x3,y3,x4,y4]   (pixel coords of BL, BR, TR, TL crosses)
     -> rectifies the photo into the paper frame, white-balances on bare paper, then fits:
        stage A  brush mechanics (stiffness, bend gain, full-spread compression) on the
                 width profiles of pressure-ramp strokes;
        stage B  one density scale per pigment on the swatches (Kubelka-Munk, exact 1-D fit);
        stage C  graphite deposition rate on the pencil pressure ramp.
     The fitted SimConfig is pickled and is what training should use as the domain-
     randomisation centre.

The same code runs fully in simulation (``self_test``): paint the sheet with hidden "true"
parameters, fit from nominal ones, and check that the parameters are recovered.
"""
from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from .config import SimConfig
from .machine import PaintingMachine
from .optics import PIGMENTS, PigmentSet, render_km, srgb_to_linear
from .strokes import Reload, Stroke, StrokeCompiler


# ======================================================================================
# calibration sheet
# ======================================================================================
@dataclass
class Region:
    name: str
    kind: str                 # "ramp_brush" | "swatch" | "ramp_pencil" | "fiducial"
    box: Tuple[float, float, float, float]  # x0, y0, x1, y1 in paper mm
    meta: dict


def calibration_strokes(cfg: SimConfig) -> Tuple[List[Stroke], List[Region]]:
    pw, ph = cfg.layout.paper_size
    wells = [s for s in cfg.layout.stations if s.kind == "well"]
    pen = next((i for i, t in enumerate(cfg.tools) if t.kind == "pen"), None)
    pencil = next((i for i, t in enumerate(cfg.tools) if t.kind == "pencil"), None)
    brushes = [i for i, t in enumerate(cfg.tools) if t.kind == "brush"]
    strokes: List[Stroke] = []
    regions: List[Region] = []
    m = 0.06 * min(pw, ph)
    # fiducial crosses (pen) at known positions: BL, BR, TR, TL
    fid = [(m, m), (pw - m, m), (pw - m, ph - m), (m, ph - m)]
    if pen is not None:
        for k, (x, y) in enumerate(fid):
            a = 0.025 * min(pw, ph)
            strokes.append(Stroke(pen, [(x - a, y), (x + a, y)], [0.5], 20))
            strokes.append(Stroke(pen, [(x, y - a), (x, y + a)], [0.5], 20))
            regions.append(Region(f"fid{k}", "fiducial", (x - a, y - a, x + a, y + a), {"center": (x, y)}))
    # brush pressure ramps 0 -> 1, one per brush, same pigment
    y = ph - 0.2 * ph
    for b in brushes:
        x0, x1 = 0.15 * pw, 0.85 * pw
        strokes.append(Stroke(b, [(x0, y), (x1, y)], [0.0, 1.0], 25.0,
                              Reload(rinse=True, wells=[(3, 2.0)])))
        regions.append(Region(f"ramp_b{b}", "ramp_brush", (x0, y - 0.06 * ph, x1, y + 0.06 * ph),
                              {"tool": b, "y": y, "x0": x0, "x1": x1}))
        y -= 0.14 * ph
    # swatches: one short wide stroke per pan
    n = len(wells)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    sw = 0.7 * pw / cols
    for i in range(n):
        r, c = divmod(i, cols)
        cx = 0.15 * pw + (c + 0.5) * sw
        cy = y - r * 0.12 * ph
        xa, xb = cx - 0.35 * sw, cx + 0.35 * sw
        strokes.append(Stroke(brushes[0], [(xa, cy), (xb, cy)], [0.8], 20.0,
                              Reload(rinse=True, wells=[(i, 2.0)])))
        regions.append(Region(f"swatch_{wells[i].pigment}", "swatch", (xa + 0.1 * sw, cy - 0.6, xb - 0.1 * sw, cy + 0.6),
                              {"pigment": wells[i].pigment}))
    y -= rows * 0.12 * ph
    if pencil is not None:
        x0, x1 = 0.15 * pw, 0.85 * pw
        strokes.append(Stroke(pencil, [(x0, y), (x1, y)], [0.0, 1.0], 25.0))
        regions.append(Region("ramp_pencil", "ramp_pencil", (x0, y - 1.5, x1, y + 1.5), {"y": y, "x0": x0, "x1": x1}))
    return strokes, regions


def calibration_program(cfg: SimConfig, bed_mesh: Optional[np.ndarray] = None) -> Tuple[str, List[Region]]:
    strokes, regions = calibration_strokes(cfg)
    comp = StrokeCompiler(cfg, bed_mesh=bed_mesh)
    return comp.compile(strokes), regions


# ======================================================================================
# photo rectification
# ======================================================================================
def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A, float))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def rectify(photo_srgb_u8: np.ndarray, fid_px: np.ndarray, fid_mm: np.ndarray, paper_mm, px_per_mm: float) -> np.ndarray:
    """Warp the photo into the simulator's paper frame (rows = +y up, like Canvas arrays)."""
    W = int(round(paper_mm[0] * px_per_mm))
    Hh = int(round(paper_mm[1] * px_per_mm))
    Hm = homography(fid_mm, fid_px)  # paper mm -> photo pixels
    ys, xs = np.mgrid[0:Hh, 0:W]
    mm = np.stack([(xs + 0.5) / px_per_mm, (ys + 0.5) / px_per_mm, np.ones_like(xs, float)], -1)
    p = mm @ Hm.T
    u = p[..., 0] / p[..., 2]
    v = p[..., 1] / p[..., 2]
    img = srgb_to_linear(photo_srgb_u8.astype(np.float64) / 255.0)
    h, w = img.shape[:2]
    u0 = np.clip(np.floor(u).astype(int), 0, w - 2)
    v0 = np.clip(np.floor(v).astype(int), 0, h - 2)
    fu = np.clip(u - u0, 0, 1)[..., None]
    fv = np.clip(v - v0, 0, 1)[..., None]
    out = (img[v0, u0] * (1 - fu) * (1 - fv) + img[v0, u0 + 1] * fu * (1 - fv) +
           img[v0 + 1, u0] * (1 - fu) * fv + img[v0 + 1, u0 + 1] * fu * fv)
    return out


def detect_fiducials(photo_srgb_u8: np.ndarray) -> np.ndarray:
    """Darkest compact blob in each image quadrant -> BL, BR, TR, TL pixel centres.
    Works on a flat scan with only the calibration marks near the corners."""
    L = photo_srgb_u8.astype(float).mean(-1)
    h, w = L.shape
    out = []
    for qx, qy in ((0, 1), (1, 1), (1, 0), (0, 0)):  # BL is bottom-left in the image (large row index)
        sub = L[qy * h // 2:(qy + 1) * h // 2, qx * w // 2:(qx + 1) * w // 2]
        thr = np.percentile(sub, 0.2)
        ys, xs = np.nonzero(sub <= thr)
        out.append((xs.mean() + qx * w // 2, ys.mean() + qy * h // 2))
    return np.asarray(out)


def white_balance(rect_linear: np.ndarray, paper_rgb: np.ndarray) -> np.ndarray:
    """Scale channels so that bare paper (bright mode of the histogram) matches the simulated paper."""
    flat = rect_linear.reshape(-1, 3)
    lum = flat.mean(1)
    bright = flat[lum >= np.percentile(lum, 70)]
    ref = np.median(bright, 0)
    return rect_linear * (paper_rgb / np.maximum(ref, 1e-6))[None, None, :]


# ======================================================================================
# fitting
# ======================================================================================
def _crop(img: np.ndarray, box, ppm: float) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[max(int(y0 * ppm), 0):int(np.ceil(y1 * ppm)), max(int(x0 * ppm), 0):int(np.ceil(x1 * ppm))]


def width_profile(img_lin: np.ndarray, region: Region, ppm: float, paper_rgb: np.ndarray, nbins: int = 12) -> np.ndarray:
    c = _crop(img_lin, region.box, ppm)
    dark = (paper_rgb[None, None, :] - c).max(-1) > 0.04
    widths = dark.sum(0) / ppm  # mm per column
    cols = np.array_split(widths, nbins)
    return np.array([np.median(x) for x in cols])


def darkness_profile(img_lin: np.ndarray, region: Region, ppm: float, nbins: int = 12) -> np.ndarray:
    c = _crop(img_lin, region.box, ppm).mean(-1)
    prof = c.min(0)
    return np.array([np.median(x) for x in np.array_split(prof, nbins)])


def simulate_sheet(cfg: SimConfig, strokes: List[Stroke], seed: int = 0, dry_s: float = 1200.0) -> PaintingMachine:
    m = PaintingMachine(cfg, np.random.default_rng(seed))
    comp = StrokeCompiler(cfg, bed_mesh=m.bed_mesh())
    comp.current_tool = m.tool
    m.run_gcode(comp.compile(strokes))
    m.idle(dry_s)
    return m


def _with_brush(cfg: SimConfig, tool: int, **kw) -> SimConfig:
    tools = list(cfg.tools)
    tools[tool] = replace(tools[tool], config=replace(tools[tool].config, **kw))
    return replace(cfg, tools=tuple(tools))


def fit(cfg: SimConfig, real_linear: np.ndarray, iters: int = 40, verbose: bool = True,
        seed: int = 0) -> Tuple[SimConfig, Dict]:
    """real_linear: rectified, white-balanced photo in the paper frame (rows = +y up)."""
    strokes, regions = calibration_strokes(cfg)
    ppm = cfg.px_per_mm
    report: Dict = {}
    paper = np.asarray(cfg.medium.paper.reflectance)

    # ---------------- stage A: brush mechanics from the pressure ramps
    for reg in [r for r in regions if r.kind == "ramp_brush"]:
        b = reg.meta["tool"]
        real = width_profile(real_linear, reg, ppm, paper)
        sub = [s for s in strokes if s.tool == b and s.reload is not None][:1]
        bc0 = cfg.tools[b].config
        x0 = np.log([bc0.belly_radius, bc0.full_spread_compression, bc0.bend_gain])

        def loss(lx):
            br, fs, bg = np.exp(lx)
            c2 = _with_brush(cfg, b, belly_radius=float(br), full_spread_compression=float(fs), bend_gain=float(bg))
            m = simulate_sheet(c2, sub, seed, dry_s=600.0)
            simp = width_profile(m.canvas.render_linear(), reg, ppm, paper)
            return float(np.mean((simp - real) ** 2))

        from scipy.optimize import minimize
        res = minimize(loss, x0, method="Nelder-Mead",
                       options={"maxfev": iters, "xatol": 0.02, "fatol": 1e-3, "initial_simplex":
                                np.vstack([x0, x0 + np.diag([0.25, 0.25, 0.25])])})
        br, fs, bg = np.exp(res.x)
        cfg = _with_brush(cfg, b, belly_radius=float(br), full_spread_compression=float(fs), bend_gain=float(bg))
        report[f"brush{b}"] = {"belly_radius": br, "full_spread_compression": fs, "bend_gain": bg, "mse_mm2": res.fun}
        if verbose:
            print(f"[A] brush {b}: belly_radius={br:.3f} full_spread={fs:.3f} bend_gain={bg:.3f}  mse={res.fun:.4f} mm^2")

    # ---------------- stage B: per-pigment density scale (exact KM re-render of the simulated deposit)
    m = simulate_sheet(cfg, strokes, seed)
    cv = m.canvas
    scales: Dict[str, float] = {}
    for reg in [r for r in regions if r.kind == "swatch"]:
        pname = reg.meta["pigment"]
        x0, y0, x1, y1 = reg.box
        sl = (slice(max(int(y0 * ppm), 0), int(np.ceil(y1 * ppm))), slice(max(int(x0 * ppm), 0), int(np.ceil(x1 * ppm))))
        real_c = np.median(real_linear[sl].reshape(-1, 3), 0)
        dep = cv.dep[:, :, sl[0], sl[1]].copy()
        top = cv.top[sl].copy()
        zeros_g = np.zeros((dep.shape[1],) + top.shape)
        zeros_w = np.zeros(top.shape)
        pi = cv.pig.index[pname]

        def sw_loss(log_a):
            K = cv.pig.K.copy(); S = cv.pig.S.copy()
            K[pi] *= np.exp(log_a); S[pi] *= np.exp(log_a)
            r = render_km(dep, top, zeros_g, zeros_w, K, S, cv.paper_rgb, 0.0)
            sim_c = np.median(r.reshape(-1, 3), 0)
            return float(np.abs(np.log(sim_c + 1e-4) - np.log(real_c + 1e-4)).sum())

        res = minimize_scalar(sw_loss, bounds=(-3.0, 3.0), method="bounded", options={"xatol": 1e-3})
        scales[pname] = float(np.exp(res.x))
        if verbose:
            print(f"[B] {pname:20s} density scale {scales[pname]:.3f}  residual {res.fun:.4f}")
    report["pigment_scale"] = scales

    # ---------------- stage C: graphite deposition from the pencil ramp
    pr = [r for r in regions if r.kind == "ramp_pencil"]
    pencil = next((i for i, t in enumerate(cfg.tools) if t.kind == "pencil"), None)
    if pr and pencil is not None:
        reg = pr[0]
        real = darkness_profile(real_linear, reg, ppm)
        sub = [s for s in strokes if s.tool == pencil]
        pc0 = cfg.tools[pencil].config

        def p_loss(log_k):
            tools = list(cfg.tools)
            tools[pencil] = replace(tools[pencil], config=replace(pc0, deposit_rate=float(pc0.deposit_rate * np.exp(log_k))))
            mm = simulate_sheet(replace(cfg, tools=tuple(tools)), sub, seed, dry_s=0.0)
            return float(np.mean((darkness_profile(mm.canvas.render_linear(), reg, ppm) - real) ** 2))

        res = minimize_scalar(p_loss, bounds=(-2.5, 2.5), method="bounded", options={"xatol": 1e-2, "maxiter": iters})
        k = float(pc0.deposit_rate * np.exp(res.x))
        tools = list(cfg.tools)
        tools[pencil] = replace(tools[pencil], config=replace(pc0, deposit_rate=k))
        cfg = replace(cfg, tools=tuple(tools))
        report["pencil_deposit_rate"] = k
        if verbose:
            print(f"[C] pencil deposit_rate {k:.3f}  mse {res.fun:.6f}")
    return cfg, report


def apply_pigment_scales(scales: Dict[str, float]) -> None:
    """Install fitted pigment densities into the global pigment table (call before building machines)."""
    for name, a in scales.items():
        p = PIGMENTS[name]
        PIGMENTS[name] = replace(p, K=tuple(np.asarray(p.K) * a), S=tuple(np.asarray(p.S) * a))


# ======================================================================================
# self test (simulation only) + CLI
# ======================================================================================
def self_test(cfg: Optional[SimConfig] = None, seed: int = 1) -> Dict:
    from .targets import fast_config
    cfg = cfg or fast_config(paper_mm=120.0, px_per_mm=2.0)
    true_cfg = _with_brush(cfg, 0, belly_radius=cfg.tools[0].config.belly_radius * 1.25,
                           full_spread_compression=cfg.tools[0].config.full_spread_compression * 0.8)
    strokes, _ = calibration_strokes(cfg)
    real = simulate_sheet(true_cfg, strokes, seed).canvas.render_linear()
    fitted, rep = fit(cfg, real, iters=30, seed=seed)
    rep["true_belly_radius"] = true_cfg.tools[0].config.belly_radius
    rep["true_full_spread"] = true_cfg.tools[0].config.full_spread_compression
    return rep


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("program")
    p1.add_argument("--out", required=True)
    p2 = sub.add_parser("fit")
    p2.add_argument("--photo", required=True)
    p2.add_argument("--fiducials", default="", help="x1,y1,...,x4,y4 pixel centres of BL,BR,TR,TL crosses")
    p2.add_argument("--out", required=True)
    p3 = sub.add_parser("selftest")
    a = ap.parse_args(argv)
    cfg = SimConfig()
    if a.cmd == "program":
        g, regions = calibration_program(cfg)
        open(a.out, "w").write(g)
        print(f"wrote {a.out}: {len(g.splitlines())} lines, {len(regions)} regions")
    elif a.cmd == "fit":
        photo = np.asarray(Image.open(a.photo).convert("RGB"))
        fid_px = (np.array([float(v) for v in a.fiducials.split(",")]).reshape(4, 2) if a.fiducials
                  else detect_fiducials(photo))
        _, regions = calibration_strokes(cfg)
        fid_mm = np.array([r.meta["center"] for r in regions if r.kind == "fiducial"])
        rect = rectify(photo, fid_px, fid_mm, cfg.layout.paper_size, cfg.px_per_mm)
        rect = white_balance(rect, np.asarray(cfg.medium.paper.reflectance))
        fitted, rep = fit(cfg, rect)
        with open(a.out, "wb") as f:
            pickle.dump({"config": fitted, "report": rep}, f)
        print(f"saved {a.out}")
    else:
        print(self_test())


if __name__ == "__main__":
    main()
