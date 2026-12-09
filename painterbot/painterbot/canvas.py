"""Paper + paint state and all media physics that act on it.

Per pixel (cell size h = 1/px_per_mm mm) the canvas stores
  tooth  (H,W)      paper surface relief in [0,1] (cold-press grain)
  w      (H,W)      surface water depth [mm]
  wet    (H,W)      pinned wet-area mask
  s      (H,W)      water held by the fibres (capillary layer) [mm]
  g      (P,H,W)    pigment suspended in surface water [areal density]
  dep    (L,P,H,W)  pigment deposited on the paper, per glazing layer [areal density]
  top    (H,W)      index of the current glazing layer

Models:
  * surface water: lubrication thin film with pinned contact lines, edge-enhanced
    evaporation (coffee-ring / edge darkening), spilling, absorption into fibres;
  * capillary layer: diffusion + evaporation (blooms / backruns when it re-wets);
  * pigment transport: conservative upwind advection with the water flux;
  * deposition / lifting: Curtis et al. 1997 (density, staining, granulation);
  * graphite: Archard abrasion on the paper tooth (Sousa & Buchanan 1999);
  * optics: layered Kubelka-Munk (optics.render_km).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, uniform_filter

from .config import MediumConfig
from .optics import PigmentSet, render_km


# ======================================================================================
# paper texture
# ======================================================================================
def make_tooth(h: int, w: int, px_per_mm: float, grain_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Cold-press paper relief: band-limited noise peaked at the grain scale plus fine fibre noise."""
    noise = rng.standard_normal((h, w))
    fy = np.fft.fftfreq(h)[:, None] * px_per_mm  # cycles per mm
    fx = np.fft.fftfreq(w)[None, :] * px_per_mm
    f = np.sqrt(fx ** 2 + fy ** 2)
    f0 = 1.0 / grain_mm
    spec = np.exp(-0.5 * (np.log(np.maximum(f, 1e-6) / f0) / 0.55) ** 2)  # log-normal band
    spec += 0.25 * np.exp(-0.5 * (np.log(np.maximum(f, 1e-6) / (3 * f0)) / 0.4) ** 2)
    nyq = 0.5 * px_per_mm
    spec *= np.exp(-0.5 * (f / (0.6 * nyq)) ** 4)  # anti-alias: never put relief above the grid's Nyquist
    spec[0, 0] = 0.0
    field = np.real(np.fft.ifft2(np.fft.fft2(noise) * spec))
    field = (field - field.mean()) / (field.std() + 1e-12)
    tooth = 1.0 / (1.0 + np.exp(-1.6 * field))  # squash to [0,1], skewed plateaus like pressed cotton
    return tooth.astype(np.float64)


# ======================================================================================
# numba kernels
# ======================================================================================
@njit(cache=True)
def _fluid_substep(w, wet, s, g, dep, top, tooth, tooth_fine, edge, y0, y1, x0, x1,
                   dt, h, mobility, relief, evap, edge_boost, absorb, cap, wet_thr, spill, spread_frac,
                   dens, stain, gran, dep_rate, pig_diff):
    P = g.shape[0]
    ny = y1 - y0
    nx = x1 - x0
    qx = np.zeros((ny, nx + 1))  # flux through left face of (i, j)
    qy = np.zeros((ny + 1, nx))
    H = w.shape[0]
    W = w.shape[1]
    # ---- face fluxes (water volume per unit width per second) ----
    for i in range(ny):
        y = y0 + i
        for j in range(nx + 1):
            xl = x0 + j - 1
            xr = x0 + j
            if xl < 0 or xr >= W:
                continue
            wl = w[y, xl]
            wr = w[y, xr]
            if wl <= 0.0 and wr <= 0.0:
                continue
            el = wl + relief * tooth[y, xl]
            er = wr + relief * tooth[y, xr]
            if el > er:
                src_w = wl; src_ok = wet[y, xl]; dst_wet = wet[y, xr]; dst_s = s[y, xr]
            else:
                src_w = wr; src_ok = wet[y, xr]; dst_wet = wet[y, xl]; dst_s = s[y, xl]
            if not src_ok or src_w <= 0.0:
                continue
            if not dst_wet and not (src_w > spill or dst_s > spread_frac * cap):
                continue
            q = -mobility * src_w * (er - el) / h
            # positivity: a cell can at most send a quarter of its water per step through one face
            qmax = 0.25 * src_w * h / dt
            if q > qmax:
                q = qmax
            elif q < -qmax:
                q = -qmax
            qx[i, j] = q
    for i in range(ny + 1):
        yt = y0 + i - 1
        yb = y0 + i
        if yt < 0 or yb >= H:
            continue
        for j in range(nx):
            x = x0 + j
            wt = w[yt, x]
            wb = w[yb, x]
            if wt <= 0.0 and wb <= 0.0:
                continue
            et = wt + relief * tooth[yt, x]
            eb = wb + relief * tooth[yb, x]
            if et > eb:
                src_w = wt; src_ok = wet[yt, x]; dst_wet = wet[yb, x]; dst_s = s[yb, x]
            else:
                src_w = wb; src_ok = wet[yb, x]; dst_wet = wet[yt, x]; dst_s = s[yt, x]
            if not src_ok or src_w <= 0.0:
                continue
            if not dst_wet and not (src_w > spill or dst_s > spread_frac * cap):
                continue
            q = -mobility * src_w * (eb - et) / h
            qmax = 0.25 * src_w * h / dt
            if q > qmax:
                q = qmax
            elif q < -qmax:
                q = -qmax
            qy[i, j] = q
    # ---- conservative update of water and pigment ----
    dw = np.zeros((ny, nx))
    dg = np.zeros((P, ny, nx))
    k = dt / h
    for i in range(ny):
        y = y0 + i
        for j in range(nx + 1):
            q = qx[i, j]
            if q == 0.0:
                continue
            xl = x0 + j - 1
            xr = x0 + j
            if q > 0.0:
                sx = xl
            else:
                sx = xr
            vol = q * k  # depth moved
            wsrc = w[y, sx]
            if j - 1 >= 0:
                dw[i, j - 1] -= vol
            if j < nx:
                dw[i, j] += vol
            for p in range(P):
                gm = g[p, y, sx] * vol / wsrc
                if j - 1 >= 0:
                    dg[p, i, j - 1] -= gm
                if j < nx:
                    dg[p, i, j] += gm
    for i in range(ny + 1):
        for j in range(nx):
            q = qy[i, j]
            if q == 0.0:
                continue
            x = x0 + j
            yt = y0 + i - 1
            yb = y0 + i
            if q > 0.0:
                sy = yt
            else:
                sy = yb
            vol = q * k
            wsrc = w[sy, x]
            if i - 1 >= 0:
                dw[i - 1, j] -= vol
            if i < ny:
                dw[i, j] += vol
            for p in range(P):
                gm = g[p, sy, x] * vol / wsrc
                if i - 1 >= 0:
                    dg[p, i - 1, j] -= gm
                if i < ny:
                    dg[p, i, j] += gm
    # ---- pigment diffusion inside the wet film (Brownian + convective mixing): wet-in-wet blooms ----
    kd = pig_diff * dt / (h * h)
    if kd > 0.0:
        for i in range(ny):
            y = y0 + i
            for j in range(nx):
                x = x0 + j
                if not wet[y, x] or w[y, x] <= 0.0:
                    continue
                for nb in range(2):
                    if nb == 0:
                        yy = y
                        xx = x + 1
                        ii = i
                        jj = j + 1
                    else:
                        yy = y + 1
                        xx = x
                        ii = i + 1
                        jj = j
                    if yy >= H or xx >= W or ii >= ny or jj >= nx:
                        continue
                    if not wet[yy, xx] or w[yy, xx] <= 0.0:
                        continue
                    wm = min(w[y, x], w[yy, xx])
                    for p in range(P):
                        ca = g[p, y, x] / w[y, x]
                        cb = g[p, yy, xx] / w[yy, xx]
                        J = kd * (ca - cb) * wm
                        if J > 0.2 * g[p, y, x]:
                            J = 0.2 * g[p, y, x]
                        elif -J > 0.2 * g[p, yy, xx]:
                            J = -0.2 * g[p, yy, xx]
                        dg[p, i, j] -= J
                        dg[p, ii, jj] += J
    for i in range(ny):
        y = y0 + i
        for j in range(nx):
            x = x0 + j
            if dw[i, j] != 0.0:
                w[y, x] += dw[i, j]
                if w[y, x] > 0.0:
                    wet[y, x] = 1
            for p in range(P):
                if dg[p, i, j] != 0.0:
                    g[p, y, x] = max(g[p, y, x] + dg[p, i, j], 0.0)
    # ---- absorption, evaporation, deposition, drying ----
    for i in range(ny):
        y = y0 + i
        for j in range(nx):
            x = x0 + j
            if not wet[y, x]:
                continue
            ww = w[y, x]
            ab = absorb * (cap - s[y, x]) * dt
            if ab < 0.0:
                ab = 0.0
            ev = evap * (1.0 + edge_boost * edge[y, x]) * dt
            loss = ab + ev
            if loss > ww:
                ab = ab * ww / loss
                loss = ww
            w[y, x] = ww - loss
            s[y, x] += ab
            t = top[y, x]
            th = 0.5 + 0.35 * (tooth_fine[y, x] - 0.5)  # granulation: pigment settles into local valleys
            for p in range(P):
                gp = g[p, y, x]
                dp = dep[t, p, y, x]
                down = gp * (1.0 - th * gran[p]) * dens[p] * dep_rate * dt
                up = dp * (1.0 + (th - 1.0) * gran[p]) * dens[p] * dep_rate * dt / stain[p]
                if down > gp:
                    down = gp
                if up > dp:
                    up = dp
                g[p, y, x] = gp - down + up
                dep[t, p, y, x] = dp + down - up
            if w[y, x] < wet_thr:
                for p in range(P):
                    dep[t, p, y, x] += g[p, y, x]
                    g[p, y, x] = 0.0
                s[y, x] = min(s[y, x] + w[y, x], cap)
                w[y, x] = 0.0
                wet[y, x] = 0


@njit(cache=True)
def _tapered_capsule_cov(px, py, ax, ay, ra, bx, by, rb, aa):
    """Anti-aliased coverage of a capsule whose radius goes linearly from ra (at A) to rb (at B).
    Returns (coverage, t along A->B)."""
    dx = bx - ax
    dy = by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        d = np.sqrt((px - ax) ** 2 + (py - ay) ** 2) - ra
        c = 0.5 - d / aa
        return (0.0 if c < 0.0 else (1.0 if c > 1.0 else c)), 0.0
    t = ((px - ax) * dx + (py - ay) * dy) / L2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = ax + t * dx
    cy = ay + t * dy
    r = ra + (rb - ra) * t
    d = np.sqrt((px - cx) ** 2 + (py - cy) ** 2) - r
    c = 0.5 - d / aa
    return (0.0 if c < 0.0 else (1.0 if c > 1.0 else c)), t


@njit(cache=True)
def _hash01(i, seed):
    x = (i * 374761393 + seed * 668265263) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return (x ^ (x >> 16)) / 4294967296.0


@njit(cache=True)
def brush_stamp(w, wet, s, g, dep, top, tooth, h, max_layers,
                ax, ay, ra, bx, by, rb,             # footprint in mm (canvas frame)
                dt, press, speed,                   # contact time [s], pressure factor [0..~2], ferrule speed [mm/s]
                brush_w, brush_cap, brush_c,        # brush water [mm^3], capacity, concentrations (P,)
                k_transfer, k_pickup, w_ref, scrub, cap, stain, lane_w, seed):
    """Bidirectional paint exchange between the tuft and the paper under one footprint.
    Mutates canvas arrays and brush_c in place. Returns the new brush water volume."""
    H, W = w.shape
    P = g.shape[0]
    area = h * h
    x_lo = max(int((min(ax - ra, bx - rb)) / h) - 1, 0)
    x_hi = min(int((max(ax + ra, bx + rb)) / h) + 2, W)
    y_lo = max(int((min(ay - ra, by - rb)) / h) - 1, 0)
    y_hi = min(int((max(ay + ra, by + rb)) / h) + 2, H)
    if x_lo >= x_hi or y_lo >= y_hi:
        return brush_w
    phi_b = brush_w / brush_cap
    # direction perpendicular to the tuft axis for bristle lanes (dry brush striation)
    dx = bx - ax
    dy = by - ay
    nrm = np.sqrt(dx * dx + dy * dy)
    if nrm > 1e-6:
        px_ = -dy / nrm
        py_ = dx / nrm
    else:
        px_ = 1.0
        py_ = 0.0
    dryness = 1.0 - min(phi_b / 0.35, 1.0)   # >0 when the tuft holds < 35% of its capacity
    total_out = 0.0
    ny = y_hi - y_lo
    nx = x_hi - x_lo
    flow = np.zeros((ny, nx))
    for i in range(ny):
        y = y_lo + i
        cy = (y + 0.5) * h
        for j in range(nx):
            x = x_lo + j
            cx = (x + 0.5) * h
            cov, t = _tapered_capsule_cov(cx, cy, ax, ay, ra, bx, by, rb, h)
            if cov <= 0.0:
                continue
            weight = cov * (1.0 - 0.45 * t)  # the belly presses harder than the tip
            if dryness > 0.0:
                lane = int(np.floor((cx * px_ + cy * py_) / lane_w))
                present = _hash01(lane + 100003, seed) > dryness * 0.85
                tooth_ok = tooth[y, x] > dryness * 0.9
                if not (present and tooth_ok):
                    weight *= 1.0 - dryness
            phi_p = min((w[y, x] + 0.5 * s[y, x]) / w_ref, 1.5)
            drive = phi_b - phi_p
            if drive >= 0.0:
                f = k_transfer * press * weight * drive * w_ref * dt
            else:
                f = k_pickup * press * weight * drive * w_ref * dt
            flow[i, j] = f
            if f > 0.0:
                total_out += f * area
    scale = 1.0
    if total_out > brush_w and total_out > 0.0:
        scale = brush_w / total_out
    new_w = brush_w
    pig_gain = np.zeros(P)
    for i in range(ny):
        y = y_lo + i
        for j in range(nx):
            f = flow[i, j]
            if f == 0.0:
                continue
            x = x_lo + j
            if f > 0.0:
                f *= scale
                # glazing: wetting dry paper that already carries pigment starts a new layer
                if not wet[y, x] and s[y, x] < 0.25 * cap:
                    tl = top[y, x]
                    tot = 0.0
                    for p in range(P):
                        tot += dep[tl, p, y, x]
                    if tot > 1e-3 and tl < max_layers - 1:
                        top[y, x] = tl + 1
                w[y, x] += f
                wet[y, x] = 1
                for p in range(P):
                    g[p, y, x] += brush_c[p] * f
                new_w -= f * area
            else:
                take = min(-f, w[y, x])
                if take <= 0.0:
                    continue
                frac = take / w[y, x]
                w[y, x] -= take
                for p in range(P):
                    m = g[p, y, x] * frac
                    g[p, y, x] -= m
                    pig_gain[p] += m * area
                new_w += take * area
            # scrubbing lifts non-staining pigment of the top layer into the water
            if wet[y, x] and scrub > 0.0:
                tl = top[y, x]
                for p in range(P):
                    lift = dep[tl, p, y, x] * scrub * press * speed * dt / stain[p]
                    if lift > dep[tl, p, y, x]:
                        lift = dep[tl, p, y, x]
                    dep[tl, p, y, x] -= lift
                    g[p, y, x] += lift
    # pigment picked up by the tuft mixes into its water
    if new_w > 1e-9:
        for p in range(P):
            brush_c[p] = (brush_c[p] * max(brush_w - max(total_out * scale, 0.0), 0.0) + pig_gain[p]) / new_w
    return max(new_w, 0.0)


@njit(cache=True)
def graphite_stamp(dep, top, tooth, wet, h, cx, cy, r, ds, force, grade_dep, grade_comp,
                   deposit_rate, p_idx, graphite_cap):
    """Archard abrasion: removed lead volume ~ force * sliding distance, distributed on the
    tooth peaks that the lead reaches at this pressure. Returns deposited amount (areal*mm^2)."""
    H, W = tooth.shape
    x_lo = max(int((cx - r) / h) - 1, 0)
    x_hi = min(int((cx + r) / h) + 2, W)
    y_lo = max(int((cy - r) / h) - 1, 0)
    y_hi = min(int((cy + r) / h) + 2, H)
    if x_lo >= x_hi or y_lo >= y_hi or ds <= 0.0:
        return 0.0
    # pressure flattens the tooth: the lead reaches deeper valleys at higher force
    reach = 1.0 - min(0.92, grade_comp * (1.0 - np.exp(-force / 1.2)) * 0.9)
    total = 0.0
    area = h * h
    for y in range(y_lo, y_hi):
        py = (y + 0.5) * h
        for x in range(x_lo, x_hi):
            px = (x + 0.5) * h
            d = np.sqrt((px - cx) ** 2 + (py - cy) ** 2) - r
            cov = 0.5 - d / h
            if cov <= 0.0:
                continue
            if cov > 1.0:
                cov = 1.0
            pen = tooth[y, x] - reach
            if pen <= 0.0:
                continue
            tl = top[y, x]
            cur = dep[tl, p_idx, y, x]
            sat = 1.0 - cur / graphite_cap  # burnishing: filled tooth accepts less graphite
            if sat <= 0.0:
                continue
            wet_factor = 0.4 if wet[y, x] else 1.0
            amt = deposit_rate * grade_dep * force * ds * pen * cov * sat * wet_factor / (np.pi * r * r + h * h)
            dep[tl, p_idx, y, x] = cur + amt
            total += amt * area
    return total


@njit(cache=True)
def ink_stamp(w, wet, g, h, cx, cy, r, volume, p_idx, conc):
    """Deposit ``volume`` mm^3 of ink uniformly under a circular nib."""
    H, W = w.shape
    x_lo = max(int((cx - r) / h) - 1, 0)
    x_hi = min(int((cx + r) / h) + 2, W)
    y_lo = max(int((cy - r) / h) - 1, 0)
    y_hi = min(int((cy + r) / h) + 2, H)
    tot = 0.0
    for y in range(y_lo, y_hi):
        py = (y + 0.5) * h
        for x in range(x_lo, x_hi):
            px = (x + 0.5) * h
            d = np.sqrt((px - cx) ** 2 + (py - cy) ** 2) - r
            cov = 0.5 - d / h
            if cov > 0.0:
                tot += min(cov, 1.0)
    if tot <= 0.0:
        return
    depth_per = volume / (tot * h * h)
    for y in range(y_lo, y_hi):
        py = (y + 0.5) * h
        for x in range(x_lo, x_hi):
            px = (x + 0.5) * h
            d = np.sqrt((px - cx) ** 2 + (py - cy) ** 2) - r
            cov = 0.5 - d / h
            if cov <= 0.0:
                continue
            if cov > 1.0:
                cov = 1.0
            dd = depth_per * cov
            w[y, x] += dd
            wet[y, x] = 1
            g[p_idx, y, x] += conc * dd


# ======================================================================================
# Canvas
# ======================================================================================
@dataclass
class CanvasSnapshot:
    arrays: dict


class Canvas:
    def __init__(self, size_mm, px_per_mm: float, pigments: PigmentSet, medium: MediumConfig,
                 rng: Optional[np.random.Generator] = None):
        self.size_mm = (float(size_mm[0]), float(size_mm[1]))
        self.ppm = float(px_per_mm)
        self.h = 1.0 / self.ppm
        self.W = int(round(self.size_mm[0] * self.ppm))
        self.H = int(round(self.size_mm[1] * self.ppm))
        self.pig = pigments
        self.medium = medium
        self.rng = rng if rng is not None else np.random.default_rng()
        P, L = len(pigments), medium.max_layers
        self.tooth = make_tooth(self.H, self.W, self.ppm, medium.paper.tooth_scale_mm, self.rng)
        # Surface tension keeps the film conformal to relief finer than the capillary length
        # (~2.7 mm for water): only the relief above that scale drives gravity/leveling flow.
        self.tooth_flow = gaussian_filter(self.tooth, sigma=1.0 * self.ppm, mode="reflect")
        self.w = np.zeros((self.H, self.W))
        self.wet = np.zeros((self.H, self.W), np.uint8)
        self.s = np.zeros((self.H, self.W))
        self.g = np.zeros((P, self.H, self.W))
        self.dep = np.zeros((L, P, self.H, self.W))
        self.top = np.zeros((self.H, self.W), np.int64)
        self.paper_rgb = np.array(medium.paper.reflectance, dtype=np.float64)
        self.time = 0.0
        self._fluid_accum = 0.0

    # ---------------------------------------------------------------- state
    def snapshot(self) -> CanvasSnapshot:
        return CanvasSnapshot({k: getattr(self, k).copy() for k in ("w", "wet", "s", "g", "dep", "top")} |
                              {"time": self.time, "_fluid_accum": self._fluid_accum})

    def restore(self, snap: CanvasSnapshot) -> None:
        for k, v in snap.arrays.items():
            setattr(self, k, v.copy() if isinstance(v, np.ndarray) else v)

    # ---------------------------------------------------------------- physics
    def advance(self, seconds: float) -> None:
        """Advance fluid + drying by ``seconds`` of wall-clock machine time."""
        if seconds <= 0:
            return
        self._fluid_accum += seconds
        fc = self.medium.fluid
        while self._fluid_accum >= fc.frame_dt:
            self._frame(fc.frame_dt)
            self._fluid_accum -= fc.frame_dt
            self.time += fc.frame_dt

    def fast_forward(self, seconds: float) -> None:
        """Advance a long dwell efficiently: full frames while surface water exists, then
        the analytic capillary evaporation for the remainder."""
        fc = self.medium.fluid
        t = 0.0
        while t < seconds and self.wet.any():
            self._frame(fc.frame_dt)
            t += fc.frame_dt
        rem = seconds - t
        if rem > 0:
            self.s = np.maximum(self.s - fc.capillary_evap * rem, 0.0)
            self.time += rem
        self.time += t

    def _frame(self, dt: float) -> None:
        fc = self.medium.fluid
        pc = self.medium.paper
        if self.wet.any():
            ys, xs = np.nonzero(self.wet)
            y0, y1 = max(ys.min() - 2, 0), min(ys.max() + 3, self.H)
            x0, x1 = max(xs.min() - 2, 0), min(xs.max() + 3, self.W)
            blur = uniform_filter(self.wet[y0:y1, x0:x1].astype(np.float64), size=5, mode="constant")
            edge = np.zeros((self.H, self.W))
            edge[y0:y1, x0:x1] = self.wet[y0:y1, x0:x1] * np.clip(1.0 - blur, 0.0, 1.0) * 2.0
            wmax = float(self.w[y0:y1, x0:x1].max())
            dt_stable = 0.2 * self.h * self.h / max(fc.mobility * max(wmax, 1e-6), 1e-9)
            n = max(1, int(np.ceil(dt / min(dt_stable, fc.max_substep))))
            sub = dt / n
            for _ in range(n):
                _fluid_substep(self.w, self.wet, self.s, self.g, self.dep, self.top, self.tooth_flow, self.tooth, edge,
                               y0, y1, x0, x1, sub, self.h, fc.mobility, fc.tooth_relief, fc.evaporation,
                               fc.edge_evap_boost, pc.absorbency, pc.capacity, fc.wet_threshold,
                               fc.spill_depth, fc.spread_threshold, self.pig.density, self.pig.staining,
                               self.pig.granulation, fc.deposition_rate, fc.pigment_diffusion)
        # capillary layer: lateral wicking + evaporation (explicit, stable for D*dt/h^2 < 0.25)
        if self.s.max() > 0:
            D = pc.capillary_diffusion
            k = D * dt / (self.h * self.h)
            n = max(1, int(np.ceil(k / 0.2)))
            kk = k / n
            for _ in range(n):
                s = self.s
                lap = np.zeros_like(s)
                lap[1:, :] += s[:-1, :] - s[1:, :]
                lap[:-1, :] += s[1:, :] - s[:-1, :]
                lap[:, 1:] += s[:, :-1] - s[:, 1:]
                lap[:, :-1] += s[:, 1:] - s[:, :-1]
                self.s = s + kk * lap
            self.s = np.clip(self.s - fc.capillary_evap * dt * (1 - self.wet), 0.0, pc.capacity)

    # ---------------------------------------------------------------- appearance
    def render_linear(self) -> np.ndarray:
        return render_km(self.dep, self.top, self.g, self.w, self.pig.K, self.pig.S, self.paper_rgb,
                         self.medium.fluid.wet_darkening)

    def is_dry(self) -> bool:
        return not self.wet.any()

    def pigment_total(self) -> float:
        return float(self.dep.sum() + self.g.sum()) * self.h * self.h
