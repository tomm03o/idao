"""The VLM's interface to the painting machine: prompt construction and the action language.

Coordinates exchanged with the model are image coordinates normalised to 0..1000 with the
origin at the TOP-LEFT of the sheet (x right, y down): Qwen-family VLMs are pre-trained for
grounding in exactly this convention, so the model can point at what it sees.
Paints are named by pigment (semantic) instead of well index.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from ..config import SimConfig
from ..strokes import Reload, Stroke


def tool_names(cfg: SimConfig) -> List[str]:
    names = []
    for slot in cfg.tools:
        n = slot.config.name
        if slot.kind == "pencil":
            n = f"pencil_{slot.config.grade}"
        names.append(n)
    return names


def well_pigments(cfg: SimConfig) -> List[str]:
    return [s.pigment for s in cfg.layout.stations if s.kind == "well"]


def system_prompt(cfg: SimConfig, medium: Optional[str] = None) -> str:
    tools = tool_names(cfg)
    pw, ph = cfg.layout.paper_size
    tool_desc = []
    for i, (slot, n) in enumerate(zip(cfg.tools, tools)):
        if slot.kind == "brush":
            c = slot.config
            tool_desc.append(f'  - "{n}": round watercolor brush, hair {c.hair_length:.0f} mm, '
                             f'line width ~{2 * c.tip_radius:.1f} mm at pressure 0 to ~{2 * c.belly_radius:.1f} mm at pressure 1')
        elif slot.kind == "pencil":
            tool_desc.append(f'  - "{n}": graphite pencil; darker with pressure, follows the paper grain, '
                             f'needs sliding to mark, the lead snaps if pressed too hard')
        else:
            tool_desc.append(f'  - "{n}": pigment fineliner, constant ~0.3 mm line, ink bleeds slightly, '
                             f'stopping on the paper makes a dot')
    return f"""You are the painter controlling a robotic painting machine (a modified Ender 3 3D printer).
The sheet is {pw:.0f} x {ph:.0f} mm of 300 g/m2 cold-press watercolor paper ({medium or cfg.medium.kind}).
Tools (one mounted at a time, changing tool costs ~6 s):
{chr(10).join(tool_desc)}
Pan colors available: {", ".join(well_pigments(cfg))}.
Physics you must respect:
  - watercolor is transparent and subtractive: you can only darken; plan light-to-dark and leave whites unpainted;
  - paint dries lighter than it looks wet; wet paint next to wet paint bleeds (wet-in-wet), on dry paper edges stay sharp;
  - a brush must be wet to pick up pan color; loading two pans mixes them on the brush; rinse to change color;
  - blotting dries the brush (dry-brush texture); more pressure = wider stroke; slow strokes deposit more paint;
  - ultramarine, cerulean and burnt umber granulate in the paper grain.
Respond ONLY with a JSON list of strokes. Each stroke:
{{"tool": "<tool name>", "path": [[x,y], ...] (2-8 points, 0..1000 image coordinates, origin top-left),
  "pressure": [p, ...] (0..1, interpolated along the path), "speed": mm/s (5-120),
  "load": {{"rinse": true|false, "pans": [["<pigment>", seconds], ...], "blot": seconds}}  (brushes only; omit to keep the current paint)}}"""


def user_prompt(n_strokes: int, brief: Optional[str], step: int, max_steps: int, has_target: bool) -> str:
    parts = []
    if has_target:
        parts.append("Image 1 is the current sheet, image 2 is the reference to reproduce.")
    else:
        parts.append("Image 1 is the current sheet.")
    if brief:
        parts.append(f"Brief: {brief}")
    parts.append(f"Painting session progress: step {step + 1} of {max_steps}.")
    parts.append(f"Give the next {n_strokes} strokes.")
    return "\n".join(parts)


def build_messages(cfg: SimConfig, canvas: Image.Image, target: Optional[Image.Image], brief: Optional[str],
                   n_strokes: int, step: int, max_steps: int) -> List[Dict]:
    content = [{"type": "image", "image": canvas}]
    if target is not None:
        content.append({"type": "image", "image": target})
    content.append({"type": "text", "text": user_prompt(n_strokes, brief, step, max_steps, target is not None)})
    return [{"role": "system", "content": [{"type": "text", "text": system_prompt(cfg)}]},
            {"role": "user", "content": content}]


# ------------------------------------------------------------------ action language <-> Stroke
def stroke_to_vlm(s: Stroke, cfg: SimConfig) -> Dict:
    pw, ph = cfg.layout.paper_size
    tools = tool_names(cfg)
    wells = well_pigments(cfg)
    d = {"tool": tools[s.tool],
         "path": [[int(round(x / pw * 1000)), int(round((1 - y / ph) * 1000))] for x, y in s.path],
         "pressure": [round(float(p), 2) for p in s.pressure],
         "speed": int(round(s.speed))}
    if s.reload is not None:
        d["load"] = {"rinse": bool(s.reload.rinse),
                     "pans": [[wells[i], round(float(t), 1)] for i, t in s.reload.wells],
                     "blot": round(float(s.reload.blot), 1)}
    return d


def vlm_to_stroke(d: Dict, cfg: SimConfig) -> Stroke:
    pw, ph = cfg.layout.paper_size
    tools = tool_names(cfg)
    wells = well_pigments(cfg)
    tool = d.get("tool", tools[0])
    if isinstance(tool, int):
        ti = tool
    elif tool in tools:
        ti = tools.index(tool)
    else:
        raise ValueError(f"unknown tool {tool!r}")
    path = d["path"]
    if not isinstance(path, list) or len(path) < 2 or len(path) > 32:
        raise ValueError("path must have 2..32 points")
    pts = []
    for p in path:
        x, y = float(p[0]), float(p[1])
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("non-finite coordinate")
        x, y = np.clip(x, 0, 1000), np.clip(y, 0, 1000)
        pts.append((x / 1000 * pw, (1 - y / 1000) * ph))
    pr = d.get("pressure", [0.5])
    if isinstance(pr, (int, float)):
        pr = [pr]
    pr = [float(np.clip(float(v), 0, 1)) for v in pr][:32] or [0.5]
    speed = float(np.clip(float(d.get("speed", 40)), 5, 120))
    reload = None
    ld = d.get("load")
    if ld is not None:
        if cfg.tools[ti].kind != "brush":
            raise ValueError("only brushes can load paint")
        pans = []
        for item in ld.get("pans", []):
            name, secs = item[0], float(item[1])
            if name not in wells:
                raise ValueError(f"no pan with {name!r}")
            pans.append((wells.index(name), float(np.clip(secs, 0.2, 5.0))))
        reload = Reload(rinse=bool(ld.get("rinse", False)), wells=pans,
                        blot=float(np.clip(float(ld.get("blot", 0.0)), 0, 5)))
    return Stroke(ti, pts, pr, speed, reload)


def parse_completion(text: str, cfg: SimConfig, max_strokes: int = 16) -> List[Stroke]:
    t = text.strip()
    if "</think>" in t:  # reasoning models: keep only the answer
        t = t.split("</think>")[-1]
    if "```" in t:
        blocks = t.split("```")[1::2]
        if blocks:
            t = blocks[-1]
            if t.startswith("json"):
                t = t[4:]
    start = t.find("[")
    end = t.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("no JSON list in the answer")
    obj = json.loads(t[start:end + 1])
    if not isinstance(obj, list) or not obj:
        raise ValueError("empty stroke list")
    if len(obj) > max_strokes:
        raise ValueError("too many strokes")
    return [vlm_to_stroke(d, cfg) for d in obj]


def strokes_to_completion(strokes: Sequence[Stroke], cfg: SimConfig) -> str:
    return json.dumps([stroke_to_vlm(s, cfg) for s in strokes], separators=(",", ":"))


def to_pil(img_u8: np.ndarray, size: int) -> Image.Image:
    return Image.fromarray(img_u8).resize((size, size), Image.LANCZOS)
