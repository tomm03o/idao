"""Generate supervised (SFT) demonstrations and GRPO start states with the teacher painter.

Output layout (``out_dir``):
  images/<id>_canvas.png, images/<id>_target.png
  states/<id>.pkl          full episode snapshot (PaintEnv.from_snapshot) for reward evaluation
  sft.jsonl                {"id", "images": [...], "prompt": [...], "completion": [...]}
  grpo.jsonl               {"id", "images": [...], "prompt": [...], "state_path"}

Usage:
  python -m painterbot.vlm.data --out data/v1 --episodes 200 --chunks 6 --strokes-per-chunk 3
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from typing import List

import numpy as np
from PIL import Image

from ..env import PaintEnv
from ..targets import ImageFolderTargets, SimulatedTargets, fast_config
from ..config import SimConfig
from ..teacher import TeacherPainter
from .format import strokes_to_completion, system_prompt, user_prompt


def _messages_json(cfg, n_imgs: int, n_strokes: int, step: int, chunks: int, brief=None):
    content = [{"type": "image"} for _ in range(n_imgs)]
    content.append({"type": "text", "text": user_prompt(n_strokes, brief, step, chunks, n_imgs > 1)})
    return [{"role": "system", "content": [{"type": "text", "text": system_prompt(cfg)}]},
            {"role": "user", "content": content}]


def generate(out: str, episodes: int, chunks: int, k: int, image_size: int, seed: int, fast: bool,
             target_dir: str = "", candidates: int = 16, dr: float = 0.5) -> None:
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "states"), exist_ok=True)
    cfg = fast_config() if fast else SimConfig()
    tf = ImageFolderTargets(target_dir, cfg=cfg) if target_dir else SimulatedTargets(cfg, (4, 10), tools=(0, 3))
    env = PaintEnv(cfg, target_fn=tf, obs_size=64, max_steps=10 ** 6, tools_allowed=[0, 3],
                   domain_randomization=dr)
    rng = np.random.default_rng(seed)
    teacher = None
    sft_f = open(os.path.join(out, "sft.jsonl"), "a")
    grpo_f = open(os.path.join(out, "grpo.jsonl"), "a")
    for ep in range(episodes):
        env.reset(seed=int(rng.integers(2 ** 31)))
        if teacher is None:
            teacher = TeacherPainter(env, n_candidates=candidates, rng=np.random.default_rng(seed))
        teacher.env = env
        tgt_img = Image.fromarray(env.target).resize((image_size, image_size), Image.LANCZOS)
        for c in range(chunks):
            rid = f"s{seed}_e{ep:05d}_c{c:02d}"
            snap = env.snapshot()
            snap["chunk"] = c
            snap["chunks"] = chunks
            with open(os.path.join(out, "states", rid + ".pkl"), "wb") as f:
                pickle.dump(snap, f, protocol=pickle.HIGHEST_PROTOCOL)
            canvas = Image.fromarray(env.render()).resize((image_size, image_size), Image.LANCZOS)
            cp = os.path.join("images", rid + "_canvas.png")
            tp = os.path.join("images", rid + "_target.png")
            canvas.save(os.path.join(out, cp))
            tgt_img.save(os.path.join(out, tp))
            strokes = []
            for _ in range(k):
                s, gain = teacher.step()
                if s is None:
                    continue
                env.step_stroke(s)
                strokes.append(s)
            prompt = _messages_json(cfg, 2, k, c, chunks)
            grpo_f.write(json.dumps({"id": rid, "images": [cp, tp], "prompt": prompt,
                                     "state_path": os.path.join("states", rid + ".pkl")}) + "\n")
            if strokes:
                sft_f.write(json.dumps({"id": rid, "images": [cp, tp], "prompt": prompt,
                                        "completion": [{"role": "assistant", "content": [
                                            {"type": "text", "text": strokes_to_completion(strokes, cfg)}]}]}) + "\n")
            sft_f.flush(); grpo_f.flush()
        print(f"episode {ep + 1}/{episodes} loss {env.loss:.3f} / {env.loss0:.3f}", flush=True)
    sft_f.close(); grpo_f.close()


def main(argv: List[str] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--strokes-per-chunk", type=int, default=3)
    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-size", action="store_true", help="160 mm sheet at 0.5 mm/px instead of the fast 80 mm sheet")
    ap.add_argument("--targets", default="", help="folder of reference images (default: simulated targets)")
    ap.add_argument("--candidates", type=int, default=16)
    ap.add_argument("--dr", type=float, default=0.5)
    a = ap.parse_args(argv)
    generate(a.out, a.episodes, a.chunks, a.strokes_per_chunk, a.image_size, a.seed, not a.full_size,
             a.targets, a.candidates, a.dr)


if __name__ == "__main__":
    main()
