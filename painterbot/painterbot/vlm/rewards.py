"""Reward functions for GRPO, in the TRL signature ``f(prompts, completions, **columns) -> list[float]``.

``PhysicsReward``   executes the completion in the simulator from the saved episode state and
                    returns the normalised objective improvement minus physical penalties.
                    This is where the model actually "trains in the gym".
``FormatReward``    small shaping term: parsable, schema-valid action language.
``SiglipPromptReward`` / ``JudgeReward``  open-ended art (no reference image): image-text
                    alignment and a frozen VLM critic. Both need a GPU.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional

import numpy as np

from ..env import PaintEnv
from .format import parse_completion


def _completion_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c:  # conversational: [{"role": "assistant", "content": ...}]
        msg = c[-1]
        content = msg.get("content", "")
        if isinstance(content, list):
            return "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return str(content)
    return str(c)


_SNAP_CACHE: "OrderedDict[str, dict]" = OrderedDict()


def _load_snapshot(path: str) -> dict:
    if path in _SNAP_CACHE:
        _SNAP_CACHE.move_to_end(path)
        return _SNAP_CACHE[path]
    with open(path, "rb") as f:
        snap = pickle.load(f)
    _SNAP_CACHE[path] = snap
    if len(_SNAP_CACHE) > 256:
        _SNAP_CACHE.popitem(last=False)
    return snap


def evaluate_completion(state_path: str, text: str, invalid_reward: float = -0.5,
                        return_image: bool = False):
    """Run one completion in the simulator. Returns (reward, info dict)."""
    snap = _load_snapshot(state_path)
    env = PaintEnv.from_snapshot(snap, action_mode="strokes_json")
    try:
        strokes = parse_completion(text, env.base_cfg)
    except (ValueError, KeyError, TypeError, IndexError) as e:  # json.JSONDecodeError is a ValueError
        return invalid_reward, {"error": str(e)}
    # Score the chunk on the *dried* result: the model must anticipate drying.
    remaining = snap.get("chunks", 1) - snap.get("chunk", 0) - 1
    env.max_steps = env.steps + 1  # this step is "final" for the reward -> dry at the end
    _, r, _, _, info = env.step(strokes)
    rep = info["report"]
    out = {"loss": info["loss"], "loss0": info["loss0"], "crashes": rep.crashes, "errors": len(rep.errors),
           "lead_breaks": rep.lead_breaks, "machine_time": rep.duration, "n_strokes": len(strokes),
           "remaining_chunks": remaining}
    if return_image:
        out["image"] = env.render()
    return float(r), out


def _eval_star(args):
    return evaluate_completion(*args)


class PhysicsReward:
    __name__ = "physics"

    def __init__(self, data_root: str, workers: int = 0, invalid_reward: float = -0.5, scale: float = 10.0):
        self.root = data_root
        self.invalid = invalid_reward
        self.scale = scale  # chunk improvements are ~0.01-0.1 of the initial loss
        # spawn, not fork: forking a process that holds the policy weights duplicates its pages
        # and is unsafe with CUDA/torch threads. Workers only import the simulator.
        self.pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) if workers > 0 else None

    def __call__(self, prompts, completions, state_path: List[str], **kw) -> List[float]:
        jobs = [(os.path.join(self.root, sp), _completion_text(c), self.invalid) for sp, c in zip(state_path, completions)]
        if self.pool is not None:
            res = list(self.pool.map(_eval_star, jobs))
        else:
            res = [_eval_star(j) for j in jobs]
        log_metric = kw.get("log_metric")
        if log_metric is not None:
            valid = [i for _, i in res if "error" not in i]
            log_metric("sim/valid_frac", len(valid) / max(len(res), 1))
            if valid:
                log_metric("sim/crashes", float(np.mean([i["crashes"] for i in valid])))
                log_metric("sim/machine_time_s", float(np.mean([i["machine_time"] for i in valid])))
        return [r * self.scale if "error" not in i else r for r, i in res]


class FormatReward:
    __name__ = "format"

    def __init__(self, cfg, weight: float = 0.1):
        self.cfg = cfg
        self.w = weight

    def __call__(self, prompts, completions, **kw) -> List[float]:
        out = []
        for c in completions:
            try:
                parse_completion(_completion_text(c), self.cfg)
                out.append(self.w)
            except (ValueError, KeyError, TypeError, IndexError):
                out.append(-self.w)
        return out


class SiglipPromptReward:
    """Cosine similarity between the painted (dried) sheet and the text brief, with a SigLIP-2
    model. Used for open-ended briefs ("a stormy sea at dusk, loose watercolor")."""
    __name__ = "siglip"

    def __init__(self, data_root: str, model_id: str = "google/siglip2-so400m-patch16-384", device: str = "cuda",
                 weight: float = 5.0):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.root = data_root
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.device = device
        self.w = weight

    def __call__(self, prompts, completions, state_path: List[str], brief: List[str], **kw) -> List[float]:
        from PIL import Image
        imgs, idx = [], []
        out = [0.0] * len(completions)
        for i, (sp, c) in enumerate(zip(state_path, completions)):
            r, info = evaluate_completion(os.path.join(self.root, sp), _completion_text(c), return_image=True)
            if "image" in info:
                imgs.append(Image.fromarray(info["image"]))
                idx.append(i)
        if not imgs:
            return out
        with self.torch.inference_mode():
            inp = self.proc(text=[brief[i] for i in idx], images=imgs, padding="max_length", return_tensors="pt").to(self.device)
            o = self.model(**inp)
            ie = self.torch.nn.functional.normalize(o.image_embeds.float(), dim=-1)
            te = self.torch.nn.functional.normalize(o.text_embeds.float(), dim=-1)
            sim = (ie * te).sum(-1).cpu().numpy()
        for k, i in enumerate(idx):
            out[i] = float(self.w * sim[k])
        return out


class JudgeReward:
    """A frozen VLM critic (by default the same base model without LoRA) scores the result 0-10
    on brief adherence, composition, value structure and handling of the medium. Kept as a
    minority term: judges are exploitable, physics + reference rewards anchor the policy."""
    __name__ = "judge"

    PROMPT = ("You are a strict watercolor teacher. The image is a student's painting for the brief: "
              "'{brief}'. Score it from 0 to 10 for brief adherence, composition, value structure and "
              "control of the medium. Answer with the number only.")

    def __init__(self, data_root: str, model_id: str, device: str = "cuda", weight: float = 0.3):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.root = data_root
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                                                 device_map=device).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.w = weight

    def __call__(self, prompts, completions, state_path: List[str], brief: List[str], **kw) -> List[float]:
        from PIL import Image
        out = []
        for sp, c, b in zip(state_path, completions, brief):
            r, info = evaluate_completion(os.path.join(self.root, sp), _completion_text(c), return_image=True)
            if "image" not in info:
                out.append(0.0)
                continue
            msgs = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(info["image"])},
                                                  {"type": "text", "text": self.PROMPT.format(brief=b)}]}]
            inp = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                return_dict=True, return_tensors="pt").to(self.model.device)
            with self.torch.inference_mode():
                gen = self.model.generate(**inp, max_new_tokens=4, do_sample=False)
            txt = self.proc.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            try:
                score = float(txt.strip().split()[0])
            except (ValueError, IndexError):
                score = 0.0
            out.append(self.w * np.clip(score, 0, 10) / 10.0)
        return out
