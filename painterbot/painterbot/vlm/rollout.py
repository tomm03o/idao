"""On-policy state generation for iterated GRPO.

GRPO trained only on teacher states optimises the policy on a state distribution it will not
visit itself. This script rolls the *current* policy forward from teacher start states, chunk
by chunk, inside the simulator, and writes the visited states as new GRPO prompts
(``grpo.jsonl`` + states + images) so the next round trains where the policy actually goes.

  python -m painterbot.vlm.rollout --data data/v1 --model qwen4-35b-a3b --adapter ckpt/grpo \
      --out data/v1_round2 --episodes 200
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from ..env import PaintEnv
from .format import parse_completion
from .models import PRESETS
from .rewards import _load_snapshot


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset with teacher start states (chunk 0 are used)")
    ap.add_argument("--model", default="qwen4-35b-a3b", choices=list(PRESETS))
    ap.add_argument("--model-path", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    a = ap.parse_args(argv)
    pre = PRESETS[a.model]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if pre.bf16 else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(a.model_path or pre.hub_id, dtype=dtype).to(dev).eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).eval()
    proc = AutoProcessor.from_pretrained(a.model_path or pre.hub_id)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "states"), exist_ok=True)
    rows = [json.loads(l) for l in open(os.path.join(a.data, "grpo.jsonl"))]
    starts = [r for r in rows if r["id"].endswith("_c00")][:a.episodes]
    fout = open(os.path.join(a.out, "grpo.jsonl"), "a")
    stats = []
    for r in starts:
        snap = _load_snapshot(os.path.join(a.data, r["state_path"]))
        env = PaintEnv.from_snapshot(snap, action_mode="strokes_json")
        chunks = snap.get("chunks", 6)
        target = Image.open(os.path.join(a.data, r["images"][1])).convert("RGB").resize((pre.image_size,) * 2)
        for c in range(chunks):
            rid = f"{r['id'][:-4]}_pol_c{c:02d}"
            s2 = env.snapshot()
            s2["chunk"], s2["chunks"] = c, chunks
            with open(os.path.join(a.out, "states", rid + ".pkl"), "wb") as f:
                pickle.dump(s2, f, protocol=pickle.HIGHEST_PROTOCOL)
            canvas = Image.fromarray(env.render()).resize((pre.image_size,) * 2)
            cp, tp = f"images/{rid}_canvas.png", f"images/{rid}_target.png"
            canvas.save(os.path.join(a.out, cp)); target.save(os.path.join(a.out, tp))
            prompt = json.loads(json.dumps(r["prompt"]))
            prompt[-1]["content"][-1]["text"] = prompt[-1]["content"][-1]["text"].replace(
                "step 1 of", f"step {c + 1} of")
            fout.write(json.dumps({"id": rid, "images": [cp, tp], "prompt": prompt,
                                   "state_path": f"states/{rid}.pkl"}) + "\n")
            # generate the policy's chunk and execute it
            msgs = json.loads(json.dumps(prompt))
            imgs = iter([canvas, target])
            for part in msgs[-1]["content"]:
                if part.get("type") == "image":
                    part["image"] = next(imgs)
            inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt").to(dev)
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=True,
                                     temperature=a.temperature)
            text = proc.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            try:
                strokes = parse_completion(text, env.base_cfg)
                env.step(strokes)
            except (ValueError, KeyError, TypeError, IndexError):
                pass  # an invalid chunk leaves the sheet unchanged, like on the real machine
        stats.append(env.loss / env.loss0)
        print(f"{r['id']}: final loss ratio {stats[-1]:.3f}", flush=True)
    fout.close()
    print(json.dumps({"episodes": len(stats), "mean_loss_ratio": float(np.mean(stats)) if stats else None}))


if __name__ == "__main__":
    main()
