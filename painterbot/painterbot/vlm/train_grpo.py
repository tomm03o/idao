"""Stage 2: reinforcement learning in the simulated painting gym with GRPO (LoRA).

For each prompt (a saved mid-painting machine state + reference), the policy samples G
completions (stroke chunks); every completion is executed by the physical simulator from the
same state; the dried-sheet improvement minus physical penalties is the reward; GRPO pushes the
policy towards the better-than-group-average chunks.

  accelerate launch -m painterbot.vlm.train_grpo --data data/v1 --model qwen4-35b-a3b \
      --init ckpt/sft --out ckpt/grpo --workers 32
  python -m painterbot.vlm.train_grpo --data data/smoke --model smoke --model-path /path/Qwen3.5-0.8B \
      --max-steps 1 --generations 2

Iterate (on-policy state distribution): after each GRPO round, regenerate start states by
rolling out the *current* policy (``painterbot.vlm.rollout``) and mix them with teacher states.
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText
from trl import GRPOConfig, GRPOTrainer

from ..targets import fast_config
from .models import LORA_TARGETS, PRESETS
from .rewards import FormatReward, PhysicsReward


def load_prompts(root: str, image_size: int) -> Dataset:
    rows = [json.loads(l) for l in open(os.path.join(root, "grpo.jsonl"))]

    def gen():
        for r in rows:
            yield {"images": [Image.open(os.path.join(root, p)).convert("RGB").resize((image_size, image_size))
                              for p in r["images"]],
                   "prompt": r["prompt"], "state_path": r["state_path"], "brief": r.get("brief", "")}
    return Dataset.from_generator(gen)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b", choices=list(PRESETS))
    ap.add_argument("--model-path", default="")
    ap.add_argument("--init", default="", help="SFT LoRA adapter to start from")
    ap.add_argument("--out", default="ckpt/grpo")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8, help="completions per device per step (multiple of generations)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-completion", type=int, default=768)
    ap.add_argument("--workers", type=int, default=0, help="simulator processes for reward evaluation")
    ap.add_argument("--vllm", action="store_true", help="use vLLM for generation (colocate mode)")
    ap.add_argument("--full-size", action="store_true")
    ap.add_argument("--save-steps", type=int, default=50)
    a = ap.parse_args(argv)
    pre = PRESETS[a.model]
    model_id = a.model_path or pre.hub_id
    dtype = torch.bfloat16 if pre.bf16 else torch.float32
    ds = load_prompts(a.data, pre.image_size)

    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
    peft_cfg = None
    if a.init:
        model = PeftModel.from_pretrained(model, a.init, is_trainable=True)
    else:
        peft_cfg = LoraConfig(r=pre.lora_r, lora_alpha=pre.lora_alpha, lora_dropout=0.0,
                              target_modules=LORA_TARGETS, task_type="CAUSAL_LM")

    cfg = GRPOConfig(
        output_dir=a.out, max_steps=a.max_steps, learning_rate=pre.lr_grpo, lr_scheduler_type="constant_with_warmup",
        warmup_steps=10, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        num_generations=a.generations, max_completion_length=a.max_completion, temperature=1.0,
        beta=0.0, loss_type="dapo", epsilon=0.2, epsilon_high=0.28, mask_truncated_completions=True,
        bf16=pre.bf16, activation_checkpointing=pre.grad_ckpt, logging_steps=1, save_steps=a.save_steps,
        save_total_limit=5, report_to=[], use_vllm=a.vllm, vllm_mode="colocate",
        remove_unused_columns=False, num_completions_to_print=1,
    )
    from ..config import SimConfig
    sim_cfg = SimConfig() if a.full_size else fast_config()
    rewards = [PhysicsReward(a.data, workers=a.workers), FormatReward(sim_cfg)]
    trainer = GRPOTrainer(model=model, reward_funcs=rewards, args=cfg, train_dataset=ds, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(a.out)
    print(json.dumps({"saved": a.out, "steps": trainer.state.global_step}))


if __name__ == "__main__":
    main()
