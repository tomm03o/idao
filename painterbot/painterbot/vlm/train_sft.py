"""Stage 1: supervised warm start on teacher demonstrations (LoRA).

  accelerate launch -m painterbot.vlm.train_sft --data data/v1 --model qwen4-35b-a3b --out ckpt/sft
  python -m painterbot.vlm.train_sft --data data/smoke --model smoke --model-path /path/Qwen3.5-0.8B --max-steps 2

Why SFT first: a fresh VLM has never emitted this action language nor seen the machine's
physics; GRPO on a policy whose samples are all invalid has zero-variance groups and learns
nothing. A few thousand demonstrations make sampled actions valid and roughly sensible, then
GRPO optimises against the simulator.
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig
from PIL import Image
from trl import SFTConfig, SFTTrainer

from .models import LORA_TARGETS, PRESETS


def load_dataset(root: str, image_size: int) -> Dataset:
    rows = [json.loads(l) for l in open(os.path.join(root, "sft.jsonl"))]

    def gen():
        for r in rows:
            yield {"images": [Image.open(os.path.join(root, p)).convert("RGB").resize((image_size, image_size))
                              for p in r["images"]],
                   "prompt": r["prompt"], "completion": r["completion"]}
    return Dataset.from_generator(gen)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b", choices=list(PRESETS))
    ap.add_argument("--model-path", default="", help="local path overriding the hub id")
    ap.add_argument("--out", default="ckpt/sft")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--save-steps", type=int, default=50)
    a = ap.parse_args(argv)
    pre = PRESETS[a.model]
    model_id = a.model_path or pre.hub_id
    ds = load_dataset(a.data, pre.image_size)
    dtype = torch.bfloat16 if pre.bf16 else torch.float32
    cfg = SFTConfig(
        output_dir=a.out, num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        learning_rate=pre.lr_sft, lr_scheduler_type="cosine", warmup_steps=0.03,
        bf16=pre.bf16, activation_checkpointing=pre.grad_ckpt, logging_steps=1, save_steps=a.save_steps,
        save_total_limit=3, report_to=[], completion_only_loss=True, max_length=None,
        model_init_kwargs={"dtype": dtype}, dataloader_num_workers=0, remove_unused_columns=False,
    )
    peft = LoraConfig(r=pre.lora_r, lora_alpha=pre.lora_alpha, lora_dropout=0.05,
                      target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model_id, args=cfg, train_dataset=ds, peft_config=peft)
    trainer.train()
    trainer.save_model(a.out)
    print(json.dumps({"saved": a.out, "steps": trainer.state.global_step,
                      "final_loss": trainer.state.log_history[-1].get("train_loss")}))


if __name__ == "__main__":
    main()
