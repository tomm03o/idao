"""Base models (verified on the Hugging Face Hub on 2026-12-09) and their training presets.

qwen4-35b-a3b   Qwen/Qwen4-35B-A3B   (released 2026-12-03, Apache-2.0, image-text-to-text, MoE
                3B active / 56.8B stored params incl. n-gram embeddings). Newest Chinese open-weight
                VLM in a fine-tunable size: the recommended painter. bf16 weights ~114 GB ->
                LoRA SFT/GRPO on one node of 4-8 x H100/H200 80-141 GB.
qwen3.8-27b     Qwen/Qwen3.8-27B     (2026-08, Apache-2.0, dense 27.8B). Mature tooling support;
                fits LoRA on 1-2 x H100 80 GB. Budget alternative.
smoke           Qwen/Qwen3.5-0.8B    same family/architecture lineage, runs on CPU: used only to
                verify that the pipeline executes end to end.
Not chosen: Kimi-K3.1-Pro (2.78T params: not fine-tunable outside a large cluster, custom
licence), DeepSeek-V4.1-Flash (vision is newer/experimental in that line), GLM-5.3-Flash
(strong text/agentic model, weaker documented visual grounding).
"""
from __future__ import annotations

from dataclasses import dataclass


LORA_TARGETS = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|"
                r"gate_proj|up_proj|down_proj)$")


@dataclass(frozen=True)
class ModelPreset:
    hub_id: str
    lora_r: int
    lora_alpha: int
    lr_sft: float
    lr_grpo: float
    image_size: int
    grad_ckpt: bool
    bf16: bool


PRESETS = {
    "qwen4-35b-a3b": ModelPreset("Qwen/Qwen4-35B-A3B", 64, 128, 1e-4, 2e-6, 448, True, True),
    "qwen3.8-27b": ModelPreset("Qwen/Qwen3.8-27B", 64, 128, 1e-4, 2e-6, 448, True, True),
    "smoke": ModelPreset("Qwen/Qwen3.5-0.8B", 8, 16, 2e-4, 1e-5, 128, False, False),
}
