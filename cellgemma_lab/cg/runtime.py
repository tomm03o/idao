"""CPU runtime for CellGemma that fits an 8.45B-parameter checkpoint into ~10 GB of RSS.

Design (first principles):
  * The checkpoint is 15.5 GB bf16; the machine has 15 GB RAM. 6.1 GB of it is the Per-Layer
    Embedding (PLE) table (282240 x 42*256) which is only ever *indexed*, never multiplied.
  * We therefore build the model on the `meta` device and bind every parameter to a zero-copy
    view of the memory-mapped safetensors shards. Pages are faulted in on demand by the kernel:
    the transformer body (touched every step) stays resident, the PLE table only pages in the
    rows of tokens that actually occur (~20 KB per token), and nothing is ever duplicated.
  * Parameters are frozen and read-only (the mmap is ACCESS_READ). Anything trainable (LoRA,
    probes, decoders) lives in separate, normal tensors.

Prompt construction follows the model card verbatim (template is part of the trained behaviour).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from .paths import MODEL_DIR
from .st_mmap import MappedCheckpoint
from .vocab import tokenizer

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def _rebuild_meta_buffers(model: nn.Module, config) -> None:
    """Re-create non-persistent buffers that stayed on `meta` (not stored in the checkpoint)."""
    from transformers.models.gemma4 import modeling_gemma4 as M

    tm = model.model
    tm.rotary_emb = M.Gemma4TextRotaryEmbedding(config)
    for mod in model.modules():
        if isinstance(mod, M.Gemma4TextScaledWordEmbedding):
            mod.embed_scale = torch.tensor(mod.scalar_embed_scale)
    leftovers = [n for n, b in model.named_buffers() if b.is_meta]
    leftovers += [n for n, p in model.named_parameters() if p.is_meta]
    if leftovers:
        raise RuntimeError(f"tensors still on meta after load: {leftovers[:10]} (+{len(leftovers) - 10})")


def load_model(model_dir=MODEL_DIR, attn_implementation: str = "sdpa"):
    config = AutoConfig.from_pretrained(str(model_dir))
    config._attn_implementation = attn_implementation
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    ck = MappedCheckpoint(model_dir)
    expected = dict(model.state_dict())
    sd = {}
    for name in expected:
        if name in ck:
            sd[name] = ck.get(name)
    missing = [n for n in expected if n not in sd and not n.startswith("lm_head")]
    model.load_state_dict(sd, strict=False, assign=True)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    _rebuild_meta_buffers(model, config.get_text_config() if hasattr(config, "get_text_config") else config)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    model._cg_checkpoint = ck  # keep mmaps alive
    model._cg_missing = missing
    return model


# ----------------------------------------------------------------------------- prompts
def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
    order = np.argsort(v, kind="stable")[::-1]
    ranked = [genes[i] for i in order if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text: str, genes: list[str], ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def wrap_turn(prompt: str) -> str:
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def encode(prompt: str) -> torch.Tensor:
    return tokenizer()(wrap_turn(prompt), return_tensors="pt", add_special_tokens=False).input_ids


@dataclass
class DatasetContext:
    name: str
    genes: list[str]
    mean_delta: np.ndarray  # aligned with genes

    @classmethod
    def load(cls, name: str, genes: list[str]):
        md = json.loads((MODEL_DIR / "decoders" / name / "mean_delta_global.json").read_text())
        md = {k.upper(): float(v) for k, v in md.items()}
        return cls(name, genes, np.array([md.get(g, 0.0) for g in genes], dtype=np.float32))

    def baseline(self, ctrl_expr: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, ctrl_expr + self.mean_delta)


def load_controls(dataset: str):
    blob = json.loads((MODEL_DIR / "controls_sample.json").read_text())[dataset]
    genes = [g.upper() for g in blob["genes"]]
    X = np.array([c["expression"] for c in blob["cells"]], dtype=np.float32)
    return genes, X


def kg_sentence(gene: str) -> str:
    from .kg import sentences

    return sentences()[gene].strip()


# ----------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, input_ids: torch.Tensor, max_new_tokens: int = 512, temperature: float = 0.7,
             do_sample: bool = True, seed: int | None = 0, return_scores: bool = False):
    tok = tokenizer()
    if seed is not None:
        torch.manual_seed(seed)
    eot = tok.convert_tokens_to_ids("<turn|>")
    out = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                         max_new_tokens=max_new_tokens, do_sample=do_sample,
                         temperature=temperature if do_sample else None, top_k=None, top_p=None,
                         pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot],
                         output_scores=return_scores, return_dict_in_generate=True)
    new = out.sequences[0, input_ids.shape[1]:]
    text = tok.decode(new, skip_special_tokens=True).strip()
    if return_scores:
        logp = torch.stack([torch.log_softmax(s[0].float(), -1)[t] for s, t in zip(out.scores, new)])
        return text, new, logp
    return text, new


def parse_signed_genes(text: str, valid: set[str] | None = None) -> list[tuple[str, int]]:
    """'+A -B +C' -> [('A',+1),('B',-1),('C',+1)] keeping order (rank carries meaning)."""
    out, seen = [], set()
    for t in text.split():
        if len(t) < 2 or t[0] not in "+-":
            continue
        g = t[1:].upper()
        if (valid is None or g in valid) and g not in seen:
            seen.add(g)
            out.append((g, 1 if t[0] == "+" else -1))
    return out


@torch.no_grad()
def prefill(model, input_ids: torch.Tensor, chunk: int = 1024, keep_hidden_layers: list[int] | None = None):
    """Chunked prefill with a DynamicCache: peak attention memory O(chunk * seq) instead of O(seq^2).

    Returns (last-position logits [vocab], cache, hidden dict {layer: [seq, d]} for requested layers
    at ALL positions of the last chunk only if keep_hidden_layers is given -- use `capture_last_token`
    for per-layer residuals at the final position).
    """
    from transformers import DynamicCache

    cache = DynamicCache(config=model.config)
    L = input_ids.shape[1]
    out = None
    for s in range(0, L, chunk):
        piece = input_ids[:, s:s + chunk]
        pos = torch.arange(s, s + piece.shape[1]).unsqueeze(0)
        out = model(input_ids=piece, cache=cache, use_cache=True, position_ids=pos, logits_to_keep=1)
        cache = out.cache if hasattr(out, "cache") and out.cache is not None else out.past_key_values
    return out.logits[0, -1].float(), cache
