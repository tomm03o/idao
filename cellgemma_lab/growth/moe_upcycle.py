"""Grow CellGemma by ~10B parameters with function-preserving sparse upcycling (Gemma 4's native MoE block).

Why this way (first principles, from our forensics):
  * Gemma 4's decoder layer supports an ADDITIVE expert branch:
        out = post_ff_norm( post_ff_norm_1(MLP(x)) + post_ff_norm_2(Experts(x)) ).
    With post_ff_norm_1.weight = 1 the first term equals the dense MLP up to a positive per-token scale, which
    the outer RMSNorm removes; with post_ff_norm_2.weight = 0 the expert term is exactly 0. => the grown model
    computes EXACTLY the same function at initialisation (up to the eps of one extra RMSNorm), and training
    starts from CellGemma, not from scratch. post_ff_norm_2 acts as a zero-init gate (LayerScale/ReZero).
  * Where: only the KV-shared layers 24..41. The weight forensics showed (a) the final residual that the gene
    head reads is written almost entirely by layers 24-41 (product of layer_scalars: >=0.2 vs <=0.003 below),
    (b) these layers never write K/V, so during prefill with logits_to_keep=1 they process only the last
    token: extra capacity there is ~free on 4.5K-token prompts, and (c) the lower stack and therefore every
    cached prompt KV stays bit-identical.
  * How much: E=7 experts per layer, each a copy of that layer's dense MLP (3 x 2560 x 10240 = 78.6M params)
    -> 7 x 78.6M x 18 = 9.91B new parameters (total ~17.6B on disk), top-2 routing (active +2 MLPs/token
    in the upper stack only). Copies + small noise = sparse upcycling (Komatsuzaki et al., 2022); the router
    is randomly initialised and breaks symmetry together with the noise.

Modes
  verify   build the grown model IN PLACE on the memory-mapped checkpoint with zero-copy expert views
           (all experts share one gate_up tensor per layer via expand()), and check that logits and the dense
           read-out match the original model on a real CellGemma prompt. Needs ~2 GB extra RAM, no disk.
  write    stream the real expert tensors (copy + noise) to safetensors shards + a config, for training
           on a GPU node (19.8 GB).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg.paths import RESULTS  # noqa: E402

UPPER = list(range(24, 42))


def moe_param_count(num_experts: int, layers: list[int], hidden: int = 2560, inter: int = 10240) -> int:
    per_expert = 3 * hidden * inter
    router = hidden * num_experts + hidden + num_experts
    norms = 3 * hidden
    return len(layers) * (num_experts * per_expert + router + norms)


def upcycle_in_place(model, layers=UPPER, num_experts: int = 7, top_k: int = 2, share_views: bool = True,
                     noise: float = 0.0, seed: int = 0):
    """Attach Gemma-4 MoE blocks to `layers` of a loaded Gemma4ForCausalLM, function-preserving."""
    from transformers.models.gemma4 import modeling_gemma4 as M

    cfg = model.config
    cfg.num_experts = num_experts
    cfg.top_k_experts = top_k
    cfg.moe_intermediate_size = cfg.intermediate_size
    cfg._experts_implementation = "eager"  # reference loop; grouped_mm is a GPU fast path
    g = torch.Generator().manual_seed(seed)
    for i in layers:
        layer = model.model.layers[i]
        mlp = layer.mlp
        gate_up = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], 0)        # [2I, H]
        down = mlp.down_proj.weight                                                # [H, I]
        with torch.device("meta"):  # real __init__ (sets the attributes the experts dispatcher needs), no allocation
            experts = M.Gemma4TextExperts(cfg)
        if share_views:
            gu = gate_up.unsqueeze(0).expand(num_experts, -1, -1)
            dn = down.unsqueeze(0).expand(num_experts, -1, -1)
        else:
            gu = gate_up.unsqueeze(0).repeat(num_experts, 1, 1).float()
            dn = down.unsqueeze(0).repeat(num_experts, 1, 1).float()
            if noise:
                gu += noise * gu.std() * torch.randn(gu.shape, generator=g)
                dn += noise * dn.std() * torch.randn(dn.shape, generator=g)
            gu, dn = gu.to(gate_up.dtype), dn.to(down.dtype)
        experts.gate_up_proj = nn.Parameter(gu, requires_grad=False)
        experts.down_proj = nn.Parameter(dn, requires_grad=False)
        router = M.Gemma4TextRouter(cfg)
        nn.init.normal_(router.proj.weight, std=cfg.hidden_size ** -0.5, generator=g)
        H = cfg.hidden_size
        n1 = M.Gemma4RMSNorm(H, eps=cfg.rms_norm_eps)          # weight = 1 -> dense branch unchanged (scale-free)
        n2 = M.Gemma4RMSNorm(H, eps=cfg.rms_norm_eps)
        nn.init.zeros_(n2.weight)                               # zero gate -> expert branch contributes exactly 0
        pre2 = M.Gemma4RMSNorm(H, eps=cfg.rms_norm_eps)
        pre2.weight.data.copy_(layer.pre_feedforward_layernorm.weight.float())  # experts see what the MLP sees
        dt = mlp.gate_proj.weight.dtype
        layer.router = router.to(dt)
        layer.experts = experts
        layer.post_feedforward_layernorm_1 = n1.to(dt)
        layer.post_feedforward_layernorm_2 = n2.to(dt)
        layer.pre_feedforward_layernorm_2 = pre2.to(dt)
        layer.enable_moe_block = True
    return model


def write_checkpoint(out_dir: Path, layers=UPPER, num_experts: int = 7, noise: float = 0.01, seed: int = 0):
    """Stream expert tensors (copies + noise) to safetensors shards; base weights are referenced, not copied."""
    from safetensors.torch import save_file

    from cg.paths import MODEL_DIR
    from cg.st_mmap import MappedCheckpoint

    out_dir.mkdir(parents=True, exist_ok=True)
    ck = MappedCheckpoint(MODEL_DIR)
    g = torch.Generator().manual_seed(seed)
    index = {}
    for i in layers:
        p = f"model.layers.{i}"
        gate = ck.get(f"{p}.mlp.gate_proj.weight")
        up = ck.get(f"{p}.mlp.up_proj.weight")
        down = ck.get(f"{p}.mlp.down_proj.weight")
        gu = torch.cat([gate, up], 0).float().unsqueeze(0).repeat(num_experts, 1, 1)
        dn = down.float().unsqueeze(0).repeat(num_experts, 1, 1)
        gu += noise * gu.std() * torch.randn(gu.shape, generator=g)
        dn += noise * dn.std() * torch.randn(dn.shape, generator=g)
        H = gate.shape[1]
        t = {f"{p}.experts.gate_up_proj": gu.bfloat16().contiguous(), f"{p}.experts.down_proj": dn.bfloat16().contiguous(),
             f"{p}.router.proj.weight": (torch.randn(num_experts, H, generator=g) * H ** -0.5).bfloat16(),
             f"{p}.router.scale": torch.ones(H, dtype=torch.bfloat16),
             f"{p}.router.per_expert_scale": torch.ones(num_experts, dtype=torch.bfloat16),
             f"{p}.post_feedforward_layernorm_1.weight": torch.ones(H, dtype=torch.bfloat16),
             f"{p}.post_feedforward_layernorm_2.weight": torch.zeros(H, dtype=torch.bfloat16),
             f"{p}.pre_feedforward_layernorm_2.weight": ck.get(f"{p}.pre_feedforward_layernorm.weight").clone()}
        fn = f"experts-layer{i:02d}.safetensors"
        save_file(t, str(out_dir / fn))
        index.update({k: fn for k in t})
        del gu, dn, t
        print(f"layer {i}: wrote {fn}", flush=True)
    meta = {"base_model_dir": str(MODEL_DIR), "moe_layers": layers, "num_experts": num_experts, "top_k_experts": 2,
            "moe_intermediate_size": 10240, "added_params": moe_param_count(num_experts, layers), "weight_map": index}
    (out_dir / "growth_index.json").write_text(json.dumps(meta, indent=1))


@torch.no_grad()
def verify(num_experts: int, top_k: int, pert: str = "MYC") -> dict:
    from cg import replogle as RP
    from cg import runtime as R
    from cg.readout import dense_readout
    from surgery.collect_readouts import k562_inputs

    torch.set_num_threads(4)
    d = RP.load("k562")
    ctrl, baseline, _ = k562_inputs(d)
    prompt = R.build_prompt(f"Gene knockdown: {R.kg_sentence(pert)}", d.genes, ctrl, baseline)
    model = R.load_model()
    t = time.time()
    ro0 = dense_readout(model, prompt)
    t0 = time.time() - t
    upcycle_in_place(model, UPPER, num_experts, top_k, share_views=True)
    t = time.time()
    ro1 = dense_readout(model, prompt)
    t1 = time.time() - t
    nparams_added = moe_param_count(num_experts, UPPER)
    res = {"added_params_logical": nparams_added, "total_params_logical": 7_731_000_000 + nparams_added,
           "moe_layers": [UPPER[0], UPPER[-1]], "num_experts": num_experts, "top_k": top_k,
           "max_abs_diff_lp_up": float(np.abs(ro0.lp_up - ro1.lp_up).max()),
           "max_abs_diff_lp_down": float(np.abs(ro0.lp_down - ro1.lp_down).max()),
           "max_abs_diff_h_up_L41": float(np.abs(ro0.h_up[41] - ro1.h_up[41]).max() / (np.abs(ro0.h_up[41]).max())),
           "lower_stack_identical": bool(np.array_equal(ro0.h_prompt[:24], ro1.h_prompt[:24])),
           "top20_up_identical": bool((np.argsort(-ro0.lp_up)[:20] == np.argsort(-ro1.lp_up)[:20]).all()),
           "corr_lp_up": float(np.corrcoef(ro0.lp_up, ro1.lp_up)[0, 1]),
           "corr_lp_down": float(np.corrcoef(ro0.lp_down, ro1.lp_down)[0, 1]),
           "top50_overlap_up": len(set(np.argsort(-ro0.lp_up)[:50]) & set(np.argsort(-ro1.lp_up)[:50])) / 50,
           "top50_overlap_down": len(set(np.argsort(-ro0.lp_down)[:50]) & set(np.argsort(-ro1.lp_down)[:50])) / 50,
           "note": "difference = bf16 rounding of the extra RMSNorm on the dense branch (x/rms(x) cast to bf16)",
           "readout_seconds_original": round(t0, 1), "readout_seconds_grown": round(t1, 1)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["verify", "write", "count"])
    ap.add_argument("--experts", type=int, default=7)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--out", default="/home/user/models/cellgemma_moe_grown")
    a = ap.parse_args()
    if a.mode == "count":
        for e in (3, 5, 7, 8):
            for L in (UPPER, list(range(42))):
                print(f"E={e} layers={len(L)}: +{moe_param_count(e, L) / 1e9:.2f}B")
        return
    if a.mode == "verify":
        r = verify(a.experts, a.top_k)
        (RESULTS / "growth_verify.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
    else:
        write_checkpoint(Path(a.out), UPPER, a.experts)


if __name__ == "__main__":
    main()
