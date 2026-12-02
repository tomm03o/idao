"""GRPO (group-relative policy optimisation) of CellGemma with LoRA, rewarded by measured biology.

Policy      : CellGemma + LoRA on the modules/layers where the original fine-tune concentrated its update
              (see forensics/weight_diff.py -> results/weight_diff.json; `--auto-targets` reads it).
Environment : one Replogle K562 knockdown per prompt (model-card prompt, KG sentence of the target gene).
Action      : the generated ranked residual list "+G1 -G2 ...".
Reward      : decoded with the official K562 ExpressionDecoder, then
                  R = Pearson(pred - meanshift, true - meanshift)          (perturbation-specific skill)
                    + w_top * Pearson-delta on the 50 strongest true DEGs
                    - w_fmt * fraction of invalid / duplicated gene tokens
              i.e. the model is optimised directly for agreeing with the measured cell, not for imitating
              a target string (which is what supervised fine-tuning does).
Objective   : per group of G samples, A_i = (R_i - mean R) / (std R + eps);
              L = - mean_i mean_t A_i * logpi(a_t) + beta * KL_k3(pi || pi_ref)   (pi_ref = adapter disabled).
Efficiency  : `logits_to_keep = len(completion)+1` so the 282K-way head and the 18 KV-shared upper layers
              only run on completion positions; gradient checkpointing on the 24 lower layers.

GPU usage (recommended): python surgery/grpo_lora.py --device cuda --steps 300 --group 8 --max-new-tokens 1024
CPU smoke test        : python surgery/grpo_lora.py --device cpu --steps 1 --group 2 --max-new-tokens 12 --n-train 4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import replogle as RP  # noqa: E402
from cg import runtime as R  # noqa: E402
from cg.decoder import load_decoder, reconstruct  # noqa: E402
from cg.paths import MODEL_DIR, RESULTS  # noqa: E402
from cg.vocab import tokenizer  # noqa: E402


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-12
    return float((a * b).sum() / den)


def auto_targets(top_layers: int = 12) -> tuple[list[str], list[int], int]:
    """Choose LoRA modules/layers/rank from the measured fine-tuning update dW = W_cell - W_base.

    Layers/modules are ranked by how GENE-SPECIFIC their update is (overlap of the top singular subspace of
    dW with the gene-token embedding subspace, relative to random: gene_read for input-side, gene_write for
    output-side matrices). Relative Frobenius change is NOT used: it is dominated by matrices whose base norm
    is tiny (per_layer_input_gate grows 10-100x) and would point at the wrong layers.
    Rank = median number of singular directions holding 50% of the update energy, clipped to [8, 64]."""
    f = RESULTS / "weight_diff.json"
    if not f.exists():
        return ["q_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], list(range(24, 42)), 16
    rows = [r for r in json.loads(f.read_text())["tensors"] if "r90" in r and r["module"] in
            ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")]

    def align(r):
        return r.get("gene_read", r.get("gene_write", 1.0))

    by_layer: dict[int, list[float]] = {}
    by_mod: dict[str, list[float]] = {}
    for r in rows:
        by_layer.setdefault(r["layer"], []).append(align(r))
        by_mod.setdefault(r["module"], []).append(align(r))
    layers = sorted(sorted(by_layer, key=lambda l: np.mean(by_layer[l]), reverse=True)[:top_layers])
    mods = sorted(by_mod, key=lambda m: np.mean(by_mod[m]), reverse=True)[:5]
    r50 = [r["r50"] for r in rows if r["layer"] in layers and r["module"] in mods]
    rank = int(np.clip(np.median(r50) if r50 else 16, 8, 64))
    return mods, layers, rank


class Env:
    def __init__(self, n_train: int, seed: int):
        self.d = RP.load()
        from surgery.collect_readouts import k562_inputs

        self.ctrl, self.baseline, _ = k562_inputs(self.d)
        self.ms = self.baseline - self.ctrl
        sel = RP.select_perturbations(self.d, 10_000, seed=seed)
        # hold out every 5th selected perturbation for evaluation
        self.train = [i for k, i in enumerate(sel) if k % 5 != 0][:n_train]
        self.test = [i for k, i in enumerate(sel) if k % 5 == 0]
        self.decoder = load_decoder("k562")
        self.valid = set(self.d.genes)

    def prompt(self, i: int) -> str:
        p = self.d.perts[i]
        return R.build_prompt(f"Gene knockdown: {R.kg_sentence(p)}", self.d.genes, self.ctrl, self.baseline)

    def reward(self, i: int, text: str, w_top: float = 0.5, w_fmt: float = 0.5) -> tuple[float, dict]:
        toks = [t for t in text.split() if len(t) > 1 and t[0] in "+-"]
        signed = R.parse_signed_genes(text, self.valid)
        if not signed:
            return -1.0, {"n_genes": 0}
        bad = 1.0 - len(signed) / max(1, len(toks))
        pred = reconstruct(signed, self.d.genes, self.baseline, self.decoder) - self.ctrl
        true = self.d.X[i] - self.d.ctrl
        pr = pearson(pred - self.ms, true - self.ms)
        top = np.argsort(-np.abs(true))[:50]
        pt = pearson(pred[top], true[top])
        return pr + w_top * pt - w_fmt * bad, {"pearson_resid": pr, "pearson_top50": pt, "bad_frac": bad,
                                               "n_genes": len(signed)}


def completion_logprobs(model, prompt_ids: torch.Tensor, comp_ids: torch.Tensor) -> torch.Tensor:
    """Sum-free per-token log-probs of `comp_ids` given the prompt (batch of completions, right padded with -1)."""
    B, T = comp_ids.shape
    pad = tokenizer().pad_token_id
    full = torch.cat([prompt_ids.expand(B, -1), comp_ids.clamp(min=0).masked_fill(comp_ids < 0, pad)], 1)
    attn = torch.cat([torch.ones_like(prompt_ids).expand(B, -1), (comp_ids >= 0).long()], 1)
    out = model(input_ids=full, attention_mask=attn, logits_to_keep=T + 1)
    logits = out.logits[:, :-1].float()  # position t predicts completion token t
    lp = torch.log_softmax(logits, -1)
    return lp.gather(-1, comp_ids.clamp(min=0).unsqueeze(-1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--n-eval", type=int, default=32)
    ap.add_argument("--auto-targets", action="store_true", default=True)
    ap.add_argument("--out", default=str(RESULTS / "grpo_lora"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    from peft import LoraConfig, get_peft_model

    if args.device == "cpu":
        torch.set_num_threads(4)
        base = R.load_model()
    else:
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16).to(args.device)
    mods, layers, rank = auto_targets()
    print(f"LoRA targets {mods} layers {layers} rank {rank}")
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=mods,
                     layers_to_transform=layers, layers_pattern="layers")
    model = get_peft_model(base, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()  # LoRA weights in fp32; peft casts activations to the adapter dtype
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    env = Env(args.n_train, args.seed)
    tok = tokenizer()
    eot = tok.convert_tokens_to_ids("<turn|>")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "log.jsonl", "a")
    rng = np.random.default_rng(args.seed)

    def rollout(i, n, sample=True):
        ids = R.encode(env.prompt(i)).to(args.device)
        model.eval()
        with torch.no_grad():
            g = model.generate(input_ids=ids.expand(n, -1), attention_mask=torch.ones_like(ids).expand(n, -1),
                               max_new_tokens=args.max_new_tokens, do_sample=sample,
                               temperature=args.temperature if sample else None, top_k=None, top_p=None,
                               pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot])
        comp = g[:, ids.shape[1]:].clone()
        # mask everything after the first stop token (keep the stop token itself: it is an action)
        stop = (comp == eot) | (comp == tok.eos_token_id) | (comp == tok.pad_token_id)
        after = stop.long().cumsum(1) - stop.long() > 0
        comp[after] = -1
        texts = [tok.decode(c[c >= 0], skip_special_tokens=True) for c in comp]
        return ids, comp, texts

    def evaluate(step):
        scores = []
        for i in env.test[: args.n_eval]:
            _, _, texts = rollout(i, 1, sample=True)
            scores.append(env.reward(i, texts[0])[1].get("pearson_resid", -1.0))
        rec = {"step": step, "eval_pearson_resid": float(np.mean(scores)), "n": len(scores)}
        print(rec, flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    for step in range(1, args.steps + 1):
        t0 = time.time()
        i = int(rng.choice(env.train))
        ids, comp, texts = rollout(i, args.group)
        rewards, infos = zip(*(env.reward(i, t) for t in texts))
        r = torch.tensor(rewards, dtype=torch.float32, device=args.device)
        adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-4)
        mask = (comp >= 0).float()
        model.train()
        with torch.no_grad(), model.disable_adapter():
            ref_lp = completion_logprobs(model, ids, comp)
        lp = completion_logprobs(model, ids, comp)
        delta = (ref_lp - lp).clamp(-20, 20)
        kl = torch.exp(delta) - delta - 1.0
        tok_loss = -adv[:, None] * lp + args.beta * kl
        loss = ((tok_loss * mask).sum(1) / mask.sum(1).clamp(min=1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        rec = {"step": step, "pert": env.d.perts[i], "reward_mean": float(r.mean()), "reward_std": float(r.std(unbiased=False)),
               "pearson_resid_mean": float(np.mean([x.get("pearson_resid", -1) for x in infos])),
               "len_mean": float(mask.sum(1).mean()), "kl": float((kl * mask).sum() / mask.sum()),
               "loss": float(loss), "grad_norm": float(gn), "sec": time.time() - t0}
        print(rec, flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(step)
            model.save_pretrained(out_dir / f"step{step}")


if __name__ == "__main__":
    main()
