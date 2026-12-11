"""Meta-train the fast memory: learn *how to learn at inference time*.

Outer loop (this script, ordinary backprop) trains the memory projections,
gates, prior and output path plus a LoRA on the backbone. Inner loop (inside
every forward pass) is the memory's own gradient descent on the experience.
The loss is measured in a fresh session that can only see the past through
the memory, so the outer loop is pushed to make inner learning useful.
"""

import argparse
import json
import math
import os
import random
import time

import torch

from plastic_lm.episodes import (fixed_eval_episodes, generative_eval, query_losses, sample_batch,
                                 write_experience)
from plastic_lm.memory import MemoryConfig
from plastic_lm.model import PlasticConfig, PlasticLM


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="runs/meta")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--memory_layers", default="12,18")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr_mem", type=float, default=2e-3)
    ap.add_argument("--lr_lora", type=float, default=2e-4)
    ap.add_argument("--lr_gain", type=float, default=1e-2)
    ap.add_argument("--gain_every", type=int, default=10, help="measure memory gain every N steps")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--kl_general", type=float, default=1.0)
    ap.add_argument("--kl_other", type=float, default=0.2)
    ap.add_argument("--bank", default="data/general_bank.json")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_episodes", type=int, default=24)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p_open", type=float, default=0.5, help="share of training values that are nonce words")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max_time_h", type=float, default=100.0)
    return ap.parse_args()


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, total - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


def main():
    args = parse()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    if args.resume:
        model = PlasticLM.load(args.resume)
    else:
        cfg = PlasticConfig(base_model=args.base,
                            memory_layers=tuple(int(x) for x in args.memory_layers.split(",")),
                            memory=MemoryConfig(n_heads=args.heads, head_dim=args.head_dim, chunk_size=args.chunk))
        model = PlasticLM(cfg)
    bank = json.load(open(args.bank)) if os.path.exists(args.bank) else []
    print(f"general bank: {len(bank)} items", flush=True)
    if not args.resume:
        calib = [b["prompt"] + " " + b["answer"] for b in bank] or ["Ciao, come stai? Tutto bene, grazie."]
        model.calibrate_memory(calib)
        print("calibrated memory centres", {k: round(float(m.center.norm()), 3) for k, m in model.memories.items()},
              flush=True)
    model.train()
    gains = [m.gain for m in model.memories.values()]
    other_mem = [p for p in model.memory_parameters() if all(p is not g for g in gains)]
    opt = torch.optim.AdamW([
        {"params": other_mem, "lr": args.lr_mem, "weight_decay": 0.0},
        {"params": gains, "lr": args.lr_gain, "weight_decay": 0.0},
        {"params": model.lora_parameters(), "lr": args.lr_lora, "weight_decay": 0.0},
    ], betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(args.warmup, args.steps))
    start = 0
    state_path = os.path.join(args.out, "trainer.pt")
    if args.resume and os.path.exists(os.path.join(args.resume, "trainer.pt")):
        blob = torch.load(os.path.join(args.resume, "trainer.pt"), weights_only=False)
        opt.load_state_dict(blob["opt"])
        sched.load_state_dict(blob["sched"])
        start = blob["step"]
        print("resumed at step", start, flush=True)
    rng = random.Random(args.seed + start)
    eval_eps = fixed_eval_episodes(args.eval_episodes, n_sessions=2)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0 = time.time()
    ema = None
    for step in range(start, args.steps):
        ts = time.time()
        batch = sample_batch(model, rng, args.batch, "train", bank, p_open=args.p_open)
        state = write_experience(model, batch)
        out = query_losses(model, batch, state, kl_other_weight=args.kl_other)
        loss = out["ce"] + args.kl_general * out["kl_general"] + args.kl_other * out["kl_other"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.memory_parameters() + model.lora_parameters(), 1.0)
        opt.step()
        sched.step()
        ce = float(out["ce"].detach())
        ema = ce if ema is None else 0.95 * ema + 0.05 * ce
        rec = {"step": step + 1, "loss": float(loss.detach()), "ce": ce, "ce_ema": ema, "acc": float(out["acc"]),
               "kl_general": float(out["kl_general"].detach()), "kl_other": float(out["kl_other"].detach()), "grad_norm": float(gn),
               "sessions": len(batch.writes), "sec": time.time() - ts,
               "o_proj": {k: float(m.o_proj.weight.norm()) for k, m in model.memories.items()},
               "mem": {k: {"surprise": round(float(s.last_surprise.mean()), 4),
                           "fw_norm": round(float(s.fast_weight_norm().mean()), 3)} for k, s in state.items()}}
        rec["gain"] = {k: round(float(m.gain), 4) for k, m in model.memories.items()}
        if args.gain_every and (step + 1) % args.gain_every == 0:
            # same batch, same weights, but no experience: what the memory is worth
            with torch.no_grad():
                # both measured with the same (post-step) weights
                st_exp = write_experience(model, batch)
                with_exp = query_losses(model, batch, st_exp, kl_other_weight=0, compute_reference=False)
                fresh = query_losses(model, batch, model.init_memory(len(batch.episodes)), kl_other_weight=0,
                                     compute_reference=False)
            rec["ce_with_experience"] = float(with_exp["ce"])
            rec["ce_fresh_memory"] = float(fresh["ce"])
            rec["memory_gain"] = float(fresh["ce"]) - float(with_exp["ce"])
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        last = step + 1 == args.steps
        if (step + 1) % args.save_every == 0 or last:
            model.save(args.out)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1}, state_path)
        if (step + 1) % args.eval_every == 0 or last:
            model.eval()
            res_mem = generative_eval(model, eval_eps, use_memory=True)
            res_nomem = generative_eval(model, eval_eps[: len(eval_eps) // 2], use_memory=False)
            model.train()
            ev = {"step": step + 1, "eval_memory": {k: v for k, v in res_mem.items() if k != "samples"},
                  "eval_no_memory": {k: v for k, v in res_nomem.items() if k != "samples"},
                  "samples": res_mem["samples"][:6]}
            print("EVAL " + json.dumps(ev, ensure_ascii=False), flush=True)
            log.write(json.dumps({"eval": ev}, ensure_ascii=False) + "\n")
            log.flush()
        if (time.time() - t0) / 3600 > args.max_time_h:
            model.save(args.out)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1}, state_path)
            print("time budget reached", flush=True)
            break


if __name__ == "__main__":
    main()
