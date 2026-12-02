"""Train an LLM agent to do biology with the CellGemma harness, by multi-turn GRPO.

CellGemma itself is non-conversational (it only emits gene lists), so the agent is a general instruction
model that uses CellGemma as an instrument through harness/tools.py. One episode (CellGemmaAgentEnv):
    system: tool specs + protocol   user: question
    loop:   agent emits ONE JSON object -> {"tool": name, "args": {...}}  or  {"answer": ...}
            env returns the tool result as the next user turn
Reward = env reward (task score - cost per call - cost per CellGemma second) - format penalty.
GRPO: G episodes per question, advantage = (R - mean_G)/std_G applied to every token the AGENT produced in
that episode (tool results and prompts are masked), plus exact-sample KL to the frozen policy (adapter off).

GPU:  python harness/agent_grpo.py --model google/gemma-3-4b-it --steps 400 --group 8
CPU smoke test (plumbing only): python harness/agent_grpo.py --model HuggingFaceTB/SmolLM2-135M-Instruct \
          --steps 1 --group 2 --max-turns 2 --max-new-tokens 48
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.agent_env import CellGemmaAgentEnv  # noqa: E402
from harness.registry import Run  # noqa: E402

SYSTEM = """You are a computational biologist. You can call tools that query CellGemma (a model of how cells
respond to perturbations), a knowledge graph, and measured CRISPRi screens of OTHER knockdowns.
Reply with exactly ONE JSON object per turn and nothing else:
  {"tool": "<name>", "args": {...}}   to call a tool, or
  {"answer": <answer>}               to finish (a list of 20 gene symbols, "up"/"down", or a gene symbol).
Tools:
"""


def parse_action(text: str) -> tuple[dict | None, bool]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, False
    s = m.group(0)
    for end in range(len(s), 0, -1):  # tolerate trailing garbage after the object
        try:
            obj = json.loads(s[:end])
            if isinstance(obj, dict) and ("tool" in obj or "answer" in obj):
                return obj, True
        except Exception:
            continue
    return None, False


class Agent:
    def __init__(self, model_id: str, device: str, lora_r: int):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        base = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
        cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, target_modules="all-linear", lora_dropout=0.0)
        self.model = get_peft_model(base, cfg)
        self.device = device

    def render(self, messages: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def act(self, messages, max_new_tokens: int, temperature: float) -> str:
        ids = self.tok(self.render(messages), return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        self.model.eval()
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                  do_sample=True, temperature=temperature, top_p=1.0, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    def episode_segments(self, messages: list[dict]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """One (ids, mask) per agent turn: exactly the prefix the agent was conditioned on + the reply it sampled.
        Scoring each turn against its own rendered prefix avoids any re-tokenisation drift of earlier turns."""
        segs = []
        for k, m in enumerate(messages):
            if m["role"] != "assistant":
                continue
            prefix = self.tok(self.render(messages[:k]), add_special_tokens=False).input_ids
            reply = self.tok(m["content"], add_special_tokens=False).input_ids
            ids = torch.tensor([prefix + reply], device=self.device)
            mask = torch.tensor([[0.0] * len(prefix) + [1.0] * len(reply)], device=self.device)
            segs.append((ids, mask))
        return segs

    def logprobs(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=ids)
        lp = torch.log_softmax(out.logits[:, :-1].float(), -1)
        return lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def play(agent: Agent, env: CellGemmaAgentEnv, obs0: dict, max_turns: int, max_new_tokens: int, temp: float):
    tools_txt = json.dumps([{k: t[k] for k in ("name", "description", "input_schema")} for t in obs0["tools"]])
    messages = [{"role": "system", "content": SYSTEM + tools_txt}, {"role": "user", "content": obs0["question"]}]
    fmt_errors = 0
    for turn in range(max_turns):
        text = agent.act(messages, max_new_tokens, temp)
        messages.append({"role": "assistant", "content": text})
        action, ok = parse_action(text)
        if not ok:
            fmt_errors += 1
            action = {"answer": None} if turn == max_turns - 1 else None
        if action is None:
            messages.append({"role": "user", "content": "Invalid. Reply with exactly one JSON object."})
            continue
        if turn == max_turns - 1 and "answer" not in action:
            action = {"answer": None}
        obs, r, done = env.step(action)
        if done:
            return messages, r, obs.get("score", 0.0), fmt_errors
        messages.append({"role": "user", "content": "Tool result: " + json.dumps(obs["result"])[:3000]})
    obs, r, _ = env.step({"answer": None})
    return messages, r, 0.0, fmt_errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3-4b-it")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--fmt-penalty", type=float, default=0.1)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=50)
    args = ap.parse_args()
    torch.manual_seed(0)
    agent = Agent(args.model, args.device, args.lora_r)
    opt = torch.optim.AdamW([p for p in agent.model.parameters() if p.requires_grad], lr=args.lr)
    env = CellGemmaAgentEnv(split="train", seed=0)
    with Run("agent_grpo", config=vars(args)) as run:
        for step in range(1, args.steps + 1):
            t0 = time.time()
            q = env.reset()
            task_state = (env.ep.task, env.ep.question, env.ep.pert, env.ep.truth)
            eps = []
            for g in range(args.group):
                env.ep.__init__(*task_state)              # same question for every member of the group
                env.tools.calls.clear()
                msgs, r, score, fe = play(agent, env, q, args.max_turns, args.max_new_tokens, args.temperature)
                eps.append((msgs, r - args.fmt_penalty * fe, score, fe))
            R = torch.tensor([e[1] for e in eps])
            A = (R - R.mean()) / (R.std() + 1e-6)
            agent.model.train()
            opt.zero_grad()
            kl_tot = 0.0
            for (msgs, _, _, _), a in zip(eps, A):
                segs = agent.episode_segments(msgs)
                n_tok = sum(float(mk.sum()) for _, mk in segs) or 1.0
                for ids, mask in segs:
                    m = mask[:, 1:]
                    lp = agent.logprobs(ids)
                    with torch.no_grad(), agent.model.disable_adapter():
                        ref = agent.logprobs(ids)
                    d = (ref - lp).clamp(-20, 20)
                    kl = torch.exp(d) - d - 1
                    loss = ((-a * lp + args.beta * kl) * m).sum() / n_tok / len(eps)
                    loss.backward()
                    kl_tot += float((kl * m).sum()) / n_tok
            torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
            opt.step()
            rec = {"step": step, "task": env.ep.task, "reward_mean": float(R.mean()), "score_mean": float(np.mean([e[2] for e in eps])),
                   "format_errors": int(sum(e[3] for e in eps)), "kl": kl_tot / len(eps), "sec": round(time.time() - t0, 1)}
            run.log(**rec)
            print(json.dumps(rec), flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                agent.model.save_pretrained(run.artifact(f"lora_step{step}"))
        run.summary(final=rec)


if __name__ == "__main__":
    main()
