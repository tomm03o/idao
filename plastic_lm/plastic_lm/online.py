"""Online slow-weight learning: the model changes its adapters while it is used.

Three signals are turned into gradient steps on the LoRA adapters while the
model is in service:

* ``sft``       - a target answer is known (a correction from the user, a
                  confirmed good answer): maximise its likelihood.
* ``reinforce`` - only a scalar judgement is known (thumbs up/down, a game
                  score): REINFORCE with a running baseline on the model's own
                  sampled answer.
* ``sleep``     - offline consolidation: replay of everything learned so far,
                  then the adapters are merged into the backbone.

Every update is regularised towards the consolidated model (KL on the same
tokens, adapters off & memory off) and interleaved with replay of past
experiences, the two standard defences against catastrophic forgetting.
Slow-weight learning is done *without* the fast memory: consolidation has to
make the knowledge independent from the fast store.
"""

from __future__ import annotations

import json
import os
import random
from collections import deque
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .data.chat_tokens import encode_session, pad_sessions
from .model import PlasticLM


@dataclass
class OnlineConfig:
    lr: float = 1e-4
    kl_coef: float = 0.1
    replay_size: int = 1024
    replay_per_update: int = 2
    steps_per_update: int = 2
    max_grad_norm: float = 1.0
    baseline_momentum: float = 0.9
    sleep_epochs: int = 2
    sleep_batch: int = 4


class OnlineLearner:
    def __init__(self, model: PlasticLM, cfg: OnlineConfig | None = None, seed: int = 0):
        self.model = model
        self.cfg = cfg or OnlineConfig()
        self.opt = torch.optim.AdamW(model.lora_parameters(), lr=self.cfg.lr, weight_decay=0.0)
        self.replay: deque = deque(maxlen=self.cfg.replay_size)
        self.baseline = 0.0
        self.n_updates = 0
        self.rng = random.Random(seed)
        self.stop = model.stop_token_ids()

    # --------------------------------------------------------------- losses
    def _sequence_loss(self, messages_list: list[list[dict]], weights: list[float]) -> tuple[torch.Tensor, dict]:
        """Weighted NLL of the *last* assistant turn of each conversation + KL to reference."""
        tok = self.model.tokenizer
        encs = []
        for msgs in messages_list:
            enc = encode_session(tok, msgs, self.stop, supervise="none", kl_turns={len(msgs) - 1})
            # encode_session put the last assistant turn in the kl mask; use it as the target mask
            enc.loss, enc.kl = enc.kl, [0] * len(enc.ids)
            encs.append(enc)
        b = pad_sessions(encs, tok.pad_token_id)
        ids, attn = b["input_ids"], b["attention_mask"]
        sel = b["loss_mask"][:, 1:].bool()
        with self.model.memory_off():
            _, _, hid = self.model(ids, attention_mask=attn, logits_to_keep=1, return_hidden=True)
        lg = self.model.base.lm_head(hid[:, :-1][sel]).float()
        tgt = ids[:, 1:][sel]
        nll = F.cross_entropy(lg, tgt, reduction="none")
        # per-sequence mean, then weighted
        seq_idx = torch.arange(ids.shape[0]).unsqueeze(1).expand_as(sel)[sel]
        w = torch.tensor(weights, dtype=torch.float32)
        per_seq = torch.zeros(ids.shape[0]).index_add(0, seq_idx, nll) / sel.sum(1).clamp(min=1)
        policy_loss = (per_seq * w).sum() / max(1, len(weights))
        with torch.no_grad(), self.model.reference():
            _, _, rhid = self.model(ids, attention_mask=attn, logits_to_keep=1, return_hidden=True)
            rl = F.log_softmax(self.model.base.lm_head(rhid[:, :-1][sel]).float(), -1)
        lp = F.log_softmax(lg, -1)
        kl = (lp.exp() * (lp - rl)).sum(-1).mean()  # KL(model || reference)
        loss = policy_loss + self.cfg.kl_coef * kl
        return loss, {"nll": float(per_seq.mean().detach()), "kl": float(kl.detach())}

    def _step(self, messages_list, weights) -> dict:
        self.model.train()
        stats = {}
        for _ in range(self.cfg.steps_per_update):
            msgs, ws = list(messages_list), list(weights)
            if self.replay:
                for item in self.rng.sample(list(self.replay), k=min(self.cfg.replay_per_update, len(self.replay))):
                    msgs.append(item["messages"])
                    ws.append(item["weight"])
            loss, stats = self._sequence_loss(msgs, ws)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.lora_parameters(), self.cfg.max_grad_norm)
            self.opt.step()
        self.model.eval()
        self.n_updates += 1
        return stats

    # ------------------------------------------------------------- signals
    def sft(self, messages: list[dict], remember: bool = True) -> dict:
        """Learn that ``messages[-1]`` (an assistant turn) is the right answer."""
        assert messages[-1]["role"] == "assistant"
        stats = self._step([messages], [1.0])
        if remember:
            self.replay.append({"messages": messages, "weight": 1.0})
        return stats

    def reinforce(self, messages: list[dict], reward: float) -> dict:
        """Policy gradient on the model's own answer ``messages[-1]`` with scalar reward."""
        assert messages[-1]["role"] == "assistant"
        adv = reward - self.baseline
        self.baseline = self.cfg.baseline_momentum * self.baseline + (1 - self.cfg.baseline_momentum) * reward
        stats = self._step([messages], [adv])
        stats["advantage"] = adv
        if reward > 0:
            self.replay.append({"messages": messages, "weight": 1.0})
        return stats

    def sleep(self, merge: bool = True) -> dict:
        """Replay everything learned (several epochs), then consolidate into the backbone."""
        items = list(self.replay)
        stats = {}
        if items:
            self.model.train()
            for _ in range(self.cfg.sleep_epochs):
                self.rng.shuffle(items)
                for i in range(0, len(items), self.cfg.sleep_batch):
                    chunk = items[i:i + self.cfg.sleep_batch]
                    loss, stats = self._sequence_loss([c["messages"] for c in chunk], [c["weight"] for c in chunk])
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.lora_parameters(), self.cfg.max_grad_norm)
                    self.opt.step()
            self.model.eval()
        if merge:
            self.model.consolidate()
            # optimizer moments refer to the old (now merged) adapter
            self.opt = torch.optim.AdamW(self.model.lora_parameters(), lr=self.cfg.lr, weight_decay=0.0)
        stats["replayed"] = len(items)
        return stats

    # --------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "online_state.json"), "w") as f:
            json.dump({"cfg": asdict(self.cfg), "baseline": self.baseline, "n_updates": self.n_updates,
                       "replay": list(self.replay)}, f, ensure_ascii=False)
        torch.save(self.opt.state_dict(), os.path.join(path, "online_opt.pt"))

    def load(self, path: str) -> None:
        p = os.path.join(path, "online_state.json")
        if not os.path.exists(p):
            return
        with open(p) as f:
            d = json.load(f)
        self.baseline = d["baseline"]
        self.n_updates = d["n_updates"]
        self.replay = deque(d["replay"], maxlen=self.cfg.replay_size)
        op = os.path.join(path, "online_opt.pt")
        if os.path.exists(op):
            try:
                self.opt.load_state_dict(torch.load(op, weights_only=False))
            except (ValueError, KeyError):
                pass
