"""A conversation engine for PlasticLM that learns while it talks.

* Every token of the conversation (user and assistant, not the system prompt)
  flows once through the model and is written into the fast memory: the model
  learns from the conversation simply by having it.
* The KV cache of the current session is kept and extended incrementally, so a
  token is never processed (or written to memory) twice.
* A session is the short-term context. When it grows beyond
  ``max_context_tokens`` - or when the user starts a new one - the KV cache is
  dropped. The memory is not: it is the only bridge between sessions.
* Explicit feedback turns into slow-weight learning through
  :class:`plastic_lm.online.OnlineLearner` (reward, corrections, sleep).
"""

from __future__ import annotations

import json
import os
import time

import torch
from transformers.cache_utils import DynamicCache

from .model import PlasticLM
from .online import OnlineLearner

DEFAULT_SYSTEM = ("Sei un assistente con una memoria a lungo termine: ricordi quello che l'utente ti ha detto nelle "
                  "conversazioni precedenti. Rispondi in modo breve e preciso.")


def _common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class PlasticChat:
    def __init__(self, model: PlasticLM, learner: OnlineLearner | None = None, system_prompt: str = DEFAULT_SYSTEM,
                 max_context_tokens: int = 1536, max_new_tokens: int = 160, temperature: float = 0.7,
                 top_p: float = 0.9, repetition_penalty: float = 1.1, seed: int = 0):
        self.model = model.eval()
        self.learner = learner
        self.system_prompt = system_prompt
        self.max_context_tokens = max_context_tokens
        self.gen_kw = dict(max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                           repetition_penalty=repetition_penalty)
        self.generator = torch.Generator().manual_seed(seed)
        self.mem = model.init_memory(1)
        self.transcript: list[dict] = []
        self.session_id = 0
        self.new_session()

    # --------------------------------------------------------------- session
    def new_session(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.cache = DynamicCache(config=self.model.base.config)
        self.fed: list[int] = []
        self.session_id += 1

    def reset_memory(self) -> None:
        self.mem = self.model.init_memory(1)

    # ------------------------------------------------------------------ turn
    @torch.no_grad()
    def reply(self, user_text: str, temperature: float | None = None) -> str:
        self.messages.append({"role": "user", "content": user_text})
        full, wm = self.model.encode_chat(self.messages, add_generation_prompt=True)
        full_ids, wm = full[0].tolist(), wm[0].tolist()
        if len(full_ids) + self.gen_kw["max_new_tokens"] > self.max_context_tokens and len(self.messages) > 2:
            # context full: keep the long-term memory, start a fresh short-term context
            last = self.messages[-1]
            self.new_session()
            self.messages.append(last)
            full, wm = self.model.encode_chat(self.messages, add_generation_prompt=True)
            full_ids, wm = full[0].tolist(), wm[0].tolist()
        L = _common_prefix(full_ids, self.fed)
        cur = self.cache.get_seq_length()
        if L < cur:
            self.cache.crop(L - cur)  # negative = number of trailing tokens to drop
            assert self.cache.get_seq_length() == L
        # tokens already experienced (fed before, then re-tokenised differently) are not written twice
        new_ids = full_ids[L:]
        new_wm = [0 if (L + i) < len(self.fed) else wm[L + i] for i in range(len(new_ids))]
        kw = dict(self.gen_kw)
        if temperature is not None:
            kw["temperature"] = temperature
        gen, self.mem = self.model.generate(
            torch.tensor([new_ids]), mem_state=self.mem, write_mask=torch.tensor([new_wm]), cache=self.cache,
            past_length=L, keep_eos=True, generator=self.generator, **kw)
        raw = gen[0]
        stop = set(self.model.stop_token_ids())
        content_ids = raw[:-1] if raw and raw[-1] in stop else raw
        text = self.model.tokenizer.decode(content_ids, skip_special_tokens=True).strip()
        self.fed = full_ids + raw
        self.messages.append({"role": "assistant", "content": text})
        self.transcript.append({"t": time.time(), "session": self.session_id, "user": user_text, "assistant": text})
        return text

    @torch.no_grad()
    def experience(self, text: str) -> None:
        """Commit a piece of text to memory without answering (e.g. a correction, a document)."""
        msgs = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": text}]
        ids, wm = self.model.encode_chat(msgs, add_generation_prompt=False)
        _, self.mem, _ = self.model(ids, mem_state=self.mem, write_mask=wm, write_only=True)

    # -------------------------------------------------------------- feedback
    def last_exchange(self) -> list[dict] | None:
        if len(self.messages) >= 3 and self.messages[-1]["role"] == "assistant":
            return [dict(m) for m in self.messages]
        return None

    def feedback(self, reward: float) -> dict:
        ex = self.last_exchange()
        if ex is None or self.learner is None:
            return {"error": "nessuna risposta da valutare o apprendimento lento disattivato"}
        return self.learner.reinforce(ex, reward)

    def correct(self, corrected: str) -> dict:
        ex = self.last_exchange()
        if ex is None or self.learner is None:
            return {"error": "nessuna risposta da correggere o apprendimento lento disattivato"}
        ex[-1] = {"role": "assistant", "content": corrected}
        stats = self.learner.sft(ex)
        # the corrected answer becomes the context of the rest of this session ...
        self.messages[-1] = {"role": "assistant", "content": corrected}
        # ... and an experience in the long-term fast memory
        self.experience(f"Correzione: alla domanda \"{ex[-2]['content']}\" la risposta giusta è: {corrected}")
        return stats

    def sleep(self) -> dict:
        if self.learner is None:
            return {"error": "apprendimento lento disattivato"}
        return self.learner.sleep(merge=True)

    # ----------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self.model.save(path)
        self.model.save_memory(self.mem, os.path.join(path, "memory_state.pt"))
        if self.learner is not None:
            self.learner.save(path)
        with open(os.path.join(path, "transcript.jsonl"), "a") as f:
            for t in self.transcript:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        self.transcript = []

    def load_memory(self, path: str) -> None:
        p = os.path.join(path, "memory_state.pt")
        if os.path.exists(p):
            self.mem = self.model.load_memory(p)

    def stats(self) -> dict:
        return {"session": self.session_id, "context_tokens": len(self.fed),
                "memory": self.model.memory_stats(self.mem),
                "slow_updates": self.learner.n_updates if self.learner else 0,
                "replay": len(self.learner.replay) if self.learner else 0,
                "consolidations": len(self.model.consolidated)}
