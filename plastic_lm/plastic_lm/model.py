"""PlasticLM: a pretrained causal LM turned into a model that learns while it runs.

Two plasticity systems are grafted onto a frozen pretrained transformer
(complementary learning systems):

* fast weights - :class:`NeuralMemory` branches on the residual stream of a few
  decoder layers. They are rewritten by gradient descent inside every forward
  pass, i.e. *inference is training*. Their state persists across calls,
  conversations and episodes and can be saved to disk.
* slow weights - LoRA adapters on every projection of the transformer. They are
  updated online by :mod:`plastic_lm.online` (self-supervised, feedback,
  reinforcement learning) and periodically consolidated (merged) into the
  backbone.

The backbone is any Hugging Face decoder exposing ``model.model.layers`` and
``model.model.norm`` (Llama, Qwen2/3, Mistral, SmolLM, ...).
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from .lora import DEFAULT_TARGETS, LoRALinear, inject_lora, lora_disabled
from .memory import MemoryConfig, NeuralMemory, NeuralMemoryState

MemState = dict  # layer index (str) -> NeuralMemoryState


@dataclass
class PlasticConfig:
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    memory_layers: tuple = (9, 15)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    lora_r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_targets: tuple = DEFAULT_TARGETS
    lora_layers: tuple | None = None  # None = every decoder layer

    def to_dict(self) -> dict:
        d = asdict(self)
        d["memory"] = self.memory.to_dict()
        d["memory_layers"] = list(self.memory_layers)
        d["lora_targets"] = list(self.lora_targets)
        d["lora_layers"] = None if self.lora_layers is None else list(self.lora_layers)
        return d

    @staticmethod
    def from_dict(d: dict) -> "PlasticConfig":
        d = dict(d)
        d["memory"] = MemoryConfig(**d["memory"])
        d["memory_layers"] = tuple(d["memory_layers"])
        d["lora_targets"] = tuple(d["lora_targets"])
        if d.get("lora_layers") is not None:
            d["lora_layers"] = tuple(d["lora_layers"])
        return PlasticConfig(**d)


class _EarlyExit(Exception):
    pass


class _Ctx:
    __slots__ = ("states", "write_mask", "capture_hidden", "hidden", "stop_at", "token_emb")

    def __init__(self, states, write_mask, capture_hidden, stop_at=None, token_emb=None):
        self.states = states
        self.write_mask = write_mask
        self.capture_hidden = capture_hidden
        self.hidden = None
        self.stop_at = stop_at
        self.token_emb = token_emb


class PlasticLM(nn.Module):
    def __init__(self, cfg: PlasticConfig, base: nn.Module | None = None, tokenizer=None,
                 torch_dtype=torch.float32):
        super().__init__()
        self.cfg = cfg
        self.base = base if base is not None else AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=torch_dtype)
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(cfg.base_model)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.layers = self.base.model.layers
        d_model = self.base.config.hidden_size
        n_layers = len(self.layers)
        for li in cfg.memory_layers:
            if not 0 <= li < n_layers:
                raise ValueError(f"memory layer {li} outside [0, {n_layers})")
        self.memories = nn.ModuleDict({str(li): NeuralMemory(d_model, cfg.memory) for li in cfg.memory_layers})
        self.lora = inject_lora(self.layers, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout,
                                targets=cfg.lora_targets, layer_ids=cfg.lora_layers)
        self.lora_modules = nn.ModuleList(self.lora.values())
        self.consolidated: list[dict] = []  # low-rank deltas already merged into the backbone
        self.memory_enabled = True
        self._ctx: _Ctx | None = None
        self._hooks = []
        for li in cfg.memory_layers:
            self._hooks.append(self.layers[li].register_forward_hook(self._make_layer_hook(str(li))))
        self._hooks.append(self.base.model.norm.register_forward_hook(self._norm_hook))
        self.memories.to(next(self.base.parameters()).device)

    # ------------------------------------------------------------------ hooks
    def _make_layer_hook(self, key: str):
        def hook(module, args, output):
            ctx = self._ctx
            if ctx is None or not self.memory_enabled:
                return output
            h = output[0] if isinstance(output, tuple) else output
            delta, ctx.states[key] = self.memories[key](h, ctx.states[key], ctx.write_mask, ctx.token_emb)
            if ctx.stop_at == key:
                raise _EarlyExit()
            h = h + delta
            if isinstance(output, tuple):
                return (h,) + tuple(output[1:])
            return h
        return hook

    def _norm_hook(self, module, args, output):
        ctx = self._ctx
        if ctx is not None and ctx.capture_hidden:
            ctx.hidden = output

    # ------------------------------------------------------------------ state
    @property
    def device(self):
        return next(self.base.parameters()).device

    def init_memory(self, batch_size: int = 1) -> MemState:
        return {k: m.init_state(batch_size, device=self.device) for k, m in self.memories.items()}

    @staticmethod
    def detach_memory(state: MemState) -> MemState:
        return {k: s.detach() for k, s in state.items()}

    @staticmethod
    def select_memory(state: MemState, idx: torch.Tensor) -> MemState:
        return {k: s.index_select(idx) for k, s in state.items()}

    @staticmethod
    def cat_memory(states: list[MemState]) -> MemState:
        return {k: NeuralMemoryState.cat([s[k] for s in states]) for k in states[0]}

    def flush_memory(self, state: MemState) -> MemState:
        return {k: self.memories[k].flush(s) for k, s in state.items()}

    def memory_stats(self, state: MemState) -> dict:
        out = {}
        for k, s in state.items():
            out[k] = {
                "tokens_written": float(s.tokens_written.mean()),
                "updates": float(s.n_updates.mean()),
                "surprise": float(s.last_surprise.mean()),
                "fast_weight_norm": float(s.fast_weight_norm().mean()),
                "pending": s.pending,
            }
        return out

    @torch.no_grad()
    def calibrate_memory(self, texts: list[str], skip_first: int = 1) -> None:
        """Set each memory's centre to the mean normalised hidden state of its layer."""
        sums = {k: 0.0 for k in self.memories}
        counts = {k: 0 for k in self.memories}
        hooks = []

        def make(k):
            def hook(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                xn = self.memories[k].in_norm(h.float())[:, skip_first:]
                sums[k] = sums[k] + xn.reshape(-1, xn.shape[-1]).sum(0)
                counts[k] += xn.shape[0] * xn.shape[1]
            return hook

        for k in self.memories:
            hooks.append(self.layers[int(k)].register_forward_hook(make(k)))
        try:
            with self.reference():
                for t in texts:
                    ids = self.tokenizer(t, return_tensors="pt", add_special_tokens=False).input_ids
                    self.base(input_ids=ids.to(self.device))
        finally:
            for h in hooks:
                h.remove()
        for k, m in self.memories.items():
            m.center.copy_(sums[k] / max(1, counts[k]))

    # --------------------------------------------------------------- toggles
    @contextmanager
    def memory_off(self):
        prev = self.memory_enabled
        self.memory_enabled = False
        try:
            yield
        finally:
            self.memory_enabled = prev

    @contextmanager
    def adapters_off(self):
        with lora_disabled(list(self.lora_modules)):
            yield

    @contextmanager
    def reference(self):
        """The consolidated model: no adapters, no fast memory."""
        with self.adapters_off(), self.memory_off():
            yield

    @contextmanager
    def original(self):
        """The untouched pretrained model: consolidated deltas subtracted, no adapters, no memory."""
        with torch.no_grad():
            for record in reversed(self.consolidated):
                for name, d in record.items():
                    m = self.lora[name]
                    m.base.weight -= (d["B"].to(m.base.weight) @ d["A"].to(m.base.weight)) * d["scaling"]
        try:
            with self.reference():
                yield
        finally:
            with torch.no_grad():
                for record in self.consolidated:
                    self._apply_consolidated(record)

    def memory_parameters(self):
        return list(self.memories.parameters())

    def lora_parameters(self):
        ps = []
        for m in self.lora_modules:
            ps += [m.lora_A, m.lora_B]
        return ps

    # --------------------------------------------------------------- forward
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                mem_state: MemState | None = None, write_mask: torch.Tensor | None = None,
                cache=None, use_cache: bool = False, position_ids: torch.Tensor | None = None,
                logits_to_keep: int = 0, return_hidden: bool = False, write_only: bool = False):
        """Run the model, reading from and writing to the fast memory.

        Returns ``(logits, new_mem_state, hidden_or_None)``. ``hidden`` is the final
        normalised hidden state (B, T, d) when ``return_hidden``. With
        ``write_only`` the forward pass stops right after the deepest memory layer
        (nothing above it can influence the memory) and logits are ``None``: this is
        how pure experience is committed to memory at a fraction of the cost.
        """
        B, T = input_ids.shape
        if mem_state is None:
            mem_state = self.init_memory(B)
        if write_mask is None:
            write_mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        if attention_mask is not None and position_ids is None and cache is None:
            position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        if write_only and (cache is not None or not self.memory_enabled):
            raise ValueError("write_only requires memory enabled and no KV cache")
        stop_at = str(max(self.cfg.memory_layers)) if write_only else None
        token_emb = None
        if self.memory_enabled and self.cfg.memory.value_source == "token":
            token_emb = self.base.get_input_embeddings()(input_ids)
        ctx = _Ctx(dict(mem_state), write_mask, return_hidden, stop_at, token_emb)
        prev = self._ctx
        self._ctx = ctx
        try:
            out = self.base(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, use_cache=use_cache, logits_to_keep=logits_to_keep)
            logits = out.logits
        except _EarlyExit:
            logits = None
        finally:
            self._ctx = prev
        return logits, ctx.states, ctx.hidden

    # ------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, mem_state: MemState | None = None,
                 attention_mask: torch.Tensor | None = None, write_mask: torch.Tensor | None = None,
                 max_new_tokens: int = 128, temperature: float = 0.7, top_p: float = 0.9, top_k: int = 50,
                 repetition_penalty: float = 1.1, write_generated: bool = True, eos_token_ids=None,
                 generator: torch.Generator | None = None, cache=None, past_length: int = 0,
                 keep_eos: bool = False):
        """Sample a continuation. Generated tokens are also written into memory
        (the model experiences its own words) unless ``write_generated=False``.

        ``cache``/``past_length`` continue an existing KV cache (batch size 1, no
        padding): the new ``input_ids`` are appended after ``past_length`` tokens.
        Every generated token, the final stop token included, is fed through the
        model, so the cache and the memory both contain the full reply.

        Returns ``(list of generated id lists, new_mem_state)``; stop tokens are
        stripped unless ``keep_eos``.
        """
        B = input_ids.shape[0]
        dev = self.device
        input_ids = input_ids.to(dev)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        attention_mask = attention_mask.to(dev)
        if mem_state is None:
            mem_state = self.init_memory(B)
        if eos_token_ids is None:
            eos_token_ids = self.stop_token_ids()
        eos = torch.tensor(sorted(set(eos_token_ids)), device=dev)
        if cache is None:
            cache = DynamicCache(config=self.base.config)
            pos = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        else:
            if B != 1 or past_length != cache.get_seq_length():
                raise ValueError("continuing a cache requires batch 1 and past_length == cached length")
            T = input_ids.shape[1]
            pos = torch.arange(past_length, past_length + T, device=dev).unsqueeze(0)
            attention_mask = torch.ones(1, past_length + T, dtype=torch.long, device=dev)
        if write_mask is None:
            write_mask = attention_mask[:, -input_ids.shape[1]:]
        logits, state, _ = self.forward(input_ids, attention_mask=attention_mask, mem_state=mem_state,
                                        write_mask=write_mask, cache=cache, use_cache=True,
                                        position_ids=pos, logits_to_keep=1)
        next_pos = pos[:, -1:] + 1
        seen = input_ids.clone()
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        generated = [[] for _ in range(B)]
        pad = self.tokenizer.pad_token_id
        for _ in range(max_new_tokens):
            lg = logits[:, -1].float()
            if repetition_penalty and repetition_penalty != 1.0:
                prev = torch.gather(lg, 1, seen)
                prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
                lg = lg.scatter(1, seen, prev)
            if temperature is None or temperature <= 0:
                nxt = lg.argmax(-1)
            else:
                lg = lg / temperature
                if top_k and top_k > 0:
                    kth = torch.topk(lg, min(top_k, lg.shape[-1]), dim=-1).values[:, -1:]
                    lg = lg.masked_fill(lg < kth, float("-inf"))
                if top_p and top_p < 1.0:
                    sl, si = torch.sort(lg, descending=True, dim=-1)
                    cp = torch.softmax(sl, -1).cumsum(-1)
                    drop = cp - torch.softmax(sl, -1) > top_p
                    sl = sl.masked_fill(drop, float("-inf"))
                    lg = torch.full_like(lg, float("-inf")).scatter(1, si, sl)
                nxt = torch.multinomial(torch.softmax(lg, -1), 1, generator=generator).squeeze(-1)
            nxt = torch.where(finished, torch.full_like(nxt, pad), nxt)
            for b in range(B):
                if not finished[b]:
                    generated[b].append(int(nxt[b]))
            is_eos = torch.isin(nxt, eos)
            alive = (~finished).long()
            step_attn = alive.unsqueeze(1)
            step_write = (alive * (1 if write_generated else 0)).unsqueeze(1)
            finished = finished | is_eos
            if bool(finished.all()):
                # still feed the final token so that it is written to memory
                attention_mask = torch.cat([attention_mask, step_attn], 1)
                _, state, _ = self.forward(nxt.unsqueeze(1), attention_mask=attention_mask, mem_state=state,
                                           write_mask=step_write, cache=cache, use_cache=True,
                                           position_ids=next_pos, logits_to_keep=1)
                break
            attention_mask = torch.cat([attention_mask, step_attn], 1)
            seen = torch.cat([seen, nxt.unsqueeze(1)], 1)
            logits, state, _ = self.forward(nxt.unsqueeze(1), attention_mask=attention_mask, mem_state=state,
                                            write_mask=step_write, cache=cache, use_cache=True,
                                            position_ids=next_pos, logits_to_keep=1)
            next_pos = next_pos + 1
        if not keep_eos:
            for b in range(B):
                if generated[b] and generated[b][-1] in eos_token_ids:
                    generated[b] = generated[b][:-1]
        return generated, state

    def stop_token_ids(self) -> list[int]:
        tok = self.tokenizer
        ids = set()
        if tok.eos_token_id is not None:
            ids.add(tok.eos_token_id)
        for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>"):
            tid = tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
                ids.add(tid)
        gen_cfg = getattr(self.base, "generation_config", None)
        if gen_cfg is not None and gen_cfg.eos_token_id is not None:
            e = gen_cfg.eos_token_id
            ids.update(e if isinstance(e, (list, tuple)) else [e])
        return sorted(ids)

    # ------------------------------------------------------------ chat utils
    def encode_chat(self, messages: list[dict], add_generation_prompt: bool = True,
                    mask_system: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenise a conversation. Returns ``(ids (1,T), write_mask (1,T))`` where
        the system prompt is excluded from memory writes (it is repeated every
        turn and carries no new experience)."""
        tok = self.tokenizer
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids
        wm = torch.ones_like(ids)
        if mask_system and messages and messages[0]["role"] == "system":
            sys_text = tok.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=False)
            if text.startswith(sys_text):
                n = len(tok(sys_text, add_special_tokens=False).input_ids)
                if ids[0, :n].tolist() == tok(sys_text, add_special_tokens=False).input_ids:
                    wm[:, :n] = 0
        return ids, wm

    # ----------------------------------------------------------- persistence
    @torch.no_grad()
    def consolidate(self) -> None:
        """Merge the slow adapters into the backbone (and remember the delta)."""
        record = {}
        for name, m in self.lora.items():
            if float(m.lora_B.abs().max()) == 0.0:
                continue
            record[name] = {"A": m.lora_A.detach().cpu().clone(), "B": m.lora_B.detach().cpu().clone(),
                            "scaling": m.scaling}
            m.merge()
        if record:
            self.consolidated.append(record)

    @torch.no_grad()
    def _apply_consolidated(self, record: dict) -> None:
        for name, d in record.items():
            m = self.lora[name]
            m.base.weight += (d["B"].to(m.base.weight) @ d["A"].to(m.base.weight)) * d["scaling"]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "plastic_config.json"), "w") as f:
            json.dump(self.cfg.to_dict(), f, indent=2)
        torch.save({
            "memories": {k: v.detach().cpu() for k, v in self.memories.state_dict().items()},
            "lora": {n: {"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu()} for n, m in self.lora.items()},
            "consolidated": self.consolidated,
        }, os.path.join(path, "plastic_weights.pt"))

    @classmethod
    def load(cls, path: str, base_model: str | None = None, torch_dtype=torch.float32) -> "PlasticLM":
        with open(os.path.join(path, "plastic_config.json")) as f:
            cfg = PlasticConfig.from_dict(json.load(f))
        if base_model is not None:
            cfg.base_model = base_model
        model = cls(cfg, torch_dtype=torch_dtype)
        blob = torch.load(os.path.join(path, "plastic_weights.pt"), map_location="cpu", weights_only=False)
        model.memories.load_state_dict(blob["memories"])
        for record in blob.get("consolidated", []):
            model._apply_consolidated(record)
        model.consolidated = list(blob.get("consolidated", []))
        with torch.no_grad():
            for n, d in blob["lora"].items():
                model.lora[n].lora_A.copy_(d["A"])
                model.lora[n].lora_B.copy_(d["B"])
        return model

    @staticmethod
    def save_memory(state: MemState, path: str) -> None:
        torch.save({k: s.state_dict() for k, s in state.items()}, path)

    def load_memory(self, path: str) -> MemState:
        blob = torch.load(path, map_location=self.device, weights_only=False)
        return {k: NeuralMemoryState.from_state_dict(v).to(self.device) for k, v in blob.items()}


def token_logprobs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """log p(targets) for already aligned logits/targets of shape (B,T,V)/(B,T)."""
    return torch.gather(F.log_softmax(logits.float(), -1), -1, targets.unsqueeze(-1)).squeeze(-1)
