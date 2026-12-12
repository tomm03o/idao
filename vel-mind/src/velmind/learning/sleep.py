"""Il sonno: riaddestramento LoRA per lignaggio su episodi vissuti.

Due parti.

**1. Costruzione degli esempi** (``build_examples``). Da ``EpisodeRecord``:

* ogni episodio è reso come testo (osservazioni e decisioni in ordine
  temporale) e tokenizzato; ogni token riceve un ``kind``: ``2`` = token di
  una decisione dell'agente (obiettivo di *policy*), ``1`` = token di
  osservazione (obiettivo ausiliario di predizione, come nel documento di
  design), ``0`` = contesto non addestrato (prefisso di decisione, padding,
  separatore tra episodi);
* ritorno scontato ``G_t = Σ_k γ^k r_{t+k}`` per ogni decisione, baseline
  leave-one-out per gruppo (lignaggio di default) o media di gruppo,
  vantaggio ``A`` normalizzato a deviazione unitaria sull'insieme delle
  decisioni e clippato, peso ``w = clip(exp(β·A), w_min, w_max)``
  (*advantage-weighted regression*, Peng, Kumar, Zhang, Levine 2019,
  arXiv:1910.00177: massimizzare la verosimiglianza delle azioni pesate da
  ``exp(A/β)`` è una policy-improvement step con vincolo KL implicito, senza
  gradiente di policy ad alta varianza e con un normale loop di fine-tuning);
* packing in sequenze di lunghezza ``L`` (episodi più lunghi sono spezzati in
  blocchi; tra episodi diversi si inserisce ``eos_id`` se dato; non c'è
  maschera di attenzione a blocchi: il contesto di un episodio può "vedere" il
  precedente nella stessa sequenza, come nel packing standard).

Un token a cavallo di un confine è attribuito al segmento in cui *termina*
(con tokenizer lenti senza offset ogni segmento è tokenizzato a parte).

**2. Addestramento** (``SleepTrainer``): un adapter PEFT nominato per
lignaggio (non per individuo: addestrare migliaia di adapter ogni giorno è
infattibile; le differenze individuali vengono dal genoma e dalla memoria in
contesto). Perdita::

    L = Σ_{t∈policy} w_t · NLL_t / N_policy  +  μ · Σ_{t∈obs} NLL_t / N_obs

con le somme su tutto il batch (le micro-batch accumulano il gradiente esatto
del batch intero).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .corpus import EpisodeRecord
from .lora_merge import Adapter, adapter_from_peft_model, attach_adapter, load_adapter, save_adapter

KIND_NONE, KIND_OBS, KIND_POLICY = 0, 1, 2


# --------------------------------------------------------------------------
# Esempi
# --------------------------------------------------------------------------
@dataclass
class ExampleConfig:
    seq_len: int = 512
    gamma: float = 0.95
    beta: float = 1.0
    adv_clip: float = 3.0
    w_min: float = 0.05
    w_max: float = 20.0
    baseline: str = "loo"  # 'loo' | 'mean' | 'none'
    group_by: str = "lineage"  # 'lineage' | 'all'
    weighting: str = "awr"  # 'awr' | 'uniform'
    reward_offset: int = 0  # il ritorno della decisione a t parte da t + offset
    decision_prefix: str = ""  # contesto non addestrato prima di ogni decisione
    sep: str = "\n"
    eos_id: int | None = None
    pad_id: int = 0
    pack: bool = True
    min_policy_tokens: int = 0  # scarta sequenze con meno token di policy (solo se >0)

    def __post_init__(self) -> None:
        if self.baseline not in ("loo", "mean", "none"):
            raise ValueError(self.baseline)
        if self.group_by not in ("lineage", "all"):
            raise ValueError(self.group_by)
        if self.weighting not in ("awr", "uniform"):
            raise ValueError(self.weighting)
        if self.seq_len < 2:
            raise ValueError("seq_len >= 2")
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError("gamma in [0,1]")
        if not (0 < self.w_min <= self.w_max):
            raise ValueError("0 < w_min <= w_max")


@dataclass
class SleepExample:
    """Una sequenza di addestramento di lunghezza ``seq_len`` (padding incluso)."""

    input_ids: np.ndarray  # int64 [L]
    kind: np.ndarray  # int8 [L]
    weight: np.ndarray  # float32 [L]: w per policy, 1 per obs, 0 altrove
    length: int  # token reali (il resto è padding)
    lineages: tuple[int, ...] = ()

    def n_policy(self) -> int:
        return int(np.sum(self.kind[1 : self.length] == KIND_POLICY))

    def n_obs(self) -> int:
        return int(np.sum(self.kind[1 : self.length] == KIND_OBS))


def discounted_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """``G_i = Σ_{k≥0} γ^k r_{i+k}`` (ricorsione all'indietro)."""
    G = np.zeros(len(rewards), dtype=np.float64)
    acc = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        acc = float(rewards[i]) + gamma * acc
        G[i] = acc
    return G


def decision_returns(rec: EpisodeRecord, gamma: float, offset: int = 0) -> list[float]:
    """Ritorno scontato per ciascuna decisione di ``rec`` (nell'ordine di ``rec.decisions``)."""
    n = rec.tick_end - rec.tick_start + 1
    r = np.zeros(n, dtype=np.float64)
    for i, v in enumerate(rec.rewards[:n]):
        r[i] = v
    G = discounted_returns(r, gamma)
    out = []
    for t, _ in rec.decisions:
        i = t - rec.tick_start + offset
        out.append(float(G[i]) if 0 <= i < n else 0.0)
    return out


def compute_advantages(
    returns: Sequence[float], groups: Sequence[int], baseline: str = "loo", clip: float = 3.0
) -> np.ndarray:
    """Vantaggi: ritorno − baseline di gruppo, normalizzati (std=1) e clippati.

    ``loo``: baseline leave-one-out nel gruppo (``(Σ − G_i)/(n−1)``); un gruppo
    di un solo elemento usa la media globale degli altri. ``mean``: media di
    gruppo. ``none``: nessuna baseline (solo normalizzazione/clip).
    """
    G = np.asarray(returns, dtype=np.float64)
    n = len(G)
    if n == 0:
        return G
    g = np.asarray(groups)
    base = np.zeros(n)
    if baseline != "none":
        for key in np.unique(g):
            idx = np.where(g == key)[0]
            if baseline == "mean":
                base[idx] = G[idx].mean()
            elif len(idx) > 1:
                s = G[idx].sum()
                base[idx] = (s - G[idx]) / (len(idx) - 1)
            else:  # gruppo singolo: media degli altri decisioni, se esistono
                others = np.delete(G, idx)
                base[idx] = others.mean() if len(others) else G[idx]
    A = G - base
    sd = A.std()
    if sd > 1e-12:
        A = A / sd
    else:
        A = np.zeros_like(A)
    return np.clip(A, -clip, clip)


def awr_weights(adv: np.ndarray, beta: float, w_min: float, w_max: float) -> np.ndarray:
    return np.clip(np.exp(beta * adv), w_min, w_max)


@dataclass
class _Piece:
    text: str
    kind: int
    decision_index: int = -1  # indice globale della decisione, se kind == POLICY


def _record_pieces(rec: EpisodeRecord, cfg: ExampleConfig, dec_offset: int) -> list[_Piece]:
    pieces: list[_Piece] = []
    d = 0
    for _, kind, text in rec.timeline():
        if kind == "obs":
            pieces.append(_Piece(text + cfg.sep, KIND_OBS))
        else:
            if cfg.decision_prefix:
                pieces.append(_Piece(cfg.decision_prefix, KIND_NONE))
            pieces.append(_Piece(text + cfg.sep, KIND_POLICY, dec_offset + d))
            d += 1
    return pieces


def _timeline_decision_order(rec: EpisodeRecord) -> list[int]:
    """Indici di ``rec.decisions`` nell'ordine in cui compaiono nella timeline."""
    items = sorted(range(len(rec.decisions)), key=lambda i: (rec.decisions[i][0], i))
    return items


def _encode(tokenizer, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def tokenize_pieces(tokenizer, pieces: Sequence[_Piece]) -> tuple[list[int], list[int], list[int]]:
    """Restituisce ``(ids, kind, decision_index)`` per token."""
    text = "".join(p.text for p in pieces)
    if not text:
        return [], [], []
    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offs = enc["offset_mapping"]
        char_kind = np.zeros(len(text), dtype=np.int8)
        char_dec = np.full(len(text), -1, dtype=np.int64)
        pos = 0
        for p in pieces:
            n = len(p.text)
            char_kind[pos : pos + n] = p.kind
            if p.kind == KIND_POLICY:
                char_dec[pos : pos + n] = p.decision_index
            pos += n
        kinds, decs = [], []
        for (s, e) in offs:
            c = max(s, e - 1) if e > s else s
            c = min(c, len(text) - 1)
            kinds.append(int(char_kind[c]))
            decs.append(int(char_dec[c]))
        return ids, kinds, decs
    ids, kinds, decs = [], [], []
    for p in pieces:
        t = _encode(tokenizer, p.text)
        ids += t
        kinds += [p.kind] * len(t)
        decs += [p.decision_index if p.kind == KIND_POLICY else -1] * len(t)
    return ids, kinds, decs


def build_examples(
    records: Sequence[EpisodeRecord], tokenizer, cfg: ExampleConfig | None = None
) -> list[SleepExample]:
    """Esempi di addestramento da record (vedi docstring del modulo).

    I vantaggi sono calcolati sull'insieme delle decisioni di *tutti* i record
    passati: chiama la funzione una volta per batch di sonno, non record per
    record. I record con ``source='world'`` non hanno decisioni e contribuiscono
    solo all'obiettivo di osservazione.
    """
    cfg = cfg or ExampleConfig()
    # 1) decisioni globali: ritorni, gruppi
    returns: list[float] = []
    groups: list[int] = []
    per_record_offset: list[int] = []
    for rec in records:
        per_record_offset.append(len(returns))
        order = _timeline_decision_order(rec)
        rets = decision_returns(rec, cfg.gamma, cfg.reward_offset)
        for i in order:
            returns.append(rets[i])
            groups.append(rec.lineage if cfg.group_by == "lineage" else 0)
    if cfg.weighting == "awr":
        adv = compute_advantages(returns, groups, cfg.baseline, cfg.adv_clip)
        weights = awr_weights(adv, cfg.beta, cfg.w_min, cfg.w_max)
    else:
        weights = np.ones(len(returns))
    # 2) token per record
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []  # ids, kind, weight, lineage
    for rec, off in zip(records, per_record_offset):
        pieces = _record_pieces(rec, cfg, off)
        ids, kinds, decs = tokenize_pieces(tokenizer, pieces)
        if not ids:
            continue
        w = np.zeros(len(ids), dtype=np.float32)
        k = np.asarray(kinds, dtype=np.int8)
        d = np.asarray(decs, dtype=np.int64)
        w[k == KIND_OBS] = 1.0
        pol = k == KIND_POLICY
        if pol.any():
            w[pol] = weights[d[pol]].astype(np.float32)
        ids_a = np.asarray(ids, dtype=np.int64)
        L = cfg.seq_len
        for s in range(0, len(ids_a), L):
            chunks.append((ids_a[s : s + L], k[s : s + L], w[s : s + L], rec.lineage))
    # 3) packing
    examples: list[SleepExample] = []
    L = cfg.seq_len

    def flush(buf):
        if not buf:
            return
        ids = np.full(L, cfg.pad_id, dtype=np.int64)
        kind = np.zeros(L, dtype=np.int8)
        wt = np.zeros(L, dtype=np.float32)
        pos = 0
        lin = []
        for i_, k_, w_, lg in buf:
            n = len(i_)
            ids[pos : pos + n] = i_
            kind[pos : pos + n] = k_
            wt[pos : pos + n] = w_
            pos += n
            lin.append(lg)
            if cfg.eos_id is not None and pos < L:
                ids[pos] = cfg.eos_id
                pos += 1
        ex = SleepExample(ids, kind, wt, min(pos, L), tuple(sorted(set(lin))))
        if ex.n_policy() >= cfg.min_policy_tokens:
            examples.append(ex)

    buf: list = []
    used = 0
    for ch in chunks:
        need = len(ch[0]) + (1 if cfg.eos_id is not None else 0)
        if not cfg.pack:
            flush([ch])
            continue
        if used + need > L and buf:
            flush(buf)
            buf, used = [], 0
        buf.append(ch)
        used += need
    flush(buf)
    return examples


def collate(examples: Sequence[SleepExample]):
    """Batch di tensori torch ``input_ids, attention_mask, kind, weight``."""
    import torch

    ids = torch.from_numpy(np.stack([e.input_ids for e in examples]))
    kind = torch.from_numpy(np.stack([e.kind for e in examples])).to(torch.int64)
    wt = torch.from_numpy(np.stack([e.weight for e in examples]))
    L = ids.shape[1]
    att = torch.zeros_like(ids)
    for i, e in enumerate(examples):
        att[i, : e.length] = 1
    return ids, att, kind, wt


# --------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------
@dataclass
class LoraSpec:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    rslora: bool = False

    def to_peft(self):
        from peft import LoraConfig

        return LoraConfig(
            r=self.r,
            lora_alpha=self.alpha,
            lora_dropout=self.dropout,
            target_modules=list(self.target_modules),
            use_rslora=self.rslora,
            bias="none",
        )


@dataclass
class StepMetrics:
    step: int
    loss: float
    loss_policy: float
    loss_obs: float
    mean_weight: float  # peso medio sui token di policy
    entropy: float  # entropia media (nats) sui token di policy
    grad_norm: float
    n_policy_tokens: int
    n_obs_tokens: int
    lr: float


class SleepTrainer:
    """Fine-tuning LoRA nominato per lignaggio, loss AWR + predizione ausiliaria."""

    def __init__(
        self,
        model,
        lora: LoraSpec | object | None = None,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        mu: float = 0.1,
        seed: int = 0,
        warmup_steps: int = 0,
        device: str | None = None,
    ):
        import torch

        self.torch = torch
        self.model = model
        self.lora = lora or LoraSpec()
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.mu = mu
        self.seed = seed
        self.warmup = warmup_steps
        self.device = torch.device(device) if device else next(model.parameters()).device
        self.active: str | None = None
        self._calls = 0

    # -- adapter -------------------------------------------------------------
    def _peft_cfg(self):
        return self.lora.to_peft() if hasattr(self.lora, "to_peft") else self.lora

    def has_adapter(self, name: str) -> bool:
        cfgs = getattr(self.model, "peft_config", None)
        return bool(cfgs) and name in cfgs

    def ensure_adapter(self, name: str):
        """Crea l'adapter ``name`` se manca e lo rende attivo e addestrabile."""
        from peft import PeftModel, get_peft_model

        if not self.has_adapter(name):
            if isinstance(self.model, PeftModel):
                self.model.add_adapter(name, self._peft_cfg())
            else:
                self.model = get_peft_model(self.model, self._peft_cfg(), adapter_name=name)
        self.set_adapter(name)
        return self.model

    def set_adapter(self, name: str) -> None:
        if not self.has_adapter(name):
            raise KeyError(f"adapter inesistente: {name}")
        self.model.set_adapter(name)
        self.active = name
        n_train = 0
        for n, p in self.model.named_parameters():
            is_active_lora = ("lora_" in n) and (f".{name}." in n or n.endswith(f".{name}"))
            p.requires_grad_(bool(is_active_lora))
            n_train += int(is_active_lora)
        if n_train == 0:
            raise RuntimeError(f"nessun parametro addestrabile per l'adapter {name}")

    def load_adapter(self, name: str, path: str | Path) -> None:
        """Carica pesi da disco nell'adapter ``name`` (lo crea se manca)."""
        ad = load_adapter(path)
        self.model = attach_adapter(self.model, ad, name)
        self.set_adapter(name)

    def save_adapter(self, name: str, path: str | Path) -> Adapter:
        if not self.has_adapter(name):
            raise KeyError(name)
        ad = adapter_from_peft_model(self.model, name)
        save_adapter(ad, path)
        return ad

    # -- addestramento ---------------------------------------------------------
    def _lr_at(self, step: int) -> float:
        if self.warmup > 0 and step < self.warmup:
            return self.lr * (step + 1) / self.warmup
        return self.lr

    def train(
        self,
        examples: Sequence[SleepExample],
        steps: int,
        batch_size: int,
        micro_batch_size: int | None = None,
        adapter: str | None = None,
        seed: int | None = None,
    ) -> list[StepMetrics]:
        torch = self.torch
        if not examples:
            raise ValueError("nessun esempio")
        if steps <= 0 or batch_size <= 0:
            raise ValueError("steps e batch_size > 0")
        if adapter is not None:
            self.ensure_adapter(adapter)
        if self.active is None:
            raise RuntimeError("nessun adapter attivo: chiama ensure_adapter(nome) o passa adapter=")
        mb = micro_batch_size or batch_size
        s = (self.seed if seed is None else seed) + 1_000_003 * self._calls
        self._calls += 1
        torch.manual_seed(s)
        rng = np.random.default_rng(s)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        was_training = self.model.training
        self.model.train()
        out: list[StepMetrics] = []
        order = rng.permutation(len(examples))
        cursor = 0
        for step in range(steps):
            idx = []
            while len(idx) < batch_size:
                if cursor >= len(order):
                    order = rng.permutation(len(examples))
                    cursor = 0
                idx.append(int(order[cursor]))
                cursor += 1
            batch = [examples[i] for i in idx]
            n_pol = sum(e.n_policy() for e in batch)
            n_obs = sum(e.n_obs() for e in batch)
            lr = self._lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            lp = lo = ent = wsum = 0.0
            for j in range(0, len(batch), mb):
                ids, att, kind, wt = [t.to(self.device) for t in collate(batch[j : j + mb])]
                logits = self.model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
                tgt = ids[:, 1:]
                tk = kind[:, 1:]
                tw = wt[:, 1:]
                nll = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none"
                ).view_as(tgt)
                pol = (tk == KIND_POLICY).float()
                obs = (tk == KIND_OBS).float()
                l_pol = (nll * tw * pol).sum() / max(n_pol, 1)
                l_obs = (nll * obs).sum() / max(n_obs, 1)
                loss = l_pol + self.mu * l_obs
                loss.backward()
                lp += float(l_pol.detach())
                lo += float(l_obs.detach())
                with torch.no_grad():
                    logp = torch.log_softmax(logits, dim=-1)
                    h = -(logp.exp() * logp).sum(-1)
                    ent += float((h * pol).sum())
                    wsum += float((tw * pol).sum())
            gn = float(torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm))
            opt.step()
            out.append(
                StepMetrics(
                    step=step,
                    loss=lp + self.mu * lo,
                    loss_policy=lp,
                    loss_obs=lo,
                    mean_weight=wsum / max(n_pol, 1),
                    entropy=ent / max(n_pol, 1),
                    grad_norm=gn,
                    n_policy_tokens=n_pol,
                    n_obs_tokens=n_obs,
                    lr=lr,
                )
            )
        if not was_training:
            self.model.eval()
        return out


def continuation_logprob(model, tokenizer, prompt: str, continuation: str, adapter: str | None = None) -> float:
    """``log p(continuation | prompt)`` (somma sui token) con l'adapter dato.

    ``prompt`` e ``continuation`` sono tokenizzati separatamente (come nel
    percorso senza offset di ``build_examples``).
    """
    import torch

    p = _encode(tokenizer, prompt)
    c = _encode(tokenizer, continuation)
    ids = torch.tensor([p + c], device=next(model.parameters()).device)
    was = model.training
    model.eval()
    ctx = model.disable_adapter() if (adapter is None and hasattr(model, "disable_adapter")) else _NullCtx()
    with torch.no_grad(), ctx:
        if adapter is not None and hasattr(model, "set_adapter"):
            model.set_adapter(adapter)
        logits = model(input_ids=ids).logits[0, :-1].float()
    lp = torch.log_softmax(logits, -1)
    tgt = ids[0, 1:]
    tok_lp = lp.gather(1, tgt[:, None])[:, 0]
    if was:
        model.train()
    return float(tok_lp[len(p) - 1 :].sum())


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False
