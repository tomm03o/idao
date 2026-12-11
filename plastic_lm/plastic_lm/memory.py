"""Neural long-term memory that learns *while* the model runs inference.

The memory is a small per-head MLP ``M(k) = silu(k W1) W2`` whose weights are
not parameters of the network but part of a *state* that is rewritten by
gradient descent on every chunk of tokens that flows through the layer:

    loss_chunk(W)   = sum_i lr_i * 1/2 * || M_W(k_i) - v_i ||^2
    S_t             = mom_t * S_{t-1} - clip(grad_W loss_chunk(W_{t-1}))
    W_t             = W_init + (1 - decay_t) * (W_{t-1} - W_init) + S_t

``k_i``, ``v_i``, ``lr_i``, ``mom_t`` and ``decay_t`` are produced by the
network from the hidden states (data dependent "surprise" driven writes, in
the spirit of Titans, Behrouz et al. 2025, and TTT layers, Sun et al. 2024).
Forgetting pulls the memory back toward the meta-learned prior ``W_init``
instead of toward zero, so an idle memory degrades into a sensible default.

Reads are strictly causal at chunk granularity: tokens of chunk ``t`` read the
memory state produced by chunks ``< t``. The same semantics are used during
(meta-)training on full sequences and during token-by-token generation, so the
behaviour seen in training is exactly the behaviour at inference time.

The inner gradient is written analytically, which keeps the whole chain
differentiable: the outer (meta) parameters - projections, gates, the memory
prior, the output path - are trained by back-propagating through the inner
updates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MemoryConfig:
    n_heads: int = 8
    head_dim: int = 64
    expansion: int = 2
    chunk_size: int = 16
    conv_kernel: int = 4
    lr_max: float = 1.0
    decay_max: float = 0.1
    momentum_max: float = 0.95
    grad_clip: float = 10.0
    init_lr: float = 0.5
    init_momentum: float = 0.5
    init_decay: float = 1e-3
    # "token": values are the (projected) input embedding of the token being read, keys the
    # context just before it -> the memory learns "in a context like this, the next token was
    # that" (with tied embeddings its read-out points straight at the LM head).
    # "hidden": values are projected hidden states (generic associative memory).
    value_source: str = "token"
    key_shift: bool = True  # initialise the key conv to look at the previous position
    nlms: bool = True  # normalised delta rule: per-token step / (1 + |a|^2)
    w1_init_std: float = 1.0  # std of W1 entries for unit-norm keys -> O(1) pre-activations
    tie_qk_init: bool = True  # initialise the query projection equal to the key projection
    # "linear": per-head matrix memory written with the normalised delta rule (DeltaNet-like)
    # "mlp":    per-head 2-layer tanh MLP (more capacity, harder to write)
    kind: str = "linear"
    nlms_eps: float = 0.1

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _inv_sigmoid(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


@dataclass
class NeuralMemoryState:
    """Fast weights + optimizer state + streaming buffers of one memory layer.

    All tensors have the batch as first dimension. Tensors are never modified
    in place by the memory: every update produces new tensors, so keeping a
    reference to an old state is a valid snapshot.
    """

    W1: torch.Tensor  # (B, H, dh, de)
    W2: torch.Tensor  # (B, H, de, dh)
    S1: torch.Tensor  # momentum of W1
    S2: torch.Tensor  # momentum of W2
    conv: torch.Tensor  # (B, K-1, 3*H*dh) raw q/k/v projections of previous tokens
    pend_k: torch.Tensor  # (B, H, p, dh) tokens read but not yet written
    pend_v: torch.Tensor  # (B, H, p, dh)
    pend_lr: torch.Tensor  # (B, H, p)
    pend_mom: torch.Tensor  # (B, H, p)
    pend_decay: torch.Tensor  # (B, H, p)
    pend_valid: torch.Tensor  # (B, p) float {0,1}
    tokens_written: torch.Tensor  # (B,) number of valid tokens written so far
    n_updates: torch.Tensor  # (B,) number of non-empty chunk updates
    last_surprise: torch.Tensor  # (B,) mean inner loss of the last update

    def tensor_fields(self):
        return [f.name for f in fields(self)]

    def map(self, fn) -> "NeuralMemoryState":
        return NeuralMemoryState(**{n: fn(getattr(self, n)) for n in self.tensor_fields()})

    def detach(self) -> "NeuralMemoryState":
        return self.map(lambda t: t.detach())

    def to(self, *args, **kwargs) -> "NeuralMemoryState":
        return self.map(lambda t: t.to(*args, **kwargs))

    def index_select(self, idx: torch.Tensor) -> "NeuralMemoryState":
        return self.map(lambda t: t.index_select(0, idx))

    @staticmethod
    def cat(states: list["NeuralMemoryState"]) -> "NeuralMemoryState":
        """Concatenate along the batch. Pending buffers must have equal length."""
        names = states[0].tensor_fields()
        return NeuralMemoryState(**{n: torch.cat([getattr(s, n) for s in states], 0) for n in names})

    @property
    def batch_size(self) -> int:
        return self.W1.shape[0]

    @property
    def pending(self) -> int:
        return self.pend_k.shape[2]

    def state_dict(self) -> dict:
        return {n: getattr(self, n).detach().cpu() for n in self.tensor_fields()}

    @staticmethod
    def from_state_dict(d: dict) -> "NeuralMemoryState":
        return NeuralMemoryState(**d)

    def fast_weight_norm(self) -> torch.Tensor:
        return torch.sqrt((self.W1 ** 2).sum((1, 2, 3)) + (self.W2 ** 2).sum((1, 2, 3)))


class NeuralMemory(nn.Module):
    """A memory branch attached to the residual stream of one decoder layer."""

    def __init__(self, d_model: int, cfg: MemoryConfig, eps: float = 1e-6):
        super().__init__()
        self.cfg = cfg
        self.d_model = d_model
        H, dh = cfg.n_heads, cfg.head_dim
        de = dh * cfg.expansion
        self.H, self.dh, self.de = H, dh, de
        self.eps = eps
        inner = H * dh

        self.in_norm = nn.RMSNorm(d_model, eps=eps)
        # hidden states are anisotropic (a few massive dimensions shared by every token): a
        # calibrated centre is subtracted so that keys of different contexts are distinguishable
        self.center = nn.Parameter(torch.zeros(d_model))
        self.qk = nn.Linear(d_model, 2 * inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)
        # depthwise causal conv over time on q, k, v
        self.conv_w = nn.Parameter(torch.zeros(3 * inner, cfg.conv_kernel))
        self.gates = nn.Linear(d_model, 3 * H, bias=True)
        self.out_norm_w = nn.Parameter(torch.ones(H, dh))
        # per-head read gate from the retrieved vector and its raw norm (retrieval confidence)
        self.read_gate = nn.Linear(inner + H, H, bias=True)
        self.o_proj = nn.Linear(inner, d_model, bias=False)
        self.out_gate = nn.Linear(d_model, d_model, bias=True)
        # scalar read-out gain, zero at init => the branch is an exact no-op until it is useful
        self.gain = nn.Parameter(torch.zeros(1))

        if cfg.kind == "linear":
            # no prior: the delta rule then stores exactly v (the write error of a new key is -v)
            self.W1_init = nn.Parameter(torch.zeros(H, dh, dh), requires_grad=False)
            self.W2_init = nn.Parameter(torch.zeros(H, 0, 0), requires_grad=False)
        elif cfg.kind == "mlp":
            self.W1_init = nn.Parameter(torch.randn(H, dh, de) * cfg.w1_init_std)
            # zero read-out prior: writes store values instead of cancelling a random prior
            self.W2_init = nn.Parameter(torch.zeros(H, de, dh))
        else:
            raise ValueError(f"unknown memory kind {cfg.kind}")
        self.reset_parameters()

    def reset_parameters(self) -> None:
        cfg = self.cfg
        H, dh, K = self.H, self.dh, cfg.conv_kernel
        inner = H * dh
        nn.init.normal_(self.qk.weight, std=1.0 / math.sqrt(self.d_model))
        if cfg.tie_qk_init:
            with torch.no_grad():
                # queries and keys start in the same space: a context read now matches the same
                # context written earlier (the key conv shift makes keys describe the previous
                # position, so a read predicts the token that followed that context)
                self.qk.weight[:inner].copy_(self.qk.weight[inner:])
        nn.init.orthogonal_(self.v_proj.weight)
        nn.init.normal_(self.gates.weight, std=0.02 / math.sqrt(self.d_model))
        with torch.no_grad():
            self.gates.bias[:H].fill_(_inv_sigmoid(cfg.init_lr))
            self.gates.bias[H:2 * H].fill_(_inv_sigmoid(cfg.init_momentum / cfg.momentum_max))
            self.gates.bias[2 * H:].fill_(_inv_sigmoid(cfg.init_decay / cfg.decay_max))
            self.conv_w.zero_()
            self.conv_w[:, K - 1] = 1.0  # identity
            if cfg.key_shift and K > 1:
                self.conv_w[inner:2 * inner, K - 1] = 0.0
                self.conv_w[inner:2 * inner, K - 2] = 1.0  # key of position t = context at t-1
            # read-out back to model space through the transpose of the value projection: with
            # token values the retrieved vector lands near the embedding of the predicted token
            if cfg.value_source == "token":
                self.o_proj.weight.copy_(self.v_proj.weight.t())
            else:
                nn.init.normal_(self.o_proj.weight, std=1.0 / math.sqrt(inner))
            self.gain.zero_()
        nn.init.zeros_(self.out_gate.weight)
        nn.init.zeros_(self.out_gate.bias)
        nn.init.zeros_(self.read_gate.weight)
        nn.init.zeros_(self.read_gate.bias)

    # ------------------------------------------------------------------ state
    def init_state(self, batch_size: int, device=None, dtype=torch.float32) -> NeuralMemoryState:
        device = device or self.W1_init.device
        H, dh, de, K = self.H, self.dh, self.de, self.cfg.conv_kernel
        W1 = self.W1_init.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1, -1)
        W2 = self.W2_init.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1, -1)
        z = lambda *s: torch.zeros(*s, device=device, dtype=dtype)
        return NeuralMemoryState(
            W1=W1,
            W2=W2,
            S1=z(*W1.shape),
            S2=z(*W2.shape),
            conv=z(batch_size, K - 1, 3 * H * dh),
            pend_k=z(batch_size, H, 0, dh),
            pend_v=z(batch_size, H, 0, dh),
            pend_lr=z(batch_size, H, 0),
            pend_mom=z(batch_size, H, 0),
            pend_decay=z(batch_size, H, 0),
            pend_valid=z(batch_size, 0),
            tokens_written=z(batch_size),
            n_updates=z(batch_size),
            last_surprise=z(batch_size),
        )

    # ------------------------------------------------------------- functional
    def _mem_fn(self, x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
        if self.cfg.kind == "linear":
            return x @ W1
        return torch.tanh(x @ W1) @ W2

    def _read(self, q: torch.Tensor, st: NeuralMemoryState) -> torch.Tensor:
        """What experience wrote: M_t(q) - M_init(q) (zero for an empty memory)."""
        W1i = self.W1_init.unsqueeze(0).to(q.dtype)
        W2i = self.W2_init.unsqueeze(0).to(q.dtype)
        return self._mem_fn(q, st.W1, st.W2) - self._mem_fn(q, W1i, W2i)

    def _write(self, st: NeuralMemoryState, k, v, lr, mom, decay, valid):
        """One chunk update. k, v: (B,H,C,dh); lr/mom/decay: (B,H,C); valid: (B,C)."""
        W1, W2, S1, S2 = st.W1, st.W2, st.S1, st.S2
        eps = self.cfg.nlms_eps
        if self.cfg.kind == "linear":
            pred = k @ W1
            err = pred - v
            if self.cfg.nlms:
                # normalised delta rule: each token corrects ~lr of its own error
                lr = lr / (eps + (k * k).sum(-1))
            g1 = k.transpose(-1, -2) @ (err * lr.unsqueeze(-1))  # (B,H,dh,dh)
            g2 = torch.zeros_like(W2)
        else:
            h = k @ W1  # (B,H,C,de)
            a = torch.tanh(h)
            pred = a @ W2  # (B,H,C,dh)
            err = pred - v
            if self.cfg.nlms:
                lr = lr / (eps + (a * a).sum(-1))
            dpred = err * lr.unsqueeze(-1)
            g2 = a.transpose(-1, -2) @ dpred  # (B,H,de,dh)
            da = dpred @ W2.transpose(-1, -2)  # (B,H,C,de)
            g1 = k.transpose(-1, -2) @ (da * (1.0 - a * a))  # (B,H,dh,de)

        clip = self.cfg.grad_clip
        if clip and clip > 0:
            gn = torch.sqrt((g1 ** 2).sum((-1, -2)) + (g2 ** 2).sum((-1, -2)) + 1e-12)  # (B,H)
            scale = (clip / torch.clamp(gn, min=clip)).unsqueeze(-1).unsqueeze(-1)
            g1 = g1 * scale
            g2 = g2 * scale

        n_valid = valid.sum(-1)  # (B,)
        denom = n_valid.clamp(min=1.0).view(-1, 1)
        vmask = valid.unsqueeze(1)  # (B,1,C)
        m = ((mom * vmask).sum(-1) / denom).unsqueeze(-1).unsqueeze(-1)  # (B,H,1,1)
        d = ((decay * vmask).sum(-1) / denom).unsqueeze(-1).unsqueeze(-1)

        S1n = m * S1 - g1
        S2n = m * S2 - g2
        W1i = self.W1_init.unsqueeze(0).to(W1.dtype)
        W2i = self.W2_init.unsqueeze(0).to(W2.dtype)
        W1n = W1i + (1.0 - d) * (W1 - W1i) + S1n
        W2n = W2i + (1.0 - d) * (W2 - W2i) + S2n

        # a chunk with no writable token leaves the state untouched
        active = (n_valid > 0).view(-1, 1, 1, 1)
        W1n = torch.where(active, W1n, W1)
        W2n = torch.where(active, W2n, W2)
        S1n = torch.where(active, S1n, S1)
        S2n = torch.where(active, S2n, S2)

        with torch.no_grad():
            per_tok = (err ** 2).sum(-1).mean(1)  # (B,C)
            surprise = (per_tok * valid).sum(-1) / n_valid.clamp(min=1.0)
            surprise = torch.where(n_valid > 0, surprise, st.last_surprise)
        return NeuralMemoryState(
            W1=W1n, W2=W2n, S1=S1n, S2=S2n, conv=st.conv,
            pend_k=st.pend_k[:, :, :0], pend_v=st.pend_v[:, :, :0],
            pend_lr=st.pend_lr[:, :, :0], pend_mom=st.pend_mom[:, :, :0],
            pend_decay=st.pend_decay[:, :, :0], pend_valid=st.pend_valid[:, :0],
            tokens_written=st.tokens_written + n_valid.to(st.tokens_written.dtype),
            n_updates=st.n_updates + (n_valid > 0).to(st.n_updates.dtype),
            last_surprise=surprise.to(st.last_surprise.dtype),
        )

    def _project(self, x: torch.Tensor, st: NeuralMemoryState, token_emb: torch.Tensor | None = None):
        B, T, _ = x.shape
        H, dh, K = self.H, self.dh, self.cfg.conv_kernel
        xn = self.in_norm(x) - self.center
        v_src = xn if token_emb is None else token_emb
        raw = torch.cat([self.qk(xn), self.v_proj(v_src)], dim=-1)  # (B,T,3*H*dh)
        full = torch.cat([st.conv.to(raw.dtype), raw], dim=1)  # (B,K-1+T,C3)
        y = full[:, K - 1:] * self.conv_w[:, K - 1]
        for j in range(K - 1):
            y = y + full[:, j:j + T] * self.conv_w[:, j]
        new_conv = full[:, -(K - 1):] if K > 1 else st.conv
        q, k, v = y.view(B, T, 3, H, dh).permute(2, 0, 3, 1, 4)  # each (B,H,T,dh)
        q = F.normalize(q, dim=-1, eps=self.eps)
        k = F.normalize(k, dim=-1, eps=self.eps)
        v = F.normalize(v, dim=-1, eps=self.eps)
        g = self.gates(xn).view(B, T, 3, H).permute(2, 0, 3, 1)  # each (B,H,T)
        lr = self.cfg.lr_max * torch.sigmoid(g[0])
        mom = self.cfg.momentum_max * torch.sigmoid(g[1])
        decay = self.cfg.decay_max * torch.sigmoid(g[2])
        return xn, q, k, v, lr, mom, decay, new_conv

    def forward(self, x: torch.Tensor, state: NeuralMemoryState, write_mask: torch.Tensor | None = None,
                token_emb: torch.Tensor | None = None):
        """Read from and write to the memory.

        x: (B, T, d_model) hidden states. write_mask: (B, T) in {0,1}; tokens with
        0 are read normally but never written (padding, system prompts, ...).
        Returns (delta to add to the residual stream, new state).
        """
        B, T, _ = x.shape
        compute_dtype = torch.float32
        x32 = x.to(compute_dtype)
        if self.cfg.value_source == "token":
            if token_emb is None:
                raise ValueError("value_source='token' needs the input token embeddings")
            token_emb = token_emb.to(compute_dtype)
        else:
            token_emb = None
        xn, q, k, v, lr, mom, decay, new_conv = self._project(x32, state, token_emb)
        if write_mask is None:
            valid = torch.ones(B, T, device=x.device, dtype=compute_dtype)
        else:
            valid = write_mask.to(device=x.device, dtype=compute_dtype)
        lr = lr * valid.unsqueeze(1)

        st = NeuralMemoryState(**{n: getattr(state, n) for n in state.tensor_fields()})
        st.conv = new_conv
        C = self.cfg.chunk_size
        outs = []
        pos = 0
        while pos < T:
            take = min(C - st.pending, T - pos)
            sl = slice(pos, pos + take)
            # read only what experience wrote: an empty (or fully forgotten) memory reads exactly
            # zero, so the branch cannot act as a generic adapter
            outs.append(self._read(q[:, :, sl], st))
            st.pend_k = torch.cat([st.pend_k, k[:, :, sl]], 2)
            st.pend_v = torch.cat([st.pend_v, v[:, :, sl]], 2)
            st.pend_lr = torch.cat([st.pend_lr, lr[:, :, sl]], 2)
            st.pend_mom = torch.cat([st.pend_mom, mom[:, :, sl]], 2)
            st.pend_decay = torch.cat([st.pend_decay, decay[:, :, sl]], 2)
            st.pend_valid = torch.cat([st.pend_valid, valid[:, sl]], 1)
            if st.pending == C:
                st = self._write(st, st.pend_k, st.pend_v, st.pend_lr, st.pend_mom, st.pend_decay, st.pend_valid)
            pos += take
        y = torch.cat(outs, dim=2)  # (B,H,T,dh)
        ms = y.pow(2).mean(-1, keepdim=True)
        y = y * torch.rsqrt(ms + self.eps) * self.out_norm_w.unsqueeze(1)
        y = y.permute(0, 2, 1, 3).reshape(B, T, self.H * self.dh)
        conf = 0.5 * torch.log(ms.squeeze(-1) + self.eps).permute(0, 2, 1)  # (B,T,H) log rms of raw read
        g = torch.sigmoid(self.read_gate(torch.cat([y, conf], dim=-1)))  # (B,T,H)
        y = (y.view(B, T, self.H, self.dh) * g.unsqueeze(-1)).reshape(B, T, self.H * self.dh)
        delta = self.gain * self.o_proj(y) * torch.sigmoid(self.out_gate(xn))
        return delta.to(x.dtype), st

    def flush(self, state: NeuralMemoryState) -> NeuralMemoryState:
        """Force-write a partially filled chunk (e.g. at the end of a session)."""
        if state.pending == 0:
            return state
        return self._write(state, state.pend_k, state.pend_v, state.pend_lr, state.pend_mom,
                           state.pend_decay, state.pend_valid)
