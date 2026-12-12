"""Testa d'ascolto L_ψ: frame ricevuti → token morbidi nello spazio della mente.

``y`` [B,T,8,4] → proiezione 32→d_inner per frame, embedding di posizione
appreso (l'ordine dei frame conta), piccolo transformer pre-norm bidirezionale
sui frame, proiezione d_inner→d, scala appresa inizializzata sull'RMS degli
embedding del modello (così i token morbidi hanno la stessa norma di quelli
veri). Nessuna maschera di padding: il silenzio è un frame ~0 (vedi speech.py).

Difesa del documento contro iniezione/manipolazione: **filtro di fiducia per
mittente**. Se ``sender_dim > 0`` un piccolo MLP mappa la firma del mittente
(es. firma di banda genetica) in un gate scalare in (0,1) che scala tutti i
token ricevuti; inizializzato ≈ ``sigmoid(trust_init)`` (fiducia alta) e
appreso con la ricompensa/loss. Un mittente che manipola sistematicamente
viene silenziato dall'ottimizzazione.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from ..schema import FRAME_DIM, MAX_FRAMES

__all__ = ["ListenHead", "Block"]


class Block(nn.Module):
    """Blocco transformer pre-norm: x + Attn(LN(x)); x + FFN(LN(x)). GELU(tanh)."""

    def __init__(self, d: int, n_heads: int, ff_mult: int = 2):
        super().__init__()
        if d % n_heads:
            raise ValueError("d_inner deve essere multiplo di n_heads")
        self.d, self.h = d, n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff_mult * d)
        self.ff2 = nn.Linear(ff_mult * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, d // self.h).unbind(dim=2)
        att = torch.softmax(torch.einsum("bthe,bshe->bhts", q, k) / math.sqrt(d // self.h), dim=-1)
        o = torch.einsum("bhts,bshe->bthe", att, v).reshape(B, T, d)
        x = x + self.proj(o)
        return x + self.ff2(F.gelu(self.ff1(self.ln2(x)), approximate="tanh"))


class ListenHead(nn.Module):
    def __init__(
        self,
        d_out: int,
        d_inner: int | None = None,
        n_layers: int = 2,
        n_heads: int = 4,
        max_frames: int = MAX_FRAMES,
        ff_mult: int = 2,
        out_scale: float = 1.0,
        sender_dim: int = 0,
        trust_init: float = 3.0,
        trust_hidden: int = 16,
    ):
        super().__init__()
        self.d_out = d_out
        self.d_inner = d_inner or d_out
        self.max_frames = max_frames
        self.sender_dim = sender_dim
        self.in_proj = nn.Linear(FRAME_DIM, self.d_inner)
        self.pos = nn.Parameter(torch.randn(max_frames, self.d_inner) * 0.02)
        self.blocks = nn.ModuleList([Block(self.d_inner, n_heads, ff_mult) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(self.d_inner)
        self.out = nn.Linear(self.d_inner, d_out)
        self.scale = nn.Parameter(torch.tensor(float(out_scale)))
        if sender_dim > 0:
            self.gate1 = nn.Linear(sender_dim, trust_hidden)
            self.gate2 = nn.Linear(trust_hidden, 1)
            nn.init.zeros_(self.gate2.weight)
            nn.init.constant_(self.gate2.bias, trust_init)

    def trust(self, sender_feat: torch.Tensor) -> torch.Tensor:
        """Gate di fiducia [B,1] in (0,1) dalla firma del mittente [B,sender_dim]."""
        if self.sender_dim == 0:
            raise RuntimeError("sender_dim=0: nessun filtro di fiducia")
        return torch.sigmoid(self.gate2(torch.tanh(self.gate1(sender_feat))))

    def forward(self, y: torch.Tensor, sender_feat: torch.Tensor | None = None) -> torch.Tensor:
        """``y`` [B,T,8,4] (o [B,T,32]) → ``e`` [B,T,d_out]."""
        B, T = y.shape[0], y.shape[1]
        if T > self.max_frames:
            raise ValueError(f"T={T} > max_frames={self.max_frames}")
        x = self.in_proj(y.reshape(B, T, FRAME_DIM)) + self.pos[:T]
        for blk in self.blocks:
            x = blk(x)
        e = self.out(self.ln_f(x)) * self.scale
        if self.sender_dim > 0:
            if sender_feat is None:
                raise ValueError("sender_feat richiesto quando sender_dim>0")
            e = e * self.trust(sender_feat).unsqueeze(1)
        return e
