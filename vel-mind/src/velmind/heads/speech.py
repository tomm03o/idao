"""Testa di parola S_φ: stato della mente h (strato L) → frame di campo.

Scelta di progetto (T): **T_max fisso (8), nessun gate di lunghezza**. Il
silenzio è già un segnale fisico: un frame con ampiezza ~0 non costa energia
(α Σ||x||² = 0) ed è indistinguibile dal rumore per chi ascolta, quindi la
lunghezza effettiva emerge dall'ottimizzazione senza maschere discrete né
gradienti sbilanciati tra training (soft) e inferenza (hard). La lunghezza
effettiva si legge a posteriori con :func:`effective_length`.

Parametrizzazione dell'uscita (potenza limitata e sparsa):

    z = fc2(gelu(fc1(LN(h))))            # [T*32]
    z = softshrink(z, shrink)            # soglia (straight-through): zeri esatti, gradiente vivo
    x = max_amp * tanh(z)                # |x| <= max_amp, potenza per frame <= 32 max_amp²

Il layout dei 32 numeri è row-major su [8 bande, 4 componenti].
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from ..schema import FRAME_DIM, MAX_FRAMES, N_BANDS, N_COMP

__all__ = ["SpeechHead", "effective_length", "frame_power"]


class SpeechHead(nn.Module):
    def __init__(self, d: int, n_frames: int = MAX_FRAMES, hidden: int = 256, max_amp: float = 2.0, shrink: float = 0.02):
        super().__init__()
        if not 1 <= n_frames <= MAX_FRAMES:
            raise ValueError(f"n_frames in [1,{MAX_FRAMES}]")
        self.d, self.n_frames, self.hidden = d, n_frames, hidden
        self.max_amp, self.shrink = float(max_amp), float(shrink)
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, n_frames * FRAME_DIM)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """``h`` [B,d] → frame [B,T,8,4]."""
        z = self.fc2(F.gelu(self.fc1(self.norm(h)), approximate="tanh"))
        if self.shrink > 0:
            # soglia con straight-through: in avanti zeri esatti, all'indietro gradiente
            # identità, così un'uscita azzerata può sempre rientrare in gioco
            z = z + (F.softshrink(z, self.shrink) - z).detach()
        x = self.max_amp * torch.tanh(z)
        return x.view(h.shape[0], self.n_frames, N_BANDS, N_COMP)


def frame_power(x: torch.Tensor) -> torch.Tensor:
    """Potenza per frame Σ_{b,c} x² → [B,T]."""
    return x.pow(2).sum(dim=(-2, -1))


def effective_length(x: torch.Tensor, thr: float = 1e-3) -> torch.Tensor:
    """Numero di frame fino all'ultimo con potenza > thr (0 = silenzio). → [B] long."""
    active = frame_power(x) > thr
    T = x.shape[1]
    idx = torch.arange(1, T + 1, device=x.device).view(1, T)
    return (active.long() * idx).amax(dim=1)
