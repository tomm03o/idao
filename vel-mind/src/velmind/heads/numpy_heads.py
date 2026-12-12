"""Export numpy delle teste per l'inferenza nel mondo, senza torch a runtime.

Le classi replicano *esattamente* le formule di ``SpeechHead`` e ``ListenHead``
(LayerNorm eps=1e-5 con varianza distorta, GELU approssimata tanh, softshrink,
tanh limitato, blocchi transformer pre-norm). Parità numerica con torch in
float32 verificata nei test (tolleranza ~1e-5 relativa).

Percorso caldo: ``NumpyHeads.load_npz(path)`` → ``speak(h)`` / ``listen(y)``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..schema import FRAME_DIM, N_BANDS, N_COMP

__all__ = ["NumpySpeech", "NumpyListen", "NumpyHeads", "to_numpy"]

F32 = np.float32


def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps) * w + b).astype(F32)


def _gelu(x: np.ndarray) -> np.ndarray:
    return (0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))).astype(F32)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(-1, keepdims=True)).astype(F32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x))).astype(F32)


@dataclass
class NumpySpeech:
    p: dict[str, np.ndarray]
    n_frames: int
    max_amp: float
    shrink: float

    def __call__(self, h: np.ndarray) -> np.ndarray:
        """``h`` [N,d] o [d] → frame [N,T,8,4] (float32)."""
        h = np.atleast_2d(np.asarray(h, dtype=F32))
        p = self.p
        z = _gelu(_ln(h, p["norm.weight"], p["norm.bias"]) @ p["fc1.weight"].T + p["fc1.bias"])
        z = z @ p["fc2.weight"].T + p["fc2.bias"]
        if self.shrink > 0:
            z = np.sign(z) * np.maximum(np.abs(z) - self.shrink, 0.0)
        x = self.max_amp * np.tanh(z)
        return x.reshape(h.shape[0], self.n_frames, N_BANDS, N_COMP).astype(F32)


@dataclass
class NumpyListen:
    p: dict[str, np.ndarray]
    n_layers: int
    n_heads: int
    sender_dim: int

    def trust(self, sender_feat: np.ndarray) -> np.ndarray:
        p = self.p
        z = np.tanh(np.atleast_2d(sender_feat).astype(F32) @ p["gate1.weight"].T + p["gate1.bias"])
        return _sigmoid(z @ p["gate2.weight"].T + p["gate2.bias"])

    def __call__(self, y: np.ndarray, sender_feat: np.ndarray | None = None) -> np.ndarray:
        """``y`` [B,T,8,4] o [T,8,4] → ``e`` [B,T,d]."""
        y = np.asarray(y, dtype=F32)
        if y.ndim == 3:
            y = y[None]
        B, T = y.shape[:2]
        p = self.p
        x = y.reshape(B, T, FRAME_DIM) @ p["in_proj.weight"].T + p["in_proj.bias"] + p["pos"][:T]
        d = x.shape[-1]
        h, dh = self.n_heads, d // self.n_heads
        for i in range(self.n_layers):
            k = f"blocks.{i}."
            q, kk, v = np.split(_ln(x, p[k + "ln1.weight"], p[k + "ln1.bias"]) @ p[k + "qkv.weight"].T + p[k + "qkv.bias"], 3, axis=-1)
            q, kk, v = (a.reshape(B, T, h, dh) for a in (q, kk, v))
            att = _softmax(np.einsum("bthe,bshe->bhts", q, kk) / math.sqrt(dh))
            o = np.einsum("bhts,bshe->bthe", att, v).reshape(B, T, d)
            x = x + o @ p[k + "proj.weight"].T + p[k + "proj.bias"]
            f = _gelu(_ln(x, p[k + "ln2.weight"], p[k + "ln2.bias"]) @ p[k + "ff1.weight"].T + p[k + "ff1.bias"])
            x = x + f @ p[k + "ff2.weight"].T + p[k + "ff2.bias"]
        e = (_ln(x, p["ln_f.weight"], p["ln_f.bias"]) @ p["out.weight"].T + p["out.bias"]) * p["scale"]
        if self.sender_dim > 0:
            if sender_feat is None:
                raise ValueError("sender_feat richiesto")
            e = e * self.trust(sender_feat)[:, None, :]
        return e.astype(F32)


@dataclass
class NumpyHeads:
    speech: NumpySpeech
    listen: NumpyListen

    def speak(self, h: np.ndarray) -> np.ndarray:
        return self.speech(h)

    def hear(self, y: np.ndarray, sender_feat: np.ndarray | None = None) -> np.ndarray:
        return self.listen(y, sender_feat)

    def save_npz(self, path: str | Path) -> None:
        meta = {
            "n_frames": self.speech.n_frames,
            "max_amp": self.speech.max_amp,
            "shrink": self.speech.shrink,
            "n_layers": self.listen.n_layers,
            "n_heads": self.listen.n_heads,
            "sender_dim": self.listen.sender_dim,
        }
        arrays = {f"s/{k}": v for k, v in self.speech.p.items()}
        arrays.update({f"l/{k}": v for k, v in self.listen.p.items()})
        np.savez(str(path), __meta__=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load_npz(cls, path: str | Path) -> "NumpyHeads":
        z = np.load(str(path), allow_pickle=False)
        meta = json.loads(str(z["__meta__"]))
        sp = {k[2:]: z[k] for k in z.files if k.startswith("s/")}
        lp = {k[2:]: z[k] for k in z.files if k.startswith("l/")}
        return cls(
            NumpySpeech(sp, meta["n_frames"], meta["max_amp"], meta["shrink"]),
            NumpyListen(lp, meta["n_layers"], meta["n_heads"], meta["sender_dim"]),
        )


def to_numpy(heads) -> NumpyHeads:
    """Esporta ``Heads`` (torch) in :class:`NumpyHeads`."""
    def grab(mod, prefix=""):
        return {prefix + k: v.detach().cpu().numpy().astype(F32) for k, v in mod.state_dict().items()}

    sp = grab(heads.speech)
    lp = grab(heads.listen)
    lp["scale"] = lp["scale"].reshape(())
    return NumpyHeads(
        NumpySpeech(sp, heads.speech.n_frames, heads.speech.max_amp, heads.speech.shrink),
        NumpyListen(lp, len(heads.listen.blocks), heads.listen.blocks[0].h, heads.listen.sender_dim),
    )
