"""Low-rank adapters: the *slow* plastic weights of the model.

The pretrained weights stay frozen; all slow learning (consolidation of what
the model experienced, reinforcement learning, corrections received while
chatting) goes into low-rank deltas ``W + (alpha/r) * B A``. Disabling the
adapters gives back the exact pretrained model, which is used as the reference
policy for KL regularisation without keeping a second copy of the network.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=base.weight.dtype, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=base.weight.dtype, device=base.weight.device))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True
        self.reset_lora()

    def reset_lora(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self):  # some HF code paths read .weight of projections
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.enabled:
            y = y + (self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return y

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the adapter into the frozen weight and restart from zero delta."""
        self.base.weight += (self.lora_B @ self.lora_A) * self.scaling
        self.reset_lora()

    def delta_norm(self) -> float:
        return float(((self.lora_B @ self.lora_A) * self.scaling).norm())


def inject_lora(decoder_layers: nn.ModuleList, r: int, alpha: float, dropout: float = 0.0,
                targets=DEFAULT_TARGETS, layer_ids=None) -> dict[str, LoRALinear]:
    """Replace target nn.Linear modules inside the given decoder layers."""
    out: dict[str, LoRALinear] = {}
    ids = range(len(decoder_layers)) if layer_ids is None else layer_ids
    for li in ids:
        layer = decoder_layers[li]
        for name, module in list(layer.named_modules()):
            for child_name, child in list(module.named_children()):
                if child_name in targets and isinstance(child, nn.Linear):
                    lora = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                    setattr(module, child_name, lora)
                    full = f"{li}.{name + '.' if name else ''}{child_name}"
                    out[full] = lora
    return out


@contextmanager
def lora_disabled(modules):
    prev = [m.enabled for m in modules]
    try:
        for m in modules:
            m.enabled = False
        yield
    finally:
        for m, p in zip(modules, prev):
            m.enabled = p
