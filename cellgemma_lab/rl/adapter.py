"""Policy adapter on the final residual stream, plus an extra channel that hands the model graph context.

h' = h + B( A( RMSNorm(h) ) ) + C( KGctx )      (zero-initialised B and C -> starts exactly at CellGemma)

* A,B: rank-r residual adapter = a LoRA on the output of the last decoder layer. It is exportable as a
  rank-r weight edit of layer 41 (o_proj/down_proj outputs feed this residual), see export_as_lora().
* C: a learned projection of the mean embedding of the knocked-down gene's knowledge-graph neighbours.
  The benchmark B7 showed CellGemma under-uses the KG it receives in text (1.4% of its top genes are KG
  neighbours vs 2.5% in reality). C gives it the same graph as a direct vector -- "more information about
  the cell's wiring" -- and RL decides how much to use it.
Separate parameters for the up and down positions (different decisions).
"""
from __future__ import annotations

import torch
from torch import nn


class ResidualAdapter(nn.Module):
    def __init__(self, d: int = 2560, rank: int = 16, use_kg: bool = True):
        super().__init__()
        self.rank = rank
        self.use_kg = use_kg
        self.A = nn.ModuleDict({k: nn.Linear(d, rank, bias=False) for k in ("up", "down")})
        self.B = nn.ModuleDict({k: nn.Linear(rank, d, bias=False) for k in ("up", "down")})
        if use_kg:
            self.Ck = nn.ModuleDict({k: nn.Linear(d, rank, bias=False) for k in ("up", "down")})
            self.Cb = nn.ModuleDict({k: nn.Linear(rank, d, bias=False) for k in ("up", "down")})
        for k in ("up", "down"):
            nn.init.normal_(self.A[k].weight, std=d ** -0.5)
            nn.init.zeros_(self.B[k].weight)
            if use_kg:
                nn.init.normal_(self.Ck[k].weight, std=d ** -0.5)
                nn.init.zeros_(self.Cb[k].weight)

    def forward(self, h: torch.Tensor, kg_ctx: torch.Tensor, which: str) -> torch.Tensor:
        scale = h.pow(2).mean(-1, keepdim=True).sqrt()  # write at the residual's own scale
        hn = h / (scale + 1e-6)
        out = h + scale * self.B[which](self.A[which](hn))
        if self.use_kg:
            kn = kg_ctx / (kg_ctx.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)
            out = out + scale * self.Cb[which](self.Ck[which](kn))
        return out

    def export_as_lora(self) -> dict[str, torch.Tensor]:
        """Rank-r factors (B @ A) acting on the normalised final residual, per decision position."""
        return {f"{k}.lora_A": self.A[k].weight.detach().clone() for k in ("up", "down")} | \
               {f"{k}.lora_B": self.B[k].weight.detach().clone() for k in ("up", "down")}
