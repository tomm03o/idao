"""Official Stage-2 ExpressionDecoder (verbatim semantics from the model card) + reconstruction."""
from __future__ import annotations

import json

import numpy as np
import safetensors.torch
import torch
from torch import nn

from .paths import MODEL_DIR


class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str) -> ExpressionDecoder:
    cfg = json.loads((MODEL_DIR / "decoders" / name / "config.json").read_text())
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(safetensors.torch.load_file(str(MODEL_DIR / "decoders" / name / "model.safetensors")))
    return dec.eval()


@torch.no_grad()
def reconstruct(signed: list[tuple[str, int]], genes: list[str], baseline: np.ndarray,
                decoder: ExpressionDecoder) -> np.ndarray:
    """Ranked (+/-) gene list -> predicted expression over `genes` (model-card algorithm)."""
    g2i = {g: i for i, g in enumerate(genes)}
    up = [g for g, s in signed if s > 0 and g in g2i]
    down = [g for g, s in signed if s < 0 and g in g2i]
    residual = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, lst in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(lst):
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(baseline[g2i[g]])
                idxs.append(g2i[g])
        d = decoder(torch.tensor(feats, dtype=torch.float32), torch.tensor(ctrl_vals, dtype=torch.float32))
        residual[idxs] = d.numpy().ravel()
    return baseline + residual
