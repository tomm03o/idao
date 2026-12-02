"""Benchmark adapter: exposes an RL-trained ResidualAdapter as a bench.suite System."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rl.adapter import ResidualAdapter
from rl.state_cache import load_state_cache


class AdapterSystem:
    def __init__(self, ckpt: Path, perts: list[str] | None = None, dataset: str = "k562", name: str | None = None):
        blob = torch.load(ckpt, map_location="cpu")
        a = blob["args"]
        self.adapter = ResidualAdapter(rank=a["rank"], use_kg=a["kg"])
        self.adapter.load_state_dict(blob["state"])
        self.adapter.eval()
        self.sc = load_state_cache(dataset)
        self.pos = {p: i for i, p in enumerate(self.sc.perts)}
        self.name = name or f"rl_adapter_{Path(ckpt).parent.name}_step{blob['step']}"

    @torch.no_grad()
    def scores(self, pert):
        i = torch.tensor([self.pos[pert]])
        out = []
        for which, H in (("up", self.sc.h_up), ("down", self.sc.h_down)):
            h = self.adapter(H[i], self.sc.kg_ctx[i], which)
            out.append(torch.log_softmax(self.sc.logits(h), -1)[0].numpy().astype(np.float32))
        return out[0], out[1]
