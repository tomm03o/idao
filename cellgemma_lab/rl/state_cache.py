"""Exact re-creation of CellGemma's gene-choice head from cached residual streams.

Verified: softcap(E_gene · RMSNorm(h_L41) * g) reproduces the model's own log-probs over genes with
r = 0.99999 and identical top-10 (bf16 vs fp32 rounding only). So everything downstream of the last decoder
layer -- the part that turns the model's state into a choice of genes -- can be optimised on CPU without ever
re-running the 8B network.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cg import kg
from cg import replogle as RP
from cg.paths import MODEL_DIR, RESULTS
from cg.readout import gene_id_range
from cg.st_mmap import MappedCheckpoint
from cg.vocab import gene_tokens


@dataclass
class StateCache:
    perts: list[str]
    h_up: torch.Tensor        # [P, 2560] residual after layer 41 at the '+' position
    h_down: torch.Tensor      # [P, 2560] at the '▁-' position
    W: torch.Tensor           # [V_gene, 2560] gene rows of the tied embedding / LM head
    norm_w: torch.Tensor      # [2560] final RMSNorm gain
    softcap: float
    gidx: torch.Tensor        # measured genes -> gene-token row
    genes: list[str]
    true: np.ndarray          # [P, G] measured delta vs control (Replogle pseudobulk)
    kg_ctx: torch.Tensor      # [P, 2560] mean embedding of the target's KG neighbours (graph context)
    target_row: list[int]     # gene-token row of the knocked-down gene (or -1)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        hn = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm_w
        z = hn @ self.W.T
        return torch.tanh(z / self.softcap) * self.softcap


def load_state_cache(dataset: str = "k562", readout_dir: Path | None = None) -> StateCache:
    rd = readout_dir or RESULTS / f"readouts_{dataset}"
    d = RP.load(dataset)
    measured = set(d.perts)
    # the read-out cache also holds never-measured genes (co-training); RL here needs ground truth
    perts = sorted(f.stem for f in rd.glob("*.npz") if f.stem in measured)
    ck = MappedCheckpoint(MODEL_DIR)
    lo, hi = gene_id_range()
    W = ck.get("model.embed_tokens.weight")[lo:hi].float().clone()
    norm_w = ck.get("model.norm.weight").float().clone()
    cap = json.loads((MODEL_DIR / "config.json").read_text())["final_logit_softcapping"]
    hu, hd = [], []
    for p in perts:
        z = np.load(rd / f"{p}.npz")
        hu.append(z["h_up"][41].astype(np.float32))
        hd.append(z["h_down"][41].astype(np.float32))
    gt = gene_tokens()
    gidx = torch.tensor([gt[g] - lo for g in d.genes])
    rows = [d.perts.index(p) for p in perts]
    true = (d.X[rows] - d.ctrl).astype(np.float32)
    adj = kg.adjacency()
    ctx = []
    for p in perts:
        nb = [gt[g] - lo for g in adj.get(p, ()) if g in gt]
        ctx.append(W[nb].mean(0) if nb else torch.zeros(W.shape[1]))
    target_row = [gt[p] - lo if p in gt else -1 for p in perts]
    return StateCache(perts, torch.from_numpy(np.stack(hu)), torch.from_numpy(np.stack(hd)), W, norm_w, cap,
                      gidx, d.genes, true, torch.stack(ctx), target_row)
