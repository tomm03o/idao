"""RL of CellGemma's gene-choice policy against arbitrary (real or verified pseudo) response targets.

Same policy/adapter and Plackett-Luce GRPO update as rl/train_continuous.py, but the environment is built from a
list of genes with cached CellGemma read-outs and a target response vector per gene over the Nadig read-out genes
(measured for training genes, verified pseudo-labels for never-measured genes, each with a reliability weight that
scales its reward). This is how the co-training loop teaches CellGemma itself.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch

from cg.paths import MODEL_DIR, RESULTS
from cg.readout import gene_id_range
from cg.st_mmap import MappedCheckpoint
from cg.vocab import gene_tokens
from rl.adapter import ResidualAdapter
from rl.train_continuous import pl_logprob, pl_sample


class TargetEnv:
    def __init__(self, genes: list[str], targets: np.ndarray, weights: np.ndarray, readout_genes: list[str], k: int = 50):
        rd = RESULTS / "readouts_k562"
        ck = MappedCheckpoint(MODEL_DIR)
        lo, hi = gene_id_range()
        self.W = ck.get("model.embed_tokens.weight")[lo:hi].float().clone()
        self.norm_w = ck.get("model.norm.weight").float().clone()
        self.cap = json.loads((MODEL_DIR / "config.json").read_text())["final_logit_softcapping"]
        hu, hd = [], []
        for g in genes:
            z = np.load(rd / f"{g}.npz")
            hu.append(z["h_up"][41].astype(np.float32))
            hd.append(z["h_down"][41].astype(np.float32))
        self.h_up, self.h_down = torch.from_numpy(np.stack(hu)), torch.from_numpy(np.stack(hd))
        self.kg_ctx = torch.zeros_like(self.h_up)
        gt = gene_tokens()
        self.gidx = torch.tensor([gt[g] - lo for g in readout_genes])
        spec = targets - targets.mean(0)              # specific part (generic response removed)
        V = self.W.shape[0]
        self.spec_vocab = torch.zeros(len(genes), V)
        self.spec_vocab[:, self.gidx] = torch.from_numpy(spec.astype(np.float32))
        self.scale = torch.from_numpy(np.abs(spec).mean(1).astype(np.float32))
        self.wt = torch.from_numpy(weights.astype(np.float32))
        self.k = k
        self.dcg = torch.tensor([1.0 / math.log2(i + 2) for i in range(k)])

    def logits(self, h):
        hn = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm_w
        z = hn @ self.W.T
        return torch.tanh(z / self.cap) * self.cap

    def reward(self, i, up, dn):
        s = self.spec_vocab[i]
        r = (s[up] * self.dcg).sum(-1) - (s[dn] * self.dcg).sum(-1)
        return r / (self.dcg.sum() * self.scale[i] + 1e-9)


def train_adapter(env: TargetEnv, steps: int = 600, rank: int = 16, lr: float = 3e-4, beta: float = 0.02,
                  batch: int = 16, group: int = 8, seed: int = 0, init: ResidualAdapter | None = None) -> ResidualAdapter:
    torch.manual_seed(seed)
    ad = init or ResidualAdapter(rank=rank, use_kg=False)
    opt = torch.optim.AdamW(ad.parameters(), lr=lr, weight_decay=1e-4)
    n = env.h_up.shape[0]
    p = (env.wt / env.wt.sum()).numpy()
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        b = torch.tensor(rng.choice(n, batch, p=p))
        lu = torch.log_softmax(env.logits(ad(env.h_up[b], env.kg_ctx[b], "up")), -1)
        ld = torch.log_softmax(env.logits(ad(env.h_down[b], env.kg_ctx[b], "down")), -1)
        with torch.no_grad():
            l0u = torch.log_softmax(env.logits(env.h_up[b]), -1)
            l0d = torch.log_softmax(env.logits(env.h_down[b]), -1)
        loss = 0.0
        for j, i in enumerate(b.tolist()):
            with torch.no_grad():
                U = pl_sample(lu[j].detach(), env.k, group)
                D = pl_sample(ld[j].detach(), env.k, group)
                R = env.reward(i, U, D)
                A = (R - R.mean()) / (R.std() + 1e-6)
            loss = loss - (A * (pl_logprob(lu[j], U) + pl_logprob(ld[j], D))).mean() / env.k
        kl = ((lu.exp() * (lu - l0u)).sum(-1) + (ld.exp() * (ld - l0d)).sum(-1)).mean()
        loss = loss / len(b) + beta * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
        opt.step()
    return ad


@torch.no_grad()
def adapted_readout(ad: ResidualAdapter, genes: list[str], readout_genes: list[str], env_like: TargetEnv) -> np.ndarray:
    """Dense read-out score (lp_up - lp_down) over read-out genes, with the adapter applied, for any cached gene."""
    rd = RESULTS / "readouts_k562"
    out = []
    for g in genes:
        z = np.load(rd / f"{g}.npz")
        hu = torch.from_numpy(z["h_up"][41].astype(np.float32))[None]
        hd = torch.from_numpy(z["h_down"][41].astype(np.float32))[None]
        zero = torch.zeros_like(hu)
        lu = torch.log_softmax(env_like.logits(ad(hu, zero, "up")), -1)[0]
        ld = torch.log_softmax(env_like.logits(ad(hd, zero, "down")), -1)[0]
        sc = (lu - ld)[env_like.gidx].numpy()
        out.append(sc - sc.mean())
    return np.stack(out)
