"""Dense, deterministic read-out of CellGemma's belief about the residual response of EVERY gene.

Why: the released pipeline samples one ranked list (T=0.7, up to 8192 tokens) and maps rank -> magnitude
with a gene-agnostic MLP. That throws away (i) the model's calibrated probabilities, (ii) every gene that
was not sampled, and (iii) costs thousands of autoregressive steps.

The output grammar is  <sign><GENE> <sign><GENE> ...  with the first sign token '+' / '-' (no space).
So with ONE prefill plus two one-token continuations we get, for all 19.7K gene tokens:
    lp_up[g]   = log P(first gene = g | prompt, '+')     (restricted-softmax over gene tokens)
    lp_down[g] = log P(first gene = g | prompt, '-')
    p_first_up = P('+' | prompt) vs '-'
which is the model's full first-choice distribution conditioned on direction. Genes the model ranks
early in the list carry high mass; this is a smooth, dense surrogate of the sampled ranking.

We also capture the residual stream at the last prompt position and at the sign position for all
42 layers (used by probes, logit-lens and the trainable heads in surgery/).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .runtime import encode, prefill
from .vocab import gene_tokens, tokenizer


@dataclass
class Readout:
    lp_up: np.ndarray          # [n_gene_tokens] log-prob over gene tokens after '+'
    lp_down: np.ndarray        # [n_gene_tokens] after '-'
    p_first_up: float          # NOTE: holds P('▁-' after the first up gene), see dense_readout
    h_prompt: np.ndarray       # [42, 2560] residual stream after each layer, last prompt position
    h_up: np.ndarray           # [42, 2560] at the '+' position (state that chooses the first up gene)
    h_down: np.ndarray         # [42, 2560]
    n_prompt_tokens: int


class _LastPosCapture:
    def __init__(self, model):
        self.layers = model.model.layers
        self.buf: dict[int, torch.Tensor] = {}
        self.handles = [l.register_forward_hook(self._hook(i)) for i, l in enumerate(self.layers)]

    def _hook(self, i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.buf[i] = h[0, -1].detach().float().clone()
        return f

    def stack(self) -> np.ndarray:
        return torch.stack([self.buf[i] for i in range(len(self.layers))]).numpy()

    def close(self):
        for h in self.handles:
            h.remove()


def gene_id_range() -> tuple[int, int]:
    g = gene_tokens()
    return min(g.values()), max(g.values()) + 1


def _sign_ids():
    t = tokenizer()
    return t.convert_tokens_to_ids("+"), t.convert_tokens_to_ids("-")


@torch.no_grad()
def dense_readout(model, prompt: str, chunk: int = 1024) -> Readout:
    """The trained grammar strictly interleaves  +U1 -D1 +U2 -D2 ...  (then the longer list continues alone),
    and the first token is always '+'. So:
        up branch   : prompt + '+'                 -> distribution of U1 over all genes
        down branch : prompt + '+' + U1* + '▁-'    -> distribution of D1 over all genes (U1* = argmax)
    p_first_up stores P('▁-' | prompt,'+',U1*) vs '▁+' -- whether a down list exists at all."""
    lo, hi = gene_id_range()
    tok = tokenizer()
    plus = tok.convert_tokens_to_ids("+")
    sp_minus, sp_plus = tok.convert_tokens_to_ids("▁-"), tok.convert_tokens_to_ids("▁+")
    ids = encode(prompt)
    L = ids.shape[1]
    cap = _LastPosCapture(model)
    try:
        _, cache = prefill(model, ids, chunk=chunk)
        h_prompt = cap.stack()
        out = model(input_ids=torch.tensor([[plus]]), cache=cache, use_cache=True,
                    position_ids=torch.tensor([[L]]), logits_to_keep=1)
        h_up = cap.stack()
        lp_up = torch.log_softmax(out.logits[0, -1, lo:hi].float(), -1)
        u1 = int(lp_up.argmax()) + lo
        out = model(input_ids=torch.tensor([[u1]]), cache=cache, use_cache=True,
                    position_ids=torch.tensor([[L + 1]]), logits_to_keep=1)
        lsign = torch.log_softmax(out.logits[0, -1].float(), -1)
        p_minus = float(torch.softmax(torch.stack([lsign[sp_minus], lsign[sp_plus]]), 0)[0])
        out = model(input_ids=torch.tensor([[sp_minus]]), cache=cache, use_cache=True,
                    position_ids=torch.tensor([[L + 2]]), logits_to_keep=1)
        h_down = cap.stack()
        lp_down = torch.log_softmax(out.logits[0, -1, lo:hi].float(), -1)
    finally:
        cap.close()
    return Readout(lp_up.numpy(), lp_down.numpy(), p_minus, h_prompt, h_up, h_down, int(L))


@torch.no_grad()
def logit_lens(model, h_layers: np.ndarray, top: int = 20) -> list[list[tuple[str, float]]]:
    """Project each layer's residual (final-norm + tied head + softcap) onto gene tokens."""
    lo, hi = gene_id_range()
    tok = tokenizer()
    W = model.model.embed_tokens.weight[lo:hi]
    cap = model.config.final_logit_softcapping
    out = []
    for l in range(h_layers.shape[0]):
        h = model.model.norm(torch.from_numpy(h_layers[l]).to(torch.bfloat16)[None])[0]
        z = (W @ h).float()
        if cap:
            z = torch.tanh(z / cap) * cap
        lp = torch.log_softmax(z, -1)
        v, i = lp.topk(top)
        out.append([(tok.convert_ids_to_tokens(int(j) + lo), float(x)) for x, j in zip(v, i)])
    return out
