"""Accesso agli stati interni di un CausalLM HF: cattura e iniezione.

* ``hidden_states[0]`` è l'uscita dell'embedding, ``hidden_states[i]`` l'uscita
  del blocco i; l'ultimo elemento è dopo la norma finale (convenzione HF).
  ``layer`` indica sempre l'indice in questa tupla (negativo ammesso).
* L'iniezione sostituisce, nelle posizioni date, l'embedding del token con un
  vettore continuo (soft token) tramite ``inputs_embeds``. La sostituzione non
  è in-place (``torch.where`` su una maschera), quindi il gradiente raggiunge i
  vettori iniettati.
* La maschera di attenzione è quella normale del modello: i soft token sono
  token a tutti gli effetti (attenzione causale standard); le posizioni di
  padding si escludono con ``attention_mask=0``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

__all__ = [
    "embed_tokens",
    "inject_soft_tokens",
    "run_mind",
    "MindStates",
    "gather_positions",
    "last_valid_position",
    "embedding_rms",
]


def embed_tokens(model, input_ids: torch.Tensor) -> torch.Tensor:
    return model.get_input_embeddings()(input_ids)


def embedding_rms(model) -> float:
    """RMS degli embedding del modello (per scalare i soft token)."""
    w = model.get_input_embeddings().weight
    return float(w.detach().float().pow(2).mean().sqrt())


def inject_soft_tokens(inputs_embeds: torch.Tensor, soft: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Sostituisce ``inputs_embeds[b, positions[b, j]] = soft[b, j]`` (non in-place).

    ``inputs_embeds`` [B,S,d]; ``soft`` [B,n,d]; ``positions`` [B,n] o [n]
    (condivise). Restituisce un nuovo tensore [B,S,d].
    """
    B, S, d = inputs_embeds.shape
    if soft.shape[0] != B or soft.shape[-1] != d:
        raise ValueError(f"soft {tuple(soft.shape)} incompatibile con inputs_embeds {tuple(inputs_embeds.shape)}")
    n = soft.shape[1]
    positions = torch.as_tensor(positions, device=inputs_embeds.device)
    if positions.ndim == 1:
        positions = positions.unsqueeze(0).expand(B, -1)
    if positions.shape != (B, n):
        raise ValueError(f"positions {tuple(positions.shape)} != {(B, n)}")
    if positions.numel() and (positions.min() < 0 or positions.max() >= S):
        raise ValueError("posizione di iniezione fuori range")
    # scatter non in-place: costruisce un tensore pieno e una maschera
    idx = positions.unsqueeze(-1).expand(B, n, d)
    scattered = torch.zeros_like(inputs_embeds).scatter(1, idx, soft.to(inputs_embeds.dtype))
    hit = torch.zeros(B, S, 1, dtype=torch.bool, device=inputs_embeds.device).scatter(1, positions.unsqueeze(-1), True)
    return torch.where(hit, scattered, inputs_embeds)


def gather_positions(h: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """``h`` [B,S,d]; ``positions`` [B] → [B,d], oppure [B,n] → [B,n,d]."""
    positions = torch.as_tensor(positions, device=h.device)
    if positions.ndim == 1:
        return h[torch.arange(h.shape[0], device=h.device), positions]
    B, n = positions.shape
    return h.gather(1, positions.unsqueeze(-1).expand(B, n, h.shape[-1]))


def last_valid_position(attention_mask: torch.Tensor) -> torch.Tensor:
    """Indice dell'ultimo token con mask=1, per riga ([B])."""
    S = attention_mask.shape[1]
    idx = torch.arange(S, device=attention_mask.device).unsqueeze(0)
    return (attention_mask.long() * (idx + 1)).amax(dim=1) - 1


@dataclass
class MindStates:
    """Stati catturati: ``layers[l]`` è [B,S,d] per ogni l richiesto."""

    layers: dict[int, torch.Tensor]
    logits: torch.Tensor | None = None


def run_mind(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    soft: torch.Tensor | None = None,
    soft_positions: torch.Tensor | None = None,
    capture: Sequence[int] = (-1,),
    want_logits: bool = False,
) -> MindStates:
    """Un forward del modello con iniezione opzionale e cattura di strati.

    Funzione pura rispetto allo stato globale: non modifica il modello. Il
    chiamante decide con ``torch.no_grad`` se serve il gradiente (necessario
    verso i soft token anche a modello congelato).
    """
    emb = embed_tokens(model, input_ids)
    if soft is not None:
        if soft_positions is None:
            raise ValueError("soft_positions richiesto con soft")
        emb = inject_soft_tokens(emb, soft, soft_positions)
    out = model(inputs_embeds=emb, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    n = len(hs)
    layers: dict[int, torch.Tensor] = {}
    for l in capture:
        li = l if l >= 0 else n + l
        if not 0 <= li < n:
            raise IndexError(f"strato {l} fuori range (hidden_states ha {n} elementi)")
        layers[l] = hs[li]
    return MindStates(layers=layers, logits=out.logits if want_logits else None)
