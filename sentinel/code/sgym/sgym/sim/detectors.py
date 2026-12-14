"""Detector adapters for the simulator: ``fn(params, tokens[B,L,NF], valid[B,L]) -> score[B]``.

The gym does not own the detector. The default adapter wraps the Stage-A model
of the training pipeline (``stpu.model.EventTransformer``): the score of a
process window is its next-event negative log-likelihood, aggregated over
positions. Aggregation matters (Stage A on BETH: max over events fails because
no single event of a malicious process is anomalous), so it is a parameter:

  mean      mean NLL over the window
  topk      mean of the k largest per-event NLLs (k = ``k``)
  lse       soft-max (temperature-scaled log-sum-exp), between mean and max
"""
from __future__ import annotations

import sys
from typing import Callable

import jax
import jax.numpy as jnp


def _import_stpu(path: str | None):
    if path and path not in sys.path:
        sys.path.insert(0, path)
    from stpu import model as M, tokenizer as T  # noqa: WPS433
    return M, T


def per_event_nll(model, params, tokens, valid, weights: dict, fields: tuple):
    """[B, L-1] weighted NLL of event t+1 given events <= t (0 where invalid)."""
    nxt, _ = model.apply({"params": params}, tokens, valid, deterministic=True)
    tgt_valid = valid[:, 1:] & valid[:, :-1]
    tot = jnp.zeros(tgt_valid.shape, jnp.float32)
    for i, f in enumerate(fields):
        if f not in nxt:
            continue
        logits = nxt[f][:, :-1].astype(jnp.float32)
        tgt = tokens[:, 1:, i]
        lp = jax.nn.log_softmax(logits, axis=-1)
        nll = -jnp.take_along_axis(lp, tgt[..., None], axis=-1)[..., 0]
        tot = tot + weights.get(f, 0.0) * nll
    return jnp.where(tgt_valid, tot, 0.0), tgt_valid


def aggregate(nll, m, agg: str = "topk", k: int = 8, temp: float = 2.0):
    cnt = jnp.maximum(m.sum(axis=1), 1)
    if agg == "mean":
        return nll.sum(axis=1) / cnt
    if agg == "topk":
        x = jnp.where(m, nll, -jnp.inf)
        top = jax.lax.top_k(x, min(k, x.shape[1]))[0]
        top = jnp.where(jnp.isfinite(top), top, 0.0)
        kk = jnp.minimum(cnt, k)
        return top.sum(axis=1) / kk
    if agg == "lse":
        x = jnp.where(m, nll / temp, -jnp.inf)
        return temp * (jax.nn.logsumexp(x, axis=1) - jnp.log(cnt))
    raise ValueError(agg)


def stpu_nll_detector(model_cfg, agg: str = "topk", k: int = 8, stpu_path: str | None = None,
                      weights: dict | None = None) -> tuple[Callable, object]:
    """Return (score_fn, model) for an stpu EventTransformer with config ``model_cfg``."""
    M, T = _import_stpu(stpu_path)
    model = M.EventTransformer(model_cfg)
    w = dict(weights or M.FIELD_WEIGHTS)
    fields = tuple(T.FIELDS)

    @jax.jit
    def score(params, tokens, valid):
        nll, m = per_event_nll(model, params, tokens, valid, w, fields)
        return aggregate(nll, m, agg, k)

    return score, model
