"""Training e inferenza JAX di Stage A v3 (CPU/GPU/TPU, data-parallel su mesh 1-D).

Scelte che correggono la bozza di Gemini:

* **Likelihood propria per i campi opzionali.** nll_f = -log p(presente) - [presente] log p(valore | presente).
  La bozza mescolava 0,65 CE(solo presenti) + 0,35 CE(tutti): il valore NONE finiva sottostimato di un
  fattore ~0,35, quindi la NLL e quindi lo scorer erano distorti per ogni campo opzionale. Qui la stessa
  funzione (`field_stats`) produce loss, NLL, entropia attesa H e varianza V: nessuna differenza fra train e score.
* **Niente label smoothing**: lo scorer legge le probabilità come verosimiglianze; lo smoothing le falsa.
* **LR a passi, non a tempo.** La bozza legava il coseno al tempo di parete (non riproducibile fra T4 e
  TPU). Qui il numero di passi si fissa dopo una misura di throughput (`--budget-min`) ed è poi registrato.
* **Checkpoint riprendibili** (la sessione Kaggle può morire) e selezione del migliore su una media
  *uguale per sorgente* della NLL di validazione, non pesata 0,6/0,4 su due sole sorgenti.
* **Domain dropout / ctx dropout** per non dipendere da `domain_id` e dal comm del padre.
"""
from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
from functools import partial
from pathlib import Path

import numpy as np

import jax
import jax.numpy as jnp
import optax
from flax import serialization
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from ..tokenizer import BASE, MASK, NONE, PAD
from .corpus import Corpus, MixtureSampler, SOURCE_IDS
from .model import (
    DOMAIN_IDS, OPTIONAL_V3, V3_FIELDS, V3_WEIGHTS, SentinelStageAV3MoE, V3MoEConfig, estimate_v3_params,
)

W_VEC = np.array([V3_WEIGHTS[f] for f in V3_FIELDS], dtype=np.float32)


# ------------------------------------------------------------------------------------------- likelihood
def field_stats(logits, gate, tgt, optional: bool):
    """(nll, H, V) per posizione. H = E[sorpresa], V = Var[sorpresa] sotto la distribuzione del modello."""
    lg = logits.astype(jnp.float32)
    if optional:
        lg = lg.at[..., :3].set(-1e9)                      # PAD, MASK, NONE fuori dalla distribuzione dei valori
    logp = jax.nn.log_softmax(lg, axis=-1)
    p = jnp.exp(logp)
    Hv = -jnp.sum(p * logp, axis=-1)
    Ev2 = jnp.sum(p * logp * logp, axis=-1)
    if not optional:
        nll = -jnp.take_along_axis(logp, tgt[..., None], axis=-1)[..., 0]
        return nll, Hv, jnp.maximum(Ev2 - Hv * Hv, 0.0)
    pres = tgt != NONE
    g = gate.astype(jnp.float32)
    a1 = jax.nn.softplus(-g)                               # -log sigmoid(g)  = -log pi
    a0 = jax.nn.softplus(g)                                # -log (1-pi)
    pi = jax.nn.sigmoid(g)
    tsafe = jnp.where(pres, tgt, BASE)
    lv = -jnp.take_along_axis(logp, tsafe[..., None], axis=-1)[..., 0]
    nll = jnp.where(pres, a1 + lv, a0)
    H = (1.0 - pi) * a0 + pi * (a1 + Hv)
    E2 = (1.0 - pi) * a0 * a0 + pi * (a1 * a1 + 2.0 * a1 * Hv + Ev2)
    return nll, H, jnp.maximum(E2 - H * H, 0.0)


def _all_field_stats(nxt, gates, tokens):
    nll, H, V = [], [], []
    for i, f in enumerate(V3_FIELDS):
        a, b, c = field_stats(nxt[f][:, :-1], gates.get(f, jnp.zeros_like(nxt[f][:, :-1, 0]))[:, :-1] if f in OPTIONAL_V3 else None,
                              tokens[:, 1:, i], f in OPTIONAL_V3)
        nll.append(a); H.append(b); V.append(c)
    return jnp.stack(nll, -1), jnp.stack(H, -1), jnp.stack(V, -1)


def make_mask_positions(tokens, valid, rng, rate: float):
    corrupt, flags = tokens, []
    for i in range(len(V3_FIELDS)):
        rng, sub = jax.random.split(rng)
        m = (jax.random.uniform(sub, valid.shape) < rate) & valid & (tokens[:, :, i] != NONE)
        flags.append(m)
        corrupt = corrupt.at[:, :, i].set(jnp.where(m, MASK, corrupt[:, :, i]))
    return corrupt, jnp.stack(flags, -1)


def loss_fn(params, model, tokens, valid, dom, ctx, rng, *, use_recon: bool, mask_rate=0.15,
            recon_weight=0.2, gate_weight=0.0):
    r_drop, r_mask, r_dom = jax.random.split(rng, 3)
    nxt, _, gates, aux, rent = model.apply({"params": params}, tokens, valid, dom, ctx, deterministic=False,
                                           rngs={"dropout": r_drop})
    nll, _, _ = _all_field_stats(nxt, gates, tokens)
    vm = valid[:, 1:].astype(jnp.float32)
    w = jnp.asarray(W_VEC)
    per_field = jnp.sum(nll * vm[..., None], axis=(0, 1)) / jnp.maximum(vm.sum(), 1.0)
    loss_next = jnp.sum(per_field * w) / w.sum()
    loss_rec = jnp.array(0.0)
    aux_tot = aux
    if use_recon:
        corrupt, mflags = make_mask_positions(tokens, valid, r_mask, mask_rate)
        _, rec, _, aux_r, _ = model.apply({"params": params}, corrupt, valid, dom, ctx, deterministic=False,
                                          rngs={"dropout": r_drop})
        lr = jnp.array(0.0)
        for i, f in enumerate(V3_FIELDS):
            lg = rec[f].astype(jnp.float32).at[..., :3].set(-1e9)
            lp = jax.nn.log_softmax(lg, axis=-1)
            tsafe = jnp.where(mflags[..., i], tokens[:, :, i], BASE)
            ce = -jnp.take_along_axis(lp, tsafe[..., None], axis=-1)[..., 0]
            m = mflags[..., i].astype(jnp.float32)
            lr = lr + w[i] * jnp.sum(ce * m) / jnp.maximum(m.sum(), 1.0)
        loss_rec = lr / w.sum()
        aux_tot = 0.5 * (aux + aux_r)
    total = loss_next + recon_weight * loss_rec + aux_tot
    return total, {"loss": total, "loss_next": loss_next, "loss_recon": loss_rec, "aux_moe": aux_tot,
                   "router_ent": jnp.sum(rent[:, 1:] * vm) / jnp.maximum(vm.sum(), 1.0),
                   "per_field": per_field}


# ------------------------------------------------------------------------------------------- scoring
def score_corpus(params, model: SentinelStageAV3MoE, c: Corpus, mesh: Mesh, batch_size: int = 64):
    """Eccesso per campo (nll - H) e varianza attesa pesata per ogni target 1..L-1 di ogni finestra."""
    sh_d, sh_r = NamedSharding(mesh, P("d")), NamedSharding(mesh, P())
    n_dev = len(mesh.devices.reshape(-1))
    bs = max(batch_size // n_dev, 1) * n_dev
    w = jnp.asarray(W_VEC)

    @partial(jax.jit, in_shardings=(sh_r, sh_d, sh_d, sh_d, sh_d))
    def fwd(p, tok, val, dom, ctx):
        nxt, _, gates, _, _ = model.apply({"params": p}, tok, val, dom, ctx, deterministic=True)
        nll, H, V = _all_field_stats(nxt, gates, tok)
        return (nll - H).astype(jnp.float16), jnp.sum(V * w * w, axis=-1), nll.astype(jnp.float16)

    params = jax.device_put(params, sh_r)
    N, L, _ = c.tokens.shape
    exc = np.zeros((N, L - 1, len(V3_FIELDS)), np.float16)
    s2 = np.zeros((N, L - 1), np.float32)
    nllv = np.zeros((N, L - 1, len(V3_FIELDS)), np.float16)
    for s in range(0, N, bs):
        e = min(s + bs, N)
        pad = bs - (e - s)
        tok = c.tokens[s:e].astype(np.int32); val = c.valid[s:e]; dom = c.domain[s:e]; ctx = c.ctx[s:e]
        if pad:
            tok = np.concatenate([tok, np.zeros((pad,) + tok.shape[1:], np.int32)])
            val = np.concatenate([val, np.zeros((pad,) + val.shape[1:], bool)])
            dom = np.concatenate([dom, np.full(pad, DOMAIN_IDS["unknown"], np.int32)])
            ctx = np.concatenate([ctx, np.full(pad, NONE, np.int32)])
        a, b, n = fwd(params, *(jax.device_put(x, sh_d) for x in (tok, val, dom.astype(np.int32), ctx.astype(np.int32))))
        exc[s:e] = np.asarray(a)[: e - s]; s2[s:e] = np.asarray(b)[: e - s]; nllv[s:e] = np.asarray(n)[: e - s]
    return exc, s2, nllv


def mean_event_nll(c: Corpus, nll: np.ndarray, source: int | None = None) -> float:
    m = c.valid[:, 1:] & c.score[:, 1:]
    if source is not None:
        m = m & (c.win_source[:, None] == source)
    if not m.any():
        return float("nan")
    return float((nll.astype(np.float32) * W_VEC).sum(-1)[m].mean() / W_VEC.sum())


# ------------------------------------------------------------------------------------------- training
def pack_fp16(params):
    def _c(x):
        a = np.asarray(x)
        return a.astype(np.float16) if (a.ndim >= 2 and np.issubdtype(a.dtype, np.floating)) else a.astype(np.float32)
    return jax.tree_util.tree_map(_c, jax.device_get(params))


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class Prefetch:
    def __init__(self, fn, depth: int = 6):
        self.q: queue.Queue = queue.Queue(depth)
        self.fn = fn
        self.stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self.stop:
            self.q.put(self.fn())

    def get(self):
        return self.q.get()


def build_cfg(vocab_sizes: dict, ctx_vocab: int, dtype: str, preset: str = "full") -> V3MoEConfig:
    presets = {
        "smoke": dict(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=2, d_expert=64),
        "small": dict(d_model=256, n_layers=6, n_heads=8, n_kv_heads=2, n_experts=8, top_k=2, d_expert=256),
        "full": dict(d_model=512, n_layers=8, n_heads=8, n_kv_heads=2, n_experts=8, top_k=2, d_expert=512),
        "xl": dict(d_model=512, n_layers=10, n_heads=8, n_kv_heads=2, n_experts=16, top_k=2, d_expert=768),
    }
    return V3MoEConfig(vocab_sizes=vocab_sizes, ctx_vocab=ctx_vocab, dtype=dtype, **presets[preset])


def run_training(train: Corpus, vals: dict[str, Corpus], cfg: V3MoEConfig, out_dir: Path, *, source_weights: dict,
                 batch_size: int = 128, lr: float = 3e-4, warmup: int = 300, steps: int | None = None,
                 budget_min: float | None = None, alpha: float = 0.5, p_domain_unknown: float = 0.15,
                 p_ctx_none: float = 0.10, recon_every: int = 3, max_epochs: float = 20.0, ckpt_every: int = 500, eval_every: int = 500,
                 seed: int = 0, resume: bool = True, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    devs = jax.devices()
    mesh = Mesh(np.array(devs), ("d",))
    n_dev = len(devs)
    batch_size = max(batch_size // n_dev, 1) * n_dev
    sh_d, sh_r = NamedSharding(mesh, P("d")), NamedSharding(mesh, P())
    log(f"[HW] {n_dev} x {devs[0].device_kind} backend={jax.default_backend()} jax={jax.__version__}")

    model = SentinelStageAV3MoE(cfg)
    rng = jax.random.PRNGKey(seed)
    rng, k0 = jax.random.split(rng)
    d_tok = jnp.zeros((n_dev, train.tokens.shape[1], len(V3_FIELDS)), jnp.int32)
    params = model.init(k0, d_tok, jnp.ones(d_tok.shape[:2], bool), jnp.full((n_dev,), 1, jnp.int32),
                        jnp.full((n_dev,), NONE, jnp.int32), deterministic=True)["params"]
    n_params = int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
    est = estimate_v3_params(cfg)
    log(f"[MODEL] {n_params:,} parametri (stima {est['total']:,}), attivi/token ~{est['active_per_token']:,}")

    decay_mask = jax.tree_util.tree_map(lambda x: x.ndim >= 2, params)
    tx = optax.chain(optax.clip_by_global_norm(1.0),
                     optax.adamw(learning_rate=1.0, b1=0.9, b2=0.95, weight_decay=0.02, mask=decay_mask))
    opt_state = tx.init(params)
    step0, best_val, best_step, history = 0, 1e9, 0, []
    last = out_dir / "last.msgpack"
    if resume and last.exists():
        st = serialization.from_bytes({"params": params, "opt": opt_state, "step": 0, "best_val": 0.0,
                                       "best_step": 0, "rng": rng, "steps": 0}, last.read_bytes())
        params, opt_state, step0 = st["params"], st["opt"], int(st["step"])
        best_val, best_step, rng = float(st["best_val"]), int(st["best_step"]), st["rng"]
        steps = steps or int(st["steps"]) or None
        log(f"[RESUME] da passo {step0}")
    params, opt_state = jax.device_put(params, sh_r), jax.device_put(opt_state, sh_r)

    def make_step(use_recon: bool):
        @partial(jax.jit, in_shardings=(sh_r, sh_r, sh_d, sh_d, sh_d, sh_d, sh_r, sh_r), out_shardings=(sh_r, sh_r, sh_r))
        def step(p, o, tok, val, dom, ctx, r, lr_now):
            r1, r2, r3 = jax.random.split(r, 3)
            B = tok.shape[0]
            dom = jnp.where(jax.random.uniform(r2, (B,)) < p_domain_unknown, DOMAIN_IDS["unknown"], dom)
            ctx = jnp.where(jax.random.uniform(r3, (B,)) < p_ctx_none, NONE, ctx)
            (_, m), g = jax.value_and_grad(loss_fn, has_aux=True)(p, model, tok, val, dom, ctx, r1, use_recon=use_recon)
            upd, no = tx.update(g, o, p)
            upd = jax.tree_util.tree_map(lambda u: u * lr_now.astype(u.dtype), upd)
            return optax.apply_updates(p, upd), no, m
        return step

    step_full, step_next = make_step(True), make_step(False)
    sampler = MixtureSampler(train, source_weights, alpha=alpha, seed=seed + 1)
    log(f"[DATA] {len(train):,} finestre, {int(train.valid.sum()):,} eventi, quote sorgente {sampler.expected_shares(train)}")

    def next_batch():
        idx = sampler.sample(batch_size)
        return (train.tokens[idx].astype(np.int32), train.valid[idx], train.domain[idx].astype(np.int32),
                train.ctx[idx].astype(np.int32))

    pf = Prefetch(next_batch)

    def lr_at(i: int, total: int) -> float:
        if i < warmup:
            return lr * (i + 1) / warmup
        f = min(1.0, (i - warmup) / max(total - warmup, 1))
        return lr * (0.06 + 0.94 * 0.5 * (1 + math.cos(math.pi * f)))

    def val_loss(p) -> dict:
        out = {}
        for name, vc in vals.items():
            sub = vc.take(np.arange(min(len(vc), 4096)))
            _, _, nl = score_corpus(p, model, sub, mesh, batch_size=batch_size)
            out[name] = mean_event_nll(sub, nl)
        return out

    def save_best(p):
        _atomic_write(out_dir / "best_params_fp16.msgpack", serialization.to_bytes({"params": pack_fp16(p)}))

    # misura di throughput -> numero di passi totale (solo se non fissato)
    if steps is None:
        assert budget_min, "serve --steps oppure --budget-min"
        t0 = time.time(); n_probe = 12
        for i in range(n_probe):
            rng, sk = jax.random.split(rng)
            b = pf.get()
            _p, _o, m = step_full(params, opt_state, *(jax.device_put(x, sh_d) for x in b), sk, jnp.asarray(1e-8, jnp.float32))
            jax.block_until_ready(m["loss"])
            if i == 1:
                t0 = time.time()
        sec = (time.time() - t0) / (n_probe - 2)
        mix = (recon_every - 1) / recon_every * 0.5 + 1.0 / recon_every      # i passi solo-next costano ~0,5
        steps = max(int(budget_min * 60.0 / (sec * mix * 1.05)), warmup * 4)
        ev_per_step = batch_size * float(train.valid.sum()) / max(len(train), 1)
        cap = max(int(max_epochs * float(train.valid.sum()) / ev_per_step), warmup * 4)
        log(f"[PLAN] {sec:.3f}s/passo (full) -> {steps} passi in ~{budget_min:.0f} min; tetto {max_epochs} epoche = {cap} passi")
        steps = min(steps, cap)

    t_log, ev_acc = time.time(), 0
    t_start = time.time()
    for i in range(step0, steps):
        b = pf.get()
        rng, sk = jax.random.split(rng)
        fn = step_full if (i % recon_every == 0) else step_next
        params, opt_state, m = fn(params, opt_state, *(jax.device_put(x, sh_d) for x in b), sk,
                                  jnp.asarray(lr_at(i, steps), jnp.float32))
        ev_acc += int(b[1].sum())
        if i == step0 or (i + 1) % 100 == 0:
            jax.block_until_ready(m["loss"])
            dt = max(time.time() - t_log, 1e-3)
            rec = {"step": i + 1, "loss": float(m["loss_next"]), "recon": float(m["loss_recon"]),
                   "aux": float(m["aux_moe"]), "router_ent": float(m["router_ent"]), "lr": lr_at(i, steps),
                   "ev_per_s": round(ev_acc / dt), "elapsed_min": round((time.time() - t_start) / 60, 2)}
            if not np.isfinite(rec["loss"]):
                raise FloatingPointError(f"loss non finita al passo {i + 1}")
            history.append(rec); log(f"[STEP] {rec}")
            t_log, ev_acc = time.time(), 0
        if (i + 1) % eval_every == 0 or i + 1 == steps:
            v = val_loss(params)
            score = float(np.mean([x for x in v.values() if np.isfinite(x)])) if v else float("nan")
            history.append({"step": i + 1, "val": v, "val_mean": score})
            log(f"[VAL] passo {i + 1}: {v} media {score:.4f}")
            if np.isfinite(score) and score < best_val:
                best_val, best_step = score, i + 1
                save_best(params)
        if (i + 1) % ckpt_every == 0 or i + 1 == steps:
            _atomic_write(last, serialization.to_bytes({"params": jax.device_get(params), "opt": jax.device_get(opt_state),
                                                        "step": i + 1, "best_val": best_val, "best_step": best_step,
                                                        "rng": rng, "steps": steps}))
    pf.stop = True
    info = {"n_params": n_params, "steps": steps, "best_step": best_step, "best_val": best_val, "history": history,
            "n_dev": n_dev, "backend": jax.default_backend(), "batch_size": batch_size,
            "train_minutes": round((time.time() - t_start) / 60, 2)}
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=1, default=float))
    return {"params": params, "model": model, "mesh": mesh, **info}
