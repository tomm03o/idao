"""Nucleo del Sistema 1 in JAX/flax: stessa architettura di velmind.core.net.CoreNet.

token → 1 strato di attenzione (pre-norm, maschere) → pool → GRU → teste:
intento (mascherato), direzione | intento, puntatore sui token-Vel | intento,
cancello di parola (Bernoulli) e frame gaussiani a σ indipendente dallo stato,
critico, predizione della propria interocezione al passo dopo.
Inizializzazione ortogonale; teste di policy a guadagno 0.01, critico 1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from .field import FRAME_DIM, N_HEARD, N_HMETA
from .obs import Tokens
from .world import ATTACK, CALM, EAT, FEED, HUNT, INTENTS, MATE, MOVE, REST, SOW, TAKE_SALT

NEG = -1e9
# intenti che il mondo JAX esegue (senza inventario: gather/combine/use/shelter/fire/give sono esclusi)
ALLOWED = np.zeros(len(INTENTS), bool)
ALLOWED[[MOVE, REST, EAT, TAKE_SALT, SOW, MATE, FEED, ATTACK, HUNT, CALM]] = True
NEEDS_TARGET = np.zeros(len(INTENTS), bool)
NEEDS_TARGET[[MATE, FEED, ATTACK]] = True


@dataclass(frozen=True)
class NetConfig:
    d_model: int = 64
    d_hidden: int = 128
    n_heads: int = 4
    ff: int = 128
    say_frames: int = 2
    say_log_std_init: float = math.log(0.3)
    say_log_std_min: float = math.log(0.05)
    say_log_std_max: float = math.log(1.0)
    speak: bool = True
    listen: bool = True
    n_pred: int = 9


def dense(n, gain=math.sqrt(2)):
    return nn.Dense(n, kernel_init=nn.initializers.orthogonal(gain), bias_init=nn.initializers.zeros)


class Listen(nn.Module):
    d: int

    @nn.compact
    def __call__(self, frames, fmask):
        T = frames.shape[-2]
        pos = self.param("pos", nn.initializers.zeros, (T, self.d))
        z = nn.gelu(dense(self.d)(frames) + pos)
        z = nn.gelu(dense(self.d)(z))
        m = fmask[..., None].astype(z.dtype)
        mean = (z * m).sum(-2) / jnp.maximum(m.sum(-2), 1.0)
        mx = jnp.where(m > 0, z, -1e4).max(-2) * fmask.any(-1, keepdims=True)
        return dense(self.d)(jnp.concatenate([mean, mx], -1))


class Core(nn.Module):
    cfg: NetConfig

    def setup(self):
        c, d = self.cfg, self.cfg.d_model
        self.g_in, self.c_in, self.v_in, self.a_in = dense(d), dense(d), dense(d), dense(d)
        self.h_meta = dense(d)
        self.listen = Listen(d)
        self.typ = self.param("typ", nn.initializers.normal(0.02), (5, d))
        self.ln1, self.ln2 = nn.LayerNorm(), nn.LayerNorm()
        self.attn = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, qkv_features=d, out_features=d)
        self.ff1, self.ff2 = dense(c.ff), dense(d)
        self.pool = dense(d)
        self.gru = nn.GRUCell(features=c.d_hidden)
        self.trunk = dense(d)
        self.intent_head = dense(len(INTENTS), 0.01)
        self.intent_emb = nn.Embed(len(INTENTS), d)
        self.arg_trunk = dense(d)
        self.dir_head = dense(8, 0.01)
        self.ptr_q = dense(d, 0.01)
        self.ptr_k = dense(d)
        self.v1, self.v2 = dense(d), dense(1, 1.0)
        self.say_gate = dense(1, 0.01)
        self.say_mu = dense(c.say_frames * FRAME_DIM, 0.01)
        self.say_log_std = self.param("say_log_std", nn.initializers.constant(c.say_log_std_init),
                                      (c.say_frames * FRAME_DIM,))
        self.p1, self.p2 = dense(d), dense(c.n_pred, 1.0)

    def encode(self, t: Tokens, drop_heard: bool = False):
        c = self.cfg
        g = self.g_in(t.g) + self.typ[0]
        ct = self.c_in(t.c) + self.typ[1]
        vt = self.v_in(t.v) + self.typ[2]
        at = self.a_in(t.a) + self.typ[3]
        hmask = t.h_mask
        if c.listen and not drop_heard:
            ht = self.listen(t.h_frames, t.h_mask[..., None] & jnp.ones(t.h_frames.shape[:-1], bool)) \
                + self.h_meta(t.h_meta) + self.typ[4]
        else:
            ht = jnp.zeros(t.h_meta.shape[:-1] + (g.shape[-1],))
            hmask = jnp.zeros_like(hmask)
        tok = jnp.concatenate([g[..., None, :], ct, vt, at, ht], -2)
        valid = jnp.concatenate([jnp.ones(g.shape[:-1] + (1,), bool), t.c_mask, t.v_mask, t.a_mask, hmask], -1)
        mask = valid[..., None, :] & valid[..., :, None]
        mask = mask[..., None, :, :]
        x = tok + self.attn(self.ln1(tok), mask=mask)
        x = x + self.ff2(nn.gelu(self.ff1(self.ln2(x))))
        rest = x[..., 1:, :]
        vm = valid[..., 1:, None].astype(x.dtype)
        mean = (rest * vm).sum(-2) / jnp.maximum(vm.sum(-2), 1.0)
        pooled = nn.gelu(self.pool(jnp.concatenate([x[..., 0, :], mean], -1)))
        n_c = t.c.shape[-2]
        vtok = x[..., 1 + n_c:1 + n_c + t.v.shape[-2], :]
        return pooled, vtok

    def __call__(self, t: Tokens, hidden, drop_heard: bool = False):
        x, vtok = self.encode(t, drop_heard)
        hidden, hs = self.gru(hidden, x)
        z = nn.gelu(self.trunk(hs))
        logits = self.intent_head(z)
        has_t = t.target_mask.any(-1, keepdims=True)
        allowed = jnp.asarray(ALLOWED) & ~(jnp.asarray(NEEDS_TARGET) & ~has_t)
        logits = jnp.where(allowed, logits, NEG)
        value = self.v2(nn.gelu(self.v1(hs)))[..., 0]
        return dict(z=z, vtok=vtok, intent_logits=logits, value=value), hidden

    def args(self, z, vtok, target_mask, intent):
        za = nn.gelu(self.arg_trunk(z + self.intent_emb(intent)))
        dir_logits = self.dir_head(za)
        q = self.ptr_q(za)
        k = self.ptr_k(vtok)
        ptr = jnp.einsum("...d,...pd->...p", q, k) / math.sqrt(k.shape[-1])
        ptr = jnp.where(target_mask, ptr, NEG)
        ptr = jnp.where(target_mask.any(-1, keepdims=True), ptr, 0.0)
        return dir_logits, ptr

    def speech(self, z):
        c = self.cfg
        gate = self.say_gate(z)[..., 0]
        mu = jnp.tanh(self.say_mu(z))
        log_std = jnp.clip(self.say_log_std, c.say_log_std_min, c.say_log_std_max)
        return gate, mu, log_std

    def predict_self(self, z, intent):
        return self.p2(nn.gelu(self.p1(jnp.concatenate([z, self.intent_emb(intent)], -1))))

    def init_all(self, t: Tokens, hidden):
        """Tocca tutte le teste (per l'inizializzazione dei parametri)."""
        out, h = self(t, hidden)
        intent = jnp.zeros(out["z"].shape[:-1], jnp.int32)
        self.args(out["z"], out["vtok"], t.target_mask, intent)
        self.speech(out["z"])
        self.predict_self(out["z"], intent)
        return out, h


def gaussian_logp(x, mu, log_std):
    return (-0.5 * ((x - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def logp_entropy(net: Core, params, out, t: Tokens, act: dict, speak_on: bool):
    """log π dell'azione composta ed entropia, come CoreNet.log_prob_entropy."""
    lp = jax.nn.log_softmax(out["intent_logits"])
    logp = jnp.take_along_axis(lp, act["intent"][..., None], -1)[..., 0]
    ent = -(jnp.exp(lp) * jnp.where(lp > NEG / 2, lp, 0.0)).sum(-1)
    dl, pl = net.apply(params, out["z"], out["vtok"], t.target_mask, act["intent"], method=Core.args)
    ld = jax.nn.log_softmax(dl)
    lt = jax.nn.log_softmax(pl)
    is_move = act["intent"] == MOVE
    is_tgt = jnp.asarray(NEEDS_TARGET)[act["intent"]]
    logp = logp + is_move * jnp.take_along_axis(ld, act["dir"][..., None], -1)[..., 0]
    logp = logp + is_tgt * jnp.take_along_axis(lt, jnp.maximum(act["target_idx"], 0)[..., None], -1)[..., 0]
    ent = ent + is_move * -(jnp.exp(ld) * ld).sum(-1)
    ent = ent + is_tgt * -(jnp.exp(lt) * jnp.where(lt > NEG / 2, lt, 0.0)).sum(-1)
    if speak_on:
        gate, mu, log_std = net.apply(params, out["z"], method=Core.speech)
        s = act["speak"].astype(jnp.float32)
        logp = logp + s * jax.nn.log_sigmoid(gate) + (1 - s) * jax.nn.log_sigmoid(-gate)
        logp = logp + s * gaussian_logp(act["frames"], mu, log_std)
        pg = jax.nn.sigmoid(gate)
        ent = ent - (pg * jax.nn.log_sigmoid(gate) + (1 - pg) * jax.nn.log_sigmoid(-gate))
    return logp, ent


def sample(net: Core, params, out, t: Tokens, key, speak_on: bool):
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    intent = jax.random.categorical(k1, out["intent_logits"])
    dl, pl = net.apply(params, out["z"], out["vtok"], t.target_mask, intent, method=Core.args)
    d = jax.random.categorical(k2, dl)
    ti = jax.random.categorical(k3, pl)
    act = dict(intent=intent.astype(jnp.int32), dir=d.astype(jnp.int32), target_idx=ti.astype(jnp.int32))
    if speak_on:
        gate, mu, log_std = net.apply(params, out["z"], method=Core.speech)
        speak = jax.random.bernoulli(k4, jax.nn.sigmoid(gate))
        frames = mu + jnp.exp(log_std) * jax.random.normal(k5, mu.shape)
        act["speak"] = speak
        act["frames"] = jnp.where(speak[..., None], frames, 0.0)
    else:
        act["speak"] = jnp.zeros(intent.shape, bool)
        act["frames"] = jnp.zeros(intent.shape + (net.cfg.say_frames * FRAME_DIM,))
    return act


__all__ = ["Core", "NetConfig", "logp_entropy", "sample", "ALLOWED", "NEEDS_TARGET", "N_HEARD", "N_HMETA"]
