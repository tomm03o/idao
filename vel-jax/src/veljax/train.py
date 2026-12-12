"""Addestramento del nucleo (IPPO per lignaggio) con mondo e canale sotto lo stesso jit.

Un aggiornamento = un rollout di `decisions` decisioni (ogni `decide_every` tick)
su `worlds` mondi in parallelo, poi PPO ricorrente. Tutto (percezione, rete,
campionamento, canale, mondo, GAE, ottimizzazione) è una sola funzione JAX.

Parametri per lignaggio: una rete per ciascuno dei lignaggi fondatori,
condivisa da tutti i mondi (popolazioni ripetute della stessa specie). Ogni
agente usa la rete del proprio lignaggio; i figli ereditano il lignaggio.

Ricompensa per decisione (come il nucleo v2 di velmind):
  Σ_tick (piacere − 0.1·dolore)                         (VelWorld.reward_acc)
  + 10 per concepimento, + 10 per figlio partorito,      (core/drives.py)
  + 5 · energia data a larve
  + kin_weight · media della stessa quantità dei consanguinei vivi nel mondo
  morte = stato assorbente di valore −death_pain/(1−γ); ai consanguinei vivi
  kin_weight · valore_morte / n_consanguinei.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import time
from dataclasses import asdict, dataclass, field as dc_field, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from vel.config import WorldConfig

from . import statics as S
from .climate import sky
from .info import world_overrides
from .field import ChannelConfig, FieldState, emit_receive
from .net import NEEDS_TARGET, Core, NetConfig, logp_entropy, sample
from .obs import Tokens, encode
from .percept import perceive
from .world import EGG, Actions, express, make_step, stages


@dataclass(frozen=True)
class TrainConfig:
    name: str = "field_asym"
    control: str = "none"          # none | silent | scrambled | random_speaker
    world: str = "asym"            # asym | sym | base (vedi info.world_overrides)
    kin_weight: float = 0.5
    worlds: int = 32
    cap: int = 128
    lineages: int = 3
    decide_every: int = 4
    decisions: int = 16            # decisioni per rollout (16 x 4 tick = 1 giorno)
    episode_days: int = 120
    pool: int = 64                 # mappe distinte da cui pescare a ogni episodio
    updates: int = 1000
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    pred_coef: float = 0.5
    lr: float = 3e-4
    epochs: int = 2
    minibatches: int = 4
    max_grad_norm: float = 0.5
    # capacità per lignaggio nell'aggiornamento PPO, come frazione delle sequenze-slot B·N:
    # si allenano solo le sequenze con passi validi di quel lignaggio (gli slot vuoti e gli
    # altri lignaggi non costano). Se un lignaggio supera la capacità, `ppo.coverage` < 1.
    lineage_capacity: float = 0.3
    death_pain: float = 1.0
    reward_clip: float = 10.0
    conceive_bonus: float = 10.0
    birth_bonus: float = 10.0
    care_per_energy: float = 5.0
    seed: int = 0
    world_overrides: tuple = ()    # ((chiave puntata, valore), ...) su WorldConfig, es. per i test
    net: NetConfig = dc_field(default_factory=NetConfig)

    @property
    def death_value(self) -> float:
        return -self.death_pain / (1.0 - self.gamma)

    @property
    def speak(self) -> bool:
        return self.control != "silent"

    def world_cfg(self) -> WorldConfig:
        return WorldConfig().replace(**{"species.max_population": self.cap, **world_overrides(self.world),
                                        **dict(self.world_overrides)})


ARMS = {
    "field_asym": dict(control="none", world="asym"),
    "silent_asym": dict(control="silent", world="asym"),
    "scrambled_asym": dict(control="scrambled", world="asym"),
    "field_sym": dict(control="none", world="sym"),
    "field_asym_nokin": dict(control="none", world="asym", kin_weight=0.0),
}


@struct.dataclass
class Env:
    st: object          # Statics (B, ...)
    s: object           # State (B, ...)
    fs: FieldState      # (B, ...)
    hid: jax.Array      # (B, N, H)
    prev_aid: jax.Array  # (B, N) chi occupava lo slot alla decisione precedente
    keys: jax.Array     # (B, 2)
    tick: jax.Array     # scalare condiviso


@struct.dataclass
class RunStats:
    ret_mean: jax.Array  # (L,)
    ret_var: jax.Array
    ret_count: jax.Array
    disc_ret: jax.Array  # (B, N) ritorno scontato in corso (per la scala delle ricompense)


def _pick(x_l, lin):
    """x_l: (L, B, N, ...) → (B, N, ...) secondo il lignaggio di ciascun agente."""
    idx = lin[None, ..., *([None] * (x_l.ndim - 3))]
    return jnp.take_along_axis(x_l, idx, axis=0)[0]


def _segment_mean_others(val, mask, lin, L):
    """Media di val sugli altri agenti (mask) dello stesso lignaggio nello stesso mondo."""
    oh = jax.nn.one_hot(lin, L) * mask[..., None]                    # (B, N, L)
    tot = jnp.einsum("bnl,bn->bl", oh, val)
    cnt = oh.sum(1)
    own_tot = jnp.take_along_axis(tot, lin, 1)
    own_cnt = jnp.take_along_axis(cnt, lin, 1)
    return jnp.where(mask & (own_cnt > 1), (own_tot - val * mask) / jnp.maximum(own_cnt - 1, 1), 0.0), cnt


class Trainer:
    def __init__(self, tc: TrainConfig):
        self.tc = tc
        self.cfg = tc.world_cfg()
        self.cc = ChannelConfig(control=tc.control, frames=tc.net.say_frames)
        self.net = Core(replace(tc.net, speak=tc.speak, listen=tc.speak))
        self.step = make_step(self.cfg)
        self.N = self.cfg.species.max_population
        self.opt = optax.chain(optax.clip_by_global_norm(tc.max_grad_norm), optax.adam(tc.lr, eps=1e-5))

    # ------------------------------------------------------------ setup
    def build_pool(self, seeds) -> tuple:
        horizon = self.tc.episode_days + 2
        return S.build_batch(self.cfg, seeds, horizon)

    def init_params(self, key):
        N = self.N
        tok = self._dummy_tokens(N)
        hid = jnp.zeros((N, self.tc.net.d_hidden))
        keys = jax.random.split(key, self.tc.lineages)
        params = jax.vmap(lambda k: self.net.init(k, tok, hid, method=Core.init_all))(keys)
        return params, jax.vmap(self.opt.init)(params)

    def _dummy_tokens(self, N):
        from .obs import A_DIM, C_DIM, G_DIM, V_DIM
        from .field import FRAME_DIM, N_HEARD, N_HMETA
        T = self.tc.net.say_frames
        z = jnp.zeros
        return Tokens(g=z((N, G_DIM)), c=z((N, 10, C_DIM)), c_mask=z((N, 10), bool), v=z((N, 10, V_DIM)),
                      v_mask=z((N, 10), bool), target_mask=z((N, 10), bool), a=z((N, 2, A_DIM)),
                      a_mask=z((N, 2), bool), h_frames=z((N, N_HEARD, T, FRAME_DIM)), h_meta=z((N, N_HEARD, N_HMETA)),
                      h_mask=z((N, N_HEARD), bool))

    def reset_env(self, pool, idx, key, tick0=0) -> Env:
        st, s = jax.tree.map(lambda a: a[idx], pool)
        B = len(idx)
        fs = jax.vmap(lambda _: FieldState.init(self.cc, self.N))(jnp.arange(B))
        return Env(st=st, s=s, fs=fs, hid=jnp.zeros((B, self.N, self.tc.net.d_hidden)),
                   prev_aid=jnp.full((B, self.N), -1, jnp.int32), keys=jax.random.split(key, B),
                   tick=jnp.int32(tick0))

    # ------------------------------------------------------------ policy
    def _observe(self, env: Env):
        cfg = self.cfg

        def one(st, s, fs):
            p = perceive(cfg, st, s)
            stage = stages(cfg, s.vel)
            sk = sky(cfg, st, env.tick)
            return p, encode(p, fs, sk, s.vel, stage), stage
        return jax.vmap(one)(env.st, env.s, env.fs)

    def _policy(self, params, tok, hid, lin, key, drop_heard=False):
        """Forward di tutte le reti di lignaggio e scelta per agente."""
        net, speak = self.net, self.tc.speak

        def per_l(pl):
            out, h2 = net.apply(pl, tok, hid, drop_heard)
            act = sample(net, pl, out, tok, key, speak)
            act["logp"] = logp_entropy(net, pl, out, tok, act, speak)[0]   # log π_old per PPO
            return out["value"], h2, act
        v_l, h_l, a_l = jax.vmap(per_l)(params)
        lin_c = jnp.clip(lin, 0, self.tc.lineages - 1)
        return _pick(v_l, lin_c), _pick(h_l, lin_c), jax.tree.map(lambda x: _pick(x, lin_c), a_l)

    # ------------------------------------------------------------ rollout
    def rollout(self, params, env: Env, rs: RunStats, key, drop_heard=False, learn=True):
        tc, cfg, cc, N = self.tc, self.cfg, self.cc, self.N
        L = tc.lineages
        de = tc.decide_every

        def decision(carry, k):
            env, rs = carry
            p, tok, stage = self._observe(env)
            v = env.s.vel
            valid = v.alive & (stage != EGG)
            reset = valid & (v.aid != env.prev_aid)
            hid0 = jnp.where(reset[..., None], 0.0, env.hid)
            lin = v.lineage
            value, hid1, act = self._policy(params, tok, hid0, lin, k, drop_heard)
            hid1 = jnp.where(valid[..., None], hid1, 0.0)
            tslot = jnp.take_along_axis(p.vel_slot, jnp.maximum(act["target_idx"], 0)[..., None], -1)[..., 0]
            tslot = jnp.where(jnp.asarray(NEEDS_TARGET)[act["intent"]], tslot, -1)
            speak = act["speak"] & valid
            r_acc = jnp.zeros(valid.shape)
            drive = jnp.zeros(valid.shape)
            died = jnp.zeros(valid.shape, bool)
            cache_food = jnp.zeros(valid.shape)
            hunt_ok = jnp.zeros(valid.shape)
            s, fs, keys, tick = env.s, env.fs, env.keys, env.tick
            for j in range(de):
                first = j == 0

                def tick_one(st, s, fs, key, sp, frames, decide_mask, intent, dirv, tgt):
                    kf, kw, key = jax.random.split(key, 3)
                    ph = express(s.vel.genome)
                    fs, cost = emit_receive(cc, cfg.field, fs, st, s.vel.alive, s.vel.y, s.vel.x, s.vel.heading,
                                            ph["band_sensitivity"], ph["field_power"], sp, frames, decide_mask,
                                            kf, tick)
                    a = Actions(decide=decide_mask, intent=intent, dir=dirv, target=tgt, think_cost=cost)
                    out = self.step(st, s, a, kw, tick)
                    return out.state, fs, key, out.agents
                dm = valid if first else jnp.zeros_like(valid)
                sp = speak if first else jnp.zeros_like(speak)
                s, fs, keys, ag = jax.vmap(tick_one)(env.st, s, fs, keys, sp, act["frames"], dm, act["intent"],
                                                      act["dir"], tslot)
                tick = tick + 1
                alive_rec = valid & ~died
                r_acc = r_acc + jnp.where(alive_rec, ag.reward, 0.0)
                drive = drive + jnp.where(alive_rec, tc.conceive_bonus * ag.conceived + tc.birth_bonus * ag.gave_birth
                                          + tc.care_per_energy * ag.care_to_larva, 0.0)
                cache_food = cache_food + jnp.where(alive_rec, ag.ate_cache, 0.0)
                hunt_ok = hunt_ok + jnp.where(alive_rec, ag.hunt_success, 0.0)
                died = died | (valid & ag.died)
            own = r_acc + drive
            kin_mean, _ = _segment_mean_others(own, valid & ~died, jnp.clip(lin, 0, L - 1), L)
            # morti dei consanguinei: valore della morte diviso tra i vivi dello stesso lignaggio
            dead_by_l = jnp.einsum("bnl,bn->bl", jax.nn.one_hot(jnp.clip(lin, 0, L - 1), L), died.astype(jnp.float32))
            _, alive_cnt = _segment_mean_others(own, valid & ~died, jnp.clip(lin, 0, L - 1), L)
            kin_death = tc.death_value * jnp.take_along_axis(dead_by_l, jnp.clip(lin, 0, L - 1), 1) / \
                jnp.maximum(jnp.take_along_axis(alive_cnt, jnp.clip(lin, 0, L - 1), 1), 1.0)
            reward = own + tc.kin_weight * (kin_mean + jnp.where(valid & ~died, kin_death, 0.0))
            reward = jnp.where(valid, reward, 0.0)
            env = env.replace(s=s, fs=fs, keys=keys, tick=tick, hid=hid1, prev_aid=jnp.where(valid, v.aid, -1))
            logp = act.pop("logp")
            rec = dict(tok=tok, valid=valid, reset=reset, lin=lin, act=act, logp=logp, value=value, reward=reward,
                       done=died,
                       speak=speak, cache=cache_food, hunt=hunt_ok, aid=v.aid)
            return (env, rs), rec

        h_start = env.hid
        prev_start = env.prev_aid
        (env, rs), traj = jax.lax.scan(decision, (env, rs), jax.random.split(key, tc.decisions))
        # valore di bootstrap alla fine del rollout
        p, tok, stage = self._observe(env)
        v = env.s.vel
        valid = v.alive & (stage != EGG)
        reset = valid & (v.aid != env.prev_aid)
        hid0 = jnp.where(reset[..., None], 0.0, env.hid)
        last_value, _, _ = self._policy(params, tok, hid0, v.lineage, key, drop_heard)
        last_cont = valid & ~reset
        return env, rs, traj, dict(h_start=h_start, prev_start=prev_start, last_value=last_value,
                                   last_cont=last_cont)

    # ------------------------------------------------------------ PPO
    def gae(self, traj, boot, rs: RunStats):
        tc = self.tc
        valid, done = traj["valid"], traj["done"]
        same_next = jnp.concatenate([(traj["aid"][1:] == traj["aid"][:-1]) & traj["valid"][1:], boot["last_cont"][None]], 0)
        v_next = jnp.concatenate([traj["value"][1:], boot["last_value"][None]], 0)
        # scala delle ricompense: deviazione standard del ritorno scontato per lignaggio
        L = tc.lineages
        lin = jnp.clip(traj["lin"], 0, L - 1)
        scale = jnp.sqrt(rs.ret_var)[lin] + 1e-8
        r = jnp.clip(traj["reward"] / scale, -tc.reward_clip, tc.reward_clip)
        dv = tc.death_value / scale

        xs = (r, traj["value"], v_next, done, same_next, valid, dv)

        def back2(carry, x):
            r_t, v_t, vn, d_t, cont, val, dvx = x
            boot_v = jnp.where(d_t, dvx, jnp.where(cont, vn, v_t))
            delta = r_t + tc.gamma * boot_v - v_t
            a = delta + tc.gamma * tc.lam * jnp.where(cont & ~d_t, carry, 0.0)
            a = jnp.where(val, a, 0.0)
            return a, a
        _, adv = jax.lax.scan(back2, jnp.zeros_like(r[0]), xs, reverse=True)
        ret = adv + traj["value"]
        return adv, ret

    def update_stats(self, rs: RunStats, traj) -> RunStats:
        tc, L = self.tc, self.tc.lineages

        def body(d, x):
            rew, val, lin, done = x
            d = jnp.where(val, d * tc.gamma + rew, d)
            d_obs = d
            d = jnp.where(done, 0.0, d)
            return d, (d_obs, val, lin)
        disc, (dobs, val, lin) = jax.lax.scan(body, rs.disc_ret, (traj["reward"], traj["valid"], traj["lin"],
                                                                   traj["done"]))
        oh = jax.nn.one_hot(jnp.clip(lin, 0, L - 1), L) * val[..., None]
        cnt = oh.sum((0, 1, 2))
        mean = jnp.einsum("tbnl,tbn->l", oh, dobs) / jnp.maximum(cnt, 1.0)
        var = jnp.einsum("tbnl,tbn->l", oh, (dobs - mean[jnp.clip(lin, 0, L - 1)]) ** 2) / jnp.maximum(cnt, 1.0)
        tot = rs.ret_count + cnt
        delta = mean - rs.ret_mean
        new_mean = rs.ret_mean + delta * cnt / jnp.maximum(tot, 1.0)
        m2 = rs.ret_var * rs.ret_count + var * cnt + delta ** 2 * rs.ret_count * cnt / jnp.maximum(tot, 1.0)
        new_var = jnp.where(cnt > 0, m2 / jnp.maximum(tot, 1.0), rs.ret_var)
        return RunStats(ret_mean=jnp.where(cnt > 0, new_mean, rs.ret_mean), ret_var=jnp.maximum(new_var, 1e-6),
                        ret_count=tot, disc_ret=disc)

    def loss(self, params_l, l, traj, h0, adv, ret, mb_mask):
        """Perdita PPO per il lignaggio l su sequenze (T, M, ...) con stato iniziale h0 (M, H)."""
        tc, net = self.tc, self.net
        tok = traj["tok"]

        def stepf(h, x):
            t, rst = x
            h = jnp.where(rst[..., None], 0.0, h)
            out, h2 = net.apply(params_l, t, h)
            return h2, out
        _, out = jax.lax.scan(stepf, h0, (tok, traj["reset"]))
        logp, ent = logp_entropy(net, params_l, out, tok, traj["act"], tc.speak)
        w = (traj["valid"] & (traj["lin"] == l) & mb_mask[None]).astype(jnp.float32)
        cnt = jnp.maximum(w.sum(), 1.0)
        a_mean = (adv * w).sum() / cnt
        a_std = jnp.sqrt((((adv - a_mean) ** 2) * w).sum() / cnt) + 1e-8
        an = (adv - a_mean) / a_std
        ratio = jnp.exp(logp - traj["logp_old"])
        pg = -jnp.minimum(ratio * an, jnp.clip(ratio, 1 - tc.clip, 1 + tc.clip) * an)
        v = out["value"]
        v_cl = traj["value"] + jnp.clip(v - traj["value"], -tc.clip, tc.clip)
        vl = jnp.maximum((v - ret) ** 2, (v_cl - ret) ** 2)
        # predizione di sé: interocezione + dolore/piacere al passo dopo dello stesso agente
        pred = net.apply(params_l, out["z"], traj["act"]["intent"], method=Core.predict_self)
        g = tok.g
        target = jnp.concatenate([g[1:, ..., :9], g[-1:, ..., :9]], 0)
        same = jnp.concatenate([(traj["aid"][1:] == traj["aid"][:-1]) & traj["valid"][1:],
                                jnp.zeros_like(traj["valid"][:1])], 0)
        wp = w * same
        pl = (((pred - target) ** 2).mean(-1) * wp).sum() / jnp.maximum(wp.sum(), 1.0)
        tot = ((pg + tc.vf_coef * 0.5 * vl - tc.ent_coef * ent) * w).sum() / cnt + tc.pred_coef * pl
        kl = (((ratio - 1) - (logp - traj["logp_old"])) * w).sum() / cnt
        return tot, dict(pg=(pg * w).sum() / cnt, vl=(vl * w).sum() / cnt, ent=(ent * w).sum() / cnt, kl=kl,
                         pred=pl, clipfrac=(((jnp.abs(ratio - 1) > tc.clip) * w).sum() / cnt))

    def lineage_capacity(self, M: int) -> int:
        mb = self.tc.minibatches
        c = int(np.ceil(self.tc.lineage_capacity * M))
        return int(min(-(-c // mb) * mb, -(-M // mb) * mb))

    def ppo_update(self, params, opt_state, traj, boot, rs, key):
        """PPO per lignaggio su sequenze impacchettate: per ciascun lignaggio l si scelgono le
        (al più C) sequenze-slot con più passi validi di l; ogni rete calcola solo quelle.
        log π_old viene dal rollout (stessi parametri, stessi ingressi)."""
        tc, L = self.tc, self.tc.lineages
        adv, ret = self.gae(traj, boot, rs)
        T, B, N = traj["valid"].shape
        flat = lambda x: x.reshape((T, B * N) + x.shape[3:])  # noqa: E731
        tr = jax.tree.map(flat, dict(tok=traj["tok"], act=traj["act"], valid=traj["valid"], reset=traj["reset"],
                                     lin=traj["lin"], value=traj["value"], aid=traj["aid"],
                                     logp_old=jax.lax.stop_gradient(traj["logp"])))
        adv, ret = flat(adv), flat(ret)
        h0 = boot["h_start"].reshape(B * N, -1)
        M = B * N
        C = self.lineage_capacity(M)
        own = tr["valid"][None] & (tr["lin"][None] == jnp.arange(L)[:, None, None])     # (L, T, M)
        score = own.sum(1)                                                               # (L, M)
        # sottocampione casuale uniforme tra le sequenze con passi di l (se eccedono C):
        # nessuna preferenza per chi vive più a lungo, le morti restano rappresentate
        key, kp = jax.random.split(key)
        pri = jnp.where(score > 0, 1.0 + jax.random.uniform(kp, score.shape), 0.0)
        _, sel = jax.lax.top_k(pri, C)                                                   # (L, C)
        top = jnp.take_along_axis(score, sel, 1)
        keep = top > 0
        coverage = top.sum() / jnp.maximum(tr["valid"].sum(), 1)
        nmb = tc.minibatches

        def epoch(carry, k):
            params, opt_state = carry
            perm = jax.vmap(lambda kk: jax.random.permutation(kk, C))(jax.random.split(k, L))   # (L, C)
            idx = jnp.take_along_axis(sel, perm, 1).reshape(L, nmb, C // nmb).transpose(1, 0, 2)
            km = jnp.take_along_axis(keep, perm, 1).reshape(L, nmb, C // nmb).transpose(1, 0, 2)

            def mb(carry, x):
                params, opt_state = carry
                ix_l, k_l = x                                                            # (L, C/nmb)

                def lossL(pl, l, ix, kk):
                    sub = jax.tree.map(lambda a: a[:, ix], tr)
                    return self.loss(pl, l, sub, h0[ix], adv[:, ix], ret[:, ix], kk)
                (lv, info), grads = jax.vmap(jax.value_and_grad(lossL, has_aux=True))(
                    params, jnp.arange(L), ix_l, k_l)
                upd, opt_state = jax.vmap(self.opt.update)(grads, opt_state, params)
                params = optax.apply_updates(params, upd)
                return (params, opt_state), info
            (params, opt_state), info = jax.lax.scan(mb, (params, opt_state), (idx, km))
            return (params, opt_state), info
        (params, opt_state), info = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, tc.epochs))
        info = jax.tree.map(lambda x: x[-1].mean(0), info)  # ultima epoca, media sui minibatch → (L,)
        info["coverage"] = coverage
        return params, opt_state, info

    # ------------------------------------------------------------ un aggiornamento
    def make_update(self):
        return jax.jit(self.update_fn(), donate_argnums=(0, 1, 2))

    def update_fn(self):
        def upd(params, opt_state, env, rs, key):
            k1, k2 = jax.random.split(key)
            env, rs_, traj, boot = self.rollout(params, env, rs, k1)
            traj = dict(traj)
            rs = self.update_stats(rs, traj)
            params, opt_state, info = self.ppo_update(params, opt_state, traj, boot, rs, k2)
            m = self.metrics(traj, env)
            return params, opt_state, env, rs, {**{f"ppo.{k}": v for k, v in info.items()}, **m}
        return upd

    def metrics(self, traj, env):
        val = traj["valid"].astype(jnp.float32)
        s = env.s
        return {
            "agent_decisions": val.sum(),
            "alive": s.vel.alive.sum(-1).astype(jnp.float32).mean(),
            "deaths": traj["done"].sum(),
            "speak_rate": (traj["speak"] * val).sum() / jnp.maximum(val.sum(), 1.0),
            "cache_food": traj["cache"].sum(),
            "hunts_ok": traj["hunt"].sum(),
            "reward": (traj["reward"] * val).sum() / jnp.maximum(val.sum(), 1.0),
            "births_total": s.n_births.sum(),
            "deaths_total": s.n_deaths.sum(),
            "deaths_by_cause": s.deaths_by_cause.sum(0),
        }


def train(tc: TrainConfig, out_dir: str, seeds_pool=None, log_every: int = 10, require: str | None = None,
          deadline_s: float | None = None) -> dict:
    from .bench import require_device
    desc = require_device(require)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**asdict(tc), "device": desc}, indent=1, default=str))
    tr = Trainer(tc)
    rng = np.random.default_rng(tc.seed)
    seeds_pool = list(seeds_pool or range(1000, 1000 + tc.pool))
    t0 = time.time()
    pool = tr.build_pool(seeds_pool)
    key = jax.random.PRNGKey(tc.seed)
    key, kp = jax.random.split(key)
    params, opt_state = tr.init_params(kp)
    ckpt = out / "ckpt.pkl"
    start = 0
    if ckpt.exists():
        with open(ckpt, "rb") as f:
            d = pickle.load(f)
        params, opt_state, start = d["params"], d["opt_state"], d["update"]
    L = tc.lineages
    rs = RunStats(ret_mean=jnp.zeros(L), ret_var=jnp.ones(L), ret_count=jnp.full(L, 1e-4),
                  disc_ret=jnp.zeros((tc.worlds, tr.N)))
    upd = tr.make_update()
    days_per_update = tc.decisions * tc.decide_every / tr.cfg.time.ticks_per_day
    ups_per_episode = max(1, int(round(tc.episode_days / days_per_update)))
    log = open(out / "train.jsonl", "a")
    env = None
    total_dec = 0.0
    u_done = start
    for u in range(start, tc.updates):
        if env is None or u % ups_per_episode == 0:
            key, ke = jax.random.split(key)
            idx = rng.choice(len(seeds_pool), tc.worlds, replace=len(seeds_pool) < tc.worlds)
            env = tr.reset_env(pool, jnp.asarray(idx), ke)
            rs = rs.replace(disc_ret=jnp.zeros((tc.worlds, tr.N)))
        key, ku = jax.random.split(key)
        params, opt_state, env, rs, m = upd(params, opt_state, env, rs, ku)
        if (u + 1) % log_every == 0 or u == start:
            m = jax.tree.map(lambda x: np.asarray(x).tolist(), m)
            total_dec += m["agent_decisions"] * (log_every if u != start else 1)
            el = time.time() - t0
            rec = dict(update=u + 1, t=round(el, 1), decisions_per_s=round(total_dec / max(el, 1e-9), 1), **m)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            with open(ckpt, "wb") as f:
                pickle.dump(dict(params=jax.device_get(params), opt_state=jax.device_get(opt_state), update=u + 1), f)
        u_done = u + 1
        if deadline_s and time.time() - t0 > deadline_s:
            break
    with open(ckpt, "wb") as f:
        pickle.dump(dict(params=jax.device_get(params), opt_state=jax.device_get(opt_state), update=u_done), f)
    log.close()
    return dict(updates=u_done, seconds=time.time() - t0)


def train_multi(tc: TrainConfig, out_dir: str, runs: int, seeds_pool=None, log_every: int = 10,
                require: str | None = None, deadline_s: float | None = None) -> dict:
    """`runs` addestramenti indipendenti (semi diversi) in parallelo: pmap sui dispositivi
    (es. gli 8 chip di una TPU v5e-8) e vmap dentro ciascun dispositivo se runs > dispositivi.
    Ogni run ha le sue reti, i suoi mondi e il suo generatore: sono le repliche dell'esperimento."""
    from .bench import require_device
    desc = require_device(require)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    devs = jax.local_devices()
    D = min(len(devs), runs)
    if runs % D:
        raise ValueError(f"runs ({runs}) deve essere multiplo dei dispositivi usati ({D})")
    P = runs // D
    (out / "config.json").write_text(json.dumps({**asdict(tc), "device": desc, "runs": runs, "devices": D},
                                                indent=1, default=str))
    tr = Trainer(tc)
    t0 = time.time()
    seeds_pool = list(seeds_pool or range(1000, 1000 + tc.pool))
    pool = tr.build_pool(seeds_pool)
    L = tc.lineages
    keys = jax.random.split(jax.random.PRNGKey(tc.seed), runs)
    params, opt_state = jax.vmap(tr.init_params)(keys)
    shape = lambda x: x.reshape((D, P) + x.shape[1:])  # noqa: E731
    params, opt_state = jax.tree.map(shape, (params, opt_state))
    ckpt = out / "ckpt.pkl"
    start = 0
    if ckpt.exists():
        with open(ckpt, "rb") as f:
            d = pickle.load(f)
        params, opt_state, start = d["params"], d["opt_state"], d["update"]
    rs = RunStats(ret_mean=jnp.zeros((D, P, L)), ret_var=jnp.ones((D, P, L)), ret_count=jnp.full((D, P, L), 1e-4),
                  disc_ret=jnp.zeros((D, P, tc.worlds, tr.N)))
    # il tick resta uno scalare per dispositivo (non vmappato): i rami giornalieri/lenti restano `cond`
    ea = Env(st=0, s=0, fs=0, hid=0, prev_aid=0, keys=0, tick=None)
    upd = jax.pmap(jax.vmap(tr.update_fn(), in_axes=(0, 0, ea, 0, 0), out_axes=(0, 0, ea, 0, 0)), devices=devs[:D])
    rng = np.random.default_rng(tc.seed)
    days_per_update = tc.decisions * tc.decide_every / tr.cfg.time.ticks_per_day
    ups_per_episode = max(1, int(round(tc.episode_days / days_per_update)))
    log = open(out / "train.jsonl", "a")
    env, total_dec, u = None, 0.0, start
    t_last = t0
    key = jax.random.PRNGKey(tc.seed + 7)
    u_done = start
    for u in range(start, tc.updates):
        if env is None or u % ups_per_episode == 0:
            envs = []
            for r in range(runs):
                key, ke = jax.random.split(key)
                idx = rng.choice(len(seeds_pool), tc.worlds, replace=len(seeds_pool) < tc.worlds)
                envs.append(tr.reset_env(pool, jnp.asarray(idx), ke))
            env = jax.tree.map(lambda *xs: shape(jnp.stack(xs)), *[e.replace(tick=None) for e in envs])
            env = env.replace(tick=jnp.zeros((D,), jnp.int32))
            rs = rs.replace(disc_ret=jnp.zeros_like(rs.disc_ret))
        key, ku = jax.random.split(key)
        params, opt_state, env, rs, m = upd(params, opt_state, env, rs, shape(jax.random.split(ku, runs)))
        if (u + 1) % log_every == 0 or u == start:
            m = jax.tree.map(lambda x: np.asarray(x).reshape((runs,) + np.asarray(x).shape[2:]).tolist(), m)
            dec_now = float(np.sum(m["agent_decisions"])) * (log_every if u != start else 1)
            total_dec += dec_now
            now = time.time()
            el = now - t0
            # decisions_per_s: dall'inizio (compilazione inclusa); window_dps: solo dall'ultimo log
            wdps = dec_now / max(now - t_last, 1e-9) if u != start else 0.0
            t_last = now
            log.write(json.dumps(dict(update=u + 1, t=round(el, 1), decisions_per_s=round(total_dec / el, 1),
                                      window_dps=round(wdps, 1), **m)) + "\n")
            log.flush()
            with open(ckpt, "wb") as f:
                pickle.dump(dict(params=jax.device_get(params), opt_state=jax.device_get(opt_state), update=u + 1), f)
        u_done = u + 1
        if deadline_s and time.time() - t0 > deadline_s:
            break
    with open(ckpt, "wb") as f:
        pickle.dump(dict(params=jax.device_get(params), opt_state=jax.device_get(opt_state), update=u_done), f)
    log.close()
    return dict(updates=u_done, seconds=round(time.time() - t0, 1), runs=runs, devices=D)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="field_asym", choices=sorted(ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--cap", type=int, default=128)
    ap.add_argument("--pool", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--require", choices=["gpu", "tpu", "cpu"], default=None)
    ap.add_argument("--deadline-h", type=float, default=None)
    ap.add_argument("--runs", type=int, default=1, help="addestramenti indipendenti in parallelo (pmap+vmap)")
    a = ap.parse_args(argv)
    tc = TrainConfig(name=a.arm, updates=a.updates, worlds=a.worlds, cap=a.cap, pool=a.pool, seed=a.seed, **ARMS[a.arm])
    dl = a.deadline_h * 3600 if a.deadline_h else None
    if a.runs > 1:
        res = train_multi(tc, a.out, a.runs, log_every=a.log_every, require=a.require, deadline_s=dl)
    else:
        res = train(tc, a.out, log_every=a.log_every, require=a.require, deadline_s=dl)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
