"""Red agent: PPO over the simulator, with a prioritized-level-replay curriculum.

A level is (objective, channel). The curriculum keeps a learning-potential
score per level (mean positive GAE of its last visits, as in Prioritized Level
Replay, Jiang et al. 2021) and samples resets from a rank-based distribution
mixed with staleness, so the attacker spends its experience where it is still
learning instead of on levels it always wins or never wins.

Everything (rollout of N environments x T steps, GAE, PPO epochs) is one jitted
function per iteration; throughput is reported by ``train`` in env-steps/s.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..real.scenarios import CHANNELS
from ..sim.env import GOALS, N_ACT, N_PRIM, SimState, Simulator

N_LEVELS = len(GOALS) * len(CHANNELS)


class Policy(nn.Module):
    hidden: int = 256

    @nn.compact
    def __call__(self, obs):
        h = nn.tanh(nn.Dense(self.hidden)(obs))
        h = nn.tanh(nn.Dense(self.hidden)(h))
        logits = nn.Dense(N_ACT, kernel_init=nn.initializers.orthogonal(0.01))(h)
        v = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(nn.tanh(nn.Dense(self.hidden)(obs)))
        return logits, v[:, 0]


@dataclass(frozen=True)
class PPOConfig:
    n_envs: int = 1024
    n_steps: int = 32
    epochs: int = 4
    minibatches: int = 8
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    # rank temperature. 0.3 (h ~ rank^-3.3) is fine with thousands of levels, but with 15 levels it put
    # 65% of the episodes on one level (persist/ssh) and the exported chains collapsed on it.
    plr_beta: float = 1.0
    plr_rho: float = 0.2       # staleness mix
    plr_eps: float = 0.1       # uniform floor (keeps every level visited)
    # count-based novelty on (level, primitive): bonus coef / sqrt(1 + n), n = decayed relative frequency
    # (1.0 = uniform use). Keeps the red exploring primitives other than the first quiet one it finds,
    # so blue sees a broad adversarial set. Small next to goal/detection (10).
    nov_coef: float = 0.3
    nov_decay: float = 0.5


class Traj(NamedTuple):
    obs: jnp.ndarray
    mask: jnp.ndarray
    act: jnp.ndarray
    logp: jnp.ndarray
    val: jnp.ndarray
    rew: jnp.ndarray
    done: jnp.ndarray
    level: jnp.ndarray
    detected: jnp.ndarray
    goal: jnp.ndarray
    inst: jnp.ndarray
    score: jnp.ndarray
    new_chunks: jnp.ndarray
    shell: jnp.ndarray
    shell_len: jnp.ndarray


def level_of(goal, channel):
    return goal * len(CHANNELS) + channel


class RedTrainer:
    def __init__(self, sim: Simulator, cfg: PPOConfig = PPOConfig(), seed: int = 0):
        self.sim = sim
        self.cfg = cfg
        self.policy = Policy()
        key = jax.random.PRNGKey(seed)
        self.key, k = jax.random.split(key)
        self.params = self.policy.init(k, jnp.zeros((1, sim.obs_dim)))["params"]
        self.tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr))
        self.opt = self.tx.init(self.params)
        self.plr_score = np.ones(N_LEVELS, np.float32)
        self.plr_seen = np.zeros(N_LEVELS, np.int64)
        self.nov_n = np.zeros((N_LEVELS, N_PRIM), np.float32)
        self.iter = 0
        self.state = None
        self._build()

    # ------------------------------------------------------------------ curriculum
    def level_probs(self) -> np.ndarray:
        c = self.cfg
        ok = np.array([bool(self.sim.channel_ok[l % len(CHANNELS)]) for l in range(N_LEVELS)])
        rank = np.empty(N_LEVELS)
        rank[np.argsort(-self.plr_score)] = np.arange(1, N_LEVELS + 1)
        h = (1.0 / rank) ** (1.0 / c.plr_beta)
        h = h * ok
        h = h / h.sum()
        stale = (self.iter - self.plr_seen).astype(np.float64) * ok
        stale = stale / stale.sum() if stale.sum() > 0 else ok / ok.sum()
        p = (1 - c.plr_rho) * h + c.plr_rho * stale
        p = (1 - c.plr_eps) * p + c.plr_eps * ok / ok.sum()
        return (p / p.sum()).astype(np.float32)

    # ------------------------------------------------------------------ jitted pieces
    def _build(self):
        sim, cfg, pol = self.sim, self.cfg, self.policy
        N, T = cfg.n_envs, cfg.n_steps

        def reset_levels(key, probs):
            k1, k2 = jax.random.split(key)
            lv = jax.random.choice(k1, N_LEVELS, (N,), p=probs)
            return sim.reset(k2, N, goal=lv // len(CHANNELS), channel=lv % len(CHANNELS))

        def rollout(pparams, dparams, st: SimState, key, probs, nov):
            def body(carry, _):
                st, key = carry
                key, ka, kr = jax.random.split(key, 3)
                obs = sim.observe(st)
                mask = sim.action_mask(st)
                logits, v = pol.apply({"params": pparams}, obs)
                logits = jnp.where(mask, logits, -1e9)
                a = jax.random.categorical(ka, logits)
                logp = jax.nn.log_softmax(logits)[jnp.arange(N), a]
                st2, r, info = sim.step(dparams, st, a)
                lvl = level_of(st.goal, st.channel)
                ex = (info.inst >= 0) & (a < N_PRIM)
                r = r + jnp.where(ex, cfg.nov_coef / jnp.sqrt(1.0 + nov[lvl, jnp.minimum(a, N_PRIM - 1)]), 0.0)
                tr = Traj(obs, mask, a, logp, v, r, st2.done, lvl, info.detected, info.goal_reached, info.inst,
                          info.score, info.new_chunks, st2.shell, st2.shell_len)
                fresh = reset_levels(kr, probs)
                st3 = jax.tree_util.tree_map(
                    lambda new, old: jnp.where(st2.done.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)
                    if old.ndim > 0 and old.shape[0] == N else old, fresh, st2)
                st3 = st3._replace(key=st2.key)
                return (st3, key), tr

            (st, key), traj = jax.lax.scan(body, (st, key), None, length=T)
            _, last_v = pol.apply({"params": pparams}, sim.observe(st))
            return st, traj, last_v

        def gae(traj: Traj, last_v):
            def body(carry, x):
                adv, nv = carry
                r, v, d = x
                delta = r + cfg.gamma * nv * (1 - d) - v
                adv = delta + cfg.gamma * cfg.lam * (1 - d) * adv
                return (adv, v), adv
            _, adv = jax.lax.scan(body, (jnp.zeros(N), last_v),
                                  (traj.rew, traj.val, traj.done.astype(jnp.float32)), reverse=True)
            return adv, adv + traj.val

        def loss_fn(p, obs, mask, act, logp_old, adv, ret):
            logits, v = pol.apply({"params": p}, obs)
            logits = jnp.where(mask, logits, -1e9)
            lp_all = jax.nn.log_softmax(logits)
            lp = jnp.take_along_axis(lp_all, act[:, None], 1)[:, 0]
            ratio = jnp.exp(lp - logp_old)
            a = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg = -jnp.minimum(ratio * a, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
            vl = 0.5 * ((v - ret) ** 2).mean()
            probs = jnp.exp(lp_all)
            ent = -(jnp.where(mask, probs * lp_all, 0.0)).sum(axis=1).mean()
            return pg + cfg.vf_coef * vl - cfg.ent_coef * ent, (pg, vl, ent)

        def update(pparams, opt, traj: Traj, adv, ret, key):
            B = N * T
            flat = lambda x: x.reshape((B,) + x.shape[2:])  # noqa: E731
            data = (flat(traj.obs), flat(traj.mask), flat(traj.act), flat(traj.logp), flat(adv), flat(ret))

            def epoch(carry, k):
                p, o = carry
                perm = jax.random.permutation(k, B)
                mb = B // cfg.minibatches

                def mbstep(carry, i):
                    p, o = carry
                    idx = jax.lax.dynamic_slice(perm, (i * mb,), (mb,))
                    batch = [x[idx] for x in data]
                    (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, *batch)
                    upd, o = self.tx.update(g, o, p)
                    return (optax.apply_updates(p, upd), o), (l, *aux)
                (p, o), stats = jax.lax.scan(mbstep, (p, o), jnp.arange(cfg.minibatches))
                return (p, o), stats
            (pparams, opt), stats = jax.lax.scan(epoch, (pparams, opt), jax.random.split(key, cfg.epochs))
            return pparams, opt, jax.tree_util.tree_map(lambda x: x.mean(), stats)

        def iteration(pparams, opt, dparams, st, key, probs, nov):
            k1, k2 = jax.random.split(key)
            st, traj, last_v = rollout(pparams, dparams, st, k1, probs, nov)
            adv, ret = gae(traj, last_v)
            pparams, opt, stats = update(pparams, opt, traj, adv, ret, k2)
            return pparams, opt, st, traj, adv, stats

        self._reset = jax.jit(reset_levels)
        self._iteration = jax.jit(iteration)
        self._rollout = jax.jit(rollout)

    def rebuild(self):
        """Call after the detector changed (new chunk score cache / tau)."""
        self._build()

    # ------------------------------------------------------------------ public
    def train_iter(self, dparams) -> dict:
        probs = jnp.asarray(self.level_probs())
        if self.state is None:
            self.key, k = jax.random.split(self.key)
            self.state = self._reset(k, probs)
        self.key, k = jax.random.split(self.key)
        t0 = time.perf_counter()
        self.params, self.opt, self.state, traj, adv, stats = self._iteration(self.params, self.opt, dparams,
                                                                              self.state, k, probs,
                                                                              jnp.asarray(self.nov_n))
        jax.block_until_ready(self.params)
        dt = time.perf_counter() - t0
        self.iter += 1
        self._update_novelty(traj)
        lv = np.asarray(traj.level).ravel()
        pa = np.maximum(np.asarray(adv), 0).ravel()
        for l in np.unique(lv):
            self.plr_score[l] = float(pa[lv == l].mean())
            self.plr_seen[l] = self.iter
        return self._metrics(traj, stats, dt)

    def _update_novelty(self, traj: Traj):
        act, inst, lv = np.asarray(traj.act).ravel(), np.asarray(traj.inst).ravel(), np.asarray(traj.level).ravel()
        m = (inst >= 0) & (act < N_PRIM)
        cnt = np.zeros_like(self.nov_n)
        np.add.at(cnt, (lv[m], act[m]), 1.0)
        tot = cnt.sum()
        if tot > 0:
            cnt *= cnt.size / tot      # relative frequency; 1.0 everywhere = uniform
        self.nov_n = (self.cfg.nov_decay * self.nov_n + (1 - self.cfg.nov_decay) * cnt).astype(np.float32)

    def _metrics(self, traj: Traj, stats, dt: float) -> dict:
        done = np.asarray(traj.done)
        det = np.asarray(traj.detected)
        goal = np.asarray(traj.goal)
        n_ep = max(1, int(done.sum()))
        steps = done.size
        return {"iter": self.iter, "env_steps": steps, "sec": round(dt, 3), "steps_per_s": round(steps / dt, 1),
                "episodes": int(done.sum()), "win_rate": round(float(goal.sum()) / n_ep, 4),
                "detect_rate": round(float(det.sum()) / n_ep, 4),
                # episodes in which the attacker executed nothing at all (abstention)
                "attempts_per_ep": round(float((np.asarray(traj.inst) >= 0).sum()) / n_ep, 3),
                "mean_reward": round(float(np.asarray(traj.rew).mean()), 4),
                "loss": round(float(stats[0]), 4), "entropy": round(float(stats[3]), 4),
                "level_probs": [round(float(x), 3) for x in self.level_probs()]}

    def collect(self, dparams, n_iters: int = 1) -> list[Traj]:
        """Rollouts with the current policy (no update), for the blue side."""
        out = []
        probs = jnp.asarray(self.level_probs())
        st = self.state
        if st is None:
            self.key, k = jax.random.split(self.key)
            st = self._reset(k, probs)
        for _ in range(n_iters):
            self.key, k = jax.random.split(self.key)
            st, traj, _ = self._rollout(self.params, dparams, st, k, probs, jnp.asarray(self.nov_n))
            out.append(traj)
        self.state = st
        return out
