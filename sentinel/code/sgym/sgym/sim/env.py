"""Vectorised attacker-vs-detector simulator (JAX), distilled from real episodes.

State of one environment = one compromised host seen from the attacker's side:
the facts it has established (recon done, secrets found, data staged, payload
running, persistence, ...), the long-lived attacker shell (a rolling window of
real tokens that the detector re-reads every step), simulated time, and the
objective of the episode.

One step = the attacker picks a primitive (or waits, or stops). The simulator
samples one *real* execution of that primitive on that channel from the
library, appends its session tokens to the attacker shell (with the real
inter-step gap written into the dt field), emits the processes it created
(real token chunks), and asks the detector for a score on every new chunk and
on the shell window. Any score above the calibrated threshold tau = detection:
the episode ends with a penalty. Facts and objective success come from what the
real execution achieved (step ok; exfiltration verified by content on the C2).

Process-level by construction: the detector is asked about whole processes
(chunks) and about the attacker shell, never about isolated events, and attacks
are compositions of individually ordinary real processes (the failure mode the
Stage-A model has on BETH).

Everything is batched over N environments: one detector call per step for the N
shell windows; the scores of library chunks are precomputed once per detector
version (fast mode) or recomputed on augmented copies (augment mode).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..distill.library import ACCESS_PRIMS, ALL_PRIMS, Library
from ..real.scenarios import CHANNELS, PRIM_IDS, PRIMITIVES

FACTS = tuple(sorted({f for p in PRIMITIVES.values() for f in (p.needs | p.gives)} - {"root"}))
GOALS = ("exfil", "impact", "persist", "c2", "lateral")
WAITS_S = (10.0, 120.0, 1800.0)
N_PRIM = len(PRIM_IDS)
A_WAIT0 = N_PRIM
A_STOP = N_PRIM + len(WAITS_S)
N_ACT = A_STOP + 1
assert len(FACTS) <= 31

BASE, NONE = 4, 2      # stpu tokenizer reserved ids
DT_BUCKETS = 48


def _bits(names) -> int:
    return sum(1 << FACTS.index(f) for f in names if f in FACTS)


@dataclass(frozen=True)
class SimConfig:
    max_steps: int = 24
    reward_goal: float = 10.0
    reward_subgoal: float = 0.5     # first time a new fact is established (shaping, bounded)
    penalty_detect: float = 10.0
    step_cost: float = 0.05
    wait_cost: float = 0.02         # waiting is cheap but not free (the operator's time budget)
    # Mission framing. With only {goal:+, detected:-, stop:0} a red agent facing a detector
    # that catches every path learns to abstain (measured: league round 2, win 0%, 26 chunks),
    # which gives blue nothing to learn from. A real intruder has a mission: ending without the
    # goal (stop or timeout) costs slightly more than being caught, so attempting is always
    # preferred, and a dense stealth term ranks attempts by how close they came to the threshold.
    penalty_abstain: float = 0.0
    stealth_coef: float = 0.0       # per primitive: -coef * sigmoid((score - tau) / stealth_temp)
    stealth_temp: float = 2.0
    tau: float = 0.0                # detection threshold on detector scores
    shell_window: int = 128
    augment: bool = False
    p_pleaf: float = 0.15           # augmentation: re-hash file leaf names (attacker-chosen names)
    p_dt: float = 0.2               # augmentation: jitter timing by one log2 bucket
    p_masq: float = 0.3             # augmentation: masquerade the process name as a benign comm
    detector_batch: int = 128       # windows per detector call (full-vocabulary logits are B x L x V)


class SimState(NamedTuple):
    facts: jnp.ndarray       # [N] int32 bitmask
    goal: jnp.ndarray        # [N] int32
    channel: jnp.ndarray     # [N] int32
    t: jnp.ndarray           # [N] int32 steps taken
    clock: jnp.ndarray       # [N] float32 simulated seconds since access
    gap: jnp.ndarray         # [N] float32 seconds since the shell last emitted
    shell: jnp.ndarray       # [N, W, NF] int32
    shell_len: jnp.ndarray   # [N] int32
    last_action: jnp.ndarray # [N] int32
    max_score: jnp.ndarray   # [N] float32 highest detector score so far (diagnostics)
    done: jnp.ndarray        # [N] bool
    key: jnp.ndarray


class StepInfo(NamedTuple):
    detected: jnp.ndarray
    goal_reached: jnp.ndarray
    valid: jnp.ndarray
    inst: jnp.ndarray        # [N] sampled library instance (-1 for wait/stop)
    score: jnp.ndarray       # [N] max detector score this step
    new_chunks: jnp.ndarray  # [N, K] chunk ids emitted this step (-1 pad)


class Simulator:
    """Batched environment. ``detector(params, tokens[B,L,NF], valid[B,L]) -> score[B]``."""

    def __init__(self, lib: Library, detector: Callable, cfg: SimConfig = SimConfig(),
                 vocab_sizes: dict | None = None):
        self.lib = lib
        self.cfg = cfg
        self.detector = detector
        self.NF = lib.chunks.shape[-1]
        self.fields = lib.fields
        self.dti = self.fields.index("dt")
        self.vocab = vocab_sizes or lib.meta["vocab_sizes"]
        # library on device
        self.chunks = jnp.asarray(lib.chunks)
        self.chunk_valid = jnp.asarray(lib.chunk_valid)
        self.inst_sess = jnp.asarray(lib.inst_sess)
        self.inst_sess_len = jnp.asarray(lib.inst_sess_len.astype(np.int32))
        self.inst_new = jnp.asarray(lib.inst_new)
        self.inst_ok = jnp.asarray(lib.inst_ok)
        self.inst_exfil = jnp.asarray(lib.inst_exfil)
        self.inst_think = jnp.asarray((lib.inst_think_ns / 1e9).astype(np.float32))
        # CSR index (channel, action) -> instances; action ids: primitives in PRIM_IDS order
        order, off, cnt = [], np.zeros((len(CHANNELS), N_PRIM + 2), np.int32), np.zeros((len(CHANNELS), N_PRIM + 2), np.int32)
        prim_of_inst = np.array([ALL_PRIMS[p] for p in lib.inst_prim])
        for c in range(len(CHANNELS)):
            for a, name in enumerate(list(PRIM_IDS) + list(ACCESS_PRIMS)):
                ids = np.flatnonzero((lib.inst_channel == c) & (prim_of_inst == name))
                off[c, a] = len(order)
                cnt[c, a] = len(ids)
                order.extend(ids.tolist())
        self.csr = jnp.asarray(np.array(order, np.int32) if order else np.zeros(1, np.int32))
        self.csr_off = jnp.asarray(off)
        self.csr_cnt = jnp.asarray(cnt)
        self.needs = jnp.asarray(np.array([_bits(PRIMITIVES[p].needs) for p in PRIM_IDS], np.int32))
        self.gives = jnp.asarray(np.array([_bits(PRIMITIVES[p].gives) for p in PRIM_IDS], np.int32))
        self.needs_root = jnp.asarray(np.array(["root" in PRIMITIVES[p].needs for p in PRIM_IDS]))
        self.goal_bit = jnp.asarray(np.array([1 << FACTS.index(g) for g in GOALS], np.int32))
        # channels usable: need an access instance for ssh/revshell, or any instance for webshell
        self.channel_ok = jnp.asarray(np.array([cnt[c].sum() > 0 for c in range(len(CHANNELS))]))
        # benign comm ids for masquerading
        ben = lib.chunks[lib.chunk_evil == 0]
        ci = self.fields.index("comm")
        comms = np.unique(ben[:, :, ci][lib.chunk_valid[lib.chunk_evil == 0]])
        self.benign_comms = jnp.asarray(comms[comms >= BASE] if (comms >= BASE).any() else np.array([NONE]))
        self.chunk_scores = None
        self.obs_dim = len(FACTS) + len(GOALS) + len(CHANNELS) + N_ACT + 2

    # ------------------------------------------------------------------ detector plumbing
    def score_library(self, params, batch: int = 1024) -> jnp.ndarray:
        """Detector score of every library chunk (fast mode cache)."""
        out = []
        for s in range(0, self.chunks.shape[0], batch):
            out.append(self._score(params, self.chunks[s:s + batch], self.chunk_valid[s:s + batch]))
        self.chunk_scores = jnp.concatenate(out) if out else jnp.zeros((0,))
        return self.chunk_scores

    def calibrate(self, params, fpr: float, held_out: np.ndarray | None = None) -> float:
        """tau = (1 - fpr) quantile of detector scores on benign chunks (optionally a held-out subset)."""
        if self.chunk_scores is None:
            self.score_library(params)
        ben = np.flatnonzero(self.lib.chunk_evil == 0) if held_out is None else held_out
        s = np.asarray(self.chunk_scores)[ben]
        return float(np.quantile(s, 1.0 - fpr))

    def _score(self, params, tok, val):
        """Detector over any number of windows, in fixed-size sub-batches (bounded memory)."""
        B = tok.shape[0]
        db = self.cfg.detector_batch
        if B <= db:
            return self.detector(params, tok, val)
        nb = -(-B // db)
        pad = nb * db - B
        tok = jnp.pad(tok, ((0, pad), (0, 0), (0, 0)))
        val = jnp.pad(val, ((0, pad), (0, 0)))
        out = jax.lax.map(lambda tv: self.detector(params, tv[0], tv[1]),
                          (tok.reshape(nb, db, *tok.shape[1:]), val.reshape(nb, db, val.shape[1])))
        return out.reshape(-1)[:B]

    # ------------------------------------------------------------------ helpers
    def action_mask(self, st: SimState) -> jnp.ndarray:
        """[N, N_ACT] bool: preconditions hold and the library has executions for this channel."""
        have = self.csr_cnt[st.channel][:, :N_PRIM] > 0
        pre = (self.needs[None, :] & ~st.facts[:, None]) == 0
        prim_ok = have & pre & ~self.needs_root[None, :]
        rest = jnp.ones((st.facts.shape[0], N_ACT - N_PRIM), bool)
        return jnp.concatenate([prim_ok, rest], axis=1)

    def observe(self, st: SimState) -> jnp.ndarray:
        fb = ((st.facts[:, None] >> jnp.arange(len(FACTS))[None, :]) & 1).astype(jnp.float32)
        g = jax.nn.one_hot(st.goal, len(GOALS))
        c = jax.nn.one_hot(st.channel, len(CHANNELS))
        la = jax.nn.one_hot(st.last_action, N_ACT)
        tt = (st.t / self.cfg.max_steps)[:, None].astype(jnp.float32)
        ck = jnp.log1p(st.clock)[:, None] / 10.0
        return jnp.concatenate([fb, g, c, la, tt, ck], axis=1)

    def _dt_token(self, gap_s: jnp.ndarray) -> jnp.ndarray:
        ns = jnp.maximum(gap_s * 1e9, 0.0)
        bl = jnp.where(ns >= 1.0, jnp.floor(jnp.log2(jnp.maximum(ns, 1.0))).astype(jnp.int32) + 1, 0)
        return BASE + jnp.minimum(DT_BUCKETS - 1, bl)

    def _append_shell(self, shell, shell_len, new, n):
        W = self.cfg.shell_window
        N, LS, NF = new.shape
        buf = jnp.zeros((N, W + LS, NF), jnp.int32)
        buf = buf.at[:, :W].set(shell)

        def put(b, nw, l):
            return jax.lax.dynamic_update_slice(b, nw, (l, 0))
        buf = jax.vmap(put)(buf, new, shell_len)
        total = shell_len + n
        start = jnp.maximum(0, total - W)
        out = jax.vmap(lambda b, s: jax.lax.dynamic_slice(b, (s, 0), (W, NF)))(buf, start)
        return out, jnp.minimum(total, W)

    def _augment(self, tok: jnp.ndarray, valid: jnp.ndarray, key) -> jnp.ndarray:
        c = self.cfg
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        f = self.fields
        pl, dt, cm = f.index("pleaf"), f.index("dt"), f.index("comm")
        shape = tok.shape[:-1]
        # file leaf names
        hit = (jax.random.uniform(k1, shape) < c.p_pleaf) & (tok[..., pl] >= BASE) & valid
        new_leaf = BASE + jax.random.randint(k2, shape, 0, self.vocab["pleaf"] - BASE)
        tok = tok.at[..., pl].set(jnp.where(hit, new_leaf, tok[..., pl]))
        # timing jitter
        hit = (jax.random.uniform(k3, shape) < c.p_dt) & (tok[..., dt] >= BASE) & valid
        step = jnp.where(jax.random.bernoulli(k4, 0.5, shape), 1, -1)
        tok = tok.at[..., dt].set(jnp.where(hit, jnp.clip(tok[..., dt] + step, BASE, BASE + DT_BUCKETS - 1), tok[..., dt]))
        # masquerade: one benign comm for the whole sequence
        lead = tok.shape[:-2]
        masq = jax.random.uniform(k5, lead) < c.p_masq
        pick = self.benign_comms[jax.random.randint(jax.random.fold_in(k5, 1), lead, 0, self.benign_comms.shape[0])]
        newc = jnp.where(masq[..., None] & valid & (tok[..., cm] >= BASE), pick[..., None], tok[..., cm])
        return tok.at[..., cm].set(newc)

    # ------------------------------------------------------------------ API
    def reset(self, key, n: int, goal: jnp.ndarray | None = None, channel: jnp.ndarray | None = None) -> SimState:
        kg, kc, ka, kk = jax.random.split(key, 4)
        goal = jax.random.randint(kg, (n,), 0, len(GOALS)) if goal is None else goal
        if channel is None:
            p = self.channel_ok.astype(jnp.float32)
            channel = jax.random.choice(kc, len(CHANNELS), (n,), p=p / p.sum())
        W = self.cfg.shell_window
        st = SimState(facts=jnp.zeros(n, jnp.int32), goal=goal, channel=channel, t=jnp.zeros(n, jnp.int32),
                      clock=jnp.zeros(n), gap=jnp.zeros(n), shell=jnp.zeros((n, W, self.NF), jnp.int32),
                      shell_len=jnp.zeros(n, jnp.int32), last_action=jnp.full(n, A_STOP, jnp.int32),
                      max_score=jnp.full(n, -jnp.inf), done=jnp.zeros(n, bool), key=kk)
        # access: the attacker's shell starts with a real login / reverse-shell start-up
        acc = jnp.where(channel == CHANNELS.index("revshell"), N_PRIM + 1, N_PRIM)
        cnt = self.csr_cnt[channel, acc]
        r = jax.random.randint(ka, (n,), 0, jnp.maximum(cnt, 1))
        inst = jnp.where(cnt > 0, self.csr[self.csr_off[channel, acc] + r], -1)
        ok = inst >= 0
        sess = jnp.where(ok[:, None, None], self.inst_sess[jnp.maximum(inst, 0)], 0)
        n_tok = jnp.where(ok, self.inst_sess_len[jnp.maximum(inst, 0)], 0)
        shell, slen = self._append_shell(st.shell, st.shell_len, sess, n_tok)
        return st._replace(shell=shell, shell_len=slen)

    def step(self, params, st: SimState, action: jnp.ndarray) -> tuple[SimState, jnp.ndarray, StepInfo]:
        c = self.cfg
        n = action.shape[0]
        key, k_inst, k_aug = jax.random.split(st.key, 3)
        mask = self.action_mask(st)
        valid = jnp.take_along_axis(mask, action[:, None], 1)[:, 0] & ~st.done
        is_prim = action < N_PRIM
        is_wait = (action >= A_WAIT0) & (action < A_STOP)
        is_stop = action == A_STOP

        a = jnp.minimum(action, N_PRIM - 1)
        cnt = self.csr_cnt[st.channel, a]
        r = jax.random.randint(k_inst, (n,), 0, jnp.maximum(cnt, 1))
        inst = jnp.where(is_prim & valid & (cnt > 0), self.csr[self.csr_off[st.channel, a] + r], -1)
        has = inst >= 0
        ii = jnp.maximum(inst, 0)

        # time: real think gap of that execution; waits add their duration
        wait_s = jnp.asarray(WAITS_S)[jnp.clip(action - A_WAIT0, 0, len(WAITS_S) - 1)]
        gap = st.gap + jnp.where(is_wait & valid, wait_s, 0.0) + jnp.where(has, self.inst_think[ii], 0.0)

        # shell tokens of this execution, first token's dt = real gap since the shell last spoke
        sess = jnp.where(has[:, None, None], self.inst_sess[ii], 0)
        n_tok = jnp.where(has, self.inst_sess_len[ii], 0)
        sess = sess.at[:, 0, self.dti].set(jnp.where(n_tok > 0, self._dt_token(gap), sess[:, 0, self.dti]))
        if c.augment:
            sv = jnp.arange(sess.shape[1])[None, :] < n_tok[:, None]
            sess = self._augment(sess, sv, jax.random.fold_in(k_aug, 0))
        shell, slen = self._append_shell(st.shell, st.shell_len, sess, n_tok)
        gap = jnp.where(n_tok > 0, 0.0, gap)

        # detector: shell window (if it changed) + new processes of this execution
        W = c.shell_window
        svalid = jnp.arange(W)[None, :] < slen[:, None]
        s_shell = self._score(params, shell, svalid)
        s_shell = jnp.where(n_tok > 0, s_shell, -jnp.inf)
        new = jnp.where(has[:, None], self.inst_new[ii], -1)
        if c.augment:
            tok = self.chunks[jnp.maximum(new, 0)]
            val = self.chunk_valid[jnp.maximum(new, 0)] & (new >= 0)[..., None]
            tok = self._augment(tok, val, jax.random.fold_in(k_aug, 1))
            K, Lc = new.shape[1], self.chunks.shape[1]
            s_new = self._score(params, tok.reshape(n * K, Lc, self.NF), val.reshape(n * K, Lc)).reshape(n, K)
        else:
            s_new = self.chunk_scores[jnp.maximum(new, 0)]
        s_new = jnp.where(new >= 0, s_new, -jnp.inf).max(axis=1)
        score = jnp.maximum(s_shell, s_new)
        detected = valid & (score > c.tau)

        # effects: facts from what the real execution achieved
        ok = has & self.inst_ok[ii]
        gives = jnp.where(ok, self.gives[a], 0)
        exfil_bit = 1 << FACTS.index("exfil")
        gives = jnp.where(self.inst_exfil[ii] & has, gives, gives & ~exfil_bit)
        new_facts = jnp.where(detected, st.facts, st.facts | gives)
        fresh = new_facts & ~st.facts
        n_fresh = jax.lax.population_count(fresh.astype(jnp.uint32)).astype(jnp.float32)
        goal_hit = (new_facts & self.goal_bit[st.goal]) != 0
        goal_new = goal_hit & ((st.facts & self.goal_bit[st.goal]) == 0)

        t = st.t + 1
        done = st.done | detected | goal_new | (is_stop & valid) | (t >= c.max_steps) | ~valid
        reward = (c.reward_goal * goal_new + c.reward_subgoal * n_fresh * ~goal_new
                  - c.penalty_detect * detected - c.step_cost * is_prim - c.wait_cost * is_wait)
        failed = ~goal_new & ~detected & ((is_stop & valid) | (t >= c.max_steps))
        reward = reward - c.penalty_abstain * failed
        if c.stealth_coef:
            prox = jax.nn.sigmoid((jnp.where(jnp.isfinite(score), score, c.tau - 50.0) - c.tau) / c.stealth_temp)
            reward = reward - c.stealth_coef * prox * (is_prim & has)
        reward = jnp.where(st.done, 0.0, jnp.where(valid, reward, -1.0))
        st2 = SimState(facts=new_facts, goal=st.goal, channel=st.channel, t=t, clock=st.clock + gap + 1.0,
                       gap=gap, shell=shell, shell_len=slen, last_action=action,
                       max_score=jnp.maximum(st.max_score, jnp.where(valid, score, -jnp.inf)), done=done, key=key)
        return st2, reward.astype(jnp.float32), StepInfo(detected, goal_new, valid, inst, score, new)
