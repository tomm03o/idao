"""Blue side: adversarial post-training of the detector against the red agent.

Why not policy-gradient RL for the detector: in the gym its reward would be a
function of ground-truth labels the simulator already knows, so a policy
gradient would estimate, with high variance, a gradient that is available
exactly. The detector is therefore post-trained with a direct loss on the data
the red agent generates (adversarial training), and RL is spent where the
reward is genuinely non-differentiable: the attacker's sequential choices.

Loss (outlier exposure, Hendrycks et al. 2019, adapted to a next-event model):
    L = NLL(benign windows) + lambda * mean(relu(m - score(red windows)))
        + lambda_b * mean(relu(score(benign windows) - m_b))
The anomaly score stays the model's own NLL-based score, so the result is a
drop-in replacement for the Stage-A checkpoint (same architecture, same
tokenizer, same scoring), and the benign term keeps its language model intact.

Evaluation is on *real* held-out episodes (a library built from different
hosts/seeds), process-level: a process is flagged if any of its windows scores
above the threshold calibrated on held-out benign processes.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..distill.library import Library
from ..sim.detectors import aggregate, per_event_nll


@dataclass(frozen=True)
class BlueConfig:
    lr: float = 1e-4
    batch: int = 64
    lam: float = 1.0
    lam_benign: float = 0.5
    margin_delta: float = 0.5    # red windows must score at least tau + delta
    benign_slack: float = 0.0    # benign windows should score below tau - slack
    agg: str = "topk"
    k: int = 8


class BlueTrainer:
    def __init__(self, model, params, fields: tuple, weights: dict, cfg: BlueConfig = BlueConfig(), seed: int = 0):
        self.model = model
        self.params = params
        self.fields = fields
        self.weights = weights
        self.cfg = cfg
        self.tx = optax.adamw(cfg.lr, weight_decay=0.01)
        self.opt = self.tx.init(params)
        self.rng = np.random.default_rng(seed)
        c = cfg

        def score(p, tok, val):
            nll, m = per_event_nll(model, p, tok, val, weights, fields)
            return aggregate(nll, m, c.agg, c.k), nll, m

        def nll_loss(p, tok, val):
            _, nll, m = score(p, tok, val)
            return nll.sum() / jnp.maximum(m.sum(), 1)

        def oe_loss(p, btok, bval, rtok, rval, tau):
            sb, nll, m = score(p, btok, bval)
            sr, _, _ = score(p, rtok, rval)
            lm = nll.sum() / jnp.maximum(m.sum(), 1)
            push = jax.nn.relu(tau + c.margin_delta - sr).mean()
            keep = jax.nn.relu(sb - (tau - c.benign_slack)).mean()
            return lm + c.lam * push + c.lam_benign * keep, (lm, push, keep, sr.mean(), sb.mean())

        @jax.jit
        def pre_step(p, o, tok, val):
            l, g = jax.value_and_grad(nll_loss)(p, tok, val)
            u, o = self.tx.update(g, o, p)
            return optax.apply_updates(p, u), o, l

        @jax.jit
        def oe_step(p, o, btok, bval, rtok, rval, tau):
            (l, aux), g = jax.value_and_grad(oe_loss, has_aux=True)(p, btok, bval, rtok, rval, tau)
            u, o = self.tx.update(g, o, p)
            return optax.apply_updates(p, u), o, l, aux

        self._pre = pre_step
        self._oe = oe_step
        self._score = jax.jit(lambda p, t, v: score(p, t, v)[0])

    def score_fn(self):
        return self._score

    # ------------------------------------------------------------------ training
    def pretrain(self, lib: Library, steps: int) -> list[float]:
        """Next-event LM on benign windows (the Stage-A objective; use a real checkpoint when available)."""
        ben = np.flatnonzero(lib.chunk_evil == 0)
        out = []
        for _ in range(steps):
            idx = self.rng.choice(ben, self.cfg.batch)
            self.params, self.opt, l = self._pre(self.params, self.opt, lib.chunks[idx], lib.chunk_valid[idx])
            out.append(float(l))
        return out

    def adversarial(self, lib: Library, red_tok: np.ndarray, red_val: np.ndarray, tau: float, steps: int) -> dict:
        ben = np.flatnonzero(lib.chunk_evil == 0)
        logs = []
        for _ in range(steps):
            bi = self.rng.choice(ben, self.cfg.batch)
            ri = self.rng.choice(len(red_tok), self.cfg.batch)
            self.params, self.opt, l, aux = self._oe(self.params, self.opt, lib.chunks[bi], lib.chunk_valid[bi],
                                                    red_tok[ri], red_val[ri], tau)
            logs.append([float(l)] + [float(x) for x in aux])
        a = np.array(logs).mean(axis=0)
        return {"loss": round(a[0], 4), "lm": round(a[1], 4), "push": round(a[2], 4), "keep": round(a[3], 4),
                "red_score": round(a[4], 4), "benign_score": round(a[5], 4)}

    # ------------------------------------------------------------------ evaluation
    def chunk_scores(self, lib: Library, batch: int = 256) -> np.ndarray:
        out = []
        for s in range(0, len(lib.chunks), batch):
            out.append(np.asarray(self._score(self.params, lib.chunks[s:s + batch], lib.chunk_valid[s:s + batch])))
        return np.concatenate(out) if out else np.zeros(0)


def process_metrics(lib: Library, scores: np.ndarray, fprs=(0.01, 0.001)) -> dict:
    """Process-level detection on a (held-out, real) library: process score = max over its windows."""
    procs = lib.chunk_proc
    uniq, inv = np.unique(procs, return_inverse=True)
    ps = np.full(len(uniq), -np.inf)
    np.maximum.at(ps, inv, scores)
    pe = np.zeros(len(uniq), np.int8)
    np.maximum.at(pe, inv, lib.chunk_evil)
    ben, mal = ps[pe == 0], ps[pe == 1]
    out = {"n_benign_procs": int(len(ben)), "n_evil_procs": int(len(mal))}
    if len(ben) and len(mal):
        # AUROC by Mann-Whitney U
        allv = np.concatenate([ben, mal])
        ranks = allv.argsort().argsort() + 1.0
        u = ranks[len(ben):].sum() - len(mal) * (len(mal) + 1) / 2
        out["auroc"] = round(float(u / (len(ben) * len(mal))), 4)
        for f in fprs:
            thr = np.quantile(ben, 1 - f)
            out[f"tpr@{f}"] = round(float((mal > thr).mean()), 4)
    return out
