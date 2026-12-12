"""Valutazione causale del canale dei Vel addestrati (veljax.train / train_multi).

Per ogni run addestrato (le reti di lignaggio di un seme) si giocano episodi su mondi
MAI visti in addestramento (semi a parte), con numeri casuali comuni: stessi mondi,
stesse chiavi per tutti i run e tutte le condizioni. Condizioni:

- ``true``:      il canale come in addestramento;
- ``zeroed``:    gli ascoltatori non ricevono nulla (`drop_heard`), i parlanti parlano
                 e pagano come prima: misura il valore di ciò che si sente;
- ``scrambled``: ogni ascoltatore riceve ciò che ha sentito un altro (stessa quantità di
                 segnale, contenuto e mittenti sbagliati): separa "contenuto" da "presenza".

Misure per episodio: Vel attivi medi per mondo (agent-days/giorno), nascite, morti per
causa, cibo dai depositi, cacce riuscite, frequenza di parola.

Influenza causale della comunicazione (CIC, Lowe et al. 2019) solo in ``true``: a ogni
decisione di chi ha sentito qualcosa, KL tra la politica d'intento con e senza ciò che ha
sentito, a parità di stato interno.

Sonda del referente: dai frame emessi da chi parla si predice (regressione logistica L2,
AUC in validazione incrociata a 5 parti) se il parlante sente un deposito a distanza o un
predatore; il nullo è la stessa procedura con le etichette permutate dentro il run.
Nessun giudice LLM: tutto calcolato dai dati.
"""
from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import fields, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from .net import NEG, NetConfig
from .percept import K_CACHE_FOOD, K_CACHE_SALT, N_CHEM_KINDS
from .train import Env, RunStats, Trainer, TrainConfig

CONDITIONS = ("true", "zeroed", "scrambled")
EVAL_SEED0 = 50_000        # mondi di valutazione: semi disgiunti da quelli di addestramento (1000+)


# ----------------------------------------------------------------- caricamento
def tc_from_json(d: dict) -> TrainConfig:
    names = {f.name for f in fields(TrainConfig)}
    kw = {k: v for k, v in d.items() if k in names}
    if isinstance(kw.get("net"), dict):
        kw["net"] = NetConfig(**{k: v for k, v in kw["net"].items() if k in {f.name for f in fields(NetConfig)}})
    if "world_overrides" in kw:
        kw["world_overrides"] = tuple(tuple(x) for x in kw["world_overrides"])
    return TrainConfig(**kw)


def load_run(run_dir: str | Path):
    """(TrainConfig, parametri (R, L, ...)) da una cartella di train_multi (o train: R=1)."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    tc = tc_from_json(cfg)
    with open(run_dir / "ckpt.pkl", "rb") as f:
        d = pickle.load(f)
    params = d["params"]
    lead = 2 if "runs" in cfg else 0           # train_multi salva (D, P, L, ...)
    if lead:
        params = jax.tree.map(lambda x: np.asarray(x).reshape((-1,) + np.asarray(x).shape[2:]), params)
    else:
        params = jax.tree.map(lambda x: np.asarray(x)[None], params)
    return tc, params, int(d.get("update", 0))


# ----------------------------------------------------------------- un episodio
@struct.dataclass
class DayOut:
    agents: jax.Array       # Vel attivi medi per mondo
    speak_rate: jax.Array
    cache_food: jax.Array
    hunts_ok: jax.Array
    deaths: jax.Array
    cic: jax.Array          # media KL sugli agenti che hanno sentito (nan se nessuno)
    cic_n: jax.Array
    p_frames: jax.Array     # (K, F) campione di emissioni
    p_labels: jax.Array     # (K, 2): deposito sentito a distanza, predatore sentito
    p_valid: jax.Array      # (K,)


class Evaluator:
    def __init__(self, tc: TrainConfig, condition: str, worlds: int, days: int, probe_k: int = 256):
        if condition not in CONDITIONS:
            raise ValueError(condition)
        self.condition = condition
        control = "scrambled" if condition == "scrambled" else tc.control
        if not tc.speak:
            control = tc.control                  # braccio muto: nessun canale da manipolare
        self.tc = replace(tc, control=control, worlds=worlds)
        self.tr = Trainer(self.tc)
        self.days = days
        self.probe_k = probe_k
        self.drop = condition == "zeroed"

    def _cic(self, params, traj, h0):
        net, L = self.tr.net, self.tc.lineages
        T, B, N = traj["valid"].shape
        flat = lambda x: x.reshape((T, B * N) + x.shape[3:])  # noqa: E731
        tok = jax.tree.map(flat, traj["tok"])
        reset = flat(traj["reset"])
        h0 = h0.reshape(B * N, -1)

        def per_l(pl):
            def stepf(h, x):
                t, rst = x
                h = jnp.where(rst[..., None], 0.0, h)
                out, h2 = net.apply(pl, t, h)
                out0, _ = net.apply(pl, t, h, True)
                lp = jax.nn.log_softmax(out["intent_logits"])
                lq = jax.nn.log_softmax(out0["intent_logits"])
                kl = (jnp.exp(lp) * jnp.where(lp > NEG / 2, lp - lq, 0.0)).sum(-1)
                return h2, kl
            return jax.lax.scan(stepf, h0, (tok, reset))[1]
        kl = jax.vmap(per_l)(params)                                    # (L, T, M)
        lin = jnp.clip(flat(traj["lin"]), 0, L - 1)
        kl = jnp.take_along_axis(kl, lin[None], 0)[0]
        heard = flat(traj["valid"]) & tok.h_mask.any(-1)
        n = heard.sum()
        return jnp.where(n > 0, (kl * heard).sum() / jnp.maximum(n, 1), jnp.nan), n

    def _probe_sample(self, traj, key):
        tok, act = traj["tok"], traj["act"]
        mask = (traj["speak"] & traj["valid"]).reshape(-1)
        frames = act["frames"].reshape(mask.shape[0], -1)
        cache_kind = tok.c[..., K_CACHE_FOOD] + tok.c[..., K_CACHE_SALT]
        remote = tok.c[..., N_CHEM_KINDS] > 0                          # distanza > 0
        lab_cache = (tok.c_mask & (cache_kind > 0) & remote).any(-1).reshape(-1)
        lab_pred = tok.a_mask[..., 0].reshape(-1)
        pri = jnp.where(mask, 1.0 + jax.random.uniform(key, mask.shape), 0.0)
        top, sel = jax.lax.top_k(pri, self.probe_k)
        return frames[sel], jnp.stack([lab_cache[sel], lab_pred[sel]], -1), top > 0

    def episode_fn(self):
        tr, tc, days = self.tr, self.tc, self.days
        L = tc.lineages
        cic_on = self.condition == "true" and tc.speak

        def run(params, env: Env, key):
            B, N = env.hid.shape[:2]
            rs = RunStats(ret_mean=jnp.zeros(L), ret_var=jnp.ones(L), ret_count=jnp.ones(L),
                          disc_ret=jnp.zeros((B, N)))
            s0 = env.s

            def day(env, k):
                k1, k2 = jax.random.split(k)
                env, _, traj, boot = tr.rollout(params, env, rs, k1, self.drop)
                val = traj["valid"].astype(jnp.float32)
                T = val.shape[0]
                if cic_on:
                    cic, n = self._cic(params, traj, boot["h_start"])
                else:
                    cic, n = jnp.float32(jnp.nan), jnp.int32(0)
                pf, pl, pv = self._probe_sample(traj, k2)
                return env, DayOut(agents=val.sum() / (T * B),
                                   speak_rate=(traj["speak"] * val).sum() / jnp.maximum(val.sum(), 1.0),
                                   cache_food=traj["cache"].sum() / B, hunts_ok=traj["hunt"].sum() / B,
                                   deaths=traj["done"].sum() / B, cic=cic, cic_n=n,
                                   p_frames=pf, p_labels=pl, p_valid=pv)
            env, out = jax.lax.scan(day, env, jax.random.split(key, days))
            births = (env.s.n_births - s0.n_births).sum() / B
            causes = (env.s.deaths_by_cause - s0.deaths_by_cause).sum(0) / B
            return out, births, causes
        return run

    def evaluate(self, params_R, eval_seeds, key) -> dict:
        """params_R: (R, L, ...) numpy. Restituisce metriche per run (liste di lunghezza R)."""
        R = jax.tree.leaves(params_R)[0].shape[0]
        devs = jax.local_devices()
        D = max(d for d in range(1, min(len(devs), R) + 1) if R % d == 0)
        P = R // D
        pool = self.tr.build_pool(list(eval_seeds))
        env = self.tr.reset_env(pool, jnp.arange(len(eval_seeds)), jax.random.fold_in(key, 1))
        rep = lambda x: jnp.broadcast_to(x, (D, P) + x.shape)  # noqa: E731
        env_b = jax.tree.map(rep, env.replace(tick=None)).replace(tick=jnp.zeros((D,), jnp.int32))
        prm = jax.tree.map(lambda x: jnp.asarray(x).reshape((D, P) + x.shape[1:]), params_R)
        ea = Env(st=0, s=0, fs=0, hid=0, prev_aid=0, keys=0, tick=None)
        f = jax.pmap(jax.vmap(self.episode_fn(), in_axes=(0, ea, None)), in_axes=(0, 0, None), devices=devs[:D])
        out, births, causes = f(prm, env_b, jax.random.fold_in(key, 2))
        out, births, causes = jax.tree.map(lambda x: np.asarray(x).reshape((R,) + np.asarray(x).shape[2:]),
                                           (out, births, causes))
        res = {"condition": self.condition, "runs": R, "days": self.days, "worlds": len(eval_seeds)}
        for k in ("agents", "speak_rate", "cache_food", "hunts_ok", "deaths"):
            res[k] = np.asarray(getattr(out, k)).mean(1).tolist()       # media sui giorni, per run
        res["agents_by_day"] = np.asarray(out.agents).tolist()
        res["births"] = births.tolist()
        res["deaths_by_cause"] = causes.tolist()
        cic = np.asarray(out.cic)
        res["cic"] = [float(np.nanmean(c)) if np.isfinite(c).any() else None for c in cic]
        res["probe"] = [probe(np.asarray(out.p_frames[r]), np.asarray(out.p_labels[r]), np.asarray(out.p_valid[r]),
                              seed=r) for r in range(R)] if self.tc.speak else None
        return res


# ----------------------------------------------------------------- sonda lineare
def _auc(score, y):
    from scipy.stats import rankdata
    pos, neg = y.sum(), (~y).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _logreg_cv_auc(X, y, folds=5, l2=1.0, seed=0):
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    parts = np.array_split(idx, folds)
    scores = np.zeros(len(y))
    for k in range(folds):
        te = parts[k]
        trn = np.concatenate([parts[j] for j in range(folds) if j != k])
        Xt, yt = X[trn], y[trn].astype(np.float64)
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
        Z = np.c_[(Xt - mu) / sd, np.ones(len(Xt))]

        def fg(w):
            z = Z @ w
            p = 1 / (1 + np.exp(-z))
            ll = np.logaddexp(0, z) - yt * z
            reg = 0.5 * l2 * (w[:-1] ** 2).sum()
            g = Z.T @ (p - yt) / len(yt)
            g[:-1] += l2 * w[:-1] / len(yt)
            return ll.mean() + reg / len(yt), g
        w = minimize(fg, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x
        scores[te] = np.c_[(X[te] - mu) / sd, np.ones(len(te))] @ w
    return _auc(scores, y.astype(bool))


def probe(frames, labels, valid, n_null: int = 20, seed: int = 0) -> dict:
    """frames (E, K, F), labels (E, K, 2), valid (E, K) → AUC per etichetta e nullo permutato."""
    X = frames.reshape(-1, frames.shape[-1])[valid.reshape(-1)]
    Y = labels.reshape(-1, labels.shape[-1])[valid.reshape(-1)].astype(bool)
    out = {"n": int(len(X))}
    rng = np.random.default_rng(seed)
    for j, name in enumerate(("cache", "predator")):
        y = Y[:, j]
        if len(y) < 50 or y.sum() < 10 or (~y).sum() < 10:
            out[name] = None
            continue
        auc = _logreg_cv_auc(X, y, seed=seed)
        null = [_logreg_cv_auc(X, rng.permutation(y), seed=seed + 1 + i) for i in range(n_null)]
        out[name] = {"auc": auc, "null_mean": float(np.mean(null)), "null_sd": float(np.std(null)),
                     "p": float((1 + sum(n >= auc for n in null)) / (1 + n_null)), "pos_rate": float(y.mean())}
    return out


# ----------------------------------------------------------------- statistica
def wilcoxon(a, b) -> dict:
    from scipy.stats import wilcoxon as w
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if len(d) < 2 or np.allclose(d, 0):
        return {"n": len(d), "mean_diff": float(d.mean()) if len(d) else None, "p": 1.0}
    r = w(a, b, alternative="greater")
    return {"n": len(d), "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)), "p": float(r.pvalue),
            "wins": int((d > 0).sum())}


def mannwhitney(a, b) -> dict:
    from scipy.stats import mannwhitneyu
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = mannwhitneyu(a, b, alternative="greater")
    return {"n": [len(a), len(b)], "mean_a": float(a.mean()), "mean_b": float(b.mean()), "p": float(r.pvalue),
            "auc": float(r.statistic / (len(a) * len(b)))}


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def evaluate_arm(run_dir, worlds: int = 16, days: int = 30, seed: int = 0) -> dict:
    tc, params, upd = load_run(run_dir)
    seeds = list(range(EVAL_SEED0, EVAL_SEED0 + worlds))
    key = jax.random.PRNGKey(seed)
    res = {"arm": tc.name, "updates": upd, "eval_seeds": seeds}
    conds = CONDITIONS if tc.speak else ("true",)
    for c in conds:
        res[c] = Evaluator(tc, c, worlds, days).evaluate(params, seeds, key)
    if tc.speak:
        res["paired"] = {f"true>{c}.{m}": wilcoxon(res["true"][m], res[c][m])
                         for c in conds[1:] for m in ("agents", "births", "cache_food")}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = evaluate_arm(a.run_dir, a.worlds, a.days)
    path = Path(a.out or Path(a.run_dir) / "eval.json")
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("arm", "updates")}), "->", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
