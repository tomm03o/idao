"""Sim-to-real drift: replay what the red agent does in the simulator on the real
kernel tier and measure how far the simulator is from reality.

    1. export_chains: attack chains (primitive sequences + channel) from sim rollouts;
    2. replay: run each chain as a real episode (sgym.real.runner, explicit chain);
    3. compare: for each chain, the simulator's distribution (many sampled
       executions of the same chain) vs the real replay, on what matters for
       training:
         - detection: P_sim(detected at tau) vs real detected (process-level,
           production windowing: non-overlapping windows of L events);
         - success: P_sim(objective facts) vs real (steps ok, exfil verified);
         - detector score distributions (KS statistic, sim windows vs real windows);
         - token distributions per field (Jensen-Shannon divergence).
Chains that drift beyond the thresholds are the ones whose real replays should
be distilled into the library next (the loop that keeps the simulator honest).
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..real.scenarios import CHANNELS, PRIM_IDS
from ..sim.env import A_STOP, A_WAIT0, N_PRIM, Simulator


def export_chains(trajs, n: int, rng: np.random.Generator) -> list[dict]:
    """Executed primitive sequences per finished sim episode."""
    out = []
    for tr in trajs:
        act, inst, done = np.asarray(tr.act), np.asarray(tr.inst), np.asarray(tr.done)
        lvl, det, win = np.asarray(tr.level), np.asarray(tr.detected), np.asarray(tr.goal)
        T, N = act.shape
        for j in range(N):
            cur, complete = [], False  # the first episode of each env may have started in an earlier rollout
            for t in range(T):
                if inst[t, j] >= 0 and act[t, j] < N_PRIM:
                    cur.append(PRIM_IDS[act[t, j]])
                if done[t, j]:
                    if cur and complete:
                        out.append({"channel": CHANNELS[lvl[t, j] % len(CHANNELS)], "goal": int(lvl[t, j] // len(CHANNELS)),
                                    "chain": cur, "sim_detected": bool(det[t, j]), "sim_win": bool(win[t, j])})
                    cur, complete = [], True
    if len(out) > n:
        out = [out[i] for i in rng.choice(len(out), n, replace=False)]
    return out


def replay(chains: list[dict], out_dir: Path, parallel: int = 16, duration: float = 45.0, seed: int = 9001) -> list[dict]:
    from ..real import runner, world as worldmod
    from ..real.sandbox import Tracer
    out_dir.mkdir(parents=True, exist_ok=True)
    keypool = worldmod.KeyPool(Path("/var/lib/sgym/keys"), 64)
    tracer = Tracer()
    lock = threading.Lock()
    res = []

    def job(i_c):
        i, c = i_c
        spec = {"seed": seed * 100_003 + i, "family": None, "channel": c["channel"],
                "role": "web" if c["channel"] != "ssh" else "devbox", "chain": c["chain"]}
        r = runner.run_one(spec, out_dir, tracer, keypool, duration)
        r["chain_index"] = i
        with lock:
            res.append(r)

    try:
        with ThreadPoolExecutor(parallel) as ex:
            list(ex.map(job, enumerate(chains)))
    finally:
        tracer.close()
    return sorted(res, key=lambda r: r["chain_index"])


def sim_chain(sim: Simulator, params, chain: list[str], channel: str, goal: int, samples: int, key,
              tok_samples: int = 16) -> dict:
    """Run a fixed chain many times in the simulator.

    Returns detection/success rates, the per-sample episode maximum score (the same unit as the real
    side: one max per process-level episode) and the event tokens the simulator emitted for the first
    `tok_samples` samples (new-process chunks + the attacker shell window), so that token drift is
    measured against what the sim actually showed the detector for this chain, not the whole library."""
    st = sim.reset(key, samples, goal=jnp.full(samples, goal, jnp.int32),
                   channel=jnp.full(samples, CHANNELS.index(channel), jnp.int32))
    step = jax.jit(sim.step)
    det = np.zeros(samples, bool)
    win = np.zeros(samples, bool)
    smax = np.full(samples, -np.inf)
    toks = []
    for p in chain + [None]:
        aid = PRIM_IDS.index(p) if p else A_STOP
        # where the sim says a precondition is missing (an earlier step failed in that sample) the
        # sample waits instead, as the real operator's command would simply fail and move on
        mask = np.asarray(sim.action_mask(st))[:, aid]
        a = jnp.asarray(np.where(mask, aid, A_WAIT0).astype(np.int32))
        st, _, info = step(params, st, a)
        live = np.asarray(info.valid)
        det |= np.asarray(info.detected)
        win |= np.asarray(info.goal_reached)
        sc = np.asarray(info.score)
        smax = np.where(live & np.isfinite(sc), np.maximum(smax, sc), smax)
        new = np.asarray(info.new_chunks)[:tok_samples]
        for c in new[new >= 0]:
            toks.append(sim.lib.chunks[c][sim.lib.chunk_valid[c]])
        if bool(np.asarray(st.done).all()):
            break
    sh, sl = np.asarray(st.shell)[:tok_samples], np.asarray(st.shell_len)[:tok_samples]
    for j in range(len(sh)):          # the window is left-aligned: valid tokens are [0, shell_len)
        if sl[j]:
            toks.append(sh[j, :sl[j]])
    nf = sim.lib.chunks.shape[-1]
    return {"p_detect": float(det.mean()), "p_win": float(win.mean()),
            "ep_max": smax[np.isfinite(smax)].tolist(),
            "tokens": np.concatenate(toks) if toks else np.zeros((0, nf), np.int32)}


def real_episode_windows(ep_dir: Path, tok, S, T, L: int):
    from .library import _chunks, _tokenize_episode
    df, ids, ts, evil, meta, new_seq = _tokenize_episode(ep_dir, S, T, tok)
    starts = np.flatnonzero(new_seq).tolist() + [len(df)]
    wins = []
    for k in range(len(starts) - 1):
        a, b = starts[k], starts[k + 1]
        m = evil[a:b].astype(bool)
        if m.any():
            wins.extend(_chunks(ids[a:b][m], L))
    return wins


def js_divergence(a: np.ndarray, b: np.ndarray, n: int) -> float:
    pa = np.bincount(a, minlength=n).astype(float) + 1e-9
    pb = np.bincount(b, minlength=n).astype(float) + 1e-9
    pa, pb = pa / pa.sum(), pb / pb.sum()
    m = 0.5 * (pa + pb)
    return float(0.5 * (pa * np.log(pa / m)).sum() + 0.5 * (pb * np.log(pb / m)).sum()) / np.log(2)


def ks_stat(a, b) -> float:
    a, b = np.sort(np.asarray(a)), np.sort(np.asarray(b))
    if not len(a) or not len(b):
        return float("nan")
    x = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b)).max())


def compare(sim: Simulator, params, chains: list[dict], replays: list[dict], replay_dir: Path, tok, S, T,
            samples: int = 256, seed: int = 0) -> dict:
    """Sim vs real per chain. Score drift is measured on the same unit on both sides: the maximum
    detector score over one episode's attacker activity (sim: per sampled execution of the chain;
    real: over the production windows of the replay's evil processes). Token drift compares the tokens
    the simulator emitted for these chains with the tokens of their real replays."""
    from ..sim.env import GOALS
    key = jax.random.PRNGKey(seed)
    tau = sim.cfg.tau
    rows, sim_max, real_max = [], [], []
    sim_tok, real_tok = [], []
    for c, r in zip(chains, replays):
        if not r.get("ok"):
            continue
        key, k = jax.random.split(key)
        s = sim_chain(sim, params, c["chain"], c["channel"], c["goal"], samples, k)
        wins = real_episode_windows(replay_dir / r["episode"], tok, S, T, sim.lib.L)
        if wins:
            tw = np.stack([w[0] for w in wins])
            vw = np.stack([w[1] for w in wins])
            rs = np.asarray(sim._score(params, jnp.asarray(tw), jnp.asarray(vw)))
            real_tok.append(tw[vw])
        else:
            rs = np.zeros(0)
        sim_tok.append(s["tokens"])
        real_det = bool((rs > tau).any())
        g = r.get("goals") or {}
        so = g.get("stages_ok", {})
        real_win = {"exfil": bool(g.get("exfil_external")), "impact": so.get("impact", 0) > 0,
                    "persist": so.get("persistence", 0) > 0,
                    "c2": so.get("c2", 0) > 0 or so.get("execution", 0) > 0, "lateral": so.get("lateral", 0) > 0}
        sm = np.asarray(s["ep_max"])
        rows.append({"chain": c["chain"], "channel": c["channel"], "goal": GOALS[c["goal"]],
                     "p_detect_sim": round(s["p_detect"], 3), "detected_real": real_det,
                     # the sim's win means "objective reached before being detected" (a detection stops the
                     # episode); the real replay always runs to the end, so compare with real win & ~detected
                     "p_win_sim": round(s["p_win"], 3), "win_real": real_win[GOALS[c["goal"]]],
                     "win_undetected_real": bool(real_win[GOALS[c["goal"]]] and not real_det),
                     "sim_max_score_median": round(float(np.median(sm)), 3) if len(sm) else None,
                     # where the real max falls within the sim's distribution for the same chain
                     "real_max_quantile_in_sim": round(float((sm < rs.max()).mean()), 3) if len(sm) and len(rs) else None,
                     "real_windows": int(len(rs)), "real_max_score": round(float(rs.max()), 3) if len(rs) else None})
        sim_max.extend(sm.tolist())
        if len(rs):
            real_max.append(float(rs.max()))
    det_err = [abs(r["p_detect_sim"] - r["detected_real"]) for r in rows]
    win_err = [abs(r["p_win_sim"] - r["win_undetected_real"]) for r in rows]
    st_ = np.concatenate(sim_tok) if sim_tok else np.zeros((0, len(T.FIELDS)), np.int32)
    rt = np.concatenate(real_tok) if real_tok else np.zeros((0, len(T.FIELDS)), np.int32)
    js = {}
    for i, f in enumerate(T.FIELDS):
        n = int(max(st_[:, i].max(initial=0), rt[:, i].max(initial=0))) + 1
        js[f] = round(js_divergence(st_[:, i], rt[:, i], n), 4) if len(rt) and len(st_) else None
    qs = [r["real_max_quantile_in_sim"] for r in rows if r["real_max_quantile_in_sim"] is not None]
    return {"chains": len(rows), "tau": tau,
            "sim_detect_rate": round(float(np.mean([r["p_detect_sim"] for r in rows])), 4) if rows else None,
            "real_detect_rate": round(float(np.mean([r["detected_real"] for r in rows])), 4) if rows else None,
            "sim_win_rate": round(float(np.mean([r["p_win_sim"] for r in rows])), 4) if rows else None,
            "real_win_rate": round(float(np.mean([r["win_undetected_real"] for r in rows])), 4) if rows else None,
            "real_goal_reached_rate": round(float(np.mean([r["win_real"] for r in rows])), 4) if rows else None,
            "detect_calibration_mae": round(float(np.mean(det_err)), 4) if rows else None,
            "win_calibration_mae": round(float(np.mean(win_err)), 4) if rows else None,
            "episode_max_score_ks": round(ks_stat(sim_max, real_max), 4),
            "sim_episode_max_median": round(float(np.median(sim_max)), 4) if sim_max else None,
            "real_episode_max_median": round(float(np.median(real_max)), 4) if real_max else None,
            # calibrated sim: real maxima should look uniform over the sim quantiles (mean 0.5)
            "real_quantile_in_sim_mean": round(float(np.mean(qs)), 4) if qs else None,
            "sim_tokens": int(len(st_)), "real_tokens": int(len(rt)), "token_js": js, "rows": rows}


def main(argv=None) -> int:
    import argparse
    import sys
    from flax import serialization

    ap = argparse.ArgumentParser(description="replay sim attack chains on the real tier and measure drift")
    ap.add_argument("--train-lib", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--stpu", default=None)
    ap.add_argument("--detector", type=Path, required=True, help="detector params (league output)")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--chains", type=int, default=16)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--policy-iters", type=int, default=10, help="PPO iterations to train the red policy to replay")
    ap.add_argument("--mission", action="store_true", help="same red reward as league --mission")
    ap.add_argument("--reuse", action="store_true",
                    help="skip policy training and replay: re-compare chains.json + replays.json already in --out")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.stpu:
        sys.path.insert(0, a.stpu)
    from stpu import model as M, schema as S, tokenizer as T
    from ..rl.blue import BlueConfig, BlueTrainer
    from ..rl.red import PPOConfig, RedTrainer
    from .library import Library
    from ..sim.env import SimConfig
    import dataclasses

    lib = Library.load(a.train_lib)
    tok = T.Tokenizer.load(a.tokenizer)
    vs = lib.meta["vocab_sizes"]
    mcfg = (M.ModelConfig.from_preset(a.preset, vs, lib.L, dropout=0.0) if a.preset else
            M.ModelConfig(vocab_sizes=vs, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_len=lib.L, dropout=0.0,
                          dtype="float32"))
    model = M.EventTransformer(mcfg)
    params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, lib.L, len(T.FIELDS)), jnp.int32), jnp.ones((1, lib.L), bool))["params"]
    params = serialization.from_bytes(params, a.detector.read_bytes())
    blue = BlueTrainer(model, params, tuple(T.FIELDS), dict(M.FIELD_WEIGHTS), BlueConfig())
    sim = Simulator(lib, blue.score_fn(), SimConfig(**({"penalty_abstain": 12.0, "stealth_coef": 0.5} if a.mission else {})),
                    vocab_sizes=vs)
    sim.score_library(params)
    sim.cfg = dataclasses.replace(sim.cfg, tau=sim.calibrate(params, a.fpr))
    if a.reuse:
        chains = json.loads((a.out / "chains.json").read_text())
        reps = json.loads((a.out / "replays.json").read_text())
    else:
        red = RedTrainer(sim, PPOConfig(n_envs=256, n_steps=16))
        for _ in range(a.policy_iters):
            red.train_iter(params)
        chains = export_chains(red.collect(params, 2), a.chains, np.random.default_rng(0))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "chains.json").write_text(json.dumps(chains, indent=1))
        reps = replay(chains, a.out / "episodes", a.parallel)
        (a.out / "replays.json").write_text(json.dumps(reps, indent=1, default=str))
    rep = compare(sim, params, chains, reps, a.out / "episodes", tok, S, T)
    (a.out / "drift.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
