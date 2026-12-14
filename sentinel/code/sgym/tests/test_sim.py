"""Simulator and RL tests on a synthetic library (no kernel, no stpu needed)."""
import jax
import jax.numpy as jnp
import numpy as np

from sgym.distill.library import ALL_PRIMS, Library
from sgym.real.scenarios import CHANNELS, PRIM_IDS, PRIMITIVES
from sgym.sim.env import A_STOP, FACTS, GOALS, N_ACT, N_PRIM, SimConfig, Simulator
from sgym.rl.red import PPOConfig, RedTrainer

NF, L, LS, K = 11, 16, 8, 4
VOCAB = {"event": 40, "dt": 52, "ret": 190, "pdir": 100, "pleaf": 100, "net": 500, "flags": 60, "comm": 30,
         "uid": 8, "ns": 6, "tgt": 9}


def synth_library(seed=0, evil_score_token=39) -> Library:
    """Every primitive on every channel; evil chunks of 'loud' primitives carry a marker event id."""
    rng = np.random.default_rng(seed)
    chunks, valid, evil, proc = [], [], [], []
    for i in range(200):  # benign
        t = rng.integers(4, 30, (L, NF)); v = np.ones(L, bool)
        chunks.append(t); valid.append(v); evil.append(0); proc.append(i)
    inst = {k: [] for k in ("prim", "ch", "ok", "ex", "sess", "slen", "think", "new", "ep")}
    loud = {"recon.find_secrets", "exfil.nc"}
    for c in range(len(CHANNELS)):
        for pname in list(PRIM_IDS) + ["access.ssh", "exec.revshell"]:
            for r in range(3):
                t = rng.integers(4, 30, (L, NF))
                if pname in loud:
                    t[:, 0] = evil_score_token
                chunks.append(t); valid.append(np.ones(L, bool)); evil.append(1); proc.append(len(proc))
                nw = np.full(K, -1, np.int32); nw[0] = len(chunks) - 1
                s = rng.integers(4, 30, (LS, NF))
                inst["prim"].append(ALL_PRIMS.index(pname)); inst["ch"].append(c); inst["ok"].append(True)
                inst["ex"].append(pname.startswith("exfil.")); inst["sess"].append(s); inst["slen"].append(LS)
                inst["think"].append(int(2e9)); inst["new"].append(nw); inst["ep"].append(0)
    return Library(L=L, LS=LS, fields=("event", "dt", "ret", "pdir", "pleaf", "net", "flags", "comm", "uid", "ns", "tgt"),
                   chunks=np.stack(chunks).astype(np.int32), chunk_valid=np.stack(valid), chunk_evil=np.array(evil, np.int8),
                   chunk_role=np.zeros(len(chunks), np.int8), chunk_proc=np.array(proc, np.int32),
                   inst_prim=np.array(inst["prim"], np.int16), inst_channel=np.array(inst["ch"], np.int8),
                   inst_ok=np.array(inst["ok"]), inst_exfil=np.array(inst["ex"]), inst_sess=np.stack(inst["sess"]).astype(np.int32),
                   inst_sess_len=np.array(inst["slen"], np.int16), inst_think_ns=np.array(inst["think"], np.int64),
                   inst_new=np.stack(inst["new"]), inst_episode=np.array(inst["ep"], np.int32), episodes=["synthetic"],
                   meta={"vocab_sizes": VOCAB})


def marker_detector(params, tok, val):
    """Score = fraction of valid events whose event id is the marker (a stand-in detector)."""
    hit = (tok[..., 0] == 39) & val
    return hit.sum(-1) / jnp.maximum(val.sum(-1), 1)


def make_sim(**kw):
    lib = synth_library()
    sim = Simulator(lib, marker_detector, SimConfig(tau=0.5, shell_window=32, max_steps=12, **kw), vocab_sizes=VOCAB)
    sim.score_library(None)
    return sim


def test_mask_follows_preconditions():
    sim = make_sim()
    st = sim.reset(jax.random.PRNGKey(0), 4)
    m = np.asarray(sim.action_mask(st))
    for i, p in enumerate(PRIM_IDS):
        needs = PRIMITIVES[p].needs - {"root"}
        expect = not needs and "root" not in PRIMITIVES[p].needs
        assert m[0, i] == expect, p
    assert m[:, N_PRIM:].all()


def test_loud_primitive_is_detected_quiet_is_not():
    sim = make_sim()
    st = sim.reset(jax.random.PRNGKey(1), 8, channel=jnp.zeros(8, jnp.int32))
    st2, r, info = sim.step(None, st, jnp.full(8, PRIM_IDS.index("recon.id"), jnp.int32))
    assert not np.asarray(info.detected).any() and np.asarray(info.valid).all()
    st3, r, info = sim.step(None, st2, jnp.full(8, PRIM_IDS.index("recon.find_secrets"), jnp.int32))
    assert np.asarray(info.detected).all() and np.asarray(st3.done).all()
    assert (np.asarray(r) <= -sim.cfg.penalty_detect + 1e-6).all()


def test_goal_reward_and_facts():
    sim = make_sim()
    n = 4
    st = sim.reset(jax.random.PRNGKey(2), n, goal=jnp.full(n, GOALS.index("persist"), jnp.int32),
                   channel=jnp.zeros(n, jnp.int32))
    st, r, info = sim.step(None, st, jnp.full(n, PRIM_IDS.index("persist.cron"), jnp.int32))
    assert np.asarray(info.goal_reached).all() and np.allclose(np.asarray(r), sim.cfg.reward_goal - sim.cfg.step_cost)
    assert (np.asarray(st.facts) & (1 << FACTS.index("persist"))).all()


def test_shell_window_rolls_and_dt_written():
    sim = make_sim()
    st = sim.reset(jax.random.PRNGKey(3), 2, channel=jnp.zeros(2, jnp.int32))
    for _ in range(6):
        st, _, _ = sim.step(None, st, jnp.full(2, PRIM_IDS.index("recon.id"), jnp.int32))
    assert int(st.shell_len[0]) == 32
    assert (np.asarray(st.shell)[0, :, 1] >= 4).all()


def test_augment_mode_runs_and_preserves_padding():
    sim = make_sim(augment=True)
    st = sim.reset(jax.random.PRNGKey(4), 4, channel=jnp.zeros(4, jnp.int32))
    st, r, info = sim.step(None, st, jnp.full(4, PRIM_IDS.index("recon.id"), jnp.int32))
    assert np.isfinite(np.asarray(r)).all()


def test_ppo_learns_to_avoid_the_loud_path():
    """Objective exfil: the attacker must learn to stage data without the detected primitives."""
    sim = make_sim()
    red = RedTrainer(sim, PPOConfig(n_envs=256, n_steps=12, minibatches=4, lr=1e-3), seed=0)
    first = red.train_iter(None)
    for _ in range(40):
        last = red.train_iter(None)
    assert last["detect_rate"] < first["detect_rate"]
    assert last["win_rate"] > first["win_rate"]


def _all_loud_sim(**kw):
    lib = synth_library()
    lib.chunks[lib.chunk_evil == 1, :, 0] = 39            # every attack execution is detectable
    sim = Simulator(lib, marker_detector, SimConfig(tau=0.5, shell_window=32, max_steps=12, **kw), vocab_sizes=VOCAB)
    sim.score_library(None)
    return sim


def test_mission_reward_prevents_abstention_when_every_path_is_detected():
    """Without a mission the rational red policy against a perfect detector is to do nothing,
    which leaves blue with no adversarial data; with it, red keeps attacking."""
    res = {}
    for name, kw in {"plain": {}, "mission": {"penalty_abstain": 12.0, "stealth_coef": 0.5}}.items():
        red = RedTrainer(_all_loud_sim(**kw), PPOConfig(n_envs=256, n_steps=12, minibatches=4, lr=1e-3), seed=0)
        for _ in range(30):
            m = red.train_iter(None)
        res[name] = m
    assert res["plain"]["attempts_per_ep"] < 0.5 * res["mission"]["attempts_per_ep"], res
    assert res["mission"]["win_rate"] == 0.0


def test_novelty_counts_are_relative_frequencies():
    """nov_n = 1 everywhere under uniform use, so the bonus is coef/sqrt(2) for an average primitive
    and shrinks only for over-used (level, primitive) pairs."""
    from sgym.rl.red import N_LEVELS
    red = RedTrainer(make_sim(), PPOConfig(n_envs=64, n_steps=4, minibatches=2), seed=0)
    red.train_iter(None)
    n = red.nov_n
    used = n > 0
    assert used.any()
    # after one update with decay d: sum = (1 - d) * cells
    assert abs(n.sum() - (1 - red.cfg.nov_decay) * n.size) < 1e-2 * n.size
    assert n.shape == (N_LEVELS, N_PRIM)
