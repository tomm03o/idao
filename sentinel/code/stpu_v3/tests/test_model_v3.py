"""Test del modello v3: causalità del dispatch MoE, LUT della rete, conteggio parametri."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from stpu.tokenizer import BASE, NONE, PORT_CLASSES, N_FAM, net_id, FAMILIES
from stpu.v3.model import (
    DOMAIN_IDS, KEY_PORTS, NET_FAM_SIZE, NET_PORT_SIZE, V3_FIELDS, SentinelStageAV3MoE, V3MoEConfig,
    build_net_luts, estimate_v3_params,
)

VOCAB = {"event": 40, "dt": 52, "ret": 190, "pdir": 120, "pleaf": 120, "net_fam": NET_FAM_SIZE,
         "net_port": NET_PORT_SIZE, "flags": 80, "comm": 50, "uid": 8, "ns": 6, "tgt": 9}


def tiny(**kw):
    base = dict(vocab_sizes=VOCAB, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=2,
                d_expert=24, capacity_factor=0.5, dropout=0.0, ctx_vocab=0)
    base.update(kw)
    return V3MoEConfig(**base)


def rand_tokens(rng, B, L):
    cols = [rng.integers(BASE, VOCAB[f], size=(B, L)) for f in V3_FIELDS]
    return np.stack(cols, axis=-1).astype(np.int32)


def init(cfg, B=2, L=16):
    m = SentinelStageAV3MoE(cfg)
    tok = jnp.asarray(rand_tokens(np.random.default_rng(0), B, L))
    val = jnp.ones((B, L), bool)
    dom = jnp.full((B,), DOMAIN_IDS["beth"], jnp.int32)
    ctx = jnp.full((B,), BASE, jnp.int32)
    p = m.init(jax.random.PRNGKey(0), tok, val, dom, ctx, deterministic=True)["params"]
    return m, p


@pytest.mark.parametrize("deterministic", [True, False])
def test_logits_at_t_do_not_depend_on_future(deterministic):
    """Cambiare i token da t0 in poi non deve cambiare nessun logit alle posizioni < t0.

    capacity_factor=0.5 con L=32 forza gli scarti per capacità in training: è il caso che nella bozza
    di Gemini (scelta top-C sulla sequenza intera) faceva trapelare il futuro nel passato.
    """
    cfg = tiny()
    B, L, t0 = 3, 32, 20
    m, p = init(cfg, B, L)
    rng = np.random.default_rng(1)
    a = rand_tokens(rng, B, L)
    b = a.copy()
    b[:, t0:] = rand_tokens(rng, B, L)[:, t0:]
    val = jnp.ones((B, L), bool)
    dom = jnp.full((B,), DOMAIN_IDS["beth"], jnp.int32)
    ctx = jnp.full((B,), BASE, jnp.int32)
    ra = m.apply({"params": p}, jnp.asarray(a), val, dom, ctx, deterministic=deterministic,
                 rngs={"dropout": jax.random.PRNGKey(3)})
    rb = m.apply({"params": p}, jnp.asarray(b), val, dom, ctx, deterministic=deterministic,
                 rngs={"dropout": jax.random.PRNGKey(3)})
    for f in V3_FIELDS:
        np.testing.assert_allclose(np.asarray(ra[0][f][:, :t0]), np.asarray(rb[0][f][:, :t0]),
                                   atol=1e-5, err_msg=f"futuro -> passato nel campo {f}")
        np.testing.assert_allclose(np.asarray(ra[1][f][:, :t0]), np.asarray(rb[1][f][:, :t0]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(ra[4][:, :t0]), np.asarray(rb[4][:, :t0]), atol=1e-5)


def test_eval_has_no_capacity_drops_and_matches_dense_reference():
    """In eval (capacità = L) l'uscita MoE deve coincidere con il calcolo denso top-k."""
    from stpu.v3.model import SharedPlusRoutedMoE

    cfg = tiny(capacity_factor=0.25)
    B, L, D = 2, 24, cfg.d_model
    x = jnp.asarray(np.random.default_rng(5).normal(size=(B, L, D)).astype(np.float32))
    valid = jnp.ones((B, L), bool)
    mod = SharedPlusRoutedMoE(cfg)
    p = mod.init(jax.random.PRNGKey(1), x, valid, True)["params"]
    out, _, _ = mod.apply({"params": p}, x, valid, True)

    xs = np.asarray(x)
    router = np.asarray(p["router"]["kernel"])
    logit = xs @ router
    pr = np.exp(logit - logit.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
    silu = lambda z: z / (1 + np.exp(-z))
    g, u, d = (np.asarray(p[k]) for k in ("exp_gate", "exp_up", "exp_down"))
    ref = np.zeros_like(xs)
    for b in range(B):
        for t in range(L):
            idx = np.argsort(-pr[b, t])[: cfg.top_k]
            w = pr[b, t, idx] / pr[b, t, idx].sum()
            for e, we in zip(idx, w):
                ref[b, t] += we * ((silu(xs[b, t] @ g[e]) * (xs[b, t] @ u[e])) @ d[e])
    sh = (silu(xs @ np.asarray(p["sh_gate"]["kernel"])) * (xs @ np.asarray(p["sh_up"]["kernel"]))) @ np.asarray(p["sh_down"]["kernel"])
    np.testing.assert_allclose(np.asarray(out), ref + sh, atol=2e-4)


def test_net_luts_follow_port_class():
    fam_lut, port_lut = build_net_luts()
    assert port_lut.max() < NET_PORT_SIZE and fam_lut.max() < NET_FAM_SIZE
    # ogni porta nota ha uno slot proprio e distinto
    slots = {}
    for p in KEY_PORTS:
        nid = net_id("AF_INET", p)
        slots[p] = int(port_lut[nid])
        assert int(fam_lut[nid]) == BASE + FAMILIES["AF_INET"]
    assert len(set(slots.values())) == len(KEY_PORTS)
    # porte vicine ma non note non collidono con quelle note
    for p in (24, 26, 124, 442, 444, 8080 - 8080 + 700):
        s = int(port_lut[net_id("AF_INET", p)])
        assert s not in slots.values() or p in KEY_PORTS
    # nessuna porta, registrata, effimera, specials
    assert int(port_lut[net_id("AF_UNIX", None)]) == BASE
    assert len({int(port_lut[net_id("AF_INET", p)]) for p in (1024, 2048, 8080, 40000, 65000)}) >= 4
    assert int(port_lut[NONE]) == NONE and int(fam_lut[NONE]) == NONE
    # NTP (123) e HTTPS (443) distinguibili da SSH (22): la bozza li confondeva per off-by-one
    assert len({slots[22], slots[123], slots[443], slots[80]}) == 4


def test_param_estimate_matches_exact_count():
    for ctx in (0, 30):
        cfg = tiny(ctx_vocab=ctx)
        _, p = init(cfg)
        exact = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(p))
        assert exact == estimate_v3_params(cfg)["total"], (exact, estimate_v3_params(cfg))


def test_ctx_embedding_changes_output_only_when_enabled():
    cfg = tiny(ctx_vocab=30)
    m, p = init(cfg, 2, 16)
    tok = jnp.asarray(rand_tokens(np.random.default_rng(9), 2, 16))
    val = jnp.ones((2, 16), bool)
    dom = jnp.full((2,), DOMAIN_IDS["beth"], jnp.int32)
    r1 = m.apply({"params": p}, tok, val, dom, jnp.array([5, 6]), deterministic=True)
    r2 = m.apply({"params": p}, tok, val, dom, jnp.array([9, 6]), deterministic=True)
    assert not np.allclose(np.asarray(r1[0]["event"][0]), np.asarray(r2[0]["event"][0]))
    np.testing.assert_allclose(np.asarray(r1[0]["event"][1]), np.asarray(r2[0]["event"][1]), atol=1e-6)


def test_padding_does_not_change_valid_positions():
    cfg = tiny(capacity_factor=1.0)
    B, L, n = 2, 32, 20
    m, p = init(cfg, B, L)
    a = rand_tokens(np.random.default_rng(2), B, L)
    b = a.copy(); b[:, n:] = 0
    val = jnp.asarray(np.arange(L)[None, :] < n).repeat(B, 0)
    dom = jnp.full((B,), DOMAIN_IDS["beth"], jnp.int32)
    ctx = jnp.full((B,), BASE, jnp.int32)
    ra = m.apply({"params": p}, jnp.asarray(a), val, dom, ctx, deterministic=True)
    rb = m.apply({"params": p}, jnp.asarray(b), val, dom, ctx, deterministic=True)
    np.testing.assert_allclose(np.asarray(ra[0]["event"][:, :n]), np.asarray(rb[0]["event"][:, :n]), atol=1e-5)
