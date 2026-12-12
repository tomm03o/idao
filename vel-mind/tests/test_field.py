import math
import time

import numpy as np
import pytest

from velmind.field import (
    FieldChannel,
    FieldConfig,
    emanation,
    emanation_leak_fraction,
    make_emanation_matrices,
)
from velmind.schema import N_BANDS, N_COMP, AgentState, TraceWrite, Utterance


def st(i, x, y, heading=0.0, sigma=0.0, sens=None, **kw):
    return AgentState(
        agent_id=i,
        x=x,
        y=y,
        heading=heading,
        noise_sigma=sigma,
        band_sensitivity=tuple(sens) if sens is not None else (1.0,) * N_BANDS,
        **kw,
    )


def ones(T=1, v=1.0):
    return np.full((T, N_BANDS, N_COMP), v, dtype=np.float32)


def utt(i, frames, tick=0, beta=0.0, theta=0.0):
    return Utterance(agent_id=i, tick=tick, frames=frames, beta=beta, theta=theta)


def cfg(**kw):
    base = dict(r0=6.0, v=1000.0, p=2.0, alpha=0.01, seed=7, cutoff_threshold=1e-4, min_gain=0.0)
    base.update(kw)
    return FieldConfig(**base)


def states(*ss):
    return {s.agent_id: s for s in ss}


def only(heard, i, via="air"):
    sig = [h for h in heard.get(i, []) if h.via == via]
    assert len(sig) == 1, (i, via, heard.get(i))
    return sig[0]


# ---------------------------------------------------------------------------
# Fisica
# ---------------------------------------------------------------------------
def test_distance_attenuation_law():
    ch = FieldChannel(cfg())
    ds = [2.0, 3.0, 6.0, 12.0, 18.0, 30.0]
    ss = states(st(0, 100.0, 100.0), *[st(k + 1, 100.0 + d, 100.0) for k, d in enumerate(ds)])
    ch.emit(0, {0: utt(0, ones())}, ss)
    heard = ch.receive(0, ss)
    assert 0 not in heard  # non sente se stesso
    for k, d in enumerate(ds):
        y = only(heard, k + 1).frames
        assert np.allclose(y, 1.0 / (1.0 + (d / 6.0) ** 2), rtol=1e-5), d


def test_exact_delay():
    ch = FieldChannel(cfg(v=2.0))
    # d=6 -> ritardo 3 ; d=4 -> 2 ; d=3 -> round(1.5)=2 (mezzo-in-su)
    ss = states(st(0, 50.0, 50.0), st(1, 56.0, 50.0), st(2, 50.0, 54.0), st(3, 47.0, 50.0))
    ch.emit(10, {0: utt(0, ones(2), tick=10)}, ss)
    arrivals = {}
    for t in range(10, 16):
        h = ch.receive(t, ss)
        for j in (1, 2, 3):
            if j in h:
                arrivals.setdefault(j, []).append(t)
                assert h[j][0].frames.shape == (2, N_BANDS, N_COMP)
    assert arrivals == {1: [13], 2: [12], 3: [12]}


def test_directionality_beta1_and_beta0():
    d = 4.0
    ang = [0.0, math.pi, math.pi / 3, math.pi / 2, -math.pi / 3]
    ls = [st(k + 1, 100 + d * math.cos(a), 100 + d * math.sin(a)) for k, a in enumerate(ang)]
    att = 1.0 / (1.0 + (d / 6.0) ** 2)
    # beta=1, p=2, lobo verso theta=0 (heading 0)
    ch = FieldChannel(cfg())
    ss = states(st(0, 100.0, 100.0), *ls)
    ch.emit(0, {0: utt(0, ones(), beta=1.0, theta=0.0)}, ss)
    h = ch.receive(0, ss)
    exp = [1.0, 0.0, 0.25, 0.0, 0.25]
    for k, e in enumerate(exp):
        if e == 0.0:
            assert (k + 1) not in h or np.allclose(h[k + 1][0].frames, 0.0, atol=1e-6)
        else:
            assert np.allclose(only(h, k + 1).frames, e * att, rtol=1e-4), k
    # beta=0: omnidirezionale
    ch = FieldChannel(cfg())
    ch.emit(0, {0: utt(0, ones(), beta=0.0, theta=1.0)}, ss)
    h = ch.receive(0, ss)
    for k in range(len(ang)):
        assert np.allclose(only(h, k + 1).frames, att, rtol=1e-4)
    # lobo ruotato con heading + theta
    ss2 = states(st(0, 100.0, 100.0, heading=0.5), *ls)
    ch = FieldChannel(cfg())
    ch.emit(0, {0: utt(0, ones(), beta=1.0, theta=math.pi / 2 - 0.5)}, ss2)  # direzione mondo = pi/2
    h = ch.receive(0, ss2)
    assert np.allclose(only(h, 4).frames, att, rtol=1e-4)  # listener a pi/2
    # beta intermedio
    ch = FieldChannel(cfg(p=1.0))
    ch.emit(0, {0: utt(0, ones(), beta=0.5, theta=0.0)}, ss)
    h = ch.receive(0, ss)
    assert np.allclose(only(h, 3).frames, (0.5 + 0.5 * math.cos(math.pi / 3)) * att, rtol=1e-4)
    assert np.allclose(only(h, 2).frames, 0.5 * att, rtol=1e-4)  # dietro: solo la parte omni


def test_linear_superposition_and_frame_alignment():
    rng = np.random.default_rng(0)
    fa = rng.standard_normal((2, N_BANDS, N_COMP)).astype(np.float32)
    fb = rng.standard_normal((3, N_BANDS, N_COMP)).astype(np.float32)
    sens = rng.uniform(0.5, 1.5, N_BANDS)
    ss = states(st(0, 10.0, 10.0), st(1, 17.0, 10.0), st(2, 12.0, 18.0, sens=sens))
    both = FieldChannel(cfg())
    both.emit(0, {0: utt(0, fa), 1: utt(1, fb)}, ss)
    y = only(both.receive(0, ss), 2).frames
    ca, cb = FieldChannel(cfg()), FieldChannel(cfg())
    ca.emit(0, {0: utt(0, fa)}, ss)
    cb.emit(0, {1: utt(1, fb)}, ss)
    ya, yb = only(ca.receive(0, ss), 2).frames, only(cb.receive(0, ss), 2).frames
    assert y.shape == (3, N_BANDS, N_COMP)
    exp = np.zeros_like(y)
    exp[:2] += ya
    exp += yb
    assert np.allclose(y, exp, atol=1e-5)
    # la sensibilità di banda dell'ascoltatore moltiplica banda per banda
    d = math.hypot(2.0, 8.0)
    ref = fa * (1.0 / (1 + (d / 6.0) ** 2)) * sens[None, :, None]
    assert np.allclose(ya, ref, atol=1e-5)


class TwoZone:
    """x < 10: aria (assorbimento 0); x >= 10: acqua che smorza le bande alte."""

    ABS = np.array([0, 0, 0, 0, 0.01, 0.02, 0.04, 0.08], dtype=np.float32)

    def band_absorption(self, x, y):
        return self.ABS if x >= 10.0 else np.zeros(N_BANDS, dtype=np.float32)


class TwoZoneMany(TwoZone):
    def band_absorption_many(self, xs, ys):
        return np.where((np.asarray(xs) >= 10.0)[:, None], self.ABS[None, :], 0.0).astype(np.float32)


@pytest.mark.parametrize("terrain_cls", [TwoZone, TwoZoneMany])
def test_terrain_absorption_per_band(terrain_cls):
    ss = states(st(0, 5.0, 5.0), st(1, 25.0, 5.0), st(2, 9.0, 5.0))
    free = FieldChannel(cfg())
    wet = FieldChannel(cfg(), terrain=terrain_cls())
    for c in (free, wet):
        c.emit(0, {0: utt(0, ones())}, ss)
    yf, yw = only(free.receive(0, ss), 1).frames[0, :, 0], only(wet.receive(0, ss), 1).frames[0, :, 0]
    # 15 celle di acqua lungo il percorso (x da 10 a 25)
    assert np.allclose(yw / yf, np.exp(-15.0 * TwoZone.ABS), rtol=2e-3)
    assert yw[7] < 0.35 * yw[0]  # le bande alte sono smorzate più delle basse
    # ascoltatore tutto in aria: nessuna differenza
    hf = FieldChannel(cfg()); hf.emit(0, {0: utt(0, ones())}, ss)
    hw = FieldChannel(cfg(), terrain=terrain_cls()); hw.emit(0, {0: utt(0, ones())}, ss)
    assert np.allclose(only(hf.receive(0, ss), 2).frames, only(hw.receive(0, ss), 2).frames, rtol=1e-5)


def test_terrain_fine_integration_off_grid():
    # percorso obliquo: confronto con integrale numerico fine
    t = TwoZone()
    ss = states(st(0, 4.3, 2.1), st(1, 31.7, 14.9))
    c = FieldChannel(cfg(), terrain=t)
    c.emit(0, {0: utt(0, ones())}, ss)
    y = only(c.receive(0, ss), 1).frames[0, :, 0]
    d = math.hypot(27.4, 12.8)
    xs = 4.3 + 27.4 * (np.arange(200000) + 0.5) / 200000
    wet_len = d * float(np.mean(xs >= 10.0))
    exp = np.exp(-wet_len * TwoZone.ABS) / (1 + (d / 6.0) ** 2)
    assert np.allclose(y, exp, rtol=0.05)


def test_noise_zero_mean_and_variance():
    sigma = 0.3
    n_l, n_t = 100, 100
    ls = [st(k + 1, 200.0 + 3.0 * math.cos(2 * math.pi * k / n_l), 200.0 + 3.0 * math.sin(2 * math.pi * k / n_l), sigma=sigma) for k in range(n_l)]
    ss = states(st(0, 200.0, 200.0), *ls)
    ch = FieldChannel(cfg())
    vals = []
    for t in range(n_t):
        ch.emit(t, {0: utt(0, np.zeros((1, N_BANDS, N_COMP), dtype=np.float32), tick=t)}, ss)
        h = ch.receive(t, ss)
        for j in range(1, n_l + 1):
            vals.append(only(h, j).frames.ravel())
    v = np.concatenate(vals)
    assert abs(v.mean()) < 4 * sigma / math.sqrt(v.size)
    assert v.var() == pytest.approx(sigma**2, rel=0.02)
    # i listener non sono correlati tra loro (stesso tick)
    m = np.stack(vals[:n_l])
    corr = np.corrcoef(m[:, 0], m[:, 1])[0, 1]
    assert abs(corr) < 0.4


def test_base_noise_adds_in_quadrature():
    ls = [st(k + 1, 300.0 + 2.0 + 0.01 * k, 300.0, sigma=0.3) for k in range(400)]
    ss = states(st(0, 300.0, 300.0), *ls)
    ch = FieldChannel(cfg(base_noise=0.4))
    ch.emit(0, {0: utt(0, np.zeros((1, N_BANDS, N_COMP), dtype=np.float32))}, ss)
    h = ch.receive(0, ss)
    v = np.concatenate([only(h, k + 1).frames.ravel() for k in range(400)])
    assert v.std() == pytest.approx(0.5, rel=0.03)


def test_determinism_independent_of_call_order():
    rng = np.random.default_rng(3)
    ids = list(range(40))
    pos = {i: (float(rng.uniform(0, 30)), float(rng.uniform(0, 30))) for i in ids}
    fr = {i: rng.standard_normal((2, N_BANDS, N_COMP)).astype(np.float32) for i in ids[:10]}

    def run(order_states, order_utts, seed=7):
        ss = {i: st(i, *pos[i], sigma=0.2) for i in order_states}
        ch = FieldChannel(cfg(seed=seed))
        ch.emit(5, {i: utt(i, fr[i], tick=5) for i in order_utts}, ss)
        return ch.receive(5, ss)

    a = run(ids, ids[:10])
    b = run(ids[::-1], ids[:10][::-1])
    assert a.keys() == b.keys() and len(a) > 20
    for j in a:
        assert len(a[j]) == len(b[j])
        for x, y in zip(a[j], b[j]):
            assert np.allclose(x.frames, y.frames, atol=1e-6) and x.power == pytest.approx(y.power)
    c = run(ids, ids[:10], seed=8)
    j = next(iter(a))
    assert not np.allclose(a[j][0].frames, c[j][0].frames)
    # il rumore dipende dal tick
    ss = {i: st(i, *pos[i], sigma=0.2) for i in ids}
    ch = FieldChannel(cfg())
    zero = np.zeros((1, N_BANDS, N_COMP), dtype=np.float32)
    ch.emit(1, {0: utt(0, zero)}, ss); h1 = ch.receive(1, ss)
    ch.emit(2, {0: utt(0, zero)}, ss); h2 = ch.receive(2, ss)
    k = next(iter(h1))
    assert not np.allclose(h1[k][0].frames, h2[k][0].frames)


def test_speech_energy_cost():
    ch = FieldChannel(cfg(alpha=0.02, beam_cost=0.5))
    ss = states(st(0, 5.0, 5.0), st(1, 8.0, 5.0, tx_gain=2.0), st(2, 9.0, 9.0, alive=False))
    f = np.random.default_rng(0).standard_normal((3, N_BANDS, N_COMP)).astype(np.float32)
    e = ch.emit(0, {0: utt(0, f), 1: utt(1, f, beta=1.0), 2: utt(2, f)}, ss)
    assert e[0] == pytest.approx(0.02 * float(np.sum(f.astype(np.float64) ** 2)), rel=1e-6)
    assert e[1] == pytest.approx(0.02 * 1.5 * 4.0 * float(np.sum(f.astype(np.float64) ** 2)), rel=1e-5)
    assert 2 not in e  # morto: non emette
    with pytest.raises(ValueError):
        ch.emit(1, {0: Utterance(agent_id=0, tick=1, tokens=["a"])}, ss)
    with pytest.raises(KeyError):
        ch.emit(1, {99: utt(99, f)}, ss)


def test_dead_do_not_receive_and_larvae_do():
    ss = states(st(0, 5.0, 5.0), st(1, 9.0, 5.0, alive=False), st(2, 5.0, 9.0, stage="larva"))
    ch = FieldChannel(cfg())
    ch.emit(0, {0: utt(0, ones())}, ss)
    h = ch.receive(0, ss)
    assert 1 not in h and 2 in h
    # morto durante il volo: non riceve
    ss = states(st(0, 5.0, 5.0), st(1, 9.0, 5.0))
    ch = FieldChannel(cfg(v=2.0))
    ch.emit(0, {0: utt(0, ones())}, ss)
    ss[1].alive = False
    ch.invalidate()
    assert 1 not in ch.receive(2, ss)


def test_cutoff_radius_and_min_gain():
    c = FieldConfig(r0=5.0, cutoff_threshold=0.04, v=1000.0)
    assert c.radius == pytest.approx(5.0 * math.sqrt(24.0))
    ss = states(st(0, 0.0, 0.0), st(1, c.radius - 0.1, 0.0), st(2, c.radius + 0.1, 0.0))
    ch = FieldChannel(c)
    ch.emit(0, {0: utt(0, ones())}, ss)
    h = ch.receive(0, ss)
    assert 1 in h and 2 not in h
    ch = FieldChannel(FieldConfig(r0=5.0, v=1000.0, min_gain=0.5))
    ss = states(st(0, 0.0, 0.0), st(1, 4.0, 0.0), st(2, 8.0, 0.0))
    ch.emit(0, {0: utt(0, ones())}, ss)
    h = ch.receive(0, ss)
    assert 1 in h and 2 not in h  # a(8)=0.28 < 0.5, a(4)=0.61


def test_contact_vs_air():
    sigma = 0.5
    cfg_ = cfg(contact_range=1.5, contact_noise_factor=0.1)
    zero = np.zeros((1, N_BANDS, N_COMP), dtype=np.float32)
    n = 300
    ls_touch = [st(k + 1, 500.0 + 1.0, 500.0 + 0.001 * k, sigma=sigma) for k in range(n)]
    ls_air = [st(1000 + k, 500.0 + 4.0, 500.0 + 0.001 * k, sigma=sigma) for k in range(n)]
    ss = states(st(0, 500.0, 500.0), *ls_touch, *ls_air)
    ch = FieldChannel(cfg_)
    ch.emit(0, {0: utt(0, zero)}, ss)
    h = ch.receive(0, ss)
    vt = np.concatenate([only(h, k + 1, "touch").frames.ravel() for k in range(n)])
    va = np.concatenate([only(h, 1000 + k, "air").frames.ravel() for k in range(n)])
    assert vt.std() == pytest.approx(0.05, rel=0.05)
    assert va.std() == pytest.approx(0.5, rel=0.05)
    assert all(not any(s.via == "air" for s in h[k + 1]) for k in range(n))  # a contatto niente aria dalla stessa sorgente
    # nessuna attenuazione né ritardo a contatto
    c2 = FieldChannel(cfg(v=0.5, contact_range=1.5))
    ss2 = states(st(0, 5.0, 5.0), st(1, 6.0, 5.0))
    c2.emit(0, {0: utt(0, ones(), beta=0.0)}, ss2)
    s = only(c2.receive(0, ss2), 1, "touch")
    assert np.allclose(s.frames, 1.0) and s.via == "touch"


def test_source_hint_dominant_source():
    ss = states(st(0, 50.0, 50.0), st(1, 50.0, 60.0), st(9, 60.0, 50.0, heading=math.pi / 2))
    ch = FieldChannel(cfg())
    # 0 parla forte (ampiezza 1), 1 debole (0.1): sorgente dominante = 0, a est del listener 9... 9 è a est di 0
    ch.emit(0, {0: utt(0, ones()), 1: utt(1, ones(v=0.1))}, ss)
    s = only(ch.receive(0, ss), 9)
    # direzione mondo ascoltatore->sorgente 0: pi ; heading pi/2 -> relativo pi/2
    assert s.source_hint == pytest.approx(math.pi / 2, abs=1e-6)
    # sorgenti ugualmente forti: nessuna dominante -> hint None
    ss = states(st(0, 50.0, 50.0), st(1, 60.0, 60.0), st(9, 55.0, 55.0))
    ch = FieldChannel(cfg())
    ch.emit(0, {0: utt(0, ones()), 1: utt(1, ones())}, ss)
    assert only(ch.receive(0, ss), 9).source_hint is None
    # SNR troppo basso: hint None
    ss = states(st(0, 50.0, 50.0), st(9, 55.0, 50.0, sigma=5.0))
    ch = FieldChannel(cfg())
    ch.emit(0, {0: utt(0, ones())}, ss)
    assert only(ch.receive(0, ss), 9).source_hint is None


def test_receive_consumes_and_memory_bounded():
    rng = np.random.default_rng(1)
    ss = {i: st(i, float(rng.uniform(0, 40)), float(rng.uniform(0, 40))) for i in range(30)}
    ch = FieldChannel(cfg(v=3.0))
    for t in range(60):
        ch.emit(t, {0: utt(0, ones(2), tick=t), 5: utt(5, ones(1), tick=t)}, ss)
        ch.receive(t, ss)
        assert ch.in_flight() <= 2 * len(ss) * (cfg(v=3.0).max_delay + 1) + 1
    h = ch.receive(59, ss)
    assert h == {}  # già consumato
    assert len(ch._voice.by_tick) <= cfg(v=3.0).max_delay + 1


def test_matches_bruteforce_reference():
    rng = np.random.default_rng(11)
    N = 40
    heading = rng.uniform(-math.pi, math.pi, N)
    ss = {
        i: st(i, float(rng.uniform(0, 30)), float(rng.uniform(0, 30)), heading=float(heading[i]), sens=rng.uniform(0.4, 1.6, N_BANDS))
        for i in range(N)
    }
    speakers = list(range(0, N, 3))
    T = {i: int(rng.integers(1, 5)) for i in speakers}
    fr = {i: rng.standard_normal((T[i], N_BANDS, N_COMP)).astype(np.float32) for i in speakers}
    beta = {i: float(rng.uniform(0, 1)) for i in speakers}
    th = {i: float(rng.uniform(-math.pi, math.pi)) for i in speakers}
    c = cfg(r0=5.0, v=3.0, p=3.0, contact_range=0.0, terrain_cache_ticks=1)
    ch = FieldChannel(c)
    ch.emit(0, {i: Utterance(agent_id=i, tick=0, frames=fr[i], beta=beta[i], theta=th[i]) for i in speakers}, ss)
    ref: dict[tuple[int, int], np.ndarray] = {}
    for i in speakers:
        for j in range(N):
            if i == j:
                continue
            dx, dy = ss[j].x - ss[i].x, ss[j].y - ss[i].y
            d = math.hypot(dx, dy)
            g = (1 - beta[i]) + beta[i] * max(math.cos(math.atan2(dy, dx) - (ss[i].heading + th[i])), 0.0) ** 3
            a = g * np.asarray(ss[j].band_sensitivity) / (1 + (d / 5.0) ** 2)
            delay = int(math.floor(d / 3.0 + 0.5))
            acc = ref.setdefault((delay, j), np.zeros((4, N_BANDS, N_COMP)))
            acc[: T[i]] += a[None, :, None] * fr[i]
    got = {}
    for t in range(0, 20):
        for j, lst in ch.receive(t, ss).items():
            assert len(lst) == 1
            got[(t, j)] = lst[0].frames
    assert set(got) == {k for k in ref if np.abs(ref[k]).max() > 0}
    for k, y in got.items():
        r = ref[k][: y.shape[0]]
        assert np.allclose(y, r, atol=1e-5), k


def test_larger_n_scaling_and_timing():
    rng = np.random.default_rng(0)
    N = 2000
    world = 256.0
    ss = {i: st(i, float(rng.uniform(0, world)), float(rng.uniform(0, world)), heading=float(rng.uniform(-3, 3)), sigma=0.05) for i in range(N)}
    ch = FieldChannel(FieldConfig(r0=6.0, v=8.0, seed=1))
    speakers = list(range(0, N, 20))  # 5%
    fr = {i: rng.standard_normal((8, N_BANDS, N_COMP)).astype(np.float32) for i in speakers}
    times = []
    n_heard = 0
    for t in range(6):
        ss_t = dict(ss)  # nuovo oggetto per tick, come farebbe il mondo
        t0 = time.perf_counter()
        ch.emit(t, {i: utt(i, fr[i], tick=t, beta=0.3) for i in speakers}, ss_t)
        h = ch.receive(t, ss_t)
        times.append(time.perf_counter() - t0)
        n_heard += len(h)
    steady = float(np.median(times[2:]))
    print(f"\n[timing] N={N} S={len(speakers)} T=8: mediana {steady * 1e3:.1f} ms/tick (tutti: {[round(x*1e3,1) for x in times]}), ascoltatori/tick ~{n_heard/6:.0f}")
    assert n_heard > 0
    assert steady < 0.3  # soglia larga anti-flake (CPU condivisa); il target di progetto è ~100 ms


def test_blas_limit_is_optional_and_does_not_change_results(monkeypatch):
    import velmind.field as fld

    rng = np.random.default_rng(4)
    ss = {i: st(i, float(rng.uniform(0, 25)), float(rng.uniform(0, 25)), sigma=0.1) for i in range(30)}
    fr = {i: rng.standard_normal((2, N_BANDS, N_COMP)).astype(np.float32) for i in (0, 7, 9)}

    def run(**kw):
        ch = FieldChannel(cfg(v=3.0, **kw))
        ch.emit(0, {i: utt(i, fr[i]) for i in fr}, ss)
        return {t: ch.receive(t, ss) for t in range(0, 8)}

    base = run()
    monkeypatch.setattr(fld, "_threadpool_limits", None)
    alt = run()
    alt2 = run(blas_threads=None)
    for t in base:
        assert base[t].keys() == alt[t].keys() == alt2[t].keys()
        for j in base[t]:
            assert np.array_equal(base[t][j][0].frames, alt[t][j][0].frames)
            assert np.array_equal(base[t][j][0].frames, alt2[t][j][0].frames)


# ---------------------------------------------------------------------------
# Tracce
# ---------------------------------------------------------------------------
def test_traces_decay_with_expected_half_life():
    lam = 0.05
    ch = FieldChannel(cfg(trace_decay=lam, trace_grid=(32, 32)))
    ss = states(st(0, 10.5, 10.5))
    fr = np.random.default_rng(0).standard_normal((N_BANDS, N_COMP)).astype(np.float32)
    cost = ch.write_traces(0, [TraceWrite(agent_id=0, tick=0, frame=fr, strength=2.0)], ss)
    assert cost[0] == pytest.approx(0.01 * 4.0 * float(np.sum(fr.astype(np.float64) ** 2)), rel=1e-5)
    a0 = ch.trace_at(0, 10.5, 10.5)
    assert np.allclose(a0, 2.0 * fr, atol=1e-6)
    half = math.log(2.0) / lam
    assert np.allclose(ch.trace_at(int(round(half)), 10.5, 10.5), a0 * math.exp(-lam * round(half)), rtol=1e-4)
    assert np.linalg.norm(ch.trace_at(14, 10.5, 10.5)) / np.linalg.norm(a0) == pytest.approx(0.5, abs=0.02)
    # scritture successive si sommano con il decadimento intermedio
    ch.write_traces(14, [TraceWrite(agent_id=0, tick=14, frame=fr, strength=1.0)], ss)
    assert np.allclose(ch.trace_at(14, 10.5, 10.5), a0 * math.exp(-lam * 14) + fr, rtol=1e-4, atol=1e-5)
    # altra cella: vuota
    assert np.allclose(ch.trace_at(14, 20.5, 20.5), 0.0)


def test_traces_survive_renormalisation_over_long_runs():
    ch = FieldChannel(cfg(trace_decay=0.05, trace_grid=(8, 8)))
    ss = states(st(0, 3.5, 3.5))
    fr = np.ones((N_BANDS, N_COMP), dtype=np.float32)
    ch.write_traces(0, [TraceWrite(0, 0, fr)], ss)
    ch.write_traces(5000, [TraceWrite(0, 5000, fr)], ss)  # exp(-250): oltre soglia di rinormalizzazione
    v = ch.trace_at(5000, 3.5, 3.5)
    assert np.allclose(v, 1.0, atol=1e-6) and np.isfinite(v).all()
    ch.write_traces(5010, [TraceWrite(0, 5010, fr)], ss)
    assert np.allclose(ch.trace_at(5010, 3.5, 3.5), 1.0 + math.exp(-0.5), rtol=1e-4)


def test_traces_are_readable_nearby_and_noise_scaled():
    ss = states(st(0, 10.5, 10.5), st(1, 10.9, 10.1, sigma=0.0), st(2, 11.5, 10.5), st(3, 15.5, 10.5), st(4, 10.2, 10.2, alive=False))
    ch = FieldChannel(cfg(trace_decay=0.1, trace_neighbor_weight=0.5, trace_grid=(32, 32)))
    fr = np.ones((N_BANDS, N_COMP), dtype=np.float32)
    ch.write_traces(0, [TraceWrite(0, 0, fr)], ss)
    h = ch.receive(0, ss)
    assert np.allclose(only(h, 1, "trace").frames, 1.0)  # stessa cella
    assert np.allclose(only(h, 2, "trace").frames, 0.5)  # cella adiacente, peso 0.5
    assert 3 not in h and 4 not in h
    assert only(h, 0, "trace").source_hint is None
    h5 = ch.receive(5, ss)
    assert np.allclose(only(h5, 1, "trace").frames, math.exp(-0.5), rtol=1e-5)


# ---------------------------------------------------------------------------
# Emanazioni
# ---------------------------------------------------------------------------
def test_emanation_matrices_and_formula():
    P1, Q1 = make_emanation_matrices(3, 1, d_model=64, d_state=4, dz=16)
    P2, Q2 = make_emanation_matrices(3, 1, 64, 4, 16)
    P3, _ = make_emanation_matrices(4, 1, 64, 4, 16)
    assert P1.shape == (16, 64) and Q1.shape == (16, 4)
    assert np.array_equal(P1, P2) and np.array_equal(Q1, Q2) and not np.array_equal(P1, P3)
    h = np.random.default_rng(0).standard_normal(64).astype(np.float32)
    u = np.array([1.0, 0.0, 0.5, -1.0], dtype=np.float32)
    z = emanation(0.2, P1, Q1, h, u)
    assert np.allclose(z, 0.2 * (P1 @ h + Q1 @ u), atol=1e-6)
    assert np.allclose(emanation(0.0, P1, Q1, h, u), 0.0)
    # componente nello spazio nullo non trapela, nello spazio delle righe sì
    _, s, vt = np.linalg.svd(P1.astype(np.float64))
    row = vt[0]
    null = vt[-1]
    assert emanation_leak_fraction(P1, null) < 1e-9
    assert emanation_leak_fraction(P1, row) == pytest.approx(1.0, abs=1e-9)
    assert 0.0 < emanation_leak_fraction(P1, row + null) < 1.0
    assert emanation_leak_fraction(P1, np.zeros(64)) == 0.0


def test_emanation_propagation_delay_sum_and_contact():
    dz = 6
    ss = states(st(0, 50.0, 50.0), st(1, 56.0, 50.0), st(2, 53.0, 54.0), st(3, 50.5, 50.0, sigma=0.5))
    z0 = np.arange(dz, dtype=np.float32) + 1
    z1 = -np.ones(dz, dtype=np.float32)
    ch = FieldChannel(cfg(v=2.0, contact_range=1.0))
    ch.emit_emanation(0, {0: z0, 1: z1}, ss)
    seen = {}
    for t in range(0, 6):
        r = ch.receive_emanations_detailed(t, ss)
        for j, lst in r.items():
            for s in lst:
                seen.setdefault(j, []).append((t, s))
    # ascoltatore 2 (d da 0: 5; d da 1: 5): ritardo round(2.5)=3 per entrambi -> un solo vettore (somma)
    assert [t for t, _ in seen[2]] == [3]
    att = 1.0 / (1 + (5.0 / 6.0) ** 2)
    assert np.allclose(seen[2][0][1].vec, att * (z0 + z1), atol=1e-5)
    assert seen[2][0][1].via == "air"
    # 1 sente 0 a d=6 -> ritardo 3
    assert [t for t, _ in seen[1]] == [3]
    assert np.allclose(seen[1][0][1].vec, z0 / (1 + 1.0), atol=1e-5)
    # 3 è a contatto con 0 (0.5): vettore completo a t=0, rumore ridotto
    s3 = [s for t, s in seen[3] if s.via == "touch"]
    assert len(s3) == 1 and np.allclose(s3[0].vec, z0, atol=0.3)
    assert abs(float(np.mean(s3[0].vec - z0))) < 0.2
    assert seen[3][0][0] == 0
    # versione semplice
    ch2 = FieldChannel(cfg(v=1000.0))
    ch2.emit_emanation(0, {0: z0}, ss)
    simple = ch2.receive_emanations(0, ss)
    assert isinstance(simple[1][0], np.ndarray) and simple[1][0].shape == (dz,)
    with pytest.raises(ValueError):
        ch2.emit_emanation(1, {0: z0, 1: np.ones(3, dtype=np.float32)}, ss)


def test_emanation_touch_noise_statistics():
    dz = 64
    n = 200
    ls = [st(k + 1, 100.5, 100.0 + 0.001 * k, sigma=0.5) for k in range(n)]
    ss = states(st(0, 100.0, 100.0), *ls)
    ch = FieldChannel(cfg(contact_range=1.0, contact_noise_factor=0.1))
    ch.emit_emanation(0, {0: np.zeros(dz, dtype=np.float32)}, ss)
    r = ch.receive_emanations(0, ss)
    v = np.concatenate([r[k + 1][0] for k in range(n)])
    assert v.std() == pytest.approx(0.05, rel=0.05)
