import json

import numpy as np
import pytest

from velmind.schema import MAX_FRAMES, N_BANDS, N_COMP, Utterance
from velmind.utterance import UtteranceCodec, encode_utterance, frame_stats

VOCAB = [f"w{i}" for i in range(40)]


def make(n=40, **kw):
    return UtteranceCodec([f"w{i}" for i in range(n)], seed=kw.pop("seed", 3), **kw)


def test_round_trip_noise_free():
    c = make()
    rng = np.random.default_rng(0)
    for _ in range(50):
        T = int(rng.integers(1, MAX_FRAMES + 1))
        toks = [VOCAB[i] for i in rng.integers(0, len(VOCAB), T)]
        fr = c.encode(toks)
        assert fr.shape == (T, N_BANDS, N_COMP)
        res = c.decode(fr)
        assert res.tokens == toks
        assert np.all(res.cosine > 0.999)
        assert np.allclose(res.amplitude, 1.0, atol=1e-5)


def test_codebook_unit_norm_sparse_and_incoherent():
    c = make(40, active_bands=3)
    cb = c.codebook.reshape(40, -1)
    assert np.allclose(np.linalg.norm(cb, axis=1), 1.0, atol=1e-5)
    # al più 3 bande attive per parola
    active = (np.abs(c.codebook).sum(axis=2) > 0).sum(axis=1)
    assert active.max() <= 3
    assert c.max_coherence() < 0.6
    # parole diverse -> codeword diversi
    assert len({tuple(np.round(r, 5)) for r in cb}) == 40


def test_amplitude_scales_frames_not_decision():
    c = make(10, amplitude=3.0)
    fr = c.encode(["w1", "w2"])
    assert np.allclose(np.linalg.norm(fr.reshape(2, -1), axis=1), 3.0, atol=1e-5)
    assert c.decode(fr).tokens == ["w1", "w2"]
    assert np.allclose(c.decode(fr).amplitude, 1.0, atol=1e-5)


def test_error_rate_monotone_in_noise():
    c = make(40)
    rng = np.random.default_rng(1)
    n = 4000
    ix = rng.integers(0, 40, n)
    fr = c.codebook[ix]
    rates = []
    for sigma in (0.02, 0.1, 0.2, 0.35, 0.6):
        noisy = fr + rng.standard_normal(fr.shape).astype(np.float32) * sigma
        res = c.decode(noisy)
        pred = np.array([c.index(t) for t in res.tokens])
        rates.append(float(np.mean(pred != ix)))
    assert rates[0] == 0.0
    assert all(b >= a - 0.005 for a, b in zip(rates, rates[1:])), rates
    assert rates[-1] > rates[1] + 0.05


def test_union_bound_dominates_empirical_error():
    c = make(40)
    rng = np.random.default_rng(2)
    sigma = 0.3
    ix = rng.integers(0, 40, 6000)
    noisy = c.codebook[ix] + rng.standard_normal((6000, N_BANDS, N_COMP)).astype(np.float32) * sigma
    pred = np.array([c.index(t) for t in c.decode(noisy).tokens])
    emp = np.mean(pred != ix)
    bound = c.word_error_bound(sigma).mean()
    assert emp <= bound + 0.01
    assert emp > 0.2 * bound  # il limite non è vuoto


def test_capacity_decreases_with_noise():
    c = make(60)
    caps = [c.capacity(s, 0.01) for s in (0.01, 0.08, 0.15, 0.3, 0.6)]
    assert caps[0] == 60
    assert all(b <= a for a, b in zip(caps, caps[1:]))
    assert caps[-1] < caps[0]
    # più parole a parità di rumore -> codeword più vicini -> meno parole affidabili in proporzione
    small = make(8)
    assert small.capacity(0.15, 0.01) / 8 >= c.capacity(0.15, 0.01) / 60


def test_two_speakers_superposition():
    c = make(40)
    a = c.encode(["w3", "w7", "w9"])
    b = 0.6 * c.encode(["w11", "w7", "w20"])
    layers = c.decode_layers(a + b, max_layers=2)
    assert len(layers) == 3
    got = [[w for w, _, _ in L] for L in layers]
    assert got[0] == ["w3", "w11"]
    assert set(got[2]) == {"w9", "w20"}
    # ampiezze relative ~ 1 e 0.6
    assert abs(layers[0][0][1] - 1.0) < 1e-6 and abs(layers[0][1][1] - 0.6) < 1e-6
    # stessa parola nello stesso frame: una sola parola con ampiezza ~1.6
    assert [w for w, _, _ in layers[1]] == ["w7"]
    assert abs(layers[1][0][1] - 1.6) < 1e-6


def test_layers_with_noise_recover_strong_speaker():
    c = make(40)
    rng = np.random.default_rng(5)
    ok = 0
    n = 300
    for _ in range(n):
        w1, w2 = rng.choice(40, 2, replace=False)
        fr = c.codebook[w1][None] + 0.5 * c.codebook[w2][None] + 0.05 * rng.standard_normal((1, N_BANDS, N_COMP))
        L = c.decode_layers(fr, max_layers=2)[0]
        names = {w for w, _, _ in L}
        ok += names == {c.vocab[w1], c.vocab[w2]}
    assert ok / n > 0.9


def test_silence_and_threshold():
    c = make(10)
    z = np.zeros((2, N_BANDS, N_COMP), dtype=np.float32)
    assert c.decode(z).tokens == [None, None]
    assert c.decode_layers(z) == [[], []]
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((50, N_BANDS, N_COMP)).astype(np.float32)
    res = c.decode(noise, min_cos=0.8)
    assert sum(t is None for t in res.tokens) > 45


def test_encode_utterance_and_errors():
    c = make(10)
    u = c.encode_utterance(7, 12, ["w1", "w2"], beta=0.4, theta=0.3, target=9)
    assert isinstance(u, Utterance)
    assert (u.agent_id, u.tick, u.beta, u.theta, u.target, u.tokens) == (7, 12, 0.4, 0.3, 9, ["w1", "w2"])
    assert u.frames.shape == (2, N_BANDS, N_COMP)
    u2 = encode_utterance(c, 7, 12, ["w1", "w2"], beta=0.4, theta=0.3, target=9)
    assert np.array_equal(u.frames, u2.frames)
    with pytest.raises(KeyError):
        c.encode(["nope"])
    with pytest.raises(ValueError):
        c.encode(["w1"] * (MAX_FRAMES + 1))
    assert c.encode([]).shape == (0, N_BANDS, N_COMP)


def test_deterministic_and_seed_dependent():
    a, b, d = make(20, seed=1), make(20, seed=1), make(20, seed=2)
    assert np.array_equal(a.codebook, b.codebook)
    assert not np.array_equal(a.codebook, d.codebook)


def test_serialization_and_stability_under_extend():
    c = make(20)
    d = json.loads(json.dumps(c.to_dict()))
    c2 = UtteranceCodec.from_dict(d)
    assert c2.vocab == c.vocab
    assert np.allclose(c2.codebook, c.codebook, atol=1e-7)
    assert np.array_equal(c2.encode(["w4", "w5"]), c.encode(["w4", "w5"]))
    before = c.codebook.copy()
    c2.extend(["new1", "new2"])
    assert np.array_equal(c2.codebook[:20], before)
    assert len(c2) == 22 and "new2" in c2
    with pytest.raises(ValueError):
        c2.extend(["new1"])
    with pytest.raises(ValueError):
        UtteranceCodec.from_dict({**d, "version": 99})


def test_frame_stats():
    fr = np.zeros((2, N_BANDS, N_COMP), dtype=np.float32)
    fr[0, 5, 1] = 2.0
    fr[1, 5, 2] = 1.0
    s = frame_stats(fr)
    assert s.dominant_band == 5 and s.centroid == pytest.approx(5.0) and s.spread == pytest.approx(0.0)
    assert s.total_power == pytest.approx(5.0)
    assert np.allclose(s.frame_power, [4.0, 1.0])
    assert s.comp_power.argmax() == 1
    fr2 = np.zeros((1, N_BANDS, N_COMP))
    fr2[0, 0, 0] = 1
    fr2[0, 7, 0] = 1
    s2 = frame_stats(fr2)
    assert s2.centroid == pytest.approx(3.5) and s2.spread == pytest.approx(3.5)
    sil = frame_stats(np.zeros((3, N_BANDS, N_COMP)))
    assert sil.centroid is None and sil.dominant_band is None and sil.total_power == 0.0
    assert frame_stats(fr[0]).band_power.shape == (N_BANDS,)
