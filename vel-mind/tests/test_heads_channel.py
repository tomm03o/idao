"""Test del canale differenziabile torch (velmind.heads.channel_torch) e parità col canale numpy (velmind.field)."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from velmind.field import FieldChannel, FieldConfig  # noqa: E402
from velmind.heads import channel_torch as ch  # noqa: E402
from velmind.schema import AgentState, N_BANDS, N_COMP, Utterance  # noqa: E402

pytestmark = pytest.mark.torch

F64 = torch.float64


# ---------------------------------------------------------------------------
# attenuazione: valori noti a mano
# ---------------------------------------------------------------------------
def _t(*v, dtype=F64):
    return torch.tensor(v, dtype=dtype)


def test_attenuation_hand_computed_values():
    tau = torch.tensor([[0.8, 1.0, 0.5, 0.0, 1.0, 0.25, 0.9, 0.6]], dtype=F64)
    s = torch.tensor([[1.25, 1.0, 2.0, 1.0, 0.0, 1.0, 1.0, 0.5]], dtype=F64)
    # d=6, r0=3 -> 1/(1+4)=0.2 ; theta=pi/3 -> cos=0.5 ; beta=0.5, p=2 -> g=0.5+0.5*0.25=0.625
    a = ch.attenuation(_t(6.0), _t(math.pi / 3), _t(0.5), _t(2.0), 3.0, tau, s)
    expect = 0.625 * 0.2 * (tau * s)
    assert a.shape == (1, 8)
    assert torch.allclose(a, expect, atol=1e-12)
    assert a[0, 0].item() == pytest.approx(0.625 * 0.2 * 0.8 * 1.25)  # = 0.125
    assert a[0, 3].item() == 0.0 and a[0, 4].item() == 0.0  # tau=0 o s=0 azzera la banda


@pytest.mark.parametrize(
    "d,theta,beta,p,r0,expected",
    [
        (0.0, 0.0, 1.0, 2.0, 4.0, 1.0),  # d=0, nel lobo: guadagno 1
        (3.0, 0.0, 1.0, 5.0, 3.0, 0.5),  # d=r0: 1/2
        (3.0, 0.0, 0.0, 3.0, 3.0, 0.5),  # beta=0: omnidirezionale, qualunque theta
        (3.0, 2.5, 0.0, 3.0, 3.0, 0.5),
        (1.0, math.pi, 1.0, 2.0, 1.0, 0.0),  # dietro, beta=1: esattamente 0 (nessun lobo posteriore)
        (1.0, math.pi, 0.4, 3.0, 1.0, 0.5 * 0.6),  # dietro, beta=0.4: solo la parte omni (p dispari: niente segno negativo)
        (2.0, math.pi / 3, 1.0, 1.0, 2.0, 0.5 * 0.5),  # cos=0.5, p=1, geo=1/2
        (4.0, -math.pi / 3, 1.0, 3.0, 2.0, 0.125 * 0.2),  # theta negativo, simmetrico; cos^3=0.125; geo=1/5
        (3.0, math.pi / 2, 1.0, 0.0, 3.0, 0.5),  # p=0: lobo pieno (0^0=1) come in field.py
    ],
)
def test_attenuation_scalar_cases(d, theta, beta, p, r0, expected):
    one = torch.ones(1, 8, dtype=F64)
    a = ch.attenuation(_t(d), _t(theta), _t(beta), _t(p), r0, one, one)
    assert a.shape == (1, 8)
    assert a[0].tolist() == pytest.approx([expected] * 8, abs=1e-12)


def test_attenuation_broadcast_shapes_and_directivity_symmetry():
    B, S = 3, 2
    d = torch.rand(B, S, dtype=F64) * 5
    th = torch.rand(B, S, dtype=F64) * 6 - 3
    beta, p = torch.rand(B, S, dtype=F64), torch.rand(B, S, dtype=F64) * 3 + 1
    tau, s = torch.rand(B, S, 8, dtype=F64), torch.rand(B, 1, 8, dtype=F64)
    a = ch.attenuation(d, th, beta, p, 4.0, tau, s)
    assert a.shape == (B, S, 8)
    assert torch.allclose(ch.directivity(th, beta, p), ch.directivity(-th, beta, p))  # solo cos(theta)
    assert torch.allclose(ch.directivity(th, beta, p), ch.directivity(th + 2 * math.pi, beta, p), atol=1e-10)
    assert (ch.directivity(th, beta, p) >= 0).all() and (ch.directivity(th, beta, p) <= 1 + 1e-12).all()


def test_delay_ticks_rounding_half_up():
    d = torch.tensor([0.0, 3.9, 4.0, 4.1, 11.9, 12.0, 20.0])
    assert ch.delay_ticks(d, 8.0).tolist() == [0, 0, 1, 1, 1, 2, 3]  # floor(d/v + 0.5)


def test_delay_ticks_keeps_float64_precision():
    # 11.999999999/8 + 0.5 = 1.9999999998749: in float32 sarebbe 2.0 (un tick di troppo rispetto a field.py)
    d = torch.tensor([11.999999999, 12.0, 3.999999999, 4.0], dtype=F64)
    assert ch.delay_ticks(d, 8.0).tolist() == [1, 2, 0, 1]
    assert ch.delay_ticks(d, 8.0).tolist() == np.floor(d.numpy() / 8.0 + 0.5).astype(int).tolist()
    assert ch.delay_ticks(torch.tensor([4, 12]), 8.0).tolist() == [1, 2]  # interi accettati


# ---------------------------------------------------------------------------
# differenziabilità
# ---------------------------------------------------------------------------
def test_attenuation_gradcheck():
    torch.manual_seed(0)
    n = 5
    d = (torch.rand(n, dtype=F64) * 5 + 0.2).requires_grad_()
    th = (torch.rand(n, dtype=F64) * 2.4 - 1.2).requires_grad_()  # cos > 0: lobo liscio
    beta = (torch.rand(n, dtype=F64) * 0.8 + 0.1).requires_grad_()
    p = (torch.rand(n, dtype=F64) * 3 + 1).requires_grad_()
    tau = (torch.rand(n, 8, dtype=F64) * 0.9 + 0.1).requires_grad_()
    s = (torch.rand(n, 8, dtype=F64) + 0.5).requires_grad_()
    assert torch.autograd.gradcheck(lambda *a: ch.attenuation(a[0], a[1], a[2], a[3], 3.0, a[4], a[5]), (d, th, beta, p, tau, s), eps=1e-6, atol=1e-5)


def test_propagate_gradcheck_and_gradients_flow():
    torch.manual_seed(1)
    x = torch.randn(2, 3, 4, 8, 4, dtype=F64, requires_grad=True)
    a = (torch.rand(2, 3, 8, dtype=F64) + 0.1).requires_grad_()
    sigma = (torch.rand(2, dtype=F64) + 0.1).requires_grad_()
    noise = torch.randn(2, 4, 8, 4, dtype=F64)
    mask = torch.tensor([[True, True, False], [True, False, True]])
    assert torch.autograd.gradcheck(lambda x_, a_, s_: ch.propagate(x_, a_, s_, mask=mask, noise=noise), (x, a, sigma), eps=1e-6, atol=1e-5)
    y = ch.propagate(x, a, sigma, mask=mask, noise=noise)
    y.pow(2).sum().backward()
    assert x.grad.abs().sum() > 0 and sigma.grad.abs().sum() > 0
    # sorgenti mascherate: gradiente esattamente 0
    assert x.grad[0, 2].abs().sum() == 0 and x.grad[1, 1].abs().sum() == 0 and x.grad[0, 0].abs().sum() > 0


def test_channel_module_gradient_to_emission_and_sampler_shapes():
    gen = torch.Generator().manual_seed(3)
    sampler = ch.ChannelSampler(n_interferers=2, sigma_range=(0.1, 0.3))
    params = sampler.sample(6, gen)
    assert params.d.shape == (6, 3) and params.tau.shape == (6, 3, 8) and params.s.shape == (6, 8)
    assert params.mask.shape == (6, 3) and params.mask[:, 0].all()
    assert params.theta[:, 0].abs().max() <= 0.5 + 1e-6  # il parlante voluto resta nel lobo
    chan = ch.DifferentiableChannel(r0=sampler.r0)
    x = torch.randn(6, 5, 8, 4, requires_grad=True)
    y, en = chan(x, params, gen)
    assert y.shape == (6, 5, 8, 4) and en.shape == (6,)
    y.pow(2).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        chan(torch.randn(2, 9, 8, 4), sampler.sample(2, gen), gen)  # T > MAX_FRAMES


# ---------------------------------------------------------------------------
# rumore riparametrizzato
# ---------------------------------------------------------------------------
def test_noise_reparametrized_statistics_and_determinism():
    B = 4000
    x = torch.zeros(B, 1, 8, 4)
    a = torch.zeros(B, 1, 8)
    gen = torch.Generator().manual_seed(0)
    y = ch.propagate(x.unsqueeze(1), a, 0.3, generator=gen)  # solo rumore
    assert y.shape == (B, 1, 8, 4)
    assert y.mean().abs() < 0.01
    assert y.std() == pytest.approx(0.3, rel=0.02)
    y2 = ch.propagate(x.unsqueeze(1), a, 0.3, generator=torch.Generator().manual_seed(0))
    assert torch.equal(y, y2)
    y3 = ch.propagate(x.unsqueeze(1), a, 0.3, generator=torch.Generator().manual_seed(1))
    assert not torch.equal(y, y3)


def test_noise_is_reparametrized_n_equals_sigma_eps():
    x = torch.randn(3, 2, 4, 8, 4)
    a = torch.rand(3, 2, 8)
    eps = torch.randn(3, 4, 8, 4)
    sig = torch.tensor([0.1, 0.5, 2.0], requires_grad=True)
    y = ch.propagate(x, a, sig, noise=eps)
    y0 = ch.propagate(x, a, 0.0, noise=eps)
    assert torch.allclose(y - y0, sig.view(-1, 1, 1, 1) * eps, atol=1e-6)
    (y - y0).sum().backward()  # d/dsigma = sum(eps)
    assert torch.allclose(sig.grad, eps.sum(dim=(1, 2, 3)), atol=1e-4)


# ---------------------------------------------------------------------------
# energia
# ---------------------------------------------------------------------------
def test_energy_cost_alpha_sum_sq():
    x = torch.zeros(2, 3, 8, 4)
    x[0, 0, 0, 0] = 2.0
    x[0, 2, 7, 3] = -1.0
    x[1] = 0.5
    e = ch.energy(x)
    assert e.tolist() == pytest.approx([5.0, 0.25 * 3 * 32])
    alpha = 0.01
    assert (alpha * e).tolist() == pytest.approx([0.05, 0.01 * 24.0])
    chan = ch.DifferentiableChannel()
    params = ch.ChannelSampler().sample(2, torch.Generator().manual_seed(0))
    _, en = chan(x, params, torch.Generator().manual_seed(0))
    assert torch.equal(en, e)  # l'energia è sull'emissione, non sul segnale ricevuto
    # gradiente: d(alpha*E)/dx = 2 alpha x
    xg = x.clone().requires_grad_()
    (alpha * ch.energy(xg)).sum().backward()
    assert torch.allclose(xg.grad, 2 * alpha * x)


# ---------------------------------------------------------------------------
# parità col canale numpy di field.py
# ---------------------------------------------------------------------------
def _torch_gain(snd: AgentState, lst: AgentState, utt: Utterance, cfg: FieldConfig, tau=None):
    """Guadagno a_ij[b] del canale torch con le convenzioni documentate:
    theta = bearing(i->j) - (heading_i + theta_utt), d in celle, lobo max(cos,0)^p."""
    dx, dy = lst.x - snd.x, lst.y - snd.y
    d = math.hypot(dx, dy)
    theta = math.atan2(dy, dx) - (snd.heading + utt.theta)
    t = torch.ones(1, 8, dtype=F64) if tau is None else torch.as_tensor(tau, dtype=F64).view(1, 8)
    s = torch.tensor([lst.band_sensitivity], dtype=F64)
    beta = min(max(utt.beta, 0.0), 1.0)
    return ch.attenuation(_t(d), _t(theta), _t(beta), _t(cfg.p), cfg.r0, t, s)[0], d


def _scene():
    sens_b = (1.0, 0.8, 1.2, 0.5, 1.0, 0.9, 1.1, 0.3)
    sens_c = (0.7, 1.0, 1.0, 1.4, 0.2, 1.0, 0.6, 1.0)
    return {
        0: AgentState(0, 10.0, 10.0, heading=0.4, band_sensitivity=(1.0,) * 8, noise_sigma=0.0, tx_gain=1.0),
        1: AgentState(1, 14.0, 13.0, heading=-1.0, band_sensitivity=sens_b, noise_sigma=0.0),  # d=5, davanti-ish
        2: AgentState(2, 5.0, 3.0, heading=2.0, band_sensitivity=sens_c, noise_sigma=0.0),  # d~8.6, dietro
        3: AgentState(3, 10.0, 22.0, heading=0.0, band_sensitivity=sens_b, noise_sigma=0.0),  # d=12
    }


def _field_cfg(**kw):
    return FieldConfig(r0=6.0, v=8.0, p=2.5, alpha=0.02, beam_cost=0.5, base_noise=0.0, trace_grid=(64, 64), blas_threads=None, **kw)


@pytest.mark.parametrize("beta,theta_utt", [(0.0, 0.0), (0.6, 0.3), (1.0, 0.9)])
def test_parity_with_field_single_speaker(beta, theta_utt):
    cfg = _field_cfg()
    states = _scene()
    rng = np.random.default_rng(0)
    frames = rng.standard_normal((5, N_BANDS, N_COMP)).astype(np.float32)
    utt = Utterance(0, 0, frames=frames, beta=beta, theta=theta_utt)
    field = FieldChannel(cfg)
    field.emit(0, {0: utt}, states)
    got: dict[int, np.ndarray] = {}
    delays = {}
    for t in range(6):
        for lid, sigs in field.receive(t, states).items():
            assert len(sigs) == 1 and sigs[0].via == "air"
            got[lid] = sigs[0].frames
            delays[lid] = t
    n_checked = 0
    for j in (1, 2, 3):
        a, d = _torch_gain(states[0], states[j], utt, cfg)
        assert d > cfg.contact_range
        # ritardo: round half up, stessa formula
        assert delays.get(j, None) == (int(ch.delay_ticks(d, cfg.v)) if j in got else None)
        if float(a.max()) < cfg.min_gain:
            assert j not in got  # il canale numpy scarta le coppie sotto min_gain
            continue
        x = torch.from_numpy(frames).to(F64)[None, None]
        y = ch.propagate(x, a[None, None], 0.0, noise=torch.zeros(1, 5, 8, 4, dtype=F64))[0]
        np.testing.assert_allclose(got[j], y.numpy(), rtol=1e-5, atol=1e-6)
        n_checked += 1
    assert n_checked >= 2
    # per ogni banda, il guadagno numerico del canale numpy è a_ij[b] (rapporto con l'emissione)
    a1, _ = _torch_gain(states[0], states[1], utt, cfg)
    ratio = got[1][0, :, 0] / frames[0, :, 0]
    np.testing.assert_allclose(ratio, a1.numpy(), rtol=1e-4)


def test_parity_with_field_two_speakers_superposition_and_noise_level():
    """Due emittenti che arrivano nello stesso tick si sommano per indice di frame; il rumore ha deviazione sigma."""
    cfg = _field_cfg()
    states = _scene()
    sig = 0.25
    # ascoltatori ad anello attorno a un punto, per stimare il rumore
    states[1].noise_sigma = sig
    f0 = np.random.default_rng(1).standard_normal((4, 8, 4)).astype(np.float32)
    f3 = np.random.default_rng(2).standard_normal((4, 8, 4)).astype(np.float32)
    # 0 e 3 emettono; ascoltatore 1: d(0->1)=5 (ritardo 1) ; sposto 3 a distanza ritardo uguale
    states[3] = AgentState(3, 14.0, 7.0, heading=1.0, band_sensitivity=(1.0,) * 8, noise_sigma=0.0)  # d(3->1)=6 -> ritardo 1
    u0, u3 = Utterance(0, 0, frames=f0, beta=0.5, theta=0.2), Utterance(3, 0, frames=f3, beta=0.0)
    field = FieldChannel(cfg)
    field.emit(0, {0: u0, 3: u3}, states)
    rec = None
    for t in range(4):
        r = field.receive(t, states)
        if 1 in r:
            rec = (t, r[1])
    assert rec is not None and rec[0] == 1 and len(rec[1]) == 1
    y_np = rec[1][0].frames
    a0, d0 = _torch_gain(states[0], states[1], u0, cfg)
    a3, d3 = _torch_gain(states[3], states[1], u3, cfg)
    assert int(ch.delay_ticks(d0, cfg.v)) == int(ch.delay_ticks(d3, cfg.v)) == 1
    xs = torch.from_numpy(np.stack([f0, f3])).to(F64)[None]  # [1,2,T,8,4]
    a = torch.stack([a0, a3])[None]
    clean = ch.propagate(xs, a, 0.0, noise=torch.zeros(1, 4, 8, 4, dtype=F64))[0].numpy()
    resid = y_np - clean
    # il numpy ha un solo rumore sigma_j per elemento: 128 campioni, deviazione ~ sigma
    assert resid.std() == pytest.approx(sig, rel=0.2)
    # senza rumore la parità è esatta
    states[1].noise_sigma = 0.0
    field2 = FieldChannel(cfg)
    field2.emit(0, {0: u0, 3: u3}, states)
    for t in range(4):
        r = field2.receive(t, states)
        if 1 in r:
            np.testing.assert_allclose(r[1][0].frames, clean, rtol=1e-5, atol=1e-6)


def test_parity_noise_std_many_listeners():
    cfg = _field_cfg()
    sig = 0.3
    states = {0: AgentState(0, 20.0, 20.0, noise_sigma=0.0)}
    for k in range(60):
        ang = 2 * math.pi * k / 60
        states[k + 1] = AgentState(k + 1, 20.0 + 4 * math.cos(ang), 20.0 + 4 * math.sin(ang), noise_sigma=sig)
    frames = np.zeros((8, 8, 4), dtype=np.float32)
    field = FieldChannel(cfg)
    field.emit(0, {0: Utterance(0, 0, frames=frames)}, states)
    ys = []
    for t in range(3):
        for lid, sigs in field.receive(t, states).items():
            ys.append(sigs[0].frames)
    arr = np.stack(ys)
    assert arr.shape[0] == 60
    # emissione nulla -> solo rumore: media ~0, std ~ sigma, stesso valore che dà il canale torch
    assert abs(arr.mean()) < 0.02
    assert arr.std() == pytest.approx(sig, rel=0.03)
    t_noise = ch.propagate(torch.zeros(60, 1, 8, 8, 4), torch.zeros(60, 1, 8), sig, generator=torch.Generator().manual_seed(0))
    assert float(t_noise.std()) == pytest.approx(arr.std(), rel=0.05)


def test_parity_with_field_uniform_terrain():
    """Con un terreno omogeneo tau = exp(-integrale) = exp(-k d) per banda; stessa convenzione di attenuation(tau=...)."""

    class Uniform:
        k = np.linspace(0.0, 0.07, 8).astype(np.float32)

        def band_absorption(self, x, y):
            return self.k

    cfg = _field_cfg()
    states = _scene()
    frames = np.random.default_rng(3).standard_normal((3, 8, 4)).astype(np.float32)
    utt = Utterance(0, 0, frames=frames, beta=0.3, theta=-0.2)
    field = FieldChannel(cfg, terrain=Uniform())
    field.emit(0, {0: utt}, states)
    got = {}
    for t in range(6):
        for lid, sigs in field.receive(t, states).items():
            got[lid] = sigs[0].frames
    for j in (1, 2):
        d = math.hypot(states[j].x - states[0].x, states[j].y - states[0].y)
        tau = np.exp(-Uniform.k.astype(np.float64) * d)
        a, _ = _torch_gain(states[0], states[j], utt, cfg, tau=tau)
        np.testing.assert_allclose(got[j], frames * a.numpy()[None, :, None], rtol=2e-3, atol=1e-5)


def test_energy_matches_field_with_alpha():
    cfg = _field_cfg()
    cfg.beam_cost = 0.0  # con beam_cost=0 il canale numpy dà esattamente alpha * sum ||x||^2
    states = _scene()
    frames = np.random.default_rng(4).standard_normal((6, 8, 4)).astype(np.float32)
    e_np = FieldChannel(cfg).emit(0, {0: Utterance(0, 0, frames=frames, beta=0.7)}, states)[0]
    e_t = cfg.alpha * float(ch.energy(torch.from_numpy(frames).double()[None])[0])
    assert e_np == pytest.approx(e_t, rel=1e-6)
