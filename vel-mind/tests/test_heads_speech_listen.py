"""Test di SpeechHead, ListenHead e dell'export numpy (parità torch-vs-numpy, shape, potenza limitata)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from velmind.heads import ListenHead, SpeechHead, effective_length, frame_power  # noqa: E402
from velmind.heads.numpy_heads import NumpyHeads, to_numpy  # noqa: E402
from velmind.heads.train import Heads, HeadsConfig  # noqa: E402

pytestmark = pytest.mark.torch

D = 48


def _randomize(m: torch.nn.Module, seed=0, scale=0.5):
    """Pesi non banali (bias e LayerNorm inclusi) perché la parità sia significativa."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p + scale * torch.randn(p.shape, generator=g) * (p.abs().mean() + 0.05))
    return m


# ------------------------------- speech ---------------------------------
def test_speech_shape_and_bounded_power():
    sp = _randomize(SpeechHead(D, n_frames=8, hidden=64, max_amp=1.5, shrink=0.02), 1, 3.0)
    h = torch.randn(10, D) * 50.0  # ingressi enormi: la potenza resta limitata
    x = sp(h)
    assert x.shape == (10, 8, 8, 4)
    assert x.abs().max() <= 1.5 + 1e-6
    assert (frame_power(x) <= 32 * 1.5**2 + 1e-4).all()
    assert torch.isfinite(x).all()
    assert SpeechHead(D, n_frames=3, hidden=16)(torch.randn(2, D)).shape == (2, 3, 8, 4)
    with pytest.raises(ValueError):
        SpeechHead(D, n_frames=9)


def test_speech_softshrink_exact_zeros_but_live_gradient():
    sp = SpeechHead(D, hidden=32, max_amp=2.0, shrink=0.5)  # soglia alta: molti zeri
    with torch.no_grad():
        sp.fc2.weight.mul_(0.1)
        sp.fc2.bias.zero_()
    h = torch.randn(4, D, requires_grad=True)
    x = sp(h)
    assert (x == 0).float().mean() > 0.5  # zeri esatti in avanti
    (x - 1.0).pow(2).sum().backward()  # verso un bersaglio non nullo: il gradiente attraversa gli zeri esatti
    assert sp.fc2.weight.grad.abs().sum() > 0 and h.grad.abs().sum() > 0
    x2 = sp(h.detach())
    assert effective_length(torch.zeros_like(x2)).tolist() == [0] * 4


def test_effective_length():
    x = torch.zeros(3, 8, 8, 4)
    x[0, 2] = 1.0
    x[1, 7] = 0.5
    x[2, 0] = 0.0001  # sotto soglia
    assert effective_length(x).tolist() == [3, 8, 0]


# ------------------------------- listen ---------------------------------
def test_listen_shape_variable_T_and_scale():
    ls = ListenHead(D, d_inner=32, n_layers=2, n_heads=4, out_scale=0.7)
    for T in (1, 4, 8):
        e = ls(torch.randn(5, T, 8, 4))
        assert e.shape == (5, T, D)
    y = torch.randn(2, 3, 32)
    assert torch.allclose(ls(y), ls(y.view(2, 3, 8, 4)))
    with pytest.raises(ValueError):
        ls(torch.randn(1, 9, 8, 4))
    # la scala si propaga linearmente sull'uscita
    e1 = ls(y)
    with torch.no_grad():
        ls.scale.mul_(2.0)
    assert torch.allclose(ls(y), 2 * e1, atol=1e-5)


def test_listen_position_embedding_makes_order_matter():
    ls = _randomize(ListenHead(D, d_inner=32), 2, 1.0)
    y = torch.randn(1, 4, 8, 4)
    yr = y.flip(1)
    assert not torch.allclose(ls(y), ls(yr).flip(1), atol=1e-4)


def test_listen_trust_gate():
    ls = ListenHead(D, d_inner=32, sender_dim=6, trust_init=3.0)
    y, snd = torch.randn(3, 4, 8, 4), torch.randn(3, 6)
    t = ls.trust(snd)
    assert t.shape == (3, 1) and (t > 0.9).all() and (t < 1).all()  # sigmoid(3)=0.953
    assert t.mean().item() == pytest.approx(0.9526, abs=1e-3)
    e = ls(y, snd)
    with torch.no_grad():
        ls.gate2.bias.fill_(-20.0)  # mittente non fidato: token silenziati
    assert ls(y, snd).abs().max() < 1e-6 * e.abs().max() + 1e-7
    with pytest.raises(ValueError):
        ls(y)
    with pytest.raises(RuntimeError):
        ListenHead(D).trust(snd)


# ------------------------------- parità numpy ---------------------------------
@pytest.mark.parametrize("sender_dim", [0, 5])
def test_numpy_heads_parity_with_torch(sender_dim, tmp_path):
    cfg = HeadsConfig(d_model=D, cards=(4, 3), word_vocab=8, n_cell=4, n_frames=8, speech_hidden=64, listen_inner=32, listen_layers=2, listen_heads=4, sender_dim=sender_dim, out_scale=0.9)
    heads = Heads(cfg)
    _randomize(heads.speech, 3, 1.0)
    _randomize(heads.listen, 4, 1.0)
    heads.eval()
    nh = to_numpy(heads)
    g = torch.Generator().manual_seed(7)
    h = torch.randn(9, D, generator=g) * 3
    y = torch.randn(9, 8, 8, 4, generator=g) * 2
    snd = torch.randn(9, sender_dim, generator=g) if sender_dim else None
    with torch.no_grad():
        xt = heads.speech(h).numpy()
        et = heads.listen(y, snd).numpy()
    xn = nh.speak(h.numpy())
    en = nh.hear(y.numpy(), snd.numpy() if sender_dim else None)
    assert xn.shape == xt.shape == (9, 8, 8, 4) and en.shape == et.shape == (9, 8, D)
    assert xn.dtype == np.float32 and en.dtype == np.float32
    np.testing.assert_allclose(xn, xt, rtol=1e-4, atol=2e-5)
    np.testing.assert_allclose(en, et, rtol=1e-4, atol=2e-5)
    # il ramo shrink produce zeri esatti anche in numpy
    assert ((xn == 0) == (xt == 0)).mean() > 0.999
    # forme non batch
    np.testing.assert_allclose(nh.speak(h[0].numpy())[0], xn[0], rtol=1e-4, atol=1e-5)
    if not sender_dim:
        np.testing.assert_allclose(nh.hear(y[0].numpy())[0], en[0], atol=1e-5)
    # round trip npz
    f = tmp_path / "heads.npz"
    nh.save_npz(f)
    nh2 = NumpyHeads.load_npz(f)
    np.testing.assert_array_equal(nh2.speak(h.numpy()), xn)
    np.testing.assert_array_equal(nh2.hear(y.numpy(), snd.numpy() if sender_dim else None), en)
    # potenza limitata anche in numpy
    big = nh.speak(np.random.default_rng(0).standard_normal((20, D)).astype(np.float32) * 100)
    assert np.abs(big).max() <= cfg.max_amp + 1e-6
    if sender_dim:
        with pytest.raises(ValueError):
            nh.hear(y.numpy())
