"""Test dell'avvio delle teste (velmind.heads.train): gioco semplice con canale rumoroso, λ→0, energia, checkpoint, export numpy.

Mente: CausalLM tiny random-init (Qwen2, d=32, 4 strati) costruito da config in memoria, congelato.
Gioco: K=4 oggetti, 3 proprietà (3 valori), posizione 3x3 → 6 campi, caso medio 0.319 di accuratezza.
"""
import copy
import math
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from velmind.heads import ChannelSampler, ReferentialGame  # noqa: E402
from velmind.heads.referential import EVT  # noqa: E402
from velmind.heads.numpy_heads import NumpyHeads, to_numpy  # noqa: E402
from velmind.heads.train import (  # noqa: E402
    ActivationCorpus,
    ChannelTrainer,
    HeadsConfig,
    TrainConfig,
    lambda_schedule,
    load_heads,
    save_heads,
)

from _heads_util import make_model  # noqa: E402

pytestmark = pytest.mark.torch

SIGMA_LOW = 0.2
SIGMA_HIGH = 3.0
STEPS = 800
D = 32


def _model():
    # init_range 0.2: lo stato dell'ultimo token dipende dal contesto (con 0.02, il default HF, il residuo
    # è dominato dall'embedding dell'EVT e h varia dello 0.4% tra episodi: non è una mente)
    return make_model(vocab=64, hidden=D, layers=4, seed=0, init_range=0.2)


class ChannelTrainerFactory:
    @staticmethod
    def game(mode="oneway", seed=0):
        return ReferentialGame(K=4, n_properties=3, grid=3, n_values=3, seed=seed, mode=mode)

    @staticmethod
    def trainer(sigma=SIGMA_LOW, alpha=0.0, n_turns=1, mode="oneway", seed=0, **tc):
        cfg = TrainConfig(batch_size=64, sigma=sigma, alpha=alpha, n_turns=n_turns, seed=seed, lr=3e-3, **tc)
        hc = HeadsConfig(d_model=D, speech_hidden=64, listen_inner=32, reader_hidden=64)
        return ChannelTrainer(_model(), ChannelTrainerFactory.game(mode, seed), cfg, hc, ChannelSampler())


@pytest.fixture(scope="module")
def trained_low():
    """Addestra una volta (σ basso, α=0, 800 passi, λ: 1→0 tra il 10% e il 60%)."""
    tr = ChannelTrainerFactory.trainer(SIGMA_LOW)
    t0 = time.time()
    log = tr.fit(STEPS)
    dt = time.time() - t0
    ev = tr.evaluate(512, sigma=SIGMA_LOW)
    print(f"\n[train σ={SIGMA_LOW}] {STEPS} passi in {dt:.1f}s acc_mean={ev['acc_mean']:.3f} (caso {ev['chance_mean']:.3f}) joint={ev['joint']:.3f} P={ev['power_per_utt']:.1f}")
    return tr, log, ev, dt


def test_lambda_schedule_values():
    assert lambda_schedule(0, 100) == 1.0 and lambda_schedule(10, 100) == 1.0  # hold 10%
    assert lambda_schedule(35, 100, kind="cosine") == pytest.approx(0.5)  # u = 0.5
    assert lambda_schedule(35, 100, kind="linear") == pytest.approx(0.5)
    assert lambda_schedule(22, 100, kind="linear") == pytest.approx(1 - 12 / 50)
    assert lambda_schedule(60, 100) == 0.0 and lambda_schedule(100, 100) == 0.0 and lambda_schedule(1000, 100) == 0.0
    assert lambda_schedule(0, 100, lam0=0.3) == 0.3
    vals = [lambda_schedule(s, 200) for s in range(201)]
    assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))
    with pytest.raises(ValueError):
        lambda_schedule(5, 100, hold=0.7, zero_at=0.6)
    with pytest.raises(ValueError):
        lambda_schedule(30, 100, kind="boh")


def test_training_accuracy_far_above_chance(trained_low):
    tr, log, ev, dt = trained_low
    assert dt < 55
    chance = ev["chance_mean"]
    assert chance == pytest.approx(np.mean([0.25] + [1 / 3] * 5))
    assert ev["acc_mean"] > 0.8  # molto sopra il caso (0.319)
    assert ev["acc_mean"] > chance + 0.45
    assert all(a > 1.0 / c + 0.3 for a, c in zip(ev["acc"].values(), tr.game.cards))  # ogni campo, non solo la media
    assert ev["joint"] > 100 * ev["chance_joint"]  # tutti e 6 i campi giusti insieme
    first = np.mean([m["L_content"] for m in log[:20]])
    last = np.mean([m["L_content"] for m in log[-20:]])
    assert last < 0.5 * first


def test_after_lambda_zero_content_only_stays_above_chance(trained_low):
    tr, log, ev, _ = trained_low
    lams = np.array([m["lam"] for m in log])
    assert lams[0] == 1.0 and (np.diff(lams) <= 1e-12).all()
    zero_from = int(np.argmax(lams == 0.0))
    assert abs(zero_from - 0.6 * STEPS) <= 1 and (lams[zero_from:] == 0.0).all()
    # con λ=0 la loss è solo contenuto (+ predizione ausiliaria, α=0)
    for m in log[-50:]:
        assert m["loss"] == pytest.approx(m["L_content"] + tr.cfg.mu * m["L_pred"], rel=1e-4, abs=1e-5)
    # e l'accuratezza di addestramento dopo lo zero resta (e cresce) sopra il caso
    acc_after = np.mean([m["acc_mean"] for m in log[zero_from:]])
    assert acc_after > 0.6
    assert np.mean([m["acc_mean"] for m in log[-50:]]) > 0.85
    # ulteriori passi con λ=0 (il schedule è sullo step globale) non fanno crollare l'accuratezza
    assert tr.step == STEPS
    cont = copy.deepcopy(tr)  # non muta il trainer condiviso dagli altri test
    for _ in range(60):
        m = cont.train_step(STEPS)
        assert m["lam"] == 0.0
    ev2 = cont.evaluate(512, sigma=SIGMA_LOW)
    assert ev2["acc_mean"] > 0.8
    # nessun gradiente dalla frase-obiettivo al lettore di frasi
    assert cont.heads.reader.sentence.weight.grad.abs().sum() == 0


def test_sentence_head_receives_gradient_only_while_lambda_positive():
    tr = ChannelTrainerFactory.trainer(SIGMA_LOW)
    m0 = tr.train_step(100)  # step 0 -> λ=1
    assert m0["lam"] == 1.0 and m0["L_sentence"] > 0
    assert tr.heads.reader.sentence.weight.grad.abs().sum() > 0
    tr.step = 90
    m1 = tr.train_step(100)  # λ=0
    assert m1["lam"] == 0.0
    assert tr.heads.reader.sentence.weight.grad.abs().sum() == 0


def test_more_noise_gives_lower_accuracy(trained_low):
    tr, _, ev_low, _ = trained_low
    t0 = time.time()
    tr_hi = ChannelTrainerFactory.trainer(SIGMA_HIGH)
    tr_hi.fit(STEPS)
    ev_hi = tr_hi.evaluate(512, sigma=SIGMA_HIGH)
    dt = time.time() - t0
    # stesso modello addestrato a σ basso e valutato a σ alto: degrada
    ev_shift = tr.evaluate(512, sigma=SIGMA_HIGH)
    print(f"\n[rumore] σ={SIGMA_LOW}: acc={ev_low['acc_mean']:.3f} | σ={SIGMA_HIGH} (addestrato lì): acc={ev_hi['acc_mean']:.3f} | σ={SIGMA_HIGH} (addestrato a σ={SIGMA_LOW}): acc={ev_shift['acc_mean']:.3f} | {dt:.1f}s")
    assert dt < 55
    assert ev_hi["acc_mean"] < ev_low["acc_mean"] - 0.15  # tolleranza: il rumore alto costa davvero
    assert ev_shift["acc_mean"] < ev_low["acc_mean"] - 0.15
    assert ev_hi["acc_mean"] > ev_hi["chance_mean"] + 0.05  # ma non è rotto: sopra il caso anche con σ=3


def test_energy_penalty_reduces_emitted_power(trained_low):
    _, _, ev0, _ = trained_low
    t0 = time.time()
    tr = ChannelTrainerFactory.trainer(SIGMA_LOW, alpha=0.01)
    log = tr.fit(STEPS)
    ev = tr.evaluate(512, sigma=SIGMA_LOW)
    dt = time.time() - t0
    print(f"\n[energia] α=0: P={ev0['power_per_utt']:.1f} acc={ev0['acc_mean']:.3f} | α=0.01: P={ev['power_per_utt']:.1f} acc={ev['acc_mean']:.3f} ({dt:.1f}s)")
    assert dt < 55
    assert ev["power_per_utt"] < 0.5 * ev0["power_per_utt"]
    # la loss include α·E esattamente
    m = log[-1]
    assert m["loss"] == pytest.approx(m["L_content"] + m["lam"] * m["L_sentence"] + 0.01 * m["energy"] + tr.cfg.mu * m["L_pred"], rel=1e-4, abs=1e-5)
    assert ev["acc_mean"] > ev["chance_mean"] + 0.15  # pagare energia non azzera la comunicazione
    # energia = Σ x² per emissione (solo parlante voluto, un turno)
    with torch.no_grad():
        out = tr.dialogue(tr.game.sample(32, np.random.default_rng(0)), sigma=SIGMA_LOW)
    assert float(out.energy.mean()) == pytest.approx(float(sum(x.pow(2).sum((1, 2, 3)) for x in out.frames).mean()), rel=1e-5)


def test_corpus_roundtrip_and_training_from_corpus(tmp_path):
    tr = ChannelTrainerFactory.trainer(SIGMA_LOW)
    corp = tr.build_corpus(300, batch=100)
    assert len(corp) == 300 and corp.h.shape == (300, D) and corp.layer == tr.layer == 2  # metà profondità di 5 hidden_states
    assert corp.content.shape == (300, 6) and corp.words.shape == (300, 6)
    # h del corpus = stato al layer L sulla posizione EVT calcolato direttamente
    h2, _ = tr._states("A", corp.content[:5], [], EVT)
    assert torch.allclose(h2, corp.h[:5], atol=1e-5)
    f = tmp_path / "corpus.safetensors"
    corp.save(f)
    corp2 = ActivationCorpus.load(f)
    assert corp2.layer == corp.layer and torch.equal(corp2.content, corp.content) and torch.equal(corp2.words, corp.words)
    assert torch.allclose(corp2.h, corp.h, rtol=2e-3, atol=2e-3)  # fp16
    # addestramento dal corpus (h0 in cache): stesso codice del trainer, impara
    t0 = time.time()
    log = tr.fit(400, corpus=corp2)
    ev = tr.evaluate(256, sigma=SIGMA_LOW)
    assert time.time() - t0 < 55
    assert log[-1]["L_content"] < log[0]["L_content"]
    assert ev["acc_mean"] > ev["chance_mean"] + 0.1
    bad = ActivationCorpus(torch.full((2, D), 1e6), corp.content[:2], corp.words[:2], corp.obs_next[:2], corp.layer)
    with pytest.raises(ValueError):
        bad.save(tmp_path / "bad.safetensors")  # fp16 overflow: errore esplicito invece di inf silenziosi


def test_checkpoint_safetensors_roundtrip_and_numpy_export(trained_low, tmp_path):
    tr, _, ev, _ = trained_low
    path = tmp_path / "heads.safetensors"
    save_heads(tr.heads, path)
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        assert "velmind_heads_config" in (f.metadata() or {})
        assert set(f.keys()) == set(tr.heads.state_dict().keys())
    h2 = load_heads(path)
    assert h2.cfg == tr.heads.cfg and isinstance(h2.cfg.cards, tuple)
    sd1, sd2 = tr.heads.state_dict(), h2.state_dict()
    assert all(torch.equal(sd1[k], sd2[k]) for k in sd1)
    # il trainer ricarica e riproduce la stessa valutazione a seed fisso
    tr2 = ChannelTrainerFactory.trainer(SIGMA_LOW, seed=0)
    tr2.load(path)
    ev2 = tr2.evaluate(512, sigma=SIGMA_LOW)
    assert ev2["acc_mean"] == pytest.approx(ev["acc_mean"], abs=1e-9) and ev2["power_per_utt"] == pytest.approx(ev["power_per_utt"], rel=1e-6)
    tr.save(tmp_path / "t.safetensors")
    # export numpy: parità sulle teste addestrate, e round trip npz
    tr.heads.eval()
    nh = to_numpy(tr.heads)
    g = torch.Generator().manual_seed(1)
    gb = tr.game.sample(16, np.random.default_rng(1))
    h, _ = tr._states("A", gb.content, [], EVT)
    with torch.no_grad():
        x = tr.heads.speech(h)
        e = tr.heads.listen(x + 0.1 * torch.randn(x.shape, generator=g))
    np.testing.assert_allclose(nh.speak(h.numpy()), x.numpy(), rtol=1e-4, atol=2e-5)
    y = (x + 0.1 * torch.randn(x.shape, generator=torch.Generator().manual_seed(1))).numpy()
    np.testing.assert_allclose(nh.hear(y), e.numpy(), rtol=1e-4, atol=2e-5)
    nh.save_npz(tmp_path / "heads.npz")
    nh2 = NumpyHeads.load_npz(tmp_path / "heads.npz")
    np.testing.assert_array_equal(nh2.speak(h.numpy()), nh.speak(h.numpy()))
    # potenza limitata da max_amp
    assert np.abs(nh.speak(h.numpy())).max() <= tr.heads.cfg.max_amp + 1e-6


def test_exchange_dialogue_two_turns_learns():
    tr = ChannelTrainerFactory.trainer(SIGMA_LOW, n_turns=2, mode="exchange")
    t0 = time.time()
    log = tr.fit(600)
    ev = tr.evaluate(256, sigma=SIGMA_LOW)
    dt = time.time() - t0
    print(f"\n[exchange 2 turni] 600 passi in {dt:.1f}s acc_mean={ev['acc_mean']:.3f} (caso {ev['chance_mean']:.3f}) joint(media ruoli)={ev['joint']:.3f}")
    assert dt < 55
    assert ev["acc_mean"] > ev["chance_mean"] + 0.2
    out = tr.dialogue(tr.game.sample(8, np.random.default_rng(0)), sigma=SIGMA_LOW)
    assert len(out.frames) == 2 and set(out.logits) == {"A", "B"}
    assert math.isfinite(log[-1]["loss"])


def test_gradient_crosses_all_turns():
    """3 turni (A, B, A): la loss di A (che ascolta solo il turno 1) raggiunge le emissioni dei turni 0 e 1 (il turno 0 via la
    risposta di B) ma non quella del turno 2, che ascolta solo B; la loss di B raggiunge tutti i turni."""
    tr = ChannelTrainerFactory.trainer(SIGMA_LOW, n_turns=3, mode="exchange")
    gb = tr.game.sample(16, np.random.default_rng(0))

    def grads(role):
        out = tr.dialogue(gb)
        assert len(out.frames) == len(out.received) == 3
        for x in out.frames:
            assert x.shape == (16, 8, 8, 4)
            x.retain_grad()
        clog = out.logits[role][0]
        loss = sum(torch.nn.functional.cross_entropy(clog[f], gb.content[:, f]) for f in tr.game.reconstruct_idx(role))
        tr.opt.zero_grad()
        loss.backward()
        return [0.0 if x.grad is None else float(x.grad.abs().sum()) for x in out.frames]

    ga, gbk = grads("A"), grads("B")
    assert ga[0] > 0 and ga[1] > 0 and ga[2] == 0.0
    assert min(gbk) > 0
    assert tr.heads.speech.fc2.weight.grad.abs().sum() > 0 and tr.heads.listen.out.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        ChannelTrainerFactory.trainer(n_turns=2, mode="oneway")


def test_interferers_and_sender_trust_run_and_learn():
    cfg = TrainConfig(batch_size=64, sigma=SIGMA_LOW, seed=0, lr=3e-3)
    hc = HeadsConfig(d_model=D, speech_hidden=64, listen_inner=32, reader_hidden=64, sender_dim=4)
    tr = ChannelTrainer(_model(), ChannelTrainerFactory.game(), cfg, hc, ChannelSampler(n_interferers=2))
    log = tr.fit(300)
    assert all(math.isfinite(m["loss"]) for m in log)
    assert np.mean([m["L_content"] for m in log[-20:]]) < np.mean([m["L_content"] for m in log[:20]]) - 0.2
    assert tr.heads.listen.gate2.weight.grad is not None


def test_lora_mind_trains_adapters_only():
    tr = ChannelTrainerFactory.trainer(SIGMA_LOW, mind_mode="lora", lora_r=4)
    base_before = {k: v.clone() for k, v in tr.model.state_dict().items() if "lora" not in k}
    lora_before = {k: v.clone() for k, v in tr.model.state_dict().items() if "lora_B" in k}
    assert lora_before and all(float(v.abs().sum()) == 0 for v in lora_before.values())  # B inizializzato a 0
    tr.fit(30)
    sd = tr.model.state_dict()
    assert any(not torch.equal(lora_before[k], sd[k]) for k in lora_before)  # gli adapter si muovono
    assert all(torch.equal(base_before[k], sd[k]) for k in base_before)  # il corpo resta congelato
    with pytest.raises(ValueError):
        tr.train_step(30, corpus=tr.build_corpus(32))  # corpus valido solo a mente congelata
