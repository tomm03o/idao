"""Test del nucleo (Sistema 1): codifica, mappa cognitiva, rete, PPO, ciclo, eventi.

Tutti deterministici su CPU, senza mock: mondi minimi veri (``_core_worlds``),
canale di campo vero, rete vera.
"""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from velmind.core.cogmap import CogMap, CogMapConfig
from velmind.core.encoding import EncodedBatch, EncoderConfig, ObsEncoder
from velmind.core.mind import CoreConfig, CoreMind
from velmind.core.net import CoreNet, NetConfig, gate_info, signalling_info
from velmind.core.ppo import PPOConfig, Rollout, gae
from velmind.events import MemorySink
from velmind.field import FieldChannel, FieldConfig
from velmind.schema import (
    ActionResult,
    ActionSpace,
    HeardSignal,
    IntentSpec,
    Observation,
    ParamSpec,
    Percept,
)

from _core_worlds import ChoiceWorld, DeathWorld, PairWorld

SPACE = ActionSpace(
    (
        IntentSpec("intent/move", (ParamSpec("dir", "choice", n=8),)),
        IntentSpec("intent/mate", (ParamSpec("target", "percept"),)),
        IntentSpec("intent/gather", (ParamSpec("substance", "concept", options=("substance/s0", "substance/s1")),)),
        IntentSpec("intent/rest"),
    ),
    max_refs=8,
)
CONCEPTS = ["entity/vel", "resource/plant", "resource/salt", "orient/north", "stage/adult", "substance/s0", "substance/s1"]


def obs(percepts, tick=0, aid=0, **kw):
    return Observation(aid, tick, intero=kw.pop("intero", {"energy": 0.4, "salt": 0.7}), percepts=percepts, **kw)


# ----------------------------------------------------------------- codifica
def test_encoder_keeps_world_order_for_pointer_and_ignores_entity_handles():
    enc = ObsEncoder(CONCEPTS, SPACE, EncoderConfig(max_percepts=6))
    ps = [Percept("chem", "resource/salt", 1.0, 0.5, 3.0), Percept("vib", "entity/vel", 0.4, -1.0, 2.0, {"entity_id": 77, "stage": "stage/adult", "lineage_same": True})]
    b = enc.encode([obs(ps)])
    assert b.p_mask[0].tolist() == [True, True, False, False, False, False]
    assert b.p_kind[0, 0] == enc.concept_id("resource/salt") and b.p_kind[0, 1] == enc.concept_id("entity/vel")
    assert b.target_mask[0, :2].all() and not b.target_mask[0, 2:].any()
    # l'attributo stringa entra come concetto, il booleano in uno slot, l'id dell'individuo no
    assert enc.concept_id("stage/adult") in b.p_attr_c[0, 1].tolist()
    assert "entity_id" not in enc.attrs.map and "lineage_same" in enc.attrs.map
    np.testing.assert_allclose(b.p_cont[0, 0, 1:3], [math.cos(0.5), math.sin(0.5)], rtol=1e-6)


def test_encoder_registry_is_stable_and_restorable():
    enc = ObsEncoder(CONCEPTS, SPACE)
    enc.encode([obs([], intero={"energy": 0.1, "salt": 0.2, "temp": 0.5})])
    sd = enc.state_dict()
    enc2 = ObsEncoder(CONCEPTS, SPACE)
    enc2.load_state_dict(sd)
    o = obs([], intero={"temp": 0.9, "energy": 0.3})  # ordine diverso: stessi slot
    np.testing.assert_array_equal(enc.encode([o]).g_cont, enc2.encode([o]).g_cont)
    with pytest.raises(ValueError):
        ObsEncoder(CONCEPTS + ["x/y"], SPACE).load_state_dict(sd)


def test_encoder_heard_and_with_heard():
    enc = ObsEncoder(CONCEPTS, SPACE)
    fr = np.ones((3, 8, 4), np.float32)
    b = enc.encode([obs([], heard=[HeardSignal(fr, power=2.0, source_hint=0.3, via="touch")])])
    assert b.h_mask[0, 0] and b.h_fmask[0, 0].sum() == 3 and b.h_meta[0, 0, 3] == 1.0
    z = b.with_heard(0, [np.zeros((2, 32), np.float32)])
    assert z.h_fmask[0, 0].sum() == 2 and float(np.abs(z.h_frames).sum()) == 0.0
    assert b.h_fmask[0, 0].sum() == 3  # l'originale non cambia


# ---------------------------------------------------------- mappa cognitiva
def test_cogmap_path_integration_from_compass_and_moved_flag():
    cm = CogMap(CogMapConfig(motion="result"))
    north = lambda phi: Percept("orient", "orient/north", 1.0, bearing=math.pi / 2 - phi)  # noqa: E731
    # vede il sale 3 celle avanti con il corpo rivolto a est (phi=0)
    cm.observe(obs([north(0.0), Percept("chem", "resource/salt", 1.0, 0.0, 3.0)], tick=0))
    cm.observe(obs([north(0.0)], tick=1, last_result=ActionResult("intent/move", True, {"moved": 1})))
    cm.observe(obs([north(0.0)], tick=2, last_result=ActionResult("intent/move", True, {"moved": 0})))  # passo non completato
    assert cm.x == pytest.approx(1.0) and cm.y == pytest.approx(0.0)
    # gira verso nord (phi=pi/2): il sale ricordato è ora alla destra del corpo, a 2 celle
    cm.observe(obs([north(math.pi / 2)], tick=3, last_result=ActionResult("intent/move", True, {"moved": 0})))
    (k, bear, d, age, conf), = cm.tokens(3)
    assert k == "resource/salt" and bear == pytest.approx(-math.pi / 2) and d == pytest.approx(2.0)
    assert age == pytest.approx(3 / cm.cfg.age_scale) and 0.99 < conf <= 1.0
    # passo in diagonale: lunghezza sqrt(2)
    cm2 = CogMap(CogMapConfig(motion="result"))
    cm2.observe(obs([north(math.pi / 4)], tick=0, last_result=ActionResult("intent/move", True, {"moved": 1})))
    assert math.hypot(cm2.x, cm2.y) == pytest.approx(math.sqrt(2.0))


def test_cogmap_negative_evidence_forgets_depleted_site_and_tokens_are_egocentric():
    cm = CogMap(CogMapConfig(motion="velocity", compass_kind=None, speed=1.0, negative_factor=0.01))
    cm.observe(obs([Percept("chem", "resource/plant", 1.0, math.pi / 2, 2.0)], tick=0))  # a nord, 2 celle
    (k, bear, d, age, conf), = cm.tokens(0)
    assert k == "resource/plant" and bear == pytest.approx(math.pi / 2) and d == pytest.approx(2.0) and conf == 1.0
    from velmind.schema import Action
    cm.commanded(Action("intent/move", {"dir": 2}))  # nord, assoluto
    cm.observe(obs([], tick=1))
    cm.observe(obs([], tick=2))  # arrivato sul sito: la pianta non c'è più
    assert cm.n_sites() == 0


# --------------------------------------------------------------------- rete
def _net(seed=0, **kw):
    torch.manual_seed(seed)
    enc = ObsEncoder(CONCEPTS, SPACE, EncoderConfig(max_percepts=6))
    return enc, CoreNet(enc, NetConfig(**kw))


def test_action_mask_forbids_target_intents_without_targets_and_pointer_respects_mask():
    enc, net = _net()
    b = enc.encode([obs([]), obs([Percept("vib", "entity/vel", 1.0, 0.0, 1.0)])])
    t = net.to_tensors(b)
    out = net.forward_seq(t, torch.zeros(2, net.cfg.d_hidden), 2, 1)
    p = torch.softmax(out["intent_logits"], -1).detach()
    mate = enc.intent_index("intent/mate")
    assert float(p[0, mate]) == 0.0 and float(p[1, mate]) > 0.0
    lg = net.arg_logits(out["z"], out["ptok"], t["target_mask"], torch.tensor([mate, mate]))
    ptr = [j for j, h in enumerate(net.heads_spec) if h.kind == "percept"][0]
    q = torch.softmax(lg[ptr][1], -1).detach()
    assert float(q[0]) == pytest.approx(1.0) and float(q[1:].sum()) == pytest.approx(0.0)


def test_log_prob_matches_sampling_distribution():
    enc, net = _net(1)
    b = enc.encode([obs([Percept("vib", "entity/vel", 1.0, 0.0, 1.0)])])
    t = net.to_tensors(b)
    out = net.forward_seq(t, torch.zeros(1, net.cfg.d_hidden), 1, 1)
    gather = enc.intent_index("intent/gather")
    j = [j for j, h in enumerate(net.heads_spec) if h.kind == "concept"][0]
    params = torch.full((1, len(net.heads_spec)), -1, dtype=torch.long)
    params[0, j] = 1
    frames = torch.zeros(1, net.cfg.say_frames * 32)
    lp = net.log_prob_entropy(out, t, torch.tensor([gather]), params, torch.zeros(1), frames)["logp"]
    li = torch.log_softmax(out["intent_logits"], -1)[0, gather]
    la = torch.log_softmax(net.arg_logits(out["z"], out["ptok"], t["target_mask"], torch.tensor([gather]))[j], -1)[0, 1]
    lg = torch.nn.functional.logsigmoid(-net.speech(out["z"])[0])[0]
    assert float(lp.detach()) == pytest.approx(float((li + la + lg).detach()), abs=1e-5)


def test_signalling_and_gate_information():
    ls = torch.full((4,), math.log(0.5))
    assert float(signalling_info(torch.ones(10, 4), ls)) == pytest.approx(0.0, abs=1e-6)
    mu = torch.cat([torch.ones(5, 4), -torch.ones(5, 4)])
    assert float(signalling_info(mu, ls)) == pytest.approx(4 * 0.5 * math.log1p(1.0 / 0.25), rel=1e-5)
    assert float(gate_info(torch.zeros(8))) == pytest.approx(0.0, abs=1e-6)
    assert float(gate_info(torch.tensor([10.0, -10.0] * 4))) > 0.6


# ---------------------------------------------------------------------- GAE
def test_gae_terminal_does_not_bootstrap_and_truncation_does():
    r = np.array([1.0, 1.0, -5.0])
    v = np.array([0.5, 0.5, 0.5])
    a = gae(r, v, np.array([False, False, True]), bootstrap=100.0, gamma=0.9, lam=1.0)
    expect = [1 + 0.9 * 1 + 0.81 * -5 - 0.5, 1 + 0.9 * -5 - 0.5, -5 - 0.5]
    np.testing.assert_allclose(a, expect)
    a2 = gae(r, v, np.array([False, False, False]), bootstrap=2.0, gamma=0.9, lam=1.0)
    assert a2[-1] == pytest.approx(-5 + 0.9 * 2.0 - 0.5)


def test_rollout_outcome_is_attached_to_last_action_only_once():
    ro = Rollout()
    from velmind.core.ppo import StepRows
    enc = ObsEncoder(CONCEPTS, SPACE)
    b = enc.encode([obs([], aid=3)])
    z = np.zeros(1)
    ro.add(StepRows(b, 0, np.zeros((1, 4)), z.astype(int), np.zeros((1, 0), int), z, np.zeros((1, 2)), z, z))
    ro.set_outcome(3, 1.0, False)
    ro.set_outcome(3, -9.0, True)  # la seconda chiamata sullo stesso passo è ignorata
    assert ro.reward[(0, 0)] == 1.0 and ro.done[(0, 0)] is False


# ------------------------------------------------------------- apprendimento
def _small(**kw):
    base = dict(seed=0, share="species", cogmap=False, train_every=64, min_train_steps=32, act_every=1,
                net=NetConfig(d_model=32, d_hidden=32, ff=64, speak=False, listen=False),
                encoder=EncoderConfig(max_percepts=2, max_memory=1, max_heard=1))
    base.update(kw)
    return CoreConfig(**base)


def test_ppo_learns_contextual_bandit():
    w = ChoiceWorld(n=16, seed=0)
    m = CoreMind(w, _small(ppo=PPOConfig(gamma=0.5, lam=0.9, lr=3e-3, ent_coef=0.0)))
    for _ in range(1500):
        m.tick()
    w.correct = w.total = 0
    for _ in range(128):
        m.tick()
    assert w.correct / w.total > 0.9


def test_death_is_not_rewarded_absorbing_terminal_vs_truncated_return():
    """Regressione dell'audit: con ritorno troncato alla morte (death_pain=0, come il vecchio
    sonno) e dolore costante, morire diventa la scelta preferita; con la morte come stato
    assorbente (default) la politica impara a restare viva."""
    rates = {}
    for dp in (0.0, 1.0):
        w = DeathWorld(n=16)
        m = CoreMind(w, _small(ppo=PPOConfig(gamma=0.95, lr=3e-3, death_pain=dp, ent_coef=0.0)))
        for _ in range(1200):
            m.tick()
        w.die_choices = w.choices = 0
        for _ in range(128):
            m.tick()
        rates[dp] = w.die_choices / w.choices
    assert rates[0.0] > 0.5, rates
    assert rates[1.0] < 0.05, rates


# ------------------------------------------------------------ campo ed eventi
def _talker(d=1.0, **kw):
    w = PairWorld(d)
    sink = MemorySink()
    ch = FieldChannel(FieldConfig(seed=0, trace_grid=(16, 16)), None)
    cfg = _small(net=NetConfig(d_model=32, d_hidden=32, ff=64, speak=True, listen=True), **kw)
    m = CoreMind(w, cfg, ch, sink)
    m.net(0).say_gate.bias.data.fill_(20.0)  # parla sempre
    return w, m, sink


def test_close_range_speech_is_heard_next_tick():
    """Regressione dell'audit: con il timbro di emissione t i segnali a ritardo 0
    (contatto e aria a meno di v/2 celle) andavano persi."""
    for d in (1.0, 3.0):
        w, m, sink = _talker(d)
        for _ in range(3):
            m.tick()
        steps = m.rollouts[0].steps
        assert not steps[0].obs.h_mask.any()  # al primo tick nessuno ha ancora parlato
        assert steps[1].obs.h_mask[:, 0].all() and steps[2].obs.h_mask[:, 0].all(), d
        via = "touch" if d <= 1.5 else "air"
        assert steps[1].obs.h_meta[0, 0, 4 + ("air", "touch", "trace").index(via)] == 1.0


def test_events_validate_against_emergence_schema_and_listen_trials_are_exact():
    emergence = pytest.importorskip("emergence.schema")
    w, m, sink = _talker(2.0, listen_trial_every=1, self_pred_every=1, snapshot_every=5)
    for _ in range(6):
        m.tick()
    utt = sink.of("utterance")
    lt = sink.of("listen_trial")
    assert utt and all(u["mode"] == "field" and "referent" in u for u in utt)
    assert {e["condition"] for e in lt} >= {"factual", "shuffled", "zeroed", "substituted"}
    assert all(abs(sum(e["p_action"]) - 1.0) < 1e-5 and len(e["p_action"]) == 2 for e in lt)
    assert sink.of("self_prediction") and sink.of("activation_snapshot")
    for e in sink.events:
        errs = emergence.validate_event(e)
        assert not errs, (e["type"], errs)


def test_channel_controls_change_what_is_heard():
    w, m, sink = _talker(2.0, channel_control="silent")
    for _ in range(3):
        m.tick()
    assert not any(s.obs.h_mask.any() for s in m.rollouts[0].steps)
    assert not sink.of("utterance")


def test_same_seed_same_behaviour_and_checkpoint_roundtrip(tmp_path):
    def run(load=None):
        w = ChoiceWorld(n=4, seed=1)
        m = CoreMind(w, _small(seed=5, train_every=16, min_train_steps=8))
        if load:
            m.net(0)
            m.load(load)
        acts = []
        for _ in range(40):
            w_out = m.tick()
            acts.append(w.correct)
        return m, acts

    m1, a1 = run()
    m2, a2 = run()
    assert a1 == a2
    p = tmp_path / "ck.pt"
    m1.save(str(p))
    m3, _ = run(load=str(p))
    for k, v in m1.nets[0].state_dict().items():
        if k in ("applies", "needs_target"):
            continue
    # dopo il caricamento la rete parte dai pesi salvati (poi continua ad apprendere)
    m4 = CoreMind(ChoiceWorld(n=4, seed=1), _small(seed=5))
    m4.net(0)
    m4.load(str(p))
    for k, v in m1.nets[0].state_dict().items():
        assert torch.equal(v, m4.nets[0].state_dict()[k]), k


def test_iterated_learning_resets_comm_organs_and_distils_through_bottleneck():
    from velmind.core.iterated import IteratedConfig, transmit

    w, m, sink = _talker(2.0)
    for _ in range(20):
        m.tick()
    net, ro = m.net(0), m.rollouts[0]
    with torch.no_grad():
        net.say_mu.weight.mul_(100.0)  # parlante "esperto" con frame lontani da zero
    obs = EncodedBatch.concat([s.obs for s in ro.steps])
    h = torch.as_tensor(np.concatenate([s.h_prev for s in ro.steps]).astype(np.float32))
    t = net.to_tensors(obs)
    with torch.no_grad():
        mu_teacher = net.speech(net.forward_seq(t, h, len(obs), 1)["z"])[1]
    old = net.say_mu.weight.clone()
    st = transmit(net, ro, IteratedConfig(n_samples=32, steps=200, lr=1e-2), generation=1)
    assert not torch.equal(old, net.say_mu.weight)  # organo nuovo
    with torch.no_grad():
        mu_student = net.speech(net.forward_seq(t, h, len(obs), 1)["z"])[1]
    base = float((mu_teacher ** 2).mean())  # errore di un parlante muto
    assert float(((mu_student - mu_teacher) ** 2).mean()) < 0.2 * base, st
    assert st["nil_samples"] == 32 and "nil_listener_kl" in st


def test_habitat_enables_iterated_learning_from_spec():
    from velmind.habitat import build

    _, mind, _ = build({"world": "toy", "seed": 0, "mind": {"iterated": {"period": 1, "steps": 5, "n_samples": 16}, "train_every": 8, "act_every": 1, "min_train_steps": 4}})
    for _ in range(17):
        mind.tick()
    assert mind._nil_gen and "nil_samples" in mind.stats.last_train
