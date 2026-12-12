"""Ponte Sistema 2 → nucleo: consegna del consiglio, ablazioni a parità di costo, LLM vero (tiny)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from velmind.core.advisor import AdvisorConfig, LLMAdvisor, RandomAdvisor, ToyOracleAdvisor
from velmind.core.encoding import ObsEncoder
from velmind.core.mind import CoreConfig, CoreMind
from velmind.core.net import NetConfig
from velmind.habitat import ToyEventWorld, build
from velmind.schema import Action
from velmind.toyworld import ToyConfig


def _mind(world, advisor, control="none"):
    cfg = CoreConfig(seed=0, share="species", advice=True, advice_control=control, act_every=1, learn=False,
                     net=NetConfig(d_model=32, d_hidden=32, ff=64, speak=False, listen=False))
    return CoreMind(world, cfg, None, advisor=advisor)


def test_advice_encoding_carries_intent_age_and_discrete_args():
    w = ToyEventWorld(ToyConfig(seed=0, n_pairs=2, role_trait=True))
    enc = ObsEncoder(w.concepts(), w.action_space(), advice=True)
    o = next(iter(w.observe().values()))
    b = enc.encode([o, o], advice=[(Action("intent/move", {"dir": 5}), 0.25), (None, 0.0)])
    g = b.g_cont
    ni = len(enc.intent_names)
    base = enc.n_gcont - enc.n_advice
    adv = g[0, base:]
    assert adv[enc.intent_index("intent/move")] == 1.0 and adv[ni] == pytest.approx(0.25)
    assert adv[ni + 1 + 5] == 1.0 and adv[ni + 1:].sum() == 1.0
    assert not g[1, base:].any()


def test_oracle_advice_reaches_agents_and_ablations_remove_it_at_equal_cost():
    delivered, own = {}, {}
    for control in ("none", "zeroed", "permuted"):
        w = ToyEventWorld(ToyConfig(seed=1, n_pairs=4, role_trait=True))
        adv = ToyOracleAdvisor(w, every=1, cost_per_advice=1e-4)
        m = _mind(w, adv, control)
        seen_own = 0
        for _ in range(5):
            truth = adv.advise(w.tick, w.observe(), w.agent_states())  # cosa direbbe l'oracolo a ciascuno
            adv.take_costs()
            m.tick()
            seen_own += sum(1 for i, a in truth.items() if i in m.rt and m.rt[i].advice is not None and m.rt[i].advice == a)
        delivered[control] = m.stats.advice
        own[control] = seen_own
    assert delivered["none"] > 0 and delivered["zeroed"] == 0 and delivered["permuted"] == delivered["none"]
    assert own["permuted"] < own["none"]


def test_advisor_thinking_cost_is_charged_to_the_world():
    w = ToyEventWorld(ToyConfig(seed=2, n_pairs=1, role_trait=True, metabolism=0.0, move_cost=0.0))
    m = _mind(w, RandomAdvisor(w.action_space(), seed=0, every=1, cost_per_advice=0.01))
    e0 = {i: a.energy for i, a in w._agents.items()}
    m.tick()
    for i, a in w._agents.items():
        assert a.energy == pytest.approx(e0[i] - 0.01)


def test_llm_advisor_with_real_tiny_model_produces_valid_constrained_advice(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("regex")
    from test_backends_hf import make_model, make_tokenizer

    from velmind.backends.hf_local import HFLocalBackend
    from velmind.lexicon import Lexicon
    from velmind.scheduler import SchedulerConfig
    from velmind.tokenizer import HFTokenizer

    tok = make_tokenizer()
    be = HFLocalBackend(make_model(tok), tok, device="cpu", max_batch=8)
    w = ToyEventWorld(ToyConfig(seed=3, n_pairs=2, role_trait=True))
    lex = Lexicon.generate(list(w.concepts()), seed=3)
    from velmind.prompt import PromptConfig

    acfg = AdvisorConfig(seed=0, scheduler=SchedulerConfig(k_min=2, k_max=4), prompt=PromptConfig(max_context_tokens=384))
    adv = LLMAdvisor(w.action_space(), be, lex, acfg, tokenizer=HFTokenizer(tok))
    m = _mind(w, adv)
    for _ in range(12):
        m.tick()
    st = adv.stats()
    assert st["calls"] > 0 and st["backend_errors"] == 0, st
    assert st["parse_failures"] == 0  # decodifica vincolata: mai azioni invalide
    names = set(w.action_space().names())
    got = [r.advice for r in m.rt.values() if r.advice is not None]
    assert got and all(a.intent in names for a in got)
    assert m.stats.advice > 0


def test_habitat_spec_builds_advisor_and_forces_advice_input():
    world, mind, ticks = build({"world": "toy", "seed": 0, "ticks": 10, "advisor": {"kind": "oracle", "every": 4},
                                "mind": {"advice_control": "permuted"}})
    assert mind.cfg.advice and mind.cfg.advice_control == "permuted" and isinstance(mind.advisor, ToyOracleAdvisor)
    for _ in range(10):
        mind.tick()
    assert mind.stats.advice > 0
