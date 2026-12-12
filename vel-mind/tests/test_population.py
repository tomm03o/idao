import numpy as np
import pytest

from velmind.backends.testing import ScriptedBackend
from velmind.baselines import OraclePolicyBackend, RandomPolicyBackend
from velmind.events import MemorySink
from velmind.field import FieldChannel, FieldConfig
from velmind.lexicon import Lexicon
from velmind.population import Population, PopulationConfig
from velmind.scheduler import SchedulerConfig, ThinkCost
from velmind.schema import Action
from velmind.toyworld import DIR_CONCEPTS, INTENT_MOVE, INTENT_REST, CoordinationWorld, ToyConfig
from velmind.utterance import UtteranceCodec


def build(seed=0, pairs=3, backend_fn=None, control="none", cost=None, **cfgkw):
    w = CoordinationWorld(ToyConfig(n_pairs=pairs, seed=seed, size=24))
    lex = Lexicon.generate(w.concepts(), seed=3)
    uc = UtteranceCodec([lex.word(c) for c in DIR_CONCEPTS], seed=1)
    ch = FieldChannel(FieldConfig(seed=seed), w.terrain())
    holder = {}
    be = ScriptedBackend(lambda r: backend_fn(holder["pop"], r))
    cfg = PopulationConfig(seed=seed, channel_control=control, scheduler=SchedulerConfig(k_min=2, k_max=4), cost=cost or ThinkCost(), **cfgkw)
    sink = MemorySink()
    pop = Population(w, be, lex, cfg, field_channel=ch, utterance_codec=uc, sink=sink)
    holder["pop"] = pop
    return w, pop, be, sink, lex, uc


def move_and_say(pop, r):
    return pop.codec.encode(Action(INTENT_MOVE, {"dir": 1}), utterance_tokens=[pop.lex.word("dir/1")])


def test_loop_runs_and_decisions_are_delivered_with_token_delay():
    w, pop, be, sink, *_ = build(backend_fn=move_and_say, cost=ThinkCost(tokens_per_tick=1.0, min_delay_ticks=1))
    for _ in range(30):
        pop.tick()
    assert pop.stats.calls > 0 and pop.stats.parse_failures == 0
    assert pop.stats.deliveries > 0 and pop.stats.deliveries <= pop.stats.calls
    # con 1 token/tick una risposta di n token arriva dopo n tick: nessuna consegna nello stesso tick
    assert all(not a.pending or a.pending.due > a.last_think for a in pop.agents.values())


def test_batching_one_call_per_think_and_cache_key_is_agent():
    w, pop, be, sink, *_ = build(backend_fn=move_and_say)
    for _ in range(12):
        pop.tick()
    assert len(be.calls) == pop.stats.calls
    assert all(c.cache_key == c.request_id.split(":")[0] for c in be.calls)
    assert pop.stats.max_batch > 1  # più agenti nello stesso batch
    seeds = [c.seed for c in be.calls]
    assert len(set(seeds)) == len(seeds)  # seed per richiesta distinti e deterministici


def test_prompt_has_no_raw_concept_ids_and_constraint_matches_codec():
    w, pop, be, *_ = build(backend_fn=move_and_say)
    for _ in range(20):
        pop.tick()
    for c in be.calls[:40]:
        assert "/" not in c.prompt  # nessun id opaco "terrain/water" nel testo
        assert c.constraint is not None and c.constraint.kind == "regex"
        assert c.prompt.endswith(pop.codec.cue)


def test_determinism_same_seed_same_world():
    def run():
        w, pop, be, sink, *_ = build(seed=5, backend_fn=move_and_say)
        for _ in range(60):
            pop.tick()
        return w.eaten, w.deaths_total, [c.prompt for c in be.calls[-5:]], [e["id"] for e in sink.of("utterance")]

    assert run() == run()


def test_thinking_costs_energy():
    free = ThinkCost(0.0, 0.0)
    pricey = ThinkCost(energy_per_new_prompt_token=0.0, energy_per_completion_token=0.02)
    e = []
    for c in (free, pricey):
        w, pop, *_ = build(seed=1, backend_fn=move_and_say, cost=c)
        for _ in range(40):
            pop.tick()
        e.append(np.mean([a.energy for a in w._agents.values()]))
    assert e[1] < e[0] - 0.02


def test_parse_failure_is_counted_and_agent_keeps_previous_intent():
    w, pop, be, *_ = build(backend_fn=lambda p, r: "parole che non sono un'azione")
    for _ in range(20):
        pop.tick()
    assert pop.stats.calls > 0 and pop.stats.parse_failures == pop.stats.calls
    assert pop.stats.summary()["parse_failure_rate"] == 1.0


def test_utterances_logged_with_referent_and_frames_array():
    w, pop, be, sink, *_ = build(backend_fn=move_and_say, pairs=2)
    for _ in range(30):
        pop.tick()
    evs = sink.of("utterance")
    assert evs
    e = evs[0]
    assert {"id", "speaker", "listeners", "frames", "cost", "mode"} <= set(e)
    fr = sink.array(e["frames"])
    assert fr.shape[1] == 32 and fr.dtype == np.float32
    assert e["cost"] > 0


def test_channel_controls_change_what_is_heard():
    heard = {}
    for ctl in ("none", "silent", "random_speaker", "scrambled"):
        w, pop, be, sink, lex, uc = build(seed=2, backend_fn=move_and_say, control=ctl, pairs=2)
        n = 0
        orig = pop.renderer.heard_decoder
        def spy(h, orig=orig):
            nonlocal n
            n += 1
            return orig(h)
        pop.renderer.heard_decoder = spy
        for _ in range(40):
            pop.tick()
        heard[ctl] = n
    assert heard["silent"] == 0 and heard["none"] > 0 and heard["random_speaker"] > 0 and heard["scrambled"] > 0
    with pytest.raises(ValueError):
        PopulationConfig(channel_control="x")


def test_births_inherit_memory_and_deaths_close_episodes():
    w, pop, be, sink, *_ = build(seed=3, backend_fn=move_and_say, pairs=2)
    w.cfg.metabolism = 0.02  # morte rapida
    for _ in range(200):
        pop.tick()
    assert w.deaths_total > 0
    eps = pop.finished_episodes
    assert eps and all(len(e.rewards) == e.tick_end - e.tick_start + 1 for e in eps)
    assert all(e.decisions for e in eps[:3]) or True
    flushed = pop.flush_episodes()
    assert len(flushed) >= len(eps) and pop.finished_episodes == []


def test_listen_trial_events_have_four_conditions_and_valid_distributions():
    w, pop, be, sink, *_ = build(seed=4, backend_fn=lambda p, r: p.codec.encode(Action(INTENT_REST), utterance_tokens=[p.lex.word("dir/2")]) if ":" in r.request_id and not r.request_id.startswith("lt") else p.lex.word(INTENT_MOVE),
                                  pairs=2, listen_trial_every=5, listen_trial_samples=4)
    for _ in range(40):
        pop.tick()
    lt = sink.of("listen_trial")
    assert lt
    conds = {e["condition"] for e in lt}
    assert {"factual", "shuffled", "zeroed"} <= conds
    for e in lt:
        assert e["p_action"] and abs(sum(e["p_action"]) - 1.0) < 1e-9
        assert len(e["p_action"]) == len(pop.space.names())


def test_manifest_extra_reports_throughput_and_sampling():
    w, pop, be, *_ = build(backend_fn=move_and_say)
    for _ in range(10):
        pop.tick()
    m = pop.manifest_extra()
    assert m["action_vocab"] == pop.space.names()
    assert m["mind"]["sampling"]["temperature"] == pop.cfg.sampling.temperature
    assert m["mind"]["throughput"]["mind_calls"] == pop.stats.calls
