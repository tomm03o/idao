import json

import numpy as np
import pytest

from velmind.memory import AgentMemory, MemoryConfig, hash_vector, wilson_lower
from velmind.tokenizer import ByteEstimator

from conftest import CONCEPTS
from velmind.lexicon import Lexicon


def mem(**kw):
    kw.setdefault("capacity", 32)
    return AgentMemory(1, MemoryConfig(**kw), ByteEstimator(), Lexicon.generate(CONCEPTS, seed=11))


def test_wilson_known_values():
    assert wilson_lower(0, 0) == 0.0
    assert wilson_lower(10, 10) == pytest.approx(0.7225, abs=1e-3)
    assert wilson_lower(5, 10) == pytest.approx(0.2366, abs=1e-3)
    assert wilson_lower(90, 100) > wilson_lower(9, 10)


def test_hash_vector_properties():
    a = hash_vector({"terrain/water", "substance/s1"}, 128)
    assert a.dtype == np.float32 and np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    b = hash_vector({"terrain/water", "substance/s1"}, 128)
    assert np.array_equal(a, b)
    same_ns = hash_vector({"terrain/rock"}, 512) @ hash_vector({"terrain/mud"}, 512)
    diff_ns = hash_vector({"terrain/rock"}, 512) @ hash_vector({"entity/vel"}, 512)
    assert same_ns > diff_ns  # il namespace (tipo) dà similarità
    assert not hash_vector([], 16).any()


def only(**w):
    base = dict(w_rec=0.0, w_imp=0.0, w_rel=0.0, w_spa=0.0)
    base.update(w)
    return base


def test_retrieval_recency_importance_relevance_space_order():
    m = mem(**only(w_rec=1.0), store_threshold=0.0, dedup_cos=2.0)
    for t, tag in [(10, "terrain/water"), (50, "terrain/rock"), (30, "terrain/mud")]:
        m.observe(t, [f"l{t}"], 0.5, {tag})
    got = [m._meta[s]["lines"][0] for s in m.retrieve(60, [], k=3)]
    assert got == ["l50", "l30", "l10"]

    m = mem(**only(w_imp=1.0), store_threshold=0.0, dedup_cos=2.0)
    for t, imp in [(10, 0.3), (11, 0.9), (12, 0.6)]:
        m.observe(t, [f"l{t}"], imp, {f"object/{t}"})
    assert [m._meta[s]["lines"][0] for s in m.retrieve(20, [], k=3)] == ["l11", "l12", "l10"]

    m = mem(**only(w_rel=1.0), store_threshold=0.0, dedup_cos=2.0)
    m.observe(1, ["agua"], 0.5, {"terrain/water", "substance/s1"})
    m.observe(2, ["roca"], 0.5, {"terrain/rock"})
    m.observe(3, ["pred"], 0.5, {"entity/predator"})
    assert m._meta[m.retrieve(5, {"terrain/water", "substance/s1"}, k=1)[0]]["lines"][0] == "agua"
    # a parità di tag esatti il "tipo" (namespace) rende terrain più simile a terrain che a entity
    top2 = [m._meta[s]["lines"][0] for s in m.retrieve(5, {"terrain/mud"}, k=2)]
    assert top2[0] in ("agua", "roca") and "pred" not in top2

    m = mem(**only(w_spa=1.0), store_threshold=0.0, dedup_cos=2.0)
    m.observe(1, ["far"], 0.5, {"a/b"}, pos=(40.0, 40.0))
    m.observe(2, ["near"], 0.5, {"a/c"}, pos=(1.0, 1.0))
    m.observe(3, ["nopos"], 0.5, {"a/d"})
    assert m._meta[m.retrieve(5, [], k=1, pos=(0.0, 0.0))[0]]["lines"][0] == "near"


def test_store_threshold_keeps_low_importance_out_of_episodic():
    m = mem()
    m.observe(1, ["x"], 0.05, {"a/b"})
    assert len(m) == 0 and m.build_context(2, 500).recent_lines == ["x"]
    m.observe(2, ["y"], 0.5, {"a/b"})
    assert len(m) == 1


def test_dedup_merges_and_counts():
    m = mem()
    for t in range(5):
        m.observe(t, ["same line"], 0.5, {"terrain/water", "substance/s1"}, pos=(float(t), 0.0))
    assert len(m) == 1
    slot = int(np.flatnonzero(m._alive)[0])
    assert m._cnt[slot] == 5 and m._last[slot] == 4
    m.observe(9, ["other"], 0.5, {"entity/predator"})
    assert len(m) == 2
    # importanza molto diversa non si fonde
    m.observe(10, ["same line"], 0.95, {"terrain/water", "substance/s1"})
    assert len(m) == 3
    # il contesto mostra "N volte"
    m.sleep(11)  # svuota la finestra: gli episodi tornano recuperabili
    ctx = m.build_context(12, 2000, {"terrain/water", "substance/s1"})
    lex = m.lex
    assert any(lex.word("meta/times") in ln.split() and lex.number_word(5) in ln for ln in ctx.retrieved_lines)


def test_capacity_evicts_lowest_forget_score():
    m = mem(capacity=8, store_threshold=0.0, dedup_cos=2.0)
    m.observe(0, ["precious"], 0.99, {"x/precious"})
    for t in range(1, 30):
        m.observe(t * 10, [f"e{t}"], 0.1, {f"x/e{t}"})
        assert len(m) <= 8
    lines = {mm["lines"][0] for mm in m._meta if mm}
    assert "precious" in lines and len(lines) == 8
    assert "e29" in lines and "e1" not in lines


def test_window_append_only_pages_and_budget():
    m = mem(window_tokens=100, window_page_tokens=40, store_threshold=2.0)
    prev: list[str] = []
    trims = 0
    for t in range(200):
        m.observe(t, [f"line {t:03d} kata"], 0.1, {"a/b"})
        cur = m.build_context(t, 10_000).recent_lines
        if cur[: len(prev)] == prev:
            pass  # solo coda aggiunta
        else:
            trims += 1
            dropped = len(prev) + 1 - len(cur)
            assert dropped >= 3  # taglio a pagina, non una riga alla volta
        prev = cur
        assert m._win_tokens <= 100
    assert 2 < trims < 100


def test_build_context_budget_respected_and_priority():
    m = mem(window_tokens=4000, window_page_tokens=500, store_threshold=0.0, dedup_cos=2.0, retrieve_k=6)
    for t in range(60):
        m.observe(t, [f"riga {t} kata kuma"] * 2, 0.5, {f"x/t{t % 7}"})
    for budget in (30, 80, 200, 1000):
        ctx = m.build_context(100, budget, {"x/t3"})
        assert ctx.n_tokens <= budget
        total = sum(m.tok.count(ln + "\n") for ln in ctx.recent_lines + ctx.retrieved_lines + ctx.semantic_lines)
        assert total == ctx.n_tokens
    small = m.build_context(100, 40)
    assert small.recent_lines and small.recent_lines == m.build_context(100, 400).recent_lines[-len(small.recent_lines):]
    assert m.build_context(100, 0).n_tokens == 0


def test_retrieved_excludes_lines_already_in_window():
    m = mem(window_tokens=60, window_page_tokens=30, store_threshold=0.0, dedup_cos=2.0, retrieve_k=20)
    for t in range(40):
        m.observe(t, [f"l{t}"], 0.5, {f"x/{t}"})
    ctx = m.build_context(41, 5000)
    ws = m._win[0][0]
    assert ctx.window_start_tick is not None and ctx.window_start_tick >= ws
    recent = set(ctx.recent_lines)
    for ln in ctx.retrieved_lines:
        assert ln not in recent


def feed_world(m, rng, days=3, p_pain_after_a=0.9, ticks_per_day=64, start=0):
    """A (contesto) precede dolore con prob p; B è neutro. Dolore base ~5%."""
    t = start
    for _ in range(days):
        for _ in range(ticks_per_day // 2):
            has_a = rng.random() < 0.4
            tags = {"substance/s1"} if has_a else {"terrain/rock"}
            m.observe(t, [f"o{t}"], 0.1, tags, outcomes=())
            t += 1
            hurt = rng.random() < (p_pain_after_a if has_a else 0.05)
            m.observe(t, [f"o{t}"], 0.1, {"terrain/rock"}, outcomes={"meta/pain"} if hurt else set())
            t += 1
        m.sleep(t)
    return t


def test_semantic_facts_learned_with_wilson_and_lift():
    rng = np.random.default_rng(0)
    m = mem()
    feed_world(m, rng)
    facts = m.facts()
    keys = {(f.ctx, f.outcome) for f in facts}
    assert ("substance/s1", "meta/pain") in keys
    assert ("terrain/rock", "meta/pain") not in keys  # nessun lift
    f = next(f for f in facts if f.ctx == "substance/s1")
    assert f.wilson_lower >= m.cfg.min_conf and f.p > 0.7 and f.lift > 1.5
    lines = m.semantic_lines({"substance/s1"})
    lex = m.lex
    assert lines and lines[0].split()[0] == lex.word("meta/fact") and lex.word("substance/s1") in lines[0].split()
    assert "substance" not in " ".join(lines)


def test_semantic_belief_revision_via_decay_and_new_evidence():
    rng = np.random.default_rng(1)
    m = mem(semantic_decay=0.7)
    t = feed_world(m, rng, days=2)
    assert any(f.ctx == "substance/s1" for f in m.facts())
    feed_world(m, rng, days=6, p_pain_after_a=0.0, start=t)  # il mito viene smentito
    assert not any(f.ctx == "substance/s1" and f.outcome == "meta/pain" for f in m.facts())


def test_semantic_action_tags_enter_context():
    m = mem()
    t = 0
    for i in range(40):
        m.observe(t, ["a"], 0.1, {"terrain/rock"})
        t += 1
        m.record_decision(t, ">kata", {"intent/eat"})
        m.observe(t, ["b"], 0.1, {"terrain/rock"}, outcomes={"meta/pleasure"})
        t += 1
    m.sleep(t)
    keys = {(f.ctx, f.outcome) for f in m.facts()}
    assert ("intent/eat", "meta/pleasure") in keys
    assert m._win == []  # finestra azzerata dal sonno


def test_sleep_summary_and_window_reset():
    m = mem(store_threshold=0.0, dedup_cos=2.0)
    for t in range(10):
        m.observe(t, [f"ev {t}"], 0.3 + 0.05 * t, {f"x/{t}"})
    seen = {}

    def summarizer(text):
        seen["text"] = text
        return "riassunto uno\nriassunto due"

    rep = m.sleep(10, summarizer)
    assert rep.summary == "riassunto uno\nriassunto due" and rep.n_day_episodes == 10
    assert "ev 9" in seen["text"]
    assert m.build_context(11, 1000).recent_lines == []
    summ = [mm for mm in m._meta if mm and mm["kind"] == "summary"]
    assert len(summ) == 1 and summ[0]["lines"] == ("riassunto uno", "riassunto due")
    slot = next(i for i, mm in enumerate(m._meta) if mm and mm["kind"] == "summary")
    assert m._imp[slot] == m.cfg.summary_importance
    # senza summarizer nessun riassunto; con testo vuoto neppure
    assert m.sleep(20).summary is None
    m.observe(21, ["z"], 0.5, {"x/z"})
    assert m.sleep(30, lambda t: "  ").summary is None


def test_state_roundtrip_json_and_equivalence():
    rng = np.random.default_rng(2)
    m = mem(capacity=16)
    feed_world(m, rng, days=2)
    for t in range(200, 230):
        m.observe(t, [f"e{t}", "second"], 0.6, {f"x/{t % 5}", "terrain/water"}, pos=(t % 7, 1.0))
    m.record_decision(230, ">decisione", {"intent/move"})
    st = json.loads(json.dumps(m.state_dict()))
    m2 = AgentMemory.from_state_dict(st, ByteEstimator(), m.lex)
    assert json.loads(json.dumps(m2.state_dict())) == st
    q = {"x/3", "terrain/water"}
    a, b = m.build_context(240, 600, q, (2.0, 1.0)), m2.build_context(240, 600, q, (2.0, 1.0))
    assert (a.recent_lines, a.retrieved_lines, a.semantic_lines) == (b.recent_lines, b.retrieved_lines, b.semantic_lines)
    # evoluzione identica dopo il restore
    for mm in (m, m2):
        mm.observe(241, ["next"], 0.7, {"x/1"})
        mm.sleep(242)
    assert m.state_dict() == m2.state_dict()


def test_determinism_across_instances():
    def run():
        rng = np.random.default_rng(5)
        m = mem()
        feed_world(m, rng, days=2)
        return json.dumps(m.state_dict(), sort_keys=True)

    assert run() == run()


def test_inherit_from_parents():
    rng = np.random.default_rng(3)
    p1, p2 = mem(), mem()
    feed_world(p1, rng, days=3)
    feed_world(p2, rng, days=3)
    n_facts = len(p1.facts()) + len(p2.facts())
    assert n_facts >= 2
    child = mem()
    assert child.inherit_from([p1, p2], 0.0, np.random.default_rng(0)) == 0 and not child.facts()
    assert child.inherit_from([p1, p2], 1.0, np.random.default_rng(0)) == n_facts
    assert {(f.ctx, f.outcome) for f in child.facts()} >= {(f.ctx, f.outcome) for f in p1.facts()}
    # frazione parziale e riproducibilità
    a, b = mem(), mem()
    na = a.inherit_from([p1, p2], 0.5, np.random.default_rng(9), noise=0.2)
    nb = b.inherit_from([p1, p2], 0.5, np.random.default_rng(9), noise=0.2)
    assert na == nb and a._pair == b._pair
    # il rumore cambia le confidenze ma non il supporto
    c0, c1 = mem(), mem()
    c0.inherit_from([p1], 1.0, np.random.default_rng(1), noise=0.0)
    c1.inherit_from([p1], 1.0, np.random.default_rng(1), noise=0.3)
    assert c0._ctx == c1._ctx and c0._pair != c1._pair
    with pytest.raises(ValueError):
        child.inherit_from([p1], 1.5, np.random.default_rng(0))


def test_no_lexicon_means_no_semantic_lines_but_facts_kept():
    rng = np.random.default_rng(0)
    m = AgentMemory(1, MemoryConfig(capacity=32), ByteEstimator())
    feed_world(m, rng)
    assert m.facts() and m.semantic_lines() == []
    ctx = m.build_context(300, 500)
    assert ctx.semantic_lines == []


def test_config_validation():
    with pytest.raises(ValueError):
        MemoryConfig(window_tokens=10, window_page_tokens=20)
    with pytest.raises(ValueError):
        MemoryConfig(capacity=0)
