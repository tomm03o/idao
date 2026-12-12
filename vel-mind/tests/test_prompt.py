import re

import numpy as np
import pytest

from velmind.actioncodec import ActionCodec, CodecConfig
from velmind.lexicon import Lexicon
from velmind.memory import AgentMemory, MemoryConfig
from velmind.prompt import AgentCard, PrefixTracker, PromptBuilder, PromptConfig
from velmind.render import Renderer
from velmind.schema import Observation, Percept
from velmind.tokenizer import ByteEstimator

from conftest import CONCEPTS, make_space


def world(max_ctx=1536, **mem_kw):
    lex = Lexicon.generate(CONCEPTS, seed=11)
    sp = make_space()
    tok = ByteEstimator()
    rend = Renderer(lex, sp)
    codec = ActionCodec(lex, sp, CodecConfig(defaults={"intent/take.item": "object/stone"}))
    pb = PromptBuilder(lex, rend, codec, tok, PromptConfig(max_context_tokens=max_ctx))
    mem = AgentMemory(1, MemoryConfig(**mem_kw), tok, lex)
    return lex, rend, codec, pb, mem, tok


def obs_at(t, rng=None):
    rng = rng or np.random.default_rng(t)
    return Observation(
        1,
        t,
        intero={"energy": float(rng.uniform(0.0, 1.0))},
        pain=float(rng.uniform(0, 0.5)),
        percepts=[
            Percept("chem", "substance/s%d" % rng.integers(0, 4), 0.9, float(rng.uniform(-3, 3)), float(rng.uniform(1, 9))),
            Percept("vib", "entity/predator", 0.6, float(rng.uniform(-3, 3)), float(rng.uniform(3, 20))),
        ],
    )


def step(rend, mem, pb, card, t, tag_pool=None):
    o = obs_at(t)
    r = rend.render_observation(o)
    mem.observe(t, r.lines, r.importance, r.tags, r.outcomes)
    ctx = mem.build_context(t, 900, r.tags)
    return pb.build(card, ctx, r, t), r


def test_prompt_structure_cue_and_regex_and_refs():
    lex, rend, codec, pb, mem, tok = world()
    card = AgentCard(1, lineage=3, stage="adult", age_ticks=64 * 30 * 2 + 5, traits={"size": 0.9, "speed": 0.1, "drive": 0.5})
    p, r = step(rend, mem, pb, card, 5)
    assert p.text.endswith(">") and not p.text.endswith("\n")
    first = p.text.split("\n")
    assert first[0].startswith("#") and first[1].startswith("#")
    assert lex.word("stage/adult") in first[0].split() and lex.number_word(2) in first[0]
    assert p.refs == r.refs and p.stop == ("\n",)
    assert p.constraint_regex == codec.regex(len(r.refs))
    assert p.n_tokens == tok.count(p.text) <= pb.cfg.max_context_tokens
    assert p.text[: p.prefix_chars].count("\n") == 2 and p.n_prefix_tokens == tok.count(p.prefix)
    # le righe dell'osservazione sono presenti una volta sola
    for ln in r.lines:
        assert p.text.count(ln + "\n") == 1


def test_no_leak_only_lexicon_words_no_digits():
    lex, rend, codec, pb, mem, tok = world()
    card = AgentCard(1, traits={"size": 0.9})
    for t in range(40):
        p, _ = step(rend, mem, pb, card, t)
    text = p.text
    assert not re.search(r"[0-9]", text)
    words = set(re.findall(r"[A-Za-z]+", text))
    assert words and words <= lex.words()
    for c in CONCEPTS:
        assert c not in text
    assert set(re.findall(r"[^\sA-Za-z]", text)) <= set("#>-:.")


def test_prefix_stable_until_sleep_and_changes_after():
    lex, rend, codec, pb, mem, tok = world(window_tokens=2000, window_page_tokens=500)
    card = AgentCard(1, traits={"size": 0.5})
    trk = PrefixTracker(tok)
    prefixes, rates = set(), []
    for t in range(30):
        p, _ = step(rend, mem, pb, card, t)
        prefixes.add(p.prefix)
        rates.append(trk.update(1, p.text))
    assert len(prefixes) == 1
    assert trk.hit_rate > 0.55 and rates[0] == 0.0 and float(np.median(rates[2:])) > 0.65
    jumps = sum(r < 0.15 for r in rates[1:])  # un salto di pagina azzera quasi tutto il riuso...
    assert jumps <= 3 and sum(r < 0.3 for r in rates[1:]) <= 2 * jumps  # ...e il recupero è rapido (<=1 passo debole dopo il salto)
    # sonno con fatti nuovi: il prefisso può cambiare (nuovo stato semantico)
    for t in range(30, 120):
        o = Observation(1, t, percepts=[Percept("chem", "substance/s1" if t % 2 == 0 else "terrain/rock", 1.0, 0.0, 1.0)], pain=0.0)
        r = rend.render_observation(o)
        mem.observe(t, r.lines, 0.1, r.tags, {"meta/pain"} if t % 2 == 1 else set())
    mem.sleep(120)
    p, _ = step(rend, mem, pb, card, 121)
    assert p.prefix != next(iter(prefixes)) and lex.word("meta/fact") in p.prefix.split()
    # il cambio di stadio cambia il prefisso, e solo quello
    p2, _ = step(rend, mem, pb, AgentCard(1, stage="elder", traits={"size": 0.5}), 122)
    assert p2.prefix != p.prefix


def test_prefix_hit_rate_high_without_volatile_retrieval():
    lex, rend, codec, pb, mem, tok = world(window_tokens=2000, window_page_tokens=500, retrieve_k=0)
    trk = PrefixTracker(tok)
    for t in range(40):
        p, _ = step(rend, mem, pb, AgentCard(1), t)
        trk.update(1, p.text)
    assert trk.hit_rate > 0.8  # restano fuori dal prefisso solo le righe nuove e il cue


def test_prefix_hit_rate_improves_with_paged_window():
    """Il troncamento a pagine mantiene alto il riuso rispetto allo scorrimento riga per riga."""
    def run(page):
        lex, rend, codec, pb, mem, tok = world(window_tokens=300, window_page_tokens=page, store_threshold=2.0)
        trk = PrefixTracker(tok)
        card = AgentCard(1)
        for t in range(120):
            p, _ = step(rend, mem, pb, card, t)
            trk.update(1, p.text)
        return trk.hit_rate

    assert run(150) > run(5) + 0.1


def test_budget_drop_order_retrieved_then_recent_then_semantic_never_cue():
    lex, rend, codec, pb, mem, tok = world(max_ctx=10_000, window_tokens=3000, window_page_tokens=500, store_threshold=0.0, dedup_cos=2.0)
    card = AgentCard(1)
    for t in range(60):
        step(rend, mem, pb, card, t)
    mem.sleep(60)
    for t in range(61, 80):
        _, r = step(rend, mem, pb, card, t)
    mem.observe(80, ["x"], 0.0, set())  # nulla
    r = rend.render_observation(obs_at(80))
    mem.observe(80, r.lines, r.importance, r.tags, r.outcomes)
    ctx = mem.build_context(80, 4000, r.tags)
    assert ctx.retrieved_lines and ctx.recent_lines
    full = pb.build(card, ctx, r, 80)
    assert full.dropped_retrieved == full.dropped_recent == 0
    # limite appena sotto il testo completo: cade prima il recuperato
    pb.cfg.max_context_tokens = full.n_tokens - 3
    p = pb.build(card, ctx, r, 80)
    assert p.dropped_retrieved > 0 and p.dropped_recent == 0 and p.n_tokens <= full.n_tokens - 3
    # limite molto stretto: cadono recuperato e recente, il cue resta, l'osservazione corrente resta
    pb.cfg.max_context_tokens = tok.count("".join(l + "\n" for l in pb.header_lines(card) + r.lines) + ">") + 2
    p = pb.build(card, ctx, r, 80)
    assert p.dropped_retrieved > 0 and p.dropped_recent > 0
    assert p.text.endswith(">") and p.n_tokens <= pb.cfg.max_context_tokens
    for ln in r.lines:
        assert ln + "\n" in p.text
    # impossibile anche solo con intestazione e cue
    pb.cfg.max_context_tokens = 3
    with pytest.raises(ValueError):
        pb.build(card, ctx, r, 80)


def test_current_obs_not_duplicated_and_appended_if_missing():
    lex, rend, codec, pb, mem, tok = world()
    card = AgentCard(1)
    r = rend.render_observation(obs_at(1))
    # non in finestra: viene aggiunta
    ctx = mem.build_context(1, 900, r.tags)
    p = pb.build(card, ctx, r, 1)
    for ln in r.lines:
        assert p.text.count(ln + "\n") == 1
    # in finestra: non duplicata
    mem.observe(1, r.lines, r.importance, r.tags)
    p = pb.build(card, mem.build_context(1, 900, r.tags), r, 1)
    for ln in r.lines:
        assert p.text.count(ln + "\n") == 1


def test_deterministic_prompts():
    def run():
        lex, rend, codec, pb, mem, tok = world()
        card = AgentCard(1, traits={"a": 0.1, "b": 0.9})
        return [step(rend, mem, pb, card, t)[0].text for t in range(25)]

    assert run() == run()


def test_traits_quantized_levels_in_header():
    lex, rend, codec, pb, mem, tok = world()
    h = pb.header_lines(AgentCard(1, traits={"size": 0.1, "speed": 0.5, "drive": 0.95}))
    words = h[1].split()
    assert words[0] == "#" and len(words) == 7
    lv = {words[i]: words[i + 1] for i in range(1, 7, 2)}
    assert lv[lex.word("trait/size")] == lex.word("meta/level_low")
    assert lv[lex.word("trait/speed")] == lex.word("meta/level_ok")
    assert lv[lex.word("trait/drive")] == lex.word("meta/level_high")
    # un leggero cambio del tratto dentro la stessa fascia non cambia il prefisso
    assert pb.header_lines(AgentCard(1, traits={"size": 0.15, "speed": 0.45, "drive": 0.9})) == h


def test_prefix_tracker_line_boundary_and_forget():
    tok = ByteEstimator()
    t = PrefixTracker(tok)
    assert t.update(1, "aa bb\ncc dd\nzz") == 0.0
    r = t.update(1, "aa bb\ncc dd\nzq xx")
    assert 0 < r < 1
    assert t.update(1, "aa bb\ncc dX\nzq") == pytest.approx(tok.count("aa bb\n") / tok.count("aa bb\ncc dX\nzq"))
    assert t.calls == 2 and t.hit_rate > 0
    t.forget(1)
    assert t.update(1, "aa") == 0.0
