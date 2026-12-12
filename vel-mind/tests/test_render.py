import re

import numpy as np

from velmind.lexicon import Lexicon
from velmind.render import RenderConfig, Renderer
from velmind.schema import ActionResult, HeardSignal, Observation, Percept

from conftest import CONCEPTS, make_space

# dizionario minimo inglese/italiano: nessuna di queste parole deve apparire
HUMAN = set(
    """water rock cave soil mud substance entity vel predator herbivore plant object stone fruit stick intero energy salt integrity temp
    intent move eat take rest drop sky sun moon cell depth attr terrain meta pain pleasure near far left right ahead behind level low ok high
    fail success heard say think end self other sense field chem vib touch light orient proprio result memory times ago fact sky inventory
    acqua roccia grotta terra fango pietra frutto bastone energia sale dolore piacere vicino lontano sinistra destra avanti dietro basso alto
    the and with for you is are was food hunger cold hot day night one two three four five six seven eight nine ten zero""".split()
)


def full_obs(agent_id=1, tick=3):
    return Observation(
        agent_id=agent_id,
        tick=tick,
        intero={"energy": 0.1, "salt": 0.5, "integrity": 0.95, "temp": 0.45},
        pain=0.6,
        pleasure=0.2,
        percepts=[
            Percept("chem", "substance/s3", 0.9, bearing=0.0, distance=2.2, attrs={"entity_id": 99}),
            Percept("vib", "entity/predator", 0.7, bearing=3.0, distance=9.0),
            Percept("touch", "terrain/mud", 1.0, bearing=None, distance=0.0, attrs={"depth": 3}),
            Percept("light", "object/stone", 0.3, bearing=-1.6, distance=40.0, attrs={"kind2": "object/fruit"}),
            Percept("field", "entity/vel", 0.5, bearing=1.5, distance=5.0, attrs={"entity_id": 7}),
        ],
        sky={"sun": 0.30, "moon1": 0.6, "moon2": 0.9},
        inventory=["object/fruit", "object/stone"],
        cell={"depth": 2.0, "terrain": "terrain/water"},
        last_result=ActionResult("intent/move", False),
        heard=[HeardSignal(np.random.default_rng(0).normal(size=(3, 8, 4)), power=0.4, source_hint=1.5)],
    )


def make(**cfg):
    lex = Lexicon.generate(CONCEPTS, seed=11)
    return lex, Renderer(lex, make_space(), RenderConfig(**cfg))


def test_no_leak_of_ids_digits_or_human_words():
    lex, r = make()
    out = r.render_observation(full_obs())
    text = "\n".join(out.lines)
    for c in CONCEPTS + ["meta/say", "sense/chem", "kind2", "entity_id"]:
        assert c not in text
        for part in re.split(r"[/_]", c):
            if len(part) > 2:
                assert part not in re.findall(r"[a-z]+", text), part
    assert not re.search(r"[0-9]", text.replace("#", "").replace(".", ""))  # nessun numero arabo
    words = re.findall(r"[A-Za-z]+", text)
    assert words and all(w in lex.words() for w in words)
    assert not set(words) & HUMAN
    assert not set(lex.words()) & HUMAN


def test_lines_deterministic_and_stable_order():
    _, r1 = make()
    _, r2 = make()
    o = full_obs()
    a, b = r1.render_observation(o), r2.render_observation(o)
    assert a.lines == b.lines and a.importance == b.importance
    # l'ordine dei percetti in ingresso non cambia le righe
    o2 = full_obs()
    o2.percepts = list(reversed(o2.percepts))
    _, r3 = make()
    assert r3.render_observation(o2).lines == a.lines


def test_refs_ranked_truncated_and_indexed():
    lex, r = make(max_lines=6)
    o = Observation(1, 0, percepts=[Percept("chem", f"substance/s{i}", 1.0, bearing=0.0, distance=float(i)) for i in range(8)] + [Percept("chem", "terrain/rock", 1.0, 0.0, 30.0)])
    out = r.render_observation(o)
    assert len(out.lines) == 6 and len(out.refs) == 6  # max_refs=8 > max_lines
    assert [p.distance for p in out.refs] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # più vicini prima
    markers = [ln.split()[0] for ln in out.lines]
    assert all(m.startswith("#") for m in markers) and len(set(markers)) == 6

    lex2 = Lexicon.generate(CONCEPTS, seed=11)
    from velmind.schema import ActionSpace

    r2 = Renderer(lex2, ActionSpace(make_space().intents, max_refs=3), RenderConfig(max_lines=5))
    out2 = r2.render_observation(o)
    assert len(out2.refs) == 3 and sum(ln.startswith("-") for ln in out2.lines) == 2


def test_ref_marker_matches_index_for_codec():
    lex, r = make()
    out = r.render_observation(full_obs())
    for line in out.lines:
        if line.startswith("#"):
            idx = lex.parse_number(line.split()[0][1:].split("."))
            assert 0 <= idx < len(out.refs)
    first_ref_line = next(ln for ln in out.lines if ln.startswith("#" + lex.number_word(0)))
    assert lex.word(out.refs[0].kind) in first_ref_line.split()


def test_intero_levels_and_outcomes():
    lex, r = make()
    out = r.render_observation(full_obs())
    e = lex.word("intero/energy")
    assert any(ln.split()[0] == e and ln.split()[1] == lex.word("meta/level_low") for ln in out.lines)
    assert not any(ln.split()[0] == lex.word("intero/salt") for ln in out.lines)  # in equilibrio: omessa
    assert {"meta/pain", "meta/fail"} <= out.outcomes
    assert "intero/energy:low" in out.tags and "substance/s3" in out.tags
    assert "terrain/water" in out.tags


def test_sky_only_when_changed_and_per_agent():
    lex, r = make()
    sky = lex.word("meta/sky")
    o = full_obs()
    assert any(ln.startswith(sky) for ln in r.render_observation(o).lines)
    assert not any(ln.startswith(sky) for ln in r.render_observation(o).lines)
    o2 = full_obs(agent_id=2)
    assert any(ln.startswith(sky) for ln in r.render_observation(o2).lines)  # altro agente
    o.sky = {"sun": 0.9, "moon1": 0.6, "moon2": 0.9}
    assert any(ln.startswith(sky) for ln in r.render_observation(o).lines)


def test_importance_components_and_novelty_decay():
    lex, r = make()
    calm = Observation(1, 0, intero={"energy": 0.5})
    assert r.render_observation(calm).importance == 0.0
    p = Observation(1, 1, pain=0.9)
    assert r.render_observation(p).importance > 0.85
    assert abs(r.render_observation(Observation(1, 2, pleasure=1.0)).importance - 0.6) < 1e-9
    a = Observation(1, 3, percepts=[Percept("chem", "substance/s5", 1.0, 0.0, 1.0)])
    first = r.render_observation(a).importance
    second = r.render_observation(a).importance
    assert first > 0 and second == 0.0  # il già visto non è più nuovo
    # intero estremo
    assert r.render_observation(Observation(2, 0, intero={"energy": 0.0})).importance > 0.5
    # la fine di un individuo cancella lo stato
    r.forget(1)
    assert r.render_observation(a).importance == first
    # importanza sempre in [0,1]
    assert 0 <= r.render_observation(full_obs(3)).importance <= 1


def test_social_alias_stable_per_observer():
    lex, r = make()
    mk = lambda ids: Observation(1, 0, percepts=[Percept("field", "entity/vel", 1.0, 0.0, float(i + 1), {"entity_id": e}) for i, e in enumerate(ids)])
    a = r.render_observation(mk([500, 900]))
    b = r.render_observation(mk([900]))
    other = lex.word("meta/other")
    n = lambda out: [ln.split()[ln.split().index(other) + 1] for ln in out.lines]
    assert n(a) == [lex.number_word(0), lex.number_word(1)]
    assert n(b) == [lex.number_word(1)]  # 900 mantiene il suo alias
    assert "500" not in "".join(a.lines)


def test_heard_line_with_decoder_and_spectrum():
    lex, _ = make()
    toks = [lex.word("terrain/water"), lex.word("substance/s1")]
    r = Renderer(lex, make_space(), heard_decoder=lambda h: toks)
    frames = np.zeros((2, 8, 4), dtype=np.float32)
    frames[:, 5, :] = 1.0
    frames[:, 2, 0] = 0.5
    o = Observation(1, 0, heard=[HeardSignal(frames, power=0.7, source_hint=0.0), HeardSignal(frames * 0.1, power=0.01, via="touch")])
    out = r.render_observation(o)
    h = [ln for ln in out.lines if ln.startswith(lex.word("meta/heard"))]
    assert len(h) == 2
    assert h[0].split()[1] == lex.word("meta/via_air") and h[1].split()[1] == lex.word("meta/via_touch")
    assert lex.word("meta/say") + " " + " ".join(toks) in h[0]
    band = h[0].split(lex.word("meta/band"))[1].split(lex.word("meta/say"))[0].split()
    assert [lex.parse_number([b]) for b in band] == [2, 5]
    assert out.heard_tokens[0] == toks
    assert out.importance >= 0.4


def test_auto_add_and_strict_mode():
    lex = Lexicon.generate(CONCEPTS, seed=11)
    r = Renderer(lex, make_space(), RenderConfig(auto_add=False))
    import pytest

    with pytest.raises(KeyError):
        r.render_observation(Observation(1, 0, percepts=[Percept("chem", "zzz/never_seen")]))
    r2 = Renderer(lex, make_space())
    out = r2.render_observation(Observation(1, 0, percepts=[Percept("chem", "zzz/never_seen")]))
    assert "zzz/never_seen" in lex and "zzz" not in out.lines[0]


def test_sectors_and_distance_words():
    lex, r = make()
    d = lambda b: r._dir_words(b)
    assert d(0.0) == [lex.word("meta/ahead")]
    assert d(np.pi / 2) == [lex.word("meta/left")]
    assert d(-np.pi / 2) == [lex.word("meta/right")]
    assert d(np.pi) == [lex.word("meta/behind")]
    assert d(np.pi / 4) == [lex.word("meta/ahead"), lex.word("meta/left")]
    assert r._dist_words(0.4) == [lex.word("meta/near")] and r._dist_words(100) == [lex.word("meta/far")]
    assert r._dist_words(5.1) == [lex.number_word(6)]
