import json
import re

import pytest

from velmind.lexicon import COMMON_WORDS, META_CONCEPTS, Lexicon, Phonotactics, humanlike

from conftest import CONCEPTS


def test_bijection_prefix_free_and_not_human(lexicon):
    lexicon.verify()
    ws = sorted(lexicon.words())
    assert len(ws) == len(lexicon)
    for a, b in zip(ws, ws[1:]):
        assert not b.startswith(a)
    assert not (set(ws) & COMMON_WORDS)
    assert not any(humanlike(w) for w in ws)
    for c in CONCEPTS + list(META_CONCEPTS):
        assert lexicon.concept(lexicon.word(c)) == c
    assert all(re.fullmatch(r"[a-z]+", w) for w in ws)


def test_deterministic_and_seed_dependent():
    a = Lexicon.generate(CONCEPTS, seed=1)
    b = Lexicon.generate(list(reversed(CONCEPTS)), seed=1)
    c = Lexicon.generate(CONCEPTS, seed=2)
    assert a.to_dict() == b.to_dict()
    assert a.to_dict() != c.to_dict()


def test_namespace_morphology():
    lex = Lexicon.generate([f"terrain/{n}" for n in "abcdefgh"] + [f"substance/s{i}" for i in range(8)], seed=5)
    pre_t = {lex.word(f"terrain/{n}")[:2] for n in "abcdefgh"}
    pre_s = {lex.word(f"substance/s{i}")[:2] for i in range(8)}
    assert len(pre_t) == 1 and len(pre_s) == 1 and pre_t != pre_s


def test_suffix_and_none_modes():
    ph = Phonotactics(affix_mode="suffix")
    lex = Lexicon.generate([f"terrain/t{i}" for i in range(6)], seed=1, phonotactics=ph)
    assert len({lex.word(f"terrain/t{i}")[-2:] for i in range(6)}) == 1
    ph = Phonotactics(affix_mode="none")
    lex = Lexicon.generate([f"terrain/t{i}" for i in range(30)], seed=1, phonotactics=ph)
    assert len({lex.word(f"terrain/t{i}")[:2] for i in range(30)}) > 3


def test_incremental_add_keeps_existing_words(lexicon):
    before = {c: lexicon.word(c) for c in lexicon.concepts()}
    new = lexicon.add([f"substance/n{i}" for i in range(40)] + ["terrain/water"])
    assert len(new) == 40
    assert all(lexicon.word(c) == w for c, w in before.items())
    lexicon.verify()
    assert lexicon.word("substance/n3")[:2] == lexicon.word("substance/s0")[:2]  # stesso affisso


def test_ensure_adds_only_when_missing(lexicon):
    w = lexicon.ensure("terrain/water")
    assert w == lexicon.word("terrain/water")
    w2 = lexicon.ensure("zzz/unknown")
    assert lexicon.concept(w2) == "zzz/unknown"
    with pytest.raises(KeyError):
        lexicon.word("nope/nope")


def test_numbers_roundtrip_and_width(lexicon):
    for n in [0, 1, 7, 8, 9, 63, 64, 100, 511, 4096]:
        assert lexicon.parse_number(lexicon.number_word(n)) == n
    assert lexicon.number_width(7) == 1 and lexicon.number_width(8) == 2 and lexicon.number_width(63) == 2
    w = lexicon.number_word(3, width=3)
    assert len(w.split()) == 3 and lexicon.parse_number(w) == 3
    assert lexicon.parse_number("zzzz") is None and lexicon.parse_number("") is None
    with pytest.raises(ValueError):
        lexicon.number_word(-1)
    with pytest.raises(ValueError):
        lexicon.number_word(100, width=1)


def test_other_number_base():
    lex = Lexicon.generate(CONCEPTS, seed=2, number_base=6)
    assert len(lex.digit_words()) == 6
    assert lex.parse_number(lex.number_word(35)) == 35 and len(lex.number_word(35).split()) == 2


def test_save_load_roundtrip(tmp_path, lexicon):
    p = tmp_path / "lex.json"
    lexicon.save(p)
    json.loads(p.read_text())
    lex2 = Lexicon.load(p)
    assert lex2.to_dict() == lexicon.to_dict()
    lex2.add(["new/concept"])
    lexicon.add(["new/concept"])
    assert lex2.word("new/concept") == lexicon.word("new/concept")  # stesso comportamento dopo il reload


def test_phonotactics_validation():
    with pytest.raises(ValueError):
        Phonotactics(consonants=("a",), vowels=("a",))
    with pytest.raises(ValueError):
        Phonotactics(affix_mode="boh")
    with pytest.raises(ValueError):
        Lexicon.generate([""], seed=0)


def test_custom_phonotactics_inventory():
    ph = Phonotactics(consonants=("k", "t", "m", "n", "s", "l"), vowels=("a", "i", "u"), codas=("n",))
    lex = Lexicon.generate([f"x/c{i}" for i in range(60)], seed=4, phonotactics=ph)
    allowed = set("ktmnsl") | set("aiu")
    assert all(set(w) <= allowed for w in lex.words())
