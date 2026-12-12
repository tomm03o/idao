import random
import re
from re import _parser as sre  # noqa: PLC2701 - serve a campionare dalla regex

import pytest

from velmind.actioncodec import ActionCodec, CodecConfig
from velmind.lexicon import Lexicon
from velmind.schema import Action, ActionSpace, IntentSpec, ParamSpec, Percept

from conftest import CONCEPTS, make_space


def sample_regex(pattern: str, rng: random.Random) -> str:
    """Campiona una stringa dal sottoinsieme semplice (letterali, gruppi, |, ?, {m,n})."""

    def gen(items) -> str:
        out = []
        for op, av in items:
            name = str(op)
            if name == "LITERAL":
                out.append(chr(av))
            elif name == "SUBPATTERN":
                out.append(gen(av[3]))
            elif name == "BRANCH":
                out.append(gen(rng.choice(av[1])))
            elif name == "MAX_REPEAT":
                lo, hi, sub = av
                out.append("".join(gen(sub) for _ in range(rng.randint(lo, hi))))
            else:
                raise AssertionError(f"operatore fuori dal sottoinsieme: {name}")
        return "".join(out)

    return gen(sre.parse(pattern))


def make_refs(n):
    return [Percept("chem", "substance/s1", 1.0, 0.0, float(i + 1)) for i in range(n)]


def build(space, **cfg):
    lex = Lexicon.generate(CONCEPTS, seed=11)
    return lex, ActionCodec(lex, space, CodecConfig(**cfg))


SPACES = {
    "base": make_space(),
    "refs3": make_space(max_refs=3),
    "wide": ActionSpace(
        (
            IntentSpec("intent/move", (ParamSpec("dir", "choice", n=12),)),
            IntentSpec("intent/take", (ParamSpec("target", "percept"), ParamSpec("item", "concept", options=("object/stone", "object/fruit", "object/stick")))),
            IntentSpec("intent/rest"),
        ),
        max_refs=10,
    ),
}


@pytest.mark.parametrize("name", list(SPACES))
@pytest.mark.parametrize("thought", [False, True])
@pytest.mark.parametrize("with_defaults", [False, True])
def test_regex_samples_are_accepted_by_decode(name, thought, with_defaults):
    space = SPACES[name]
    defaults = {"intent/take.item": "object/stone", "intent/move.dir": 0} if with_defaults and name != "refs3" else {}
    if with_defaults and name == "refs3":
        defaults = {"intent/drop.item": "object/stick"}
    lex, codec = build(space, allow_thought=thought, defaults=defaults)
    rng = random.Random(0)
    for n_refs in (None, space.max_refs, 1):
        rx = codec.regex(n_refs)
        refs = make_refs(space.max_refs if n_refs is None else n_refs)
        for _ in range(400):
            s = sample_regex(rx, rng)
            assert re.fullmatch(rx, s)
            d = codec.decode(s, refs)
            assert d.valid, (s, d.error)
            assert d.action.intent in space.names()


@pytest.mark.parametrize("name", list(SPACES))
def test_decode_accepts_only_regex_language(name):
    """Mutazioni (cancella/inserisci/sostituisci/scambia) di stringhe valide:
    decode.valid ⟺ fullmatch della regex, sulla forma canonica."""
    space = SPACES[name]
    defaults = {"intent/take.item": "object/stone"}
    lex, codec = build(space, allow_thought=True, defaults=defaults)
    rng = random.Random(1)
    n_refs = min(space.max_refs, 4)
    rx = codec.regex(n_refs)
    refs = make_refs(n_refs)
    alphabet = sorted(codec.vocab)[:6] + [codec.say_word, codec.think_word, codec.end_word] + lex.digit_words() + [lex.word("object/stone"), lex.word("intent/move"), lex.word("intent/rest")]
    n_valid = n_invalid = 0
    for _ in range(3000):
        toks = sample_regex(rx, rng).split()
        for _ in range(rng.randint(0, 2)):
            op = rng.randrange(4)
            if op == 0 and toks:
                toks.pop(rng.randrange(len(toks)))
            elif op == 1:
                toks.insert(rng.randint(0, len(toks)), rng.choice(alphabet))
            elif op == 2 and toks:
                toks[rng.randrange(len(toks))] = rng.choice(alphabet)
            elif op == 3 and len(toks) > 1:
                i = rng.randrange(len(toks) - 1)
                toks[i], toks[i + 1] = toks[i + 1], toks[i]
        s = " " + " ".join(toks)
        member = re.fullmatch(rx, s) is not None
        d = codec.decode(s, refs)
        assert d.valid == member, (s, d.error, member)
        n_valid += member
        n_invalid += not member
    assert n_valid > 200 and n_invalid > 200  # il test discrimina davvero


@pytest.mark.parametrize("thought", [False, True])
def test_encode_decode_roundtrip(thought):
    lex, codec = build(make_space(), allow_thought=thought)
    refs = make_refs(5)
    voc = codec.vocab
    for action in [
        Action("intent/move", {"dir": 5}),
        Action("intent/eat", {"target": 4}),
        Action("intent/take", {"target": 2, "item": "object/fruit"}),
        Action("intent/rest"),
        Action("intent/drop", {"item": "object/stick"}),
    ]:
        for say in (None, [voc[0], voc[3], voc[7]]):
            th = [voc[1], voc[2]] if thought else None
            text = codec.encode(action, say, th)
            assert text.startswith(" ") and "\n" not in text
            assert re.fullmatch(codec.regex(5), text)
            d = codec.decode(text + "\n", refs)
            assert d.valid and d.action == action and d.say_tokens == say and d.thought == th
    d = codec.decode(codec.encode(Action("intent/eat", {"target": 3})), refs)
    assert d.resolved["target"] is refs[3]
    assert codec.line(Action("intent/rest")).startswith(codec.cue) and codec.line(Action("intent/rest")).endswith("\n")


def test_decode_tolerance_whitespace_cue_and_trailing_lines():
    lex, codec = build(make_space())
    refs = make_refs(2)
    w = lex.word
    txt = f"\n  >  {w('intent/move')}   {lex.number_word(3)}  \nignorato {w('intent/rest')}"
    d = codec.decode(txt, refs)
    assert d.valid and d.action == Action("intent/move", {"dir": 3})


def test_truncation_and_defaults():
    lex, codec = build(make_space(), defaults={"intent/take.item": "object/fruit"})
    refs = make_refs(3)
    w = lex.word
    # item mancante (troncato) con default → valido e segnalato
    d = codec.decode(f" {w('intent/take')} {lex.number_word(1, width=1)}", refs)
    assert d.valid and d.action.args == {"target": 1, "item": "object/fruit"} and d.filled_defaults == ("item",)
    # parlato dopo argomento omesso
    sayw = codec.vocab[0]
    d = codec.decode(f" {w('intent/take')} {lex.number_word(0)} {codec.say_word} {sayw}", refs)
    assert d.valid and d.say_tokens == [sayw] and d.action.args["item"] == "object/fruit"
    # argomento obbligatorio mancante → non valido
    assert not codec.decode(f" {w('intent/move')}", refs).valid
    assert not codec.decode(f" {w('intent/take')}", refs).valid
    # argomento sbagliato (non troncamento) → non valido anche con default
    assert not codec.decode(f" {w('intent/take')} {lex.number_word(0)} {codec.vocab[0]}", refs).valid


def test_invalid_cases():
    lex, codec = build(make_space(), allow_thought=False)
    refs = make_refs(2)
    w = lex.word
    bads = [
        "",
        "   \n",
        "zzzz",
        f" {w('terrain/water')}",  # concetto non intento
        f" {w('intent/move')} {lex.number_word(9)}",  # fuori range
        f" {w('intent/eat')} {lex.number_word(5)}",  # percetto inesistente (n_refs=2)
        f" {w('intent/rest')} {w('intent/rest')}",
        f" {codec.think_word} {codec.vocab[0]} {codec.end_word} {w('intent/rest')}",  # monologo vietato
        f" {w('intent/rest')} {codec.say_word}",  # say senza parole
        f" {w('intent/rest')} {codec.say_word} {w('meta/self')}",  # parola meta nel parlato
        f" {w('intent/rest')} {codec.say_word} " + " ".join([codec.vocab[0]] * 9),  # troppe parole
    ]
    for b in bads:
        d = codec.decode(b, refs)
        assert not d.valid and d.action is None and d.error, b
    # senza percetti l'intento con percept è indisponibile
    assert not codec.decode(f" {w('intent/eat')} {lex.number_word(0)}", []).valid
    assert w("intent/eat") not in "".join(codec.choices_for_intent(0)).split()
    assert " " + w("intent/rest") in codec.choices_for_intent(0)


def test_thought_requires_close_and_vocab():
    lex, codec = build(make_space(), allow_thought=True)
    refs = make_refs(1)
    t = codec.think_word
    assert not codec.decode(f" {t} {codec.vocab[0]}", refs).valid  # non chiuso
    assert not codec.decode(f" {t} {codec.end_word} {lex.word('intent/rest')}", refs).valid  # vuoto
    d = codec.decode(f" {t} {codec.vocab[0]} {codec.end_word} {lex.word('intent/rest')}", refs)
    assert d.valid and d.thought == [codec.vocab[0]]


def test_two_stage_decision_equals_one_stage():
    lex, codec = build(make_space(), defaults={"intent/take.item": "object/stone"})
    rng = random.Random(3)
    refs = make_refs(8)
    rx = codec.regex(8)
    choices = codec.choices_for_intent(8)
    for _ in range(300):
        s = sample_regex(rx, rng)
        head = next(c for c in choices if s.startswith(c) and (len(s) == len(c) or s[len(c)] == " "))
        intent = lex.concept(head.strip())
        rest = s[len(head):]
        assert re.fullmatch(codec.args_regex(intent, 8), rest), (s, rest)
    # e viceversa: ogni (scelta, sample del secondo stadio) è nel linguaggio completo
    for c in choices:
        intent = lex.concept(c.strip())
        for _ in range(50):
            full = c + sample_regex(codec.args_regex(intent, 8), rng)
            assert re.fullmatch(rx, full) and codec.decode(full, refs).valid
    with pytest.raises(ValueError):
        codec.args_regex("intent/eat", 0)


def test_stop_and_max_tokens_hint_and_vocab(lexicon, space):
    codec = ActionCodec(lexicon, space, CodecConfig(allow_thought=True))
    assert codec.stop_strings() == ("\n",)
    h = codec.max_tokens_hint()
    assert h > codec.cfg.max_say_words + codec.cfg.max_think_words
    assert all(not lexicon.concept(w).startswith(("meta/", "intent/")) for w in codec.vocab)

    class Tok:
        def count(self, t):
            return 3 * len(t.split())

    assert ActionCodec(lexicon, space, CodecConfig(allow_thought=True), tokenizer=Tok()).max_tokens_hint() > h


def test_bad_defaults_and_vocab():
    lex = Lexicon.generate(CONCEPTS, seed=11)
    sp = make_space()
    with pytest.raises(ValueError):
        ActionCodec(lex, sp, CodecConfig(defaults={"intent/move.dir": 99}))
    with pytest.raises(ValueError):
        ActionCodec(lex, sp, CodecConfig(defaults={"intent/move.nope": 0}))
    with pytest.raises(ValueError):
        ActionCodec(lex, sp, CodecConfig(say_vocab=("notaword",)))
    codec = ActionCodec(lex, sp, CodecConfig(say_vocab=(lex.word("terrain/water"), lex.word("terrain/rock"))))
    assert not codec.decode(f" {lex.word('intent/rest')} {codec.say_word} {lex.word('substance/s0')}", make_refs(1)).valid
    with pytest.raises(ValueError):
        codec.encode(Action("intent/rest"), utterance_tokens=[lex.word("substance/s0")])
    with pytest.raises(ValueError):
        codec.encode(Action("intent/move", {"dir": 8}))
    with pytest.raises(ValueError):
        codec.encode(Action("intent/move"))
