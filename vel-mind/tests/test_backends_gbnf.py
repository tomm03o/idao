import random
import re

import pytest

from velmind.backends.fake_server import gbnf_to_regex
from velmind.backends.regex_gbnf import RegexSyntaxError, choices_to_gbnf, sample, to_gbnf

PATTERNS = [
    r"ko (ta|ki)",
    r"(ab)*c",
    r"[a-z]{2,4}(x|yz)?",
    r"ko [0-9]+( [0-9]+)?",
    r"a{3}",
    r"(?:ab|c)+d{0,2}",
    r"[^\n\"]*",
    r"\d{1,3}(\.\d{1,2})?",
    r"(intent/[a-z]+|\w+) ?[0-9]?",
    r"x{2,}y",
    r"[a-c-]+",
    r"[\]\\^]+",
    r".{0,3}z",
    r"(a|b|)c",
    r"héllo [é-ü]+",
    r"\t\n?q",
]


@pytest.mark.parametrize("pat", PATTERNS)
def test_sampled_strings_are_accepted_by_gbnf_translation(pat):
    """Le stringhe generate dall'AST devono essere accettate sia da re sia dalla GBNF (via traduzione indipendente)."""
    rx = re.compile(pat, re.ASCII)
    gx = re.compile(gbnf_to_regex(to_gbnf(pat)), re.DOTALL)
    rng = random.Random(7)
    for _ in range(300):
        s = sample(pat, rng)
        assert rx.fullmatch(s), (pat, s)
        assert gx.fullmatch(s), (pat, s, to_gbnf(pat))


@pytest.mark.parametrize("pat", PATTERNS)
def test_gbnf_language_equals_regex_language_on_random_strings(pat):
    """Equivalenza sul versante negativo: stringhe casuali/mutate hanno lo stesso verdetto."""
    rx = re.compile(pat, re.ASCII)
    gx = re.compile(gbnf_to_regex(to_gbnf(pat)), re.DOTALL)
    rng = random.Random(11)
    alphabet = "abcdxyzkoit 0129.\n\t\"\\]^-é/"
    for _ in range(600):
        base = sample(pat, rng)
        if base and rng.random() < 0.7:
            i = rng.randrange(len(base))
            op = rng.choice("del ins sub".split())
            ch = rng.choice(alphabet)
            base = base[:i] + {"del": "", "ins": ch + base[i:i], "sub": ch}[op] + base[i + (0 if op == "ins" else 1) :]
        else:
            base = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
        assert bool(rx.fullmatch(base)) == bool(gx.fullmatch(base)), (pat, base)


def test_choices_gbnf():
    g = choices_to_gbnf(["intent/move", 'say "x"', "a\nb"])
    rx = re.compile(gbnf_to_regex(g), re.DOTALL)
    for c in ["intent/move", 'say "x"', "a\nb"]:
        assert rx.fullmatch(c)
    assert not rx.fullmatch("intent")


@pytest.mark.parametrize("bad", [r"^a", r"a$", r"a*?", r"(?=a)", r"\bx", r"(a", r"a)", r"[]", r"*a", r"a{3,1}", r"\1"])
def test_unsupported_patterns_raise(bad):
    with pytest.raises(RegexSyntaxError):
        to_gbnf(bad)


def test_gbnf_shape():
    assert to_gbnf("ab") == 'root ::= "ab"\n'
    assert to_gbnf("[a-z]+") == "root ::= [a-z]+\n"
    assert to_gbnf("") == 'root ::= ""\n'
