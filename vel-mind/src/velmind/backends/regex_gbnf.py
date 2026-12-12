"""Convertitore da un sottoinsieme di espressioni regolari a GBNF (llama.cpp).

Sottoinsieme supportato (sintassi ``re`` di Python, semantica di *fullmatch*):

* letterali e escape (``\\n \\t \\r \\\\ \\. ...``), qualsiasi carattere Unicode
* classi ``[a-z0-9_]``, ``[^...]``, con escape ``\\d \\w \\s`` dentro la classe
* ``.`` (qualsiasi carattere tranne ``\\n``), ``\\d \\D \\w \\W \\s \\S``  (le abbreviazioni sono solo ASCII, come con ``re.ASCII``)
* gruppi ``( ... )`` e ``(?: ... )`` (entrambi non catturanti), alternanza ``|``
* quantificatori ``? * + {m} {m,} {m,n}`` (solo greedy: il suffisso lazy ``?`` è
  rifiutato perché in GBNF non ha significato)

Non supportati (sollevano ``RegexSyntaxError``): ancore ``^ $ \\b``, riferimenti
all'indietro, lookaround, flag inline. GBNF riconosce sempre l'intera stringa,
quindi ``^``/``$`` sarebbero ridondanti; vengono rifiutati per non nascondere
errori di intento.

Oltre alla conversione ``to_gbnf`` il modulo espone ``sample`` (generatore di
stringhe valide dall'AST) usato dai test di equivalenza.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

__all__ = ["RegexSyntaxError", "to_gbnf", "choices_to_gbnf", "parse", "sample"]


class RegexSyntaxError(ValueError):
    pass


# ----------------------------------------------------------------- AST ----
@dataclass(frozen=True)
class Lit:
    text: str


@dataclass(frozen=True)
class CharClass:
    ranges: tuple[tuple[int, int], ...]  # intervalli di code point inclusivi, normalizzati
    negated: bool = False


@dataclass(frozen=True)
class Seq:
    items: tuple["Node", ...]


@dataclass(frozen=True)
class Alt:
    options: tuple["Node", ...]


@dataclass(frozen=True)
class Repeat:
    node: "Node"
    lo: int
    hi: int | None  # None = illimitato


Node = Lit | CharClass | Seq | Alt | Repeat

_DIGIT = ((ord("0"), ord("9")),)
_WORD = ((ord("0"), ord("9")), (ord("A"), ord("Z")), (ord("_"), ord("_")), (ord("a"), ord("z")))
_SPACE = ((9, 10), (13, 13), (32, 32))  # \t \n \r ' ' (\f \v esclusi: irrilevanti per i nostri prompt)
_SIMPLE_ESC = {"n": "\n", "t": "\t", "r": "\r", "f": "\f", "v": "\v", "0": "\0"}
_CLASS_ESC = {"d": (_DIGIT, False), "D": (_DIGIT, True), "w": (_WORD, False), "W": (_WORD, True), "s": (_SPACE, False), "S": (_SPACE, True)}
_MAXCP = 0x10FFFF


def _normalize(ranges: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    rs = sorted(ranges)
    out: list[list[int]] = []
    for lo, hi in rs:
        if out and lo <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return tuple((a, b) for a, b in out)


def _complement(ranges: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    out = []
    prev = 0
    for lo, hi in ranges:
        if lo > prev:
            out.append((prev, lo - 1))
        prev = hi + 1
    if prev <= _MAXCP:
        out.append((prev, _MAXCP))
    return tuple(out)


class _Parser:
    def __init__(self, src: str):
        self.s = src
        self.i = 0

    def error(self, msg: str) -> RegexSyntaxError:
        return RegexSyntaxError(f"{msg} (posizione {self.i} in {self.s!r})")

    def peek(self) -> str | None:
        return self.s[self.i] if self.i < len(self.s) else None

    def take(self) -> str:
        c = self.s[self.i]
        self.i += 1
        return c

    def parse(self) -> Node:
        node = self.alt()
        if self.i != len(self.s):
            raise self.error("carattere inatteso (parentesi non bilanciata?)")
        return node

    def alt(self) -> Node:
        opts = [self.seq()]
        while self.peek() == "|":
            self.take()
            opts.append(self.seq())
        return opts[0] if len(opts) == 1 else Alt(tuple(opts))

    def seq(self) -> Node:
        items: list[Node] = []
        while True:
            c = self.peek()
            if c is None or c in "|)":
                break
            items.append(self.quantified())
        # fonde i letterali adiacenti
        merged: list[Node] = []
        for it in items:
            if isinstance(it, Lit) and merged and isinstance(merged[-1], Lit):
                merged[-1] = Lit(merged[-1].text + it.text)  # type: ignore[union-attr]
            else:
                merged.append(it)
        if len(merged) == 1:
            return merged[0]
        return Seq(tuple(merged))

    def quantified(self) -> Node:
        atom = self.atom()
        c = self.peek()
        if c is None:
            return atom
        if c in "?*+":
            self.take()
            lo, hi = {"?": (0, 1), "*": (0, None), "+": (1, None)}[c]
        elif c == "{":
            save = self.i
            q = self.brace()
            if q is None:
                self.i = save
                return atom
            lo, hi = q
        else:
            return atom
        if self.peek() in ("?", "+"):
            raise self.error("quantificatori lazy/possessivi non supportati")
        return Repeat(atom, lo, hi)

    def brace(self) -> tuple[int, int | None] | None:
        # '{' già visto
        self.take()
        j = self.s.find("}", self.i)
        if j < 0:
            return None
        body = self.s[self.i : j]
        parts = body.split(",")
        try:
            if len(parts) == 1:
                lo = hi = int(parts[0])
            elif len(parts) == 2:
                lo = int(parts[0]) if parts[0].strip() else 0
                hi = int(parts[1]) if parts[1].strip() else None
            else:
                return None
        except ValueError:
            return None
        if lo < 0 or (hi is not None and hi < lo):
            raise self.error("intervallo {m,n} non valido")
        self.i = j + 1
        return lo, hi

    def atom(self) -> Node:
        c = self.take()
        if c == "(":
            if self.s.startswith("?", self.i):
                if self.s.startswith("?:", self.i):
                    self.i += 2
                else:
                    raise self.error("gruppi speciali (?...) non supportati, solo (?:...)")
            inner = self.alt()
            if self.peek() != ")":
                raise self.error("parentesi ')' mancante")
            self.take()
            return inner
        if c == "[":
            return self.char_class()
        if c == ".":
            return CharClass(((10, 10),), negated=True)
        if c == "\\":
            return self.escape_outside()
        if c in "^$":
            raise self.error("ancore ^ e $ non supportate (la corrispondenza è sempre completa)")
        if c in "*+?":
            raise self.error("quantificatore senza operando")
        return Lit(c)

    def escape_outside(self) -> Node:
        if self.peek() is None:
            raise self.error("escape finale")
        e = self.take()
        if e in _CLASS_ESC:
            rs, neg = _CLASS_ESC[e]
            return CharClass(_normalize(rs), negated=neg)
        if e in _SIMPLE_ESC:
            return Lit(_SIMPLE_ESC[e])
        if e in "bBAZ" or e.isdigit():
            raise self.error(f"escape \\{e} non supportato")
        if e == "x":
            h = self.s[self.i : self.i + 2]
            self.i += 2
            return Lit(chr(int(h, 16)))
        if e == "u":
            h = self.s[self.i : self.i + 4]
            self.i += 4
            return Lit(chr(int(h, 16)))
        return Lit(e)

    def char_class(self) -> Node:
        negated = False
        if self.peek() == "^":
            self.take()
            negated = True
        ranges: list[tuple[int, int]] = []
        first = True
        while True:
            c = self.peek()
            if c is None:
                raise self.error("classe ']' mancante")
            if c == "]" and not first:
                self.take()
                break
            first = False
            lo = self.class_atom(ranges)
            if lo is None:
                continue
            if self.peek() == "-" and self.s[self.i + 1 : self.i + 2] not in ("]", ""):
                self.take()
                hi = self.class_atom(ranges)
                if hi is None:
                    raise self.error("intervallo di classe con classe-abbreviazione")
                if hi < lo:
                    raise self.error("intervallo di classe invertito")
                ranges.append((lo, hi))
            else:
                ranges.append((lo, lo))
        if not ranges:
            raise self.error("classe vuota")
        return CharClass(_normalize(ranges), negated=negated)

    def class_atom(self, ranges: list[tuple[int, int]]) -> int | None:
        c = self.take()
        if c != "\\":
            return ord(c)
        if self.peek() is None:
            raise self.error("escape finale")
        e = self.take()
        if e in _CLASS_ESC:
            rs, neg = _CLASS_ESC[e]
            ranges.extend(_complement(_normalize(rs)) if neg else rs)
            return None
        if e in _SIMPLE_ESC:
            return ord(_SIMPLE_ESC[e])
        if e == "x":
            h = self.s[self.i : self.i + 2]
            self.i += 2
            return int(h, 16)
        if e == "u":
            h = self.s[self.i : self.i + 4]
            self.i += 4
            return int(h, 16)
        return ord(e)


def parse(pattern: str) -> Node:
    """Parsa ``pattern`` e restituisce l'AST."""
    return _fix(_Parser(pattern).parse())


def _fix(n: Node) -> Node:
    """Rende il quantificatore applicabile solo all'ultimo carattere dei letterali.

    Il parser fonde i letterali *dopo* aver applicato i quantificatori
    (``ab*`` -> Lit('a'), Repeat(Lit('b')) -> fusione solo tra Lit adiacenti),
    quindi qui basta ricorrere sui figli.
    """
    if isinstance(n, Seq):
        return Seq(tuple(_fix(c) for c in n.items))
    if isinstance(n, Alt):
        return Alt(tuple(_fix(c) for c in n.options))
    if isinstance(n, Repeat):
        return Repeat(_fix(n.node), n.lo, n.hi)
    return n


# ---------------------------------------------------------------- GBNF ----
def _gbnf_str(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif o < 0x20 or o == 0x7F:
            out.append(f"\\x{o:02X}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _class_char(cp: int) -> str:
    ch = chr(cp)
    if ch in "]\\^-[":
        return "\\" + ch
    if ch == "\n":
        return "\\n"
    if ch == "\r":
        return "\\r"
    if ch == "\t":
        return "\\t"
    if cp < 0x20 or cp == 0x7F:
        return f"\\x{cp:02X}"
    return ch


def _gbnf_class(c: CharClass) -> str:
    parts = []
    for lo, hi in c.ranges:
        parts.append(_class_char(lo) if lo == hi else f"{_class_char(lo)}-{_class_char(hi)}")
    return "[" + ("^" if c.negated else "") + "".join(parts) + "]"


def _emit(n: Node) -> str:
    """Espressione a livello di sequenza/alternanza (non serve racchiuderla per un'opzione di Alt)."""
    if isinstance(n, Lit):
        return _gbnf_str(n.text)
    if isinstance(n, CharClass):
        return _gbnf_class(n)
    if isinstance(n, Seq):
        return " ".join(_atom(i) for i in n.items) if n.items else '""'
    if isinstance(n, Alt):
        return " | ".join(_emit(o) for o in n.options)
    if isinstance(n, Repeat):
        return _emit_repeat(n)
    raise TypeError(n)


def _atom(n: Node) -> str:
    """Elemento utilizzabile dentro una sequenza (Alt/Seq annidati vanno tra parentesi)."""
    if isinstance(n, (Alt, Seq)):
        return f"({_emit(n)})"
    return _emit(n)  # Lit, CharClass, Repeat (già lista di elementi)


def _operand(n: Node) -> str:
    """Operando di un quantificatore postfisso."""
    if isinstance(n, CharClass) or (isinstance(n, Lit) and len(n.text) == 1):
        return _emit(n)
    return f"({_emit(n)})"


def _emit_repeat(r: Repeat) -> str:
    # Espansione esplicita di {m,n}: massima compatibilità con versioni di GBNF senza intervalli.
    base = _operand(r.node)
    lo, hi = r.lo, r.hi
    if hi is None:
        if lo == 0:
            return f"{base}*"
        return " ".join([base] * (lo - 1) + [f"{base}+"])
    if hi == 0:
        return '""'
    parts = [base] * lo
    opt = hi - lo
    if opt > 0:
        parts.append(f"({base}" + f" ({base}" * (opt - 1) + ")?" * (opt - 1) + ")?")
    return " ".join(parts)


def to_gbnf(pattern: str, rule: str = "root") -> str:
    """Converte ``pattern`` in una grammatica GBNF con regola iniziale ``rule``."""
    ast = parse(pattern)
    return f"{rule} ::= {_emit(ast)}\n"


def choices_to_gbnf(choices: Iterable[str], rule: str = "root") -> str:
    cs = list(choices)
    if not cs:
        raise ValueError("choices vuoto")
    return f"{rule} ::= " + " | ".join(_gbnf_str(c) for c in cs) + "\n"


# ------------------------------------------------------------- sampler ----
def sample(pattern_or_ast: str | Node, rng: random.Random, max_rep: int = 4, alphabet: str | None = None) -> str:
    """Genera una stringa che soddisfa il pattern (per test di equivalenza)."""
    ast = parse(pattern_or_ast) if isinstance(pattern_or_ast, str) else pattern_or_ast
    pool = alphabet or "abcXYZ019 _-.,;:/\n\t"

    def pick(c: CharClass) -> str:
        allowed = _complement(c.ranges) if c.negated else c.ranges
        cands = [ch for ch in pool if any(lo <= ord(ch) <= hi for lo, hi in allowed)]
        if cands:
            return rng.choice(cands)
        lo, hi = rng.choice(allowed)
        return chr(rng.randint(lo, min(hi, lo + 50)))

    def go(n: Node) -> str:
        if isinstance(n, Lit):
            return n.text
        if isinstance(n, CharClass):
            return pick(n)
        if isinstance(n, Seq):
            return "".join(go(i) for i in n.items)
        if isinstance(n, Alt):
            return go(rng.choice(n.options))
        if isinstance(n, Repeat):
            hi = n.hi if n.hi is not None else n.lo + max_rep
            return "".join(go(n.node) for _ in range(rng.randint(n.lo, hi)))
        raise TypeError(n)

    return go(ast)
