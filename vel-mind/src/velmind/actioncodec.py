"""Formato di completamento della decisione e suo decodificatore.

Il modello base continua un testo che termina con la *cue* (``>``). Il
completamento valido è una sola riga::

    " " [THINK w+ END " "] INTENTO [" " arg]* [" " SAY w+]

* ``INTENTO``, ``THINK``, ``END``, ``SAY`` sono parole del lessico.
* argomenti ``choice``/``percept``: numero-parola a larghezza fissa (cifre
  con zero iniziale), così il linguaggio è regolare; ``concept``: parola del
  concetto scelto fra ``options``.
* ``THINK … END`` (monologo interiore) solo se ``cfg.allow_thought``.
* ``SAY`` introduce l'emissione di campo in forma di parole (``say_vocab``).
* argomenti **opzionali**: solo i parametri finali con un valore in
  ``cfg.defaults`` (chiave ``"intent/x.param"``) possono mancare; se mancano
  (troncamento per ``max_tokens`` o stile del modello) vengono riempiti col
  default. Un argomento mancante senza default rende la decisione non valida.

``regex()`` descrive esattamente il linguaggio che ``decode`` accetta nella
forma canonica a spazio singolo (verificato per campionamento nei test): è
pensata per il guided decoding di vLLM/llama.cpp. Usa solo letterali, gruppi,
``|``, ``?`` e ``{m,n}``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .lexicon import Lexicon
from .schema import Action, ActionSpace, IntentSpec, ParamSpec, Percept, Scalar
from .tokenizer import Tokenizer


@dataclass
class CodecConfig:
    allow_thought: bool = False
    max_think_words: int = 12
    max_say_words: int = 8  # = MAX_FRAMES: una parola per frame
    say_vocab: tuple[str, ...] | None = None  # None: parole di tutti i concetti non-meta/non-intento
    defaults: dict[str, Scalar] = field(default_factory=dict)
    cue: str = ">"
    tokens_per_word: float = 2.0  # usato da max_tokens_hint senza tokenizer
    max_vocab_in_regex: int = 4096


@dataclass
class Decoded:
    action: Action | None
    say_tokens: list[str] | None
    thought: list[str] | None
    valid: bool
    error: str | None = None
    resolved: dict[str, Percept] = field(default_factory=dict)  # parametro percept -> Percept scelto
    filled_defaults: tuple[str, ...] = ()


class ActionCodec:
    def __init__(
        self,
        lexicon: Lexicon,
        action_space: ActionSpace,
        cfg: CodecConfig | None = None,
        tokenizer: Tokenizer | None = None,
    ):
        self.lex = lexicon
        self.space = action_space
        self.cfg = cfg or CodecConfig()
        self.tok = tokenizer
        for c in ("meta/say", "meta/think", "meta/end"):
            lexicon.ensure(c)
        for it in action_space.intents:
            lexicon.ensure(it.name)
            for p in it.params:
                for o in p.options:
                    lexicon.ensure(o)
        self._validate_defaults()
        self.refresh_vocab()

    # ------------------------------------------------------------------ setup
    def _validate_defaults(self) -> None:
        for key, val in self.cfg.defaults.items():
            iname, _, pname = key.partition(".")
            it = self.space.intent(iname)
            p = next((p for p in it.params if p.name == pname), None)
            if p is None:
                raise ValueError(f"default per parametro inesistente: {key}")
            if p.kind == "concept" and val not in p.options:
                raise ValueError(f"default non valido per {key}")
            if p.kind == "choice" and not (isinstance(val, int) and 0 <= val < p.n):
                raise ValueError(f"default non valido per {key}")
            if p.kind == "percept" and not (isinstance(val, int) and 0 <= val < self.space.max_refs):
                raise ValueError(f"default non valido per {key}")

    def refresh_vocab(self) -> None:
        """Ricalcola il vocabolario di parlato (da chiamare se il lessico cresce)."""
        if self.cfg.say_vocab is not None:
            vocab = list(self.cfg.say_vocab)
            for w in vocab:
                if self.lex.concept(w) is None:
                    raise ValueError(f"parola di say_vocab fuori lessico: {w!r}")
        else:
            vocab = [
                w
                for c, w in self.lex._c2w.items()
                if not c.startswith("meta/") and not c.startswith("intent/")
            ]
        vocab = sorted(set(vocab))
        if not vocab:
            raise ValueError("say_vocab vuoto")
        if len(vocab) > self.cfg.max_vocab_in_regex:
            raise ValueError("vocabolario troppo grande per la regex")
        self.vocab = tuple(vocab)
        self._vocab_set = frozenset(vocab)
        self._regex_cache: dict = {}

    # ------------------------------------------------------------------ props
    @property
    def cue(self) -> str:
        return self.cfg.cue

    @property
    def say_word(self) -> str:
        return self.lex.word("meta/say")

    @property
    def think_word(self) -> str:
        return self.lex.word("meta/think")

    @property
    def end_word(self) -> str:
        return self.lex.word("meta/end")

    def stop_strings(self) -> tuple[str, ...]:
        return ("\n",)

    # --------------------------------------------------------------- param IO
    def _width(self, p: ParamSpec) -> int:
        top = p.n - 1 if p.kind == "choice" else self.space.max_refs - 1
        return self.lex.number_width(top)

    def _values(self, p: ParamSpec, n_refs: int | None) -> list[tuple[str, Scalar]]:
        if p.kind == "concept":
            return [(self.lex.word(o), o) for o in p.options]
        w = self._width(p)
        n = p.n if p.kind == "choice" else (self.space.max_refs if n_refs is None else min(n_refs, self.space.max_refs))
        return [(self.lex.number_word(i, width=w), i) for i in range(n)]

    def _available(self, it: IntentSpec, n_refs: int | None) -> bool:
        if n_refs is None:
            return True
        return all(not (p.kind == "percept") or n_refs >= 1 for p in it.params)

    def _tail_start(self, it: IntentSpec, n_refs: int | None) -> int:
        """Indice del primo parametro del suffisso di parametri tutti omissibili
        (con default; per i percetti il default deve indirizzare un riferimento presente)."""
        eff = self.space.max_refs if n_refs is None else n_refs
        m = len(it.params)
        while m > 0:
            p = it.params[m - 1]
            key = f"{it.name}.{p.name}"
            if key not in self.cfg.defaults or (p.kind == "percept" and int(self.cfg.defaults[key]) >= eff):
                break
            m -= 1
        return m

    def _default(self, it: IntentSpec, p: ParamSpec) -> Scalar:
        return self.cfg.defaults[f"{it.name}.{p.name}"]

    # ------------------------------------------------------------------ regex
    @staticmethod
    def _alt(options: Sequence[str]) -> str:
        opts = list(dict.fromkeys(options))
        return opts[0] if len(opts) == 1 else "(" + "|".join(opts) + ")"

    def _vocab_alt(self) -> str:
        return self._alt(self.vocab)

    def _args_regex(self, it: IntentSpec, n_refs: int | None) -> str | None:
        """Regex degli argomenti (ciascuno preceduto da spazio) o None se
        l'intento non è disponibile con n_refs riferimenti."""
        if not self._available(it, n_refs):
            return None
        m = self._tail_start(it, n_refs)
        parts = [" " + self._alt([w for w, _ in self._values(p, n_refs)]) for p in it.params[:m]]
        tail = ""
        for p in reversed(it.params[m:]):
            tail = "(" + " " + self._alt([w for w, _ in self._values(p, n_refs)]) + tail + ")?"
        return "".join(parts) + tail

    def _say_regex(self) -> str:
        return f"( {self.say_word}( {self._vocab_alt()}){{1,{self.cfg.max_say_words}}})?"

    def thought_regex(self) -> str:
        """Blocco di monologo (incluso lo spazio iniziale), obbligatorio se presente."""
        return (
            f" {self.think_word}( {self._vocab_alt()}){{1,{self.cfg.max_think_words}}} {self.end_word}"
        )

    def args_regex(self, intent: str, n_refs: int | None = None) -> str:
        """Regex del resto della riga dopo la parola-intento (secondo stadio)."""
        it = self.space.intent(intent)
        a = self._args_regex(it, n_refs)
        if a is None:
            raise ValueError(f"intento non disponibile con n_refs={n_refs}")
        return a + self._say_regex()

    def choices_for_intent(self, n_refs: int | None = None) -> tuple[str, ...]:
        """Primo stadio: stringhe (con spazio iniziale) fra cui scegliere l'intento."""
        return tuple(
            " " + self.lex.word(it.name) for it in self.space.intents if self._available(it, n_refs)
        )

    def regex(self, n_refs: int | None = None) -> str:
        """Regex dell'intero completamento (dopo la cue). ``n_refs``: numero di
        percetti indirizzabili presenti nel prompt (None = max_refs)."""
        key = n_refs
        if key in self._regex_cache:
            return self._regex_cache[key]
        alts = []
        for it in self.space.intents:
            a = self._args_regex(it, n_refs)
            if a is not None:
                alts.append(self.lex.word(it.name) + a)
        if not alts:
            raise ValueError("nessun intento disponibile")
        r = " "
        if self.cfg.allow_thought:
            r += f"({self.think_word}( {self._vocab_alt()}){{1,{self.cfg.max_think_words}}} {self.end_word} )?"
        r += self._alt(alts) + self._say_regex()
        self._regex_cache[key] = r
        return r

    def max_tokens_hint(self) -> int:
        """Stima per eccesso dei token del completamento più lungo (+1 a-capo)."""
        cfg = self.cfg
        words = 0
        longest = 1
        for it in self.space.intents:
            w = 1
            for p in it.params:
                w += self._width(p) if p.kind != "concept" else 1
            longest = max(longest, w)
        words += longest + 1 + cfg.max_say_words
        if cfg.allow_thought:
            words += cfg.max_think_words + 2
        if self.tok is not None:
            sample = [" " + w for w in self.vocab[:512]] + [" " + w for w in self.lex.digit_words()]
            per = max(self.tok.count(s) for s in sample)
        else:
            per = cfg.tokens_per_word
        return int(words * per + 1 + 0.999)

    # ----------------------------------------------------------------- encode
    def encode(
        self,
        action: Action,
        utterance_tokens: Sequence[str] | None = None,
        thought: Sequence[str] | None = None,
    ) -> str:
        it = self.space.intent(action.intent)
        out = [self.lex.word(it.name)]
        for p in it.params:
            if p.name in action.args:
                v = action.args[p.name]
            elif f"{it.name}.{p.name}" in self.cfg.defaults:
                v = self._default(it, p)
            else:
                raise ValueError(f"manca l'argomento {p.name!r} di {it.name}")
            if p.kind == "concept":
                if v not in p.options:
                    raise ValueError(f"valore non ammesso per {p.name}: {v!r}")
                out.append(self.lex.word(str(v)))
            else:
                top = p.n if p.kind == "choice" else self.space.max_refs
                if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < top:
                    raise ValueError(f"valore non ammesso per {p.name}: {v!r}")
                out.append(self.lex.number_word(v, width=self._width(p)))
        body = " ".join(out)
        if thought:
            if not self.cfg.allow_thought:
                raise ValueError("monologo non consentito")
            self._check_words(thought, self.cfg.max_think_words, "pensiero")
            body = f"{self.think_word} {' '.join(thought)} {self.end_word} {body}"
        if utterance_tokens:
            self._check_words(utterance_tokens, self.cfg.max_say_words, "parlato")
            body += f" {self.say_word} {' '.join(utterance_tokens)}"
        return " " + body

    def line(self, action: Action, utterance_tokens=None, thought=None) -> str:
        """Riga completa come appare nel testo: cue + completamento + a-capo."""
        return self.cue + self.encode(action, utterance_tokens, thought) + "\n"

    def _check_words(self, words: Sequence[str], mx: int, what: str) -> None:
        if not 1 <= len(words) <= mx:
            raise ValueError(f"{what}: servono 1..{mx} parole")
        for w in words:
            if w not in self._vocab_set:
                raise ValueError(f"{what}: parola fuori vocabolario: {w!r}")

    # ----------------------------------------------------------------- decode
    def decode(self, text: str, refs: Sequence[Percept] = ()) -> Decoded:
        def bad(msg: str) -> Decoded:
            return Decoded(None, None, None, False, msg)

        body = text.lstrip()
        if body.startswith(self.cue):
            body = body[len(self.cue) :].lstrip()
        toks = body.split("\n", 1)[0].split()
        if not toks:
            return bad("completamento vuoto")
        n_refs = len(refs)
        i = 0
        thought: list[str] | None = None
        if toks[0] == self.think_word:
            if not self.cfg.allow_thought:
                return bad("monologo non consentito")
            try:
                j = toks.index(self.end_word, 1)
            except ValueError:
                return bad("monologo non chiuso")
            thought = toks[1:j]
            if not 1 <= len(thought) <= self.cfg.max_think_words:
                return bad("monologo di lunghezza non valida")
            if any(w not in self._vocab_set for w in thought):
                return bad("parola fuori vocabolario nel monologo")
            i = j + 1
            if i >= len(toks):
                return bad("manca l'intento")
        concept = self.lex.concept(toks[i])
        it = None
        if concept is not None:
            it = next((x for x in self.space.intents if x.name == concept), None)
        if it is None:
            return bad(f"intento sconosciuto: {toks[i]!r}")
        if not self._available(it, n_refs):
            return bad("intento non disponibile senza percetti")
        i += 1
        args: dict[str, Scalar] = {}
        resolved: dict[str, Percept] = {}
        filled: list[str] = []
        m = self._tail_start(it, n_refs)
        for pi, p in enumerate(it.params):
            at_end = i >= len(toks) or toks[i] == self.say_word
            if at_end:
                if pi < m:
                    return bad(f"manca l'argomento {p.name!r}")
                for q in it.params[pi:]:
                    dv = self._default(it, q)
                    args[q.name] = dv
                    filled.append(q.name)
                    if q.kind == "percept":
                        resolved[q.name] = refs[int(dv)]
                break
            if p.kind == "concept":
                c = self.lex.concept(toks[i])
                if c is None or c not in p.options:
                    return bad(f"valore non ammesso per {p.name!r}: {toks[i]!r}")
                args[p.name] = c
                i += 1
            else:
                w = self._width(p)
                chunk = toks[i : i + w]
                if len(chunk) < w:
                    return bad(f"argomento {p.name!r} troncato")
                v = self.lex.parse_number(chunk)
                limit = p.n if p.kind == "choice" else n_refs
                if v is None or v >= limit:
                    return bad(f"valore non ammesso per {p.name!r}")
                args[p.name] = v
                if p.kind == "percept":
                    resolved[p.name] = refs[v]
                i += w
        say: list[str] | None = None
        if i < len(toks):
            if toks[i] != self.say_word:
                return bad(f"token inatteso: {toks[i]!r}")
            say = toks[i + 1 :]
            if not 1 <= len(say) <= self.cfg.max_say_words:
                return bad("parlato di lunghezza non valida")
            if any(w not in self._vocab_set for w in say):
                return bad("parola fuori vocabolario nel parlato")
        return Decoded(Action(it.name, args), say, thought, True, None, resolved, tuple(filled))
