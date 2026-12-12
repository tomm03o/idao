"""Assemblaggio del prompt di decisione per il modello base.

Layout (ordinato per massimizzare il prefisso comune tra chiamate dello
stesso agente, cioè i colpi di prefix cache del server)::

    # intestazione identitaria (stabile)        ┐
    # tratti del genoma quantizzati (stabile)   │ PREFISSO: cambia solo al
    fatti semantici consolidati (stabile)       ┘ sonno o al cambio di stadio
    righe recenti (finestra, append-only a pagine, include l'osservazione corrente)
    ricordi recuperati (volatili: dipendono dalla query, quindi DOPO la finestra)
    cue ("> ")

Le sole parole del testo sono parole del lessico; la struttura usa simboli
non linguistici (``# > \\n``). Nessuna cifra araba.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .actioncodec import ActionCodec
from .lexicon import Lexicon
from .memory import MemoryContext
from .render import Renderer, RenderedObs
from .schema import Percept
from .tokenizer import Tokenizer


@dataclass
class AgentCard:
    agent_id: int
    lineage: int = 0
    stage: str = "adult"
    age_ticks: int = 0
    traits: dict[str, float] = field(default_factory=dict)  # in [0,1]; chiavi = id di concetto o nomi semplici


@dataclass
class PromptConfig:
    max_context_tokens: int = 1536
    ticks_per_day: int = 64
    season_days: int = 30
    trait_low: float = 0.34
    trait_high: float = 0.67


@dataclass
class Prompt:
    text: str
    prefix_chars: int
    n_tokens: int
    n_prefix_tokens: int
    refs: list[Percept]
    stop: tuple[str, ...]
    constraint_regex: str
    dropped_retrieved: int = 0  # righe
    dropped_recent: int = 0
    dropped_semantic: int = 0
    dropped_obs: int = 0

    @property
    def prefix(self) -> str:
        return self.text[: self.prefix_chars]


class PromptBuilder:
    def __init__(
        self,
        lexicon: Lexicon,
        renderer: Renderer,
        codec: ActionCodec,
        tokenizer: Tokenizer,
        cfg: PromptConfig | None = None,
    ):
        self.lex = lexicon
        self.renderer = renderer
        self.codec = codec
        self.tok = tokenizer
        self.cfg = cfg or PromptConfig()
        self._mem_word = lexicon.ensure("meta/memory")
        self._sep = "#"

    # --------------------------------------------------------------- header
    def header_lines(self, card: AgentCard) -> list[str]:
        lex, c = self.lex, self.cfg
        seasons = card.age_ticks // max(1, c.ticks_per_day * c.season_days)
        head = " ".join(
            [
                self._sep,
                lex.ensure("meta/self"),
                lex.ensure("meta/lineage"),
                lex.number_word(max(0, card.lineage)),
                lex.ensure(f"stage/{card.stage}"),
                lex.ensure("meta/age"),
                lex.number_word(seasons),
            ]
        )
        out = [head]
        if card.traits:
            parts = [self._sep]
            for k in sorted(card.traits):
                v = float(card.traits[k])
                lvl = "meta/level_low" if v < c.trait_low else "meta/level_high" if v >= c.trait_high else "meta/level_ok"
                parts += [lex.ensure(k if "/" in k else f"trait/{k}"), lex.ensure(lvl)]
            out.append(" ".join(parts))
        return out

    # ---------------------------------------------------------------- build
    def build(self, card: AgentCard, mem_ctx: MemoryContext, rendered: RenderedObs, tick: int) -> Prompt:
        cue = self.codec.cue
        header = self.header_lines(card)
        sem = list(mem_ctx.semantic_lines)
        recent = list(mem_ctx.recent_lines)
        obs = list(rendered.lines)
        if obs and recent[-len(obs) :] == obs:
            extra: list[str] = []  # l'osservazione corrente è già in coda alla finestra
        else:
            extra = obs
        retrieved = list(mem_ctx.retrieved_lines)

        cnt = self.tok.count
        limit = self.cfg.max_context_tokens
        dropped = {"retrieved": 0, "recent": 0, "semantic": 0, "obs": 0}

        def assemble() -> tuple[str, int]:
            prefix = "".join(ln + "\n" for ln in header + sem)
            body = "".join(ln + "\n" for ln in recent + extra + retrieved)
            return prefix + body + cue, len(prefix)

        def estimate() -> int:
            return sum(cnt(ln + "\n") for ln in header + sem + recent + extra + retrieved) + cnt(cue)

        # stima additiva, poi verifica esatta (un tokenizer reale non è additivo)
        def over() -> bool:
            return estimate() > limit

        def drop_retrieved() -> bool:
            if not retrieved:
                return False
            n = 1
            while n < len(retrieved) and retrieved[n].split()[:1] != [self._mem_word]:
                n += 1  # rimuove il blocco-ricordo più vecchio per intero
            del retrieved[:n]
            dropped["retrieved"] += n
            return True

        def drop_recent() -> bool:
            if not recent:
                return False
            recent.pop(0)
            dropped["recent"] += 1
            return True

        def drop_sem() -> bool:
            if not sem:
                return False
            sem.pop()
            dropped["semantic"] += 1
            return True

        def drop_obs() -> bool:
            if not extra:
                return False
            extra.pop()
            dropped["obs"] += 1
            return True

        for step in (drop_retrieved, drop_recent, drop_sem, drop_obs):
            while over() and step():
                pass
        text, plen = assemble()
        n = cnt(text)
        while n > limit:  # correzione esatta
            if not any(step() for step in (drop_retrieved, drop_recent, drop_sem, drop_obs)):
                break
            text, plen = assemble()
            n = cnt(text)
        if n > limit:
            raise ValueError(f"intestazione + cue ({n} token) superano max_context_tokens={limit}")
        refs = list(rendered.refs)
        return Prompt(
            text=text,
            prefix_chars=plen,
            n_tokens=n,
            n_prefix_tokens=cnt(text[:plen]),
            refs=refs,
            stop=self.codec.stop_strings(),
            constraint_regex=self.codec.regex(len(refs)),
            dropped_retrieved=dropped["retrieved"],
            dropped_recent=dropped["recent"],
            dropped_semantic=dropped["semantic"],
            dropped_obs=dropped["obs"],
        )


class PrefixTracker:
    """Misura la quota di prefisso condivisa tra prompt consecutivi dello stesso
    agente: è il limite superiore dei token serviti dalla prefix cache."""

    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
        self._last: dict[int, str] = {}
        self.calls = 0
        self.shared_tokens = 0
        self.total_tokens = 0

    def update(self, agent_id: int, text: str) -> float:
        prev = self._last.get(agent_id)
        self._last[agent_id] = text
        if prev is None:
            return 0.0
        shared = len(os.path.commonprefix([prev, text]))
        shared = text.rfind("\n", 0, shared) + 1  # confine di riga: sicuro rispetto alla tokenizzazione
        s = self.tok.count(text[:shared]) if shared else 0
        n = self.tok.count(text)
        self.calls += 1
        self.shared_tokens += s
        self.total_tokens += n
        return s / n if n else 0.0

    @property
    def hit_rate(self) -> float:
        return self.shared_tokens / self.total_tokens if self.total_tokens else 0.0

    def forget(self, agent_id: int) -> None:
        self._last.pop(agent_id, None)
