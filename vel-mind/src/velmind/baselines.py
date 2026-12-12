"""Politiche di riferimento per il mondo di coordinamento (tetto e pavimento).

Servono a dare scala agli esperimenti: un punteggio della mente LLM ha senso
solo tra il pavimento (politica casuale valida) e il tetto (coordinamento
perfetto sul canale reale). Sono *backend* nel senso di ``backends.base``, così
passano dallo stesso ciclo di popolazione, prompt e canale di una mente vera.
"""
from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np

from .actioncodec import ActionCodec
from .backends.base import Capabilities, GenRequest, GenResult
from .lexicon import Lexicon
from .schema import Action
from .toyworld import DIR_CONCEPTS, INTENT_EAT, INTENT_MOVE, INTENT_REST, CoordinationWorld, N_DIRS


def _caps() -> Capabilities:
    return Capabilities(guided_regex=True, guided_choice=True, prefix_cache=True, max_concurrency=10**6, context_window=1 << 20)


class RandomPolicyBackend:
    """Pavimento: sceglie un intento valido e argomenti validi a caso, per qualunque
    ``ActionSpace`` (e a volte parla a caso). Rispetta il formato del codec."""

    name = "random-policy"
    capabilities = _caps()

    def __init__(self, codec: ActionCodec, say_vocab: Sequence[str], seed: int = 0, p_say: float = 0.3):
        self.codec, self.say_vocab = codec, list(say_vocab)
        self.rng = np.random.default_rng(seed)
        self.p_say = p_say

    def _random_action(self) -> Action:
        space = self.codec.space
        it = space.intents[int(self.rng.integers(len(space.intents)))]
        args: dict = {}
        for p in it.params:
            if p.kind == "choice":
                args[p.name] = int(self.rng.integers(p.n))
            elif p.kind == "percept":
                args[p.name] = 0  # l'indice 0 esiste sempre quando il percetto è disponibile
            else:
                args[p.name] = p.options[int(self.rng.integers(len(p.options)))]
        return Action(it.name, args)

    def generate_batch(self, requests):
        out = []
        for r in requests:
            act = self._random_action()
            say = [self.say_vocab[int(self.rng.integers(len(self.say_vocab)))]] if self.say_vocab and self.rng.random() < self.p_say else None
            try:
                text = self.codec.encode(act, utterance_tokens=say)
            except ValueError:
                text = self.codec.encode(Action(self.codec.space.intents[0].name, {}))
            out.append(GenResult(r.request_id, text, "stop", prompt_tokens=len(r.prompt.split()), completion_tokens=len(text.split())))
        return out

    def close(self) -> None:
        return None


class OraclePolicyBackend:
    """Tetto: il vedente dice la direzione vera del cibo e si muove verso di essa;
    il cieco **usa solo ciò che ha sentito** (parsa la riga di campo nel prompt) e
    mangia quando il cibo è a portata di vista. Il vedente usa la verità del mondo
    (è un oracolo per definizione); il cieco no: misura ciò che il canale porta."""

    name = "oracle-policy"
    capabilities = _caps()

    def __init__(self, world: CoordinationWorld, lexicon: Lexicon, codec: ActionCodec, seed: int = 0):
        self.w, self.lex, self.codec = world, lexicon, codec
        self.rng = np.random.default_rng(seed)
        self._dir: dict[int, int] = {}  # ultima direzione per agente: senza informazione il cieco prosegue dritto (miglior ricerca non informata)
        self._dir_words = [lexicon.word(c) for c in DIR_CONCEPTS]
        self._heard = lexicon.word("meta/heard")
        self._say = lexicon.word("meta/say")
        self._food = lexicon.word("entity/food")
        self._near = lexicon.word("meta/near")

    def _dir_sector(self, agent) -> int:
        """Settore della direzione cibo rispetto al CIECO della coppia (il contenuto vero
        del messaggio, ``ground_truth().per_agent[cieco]['referent']``)."""
        blind = next((b for b in self.w._agents.values() if b.pair == agent.pair and not b.seer), agent)
        fx, fy = self.w._food[agent.pair]
        return self.w._sector(self.w._delta(blind.x, fx), self.w._delta(blind.y, fy))

    def _one(self, r: GenRequest) -> str:
        aid = int(r.request_id.split(":")[0])
        ag = self.w._agents.get(aid)
        if ag is None:
            return self.codec.encode(Action(INTENT_REST))
        if ag.seer:
            s = self._dir_sector(ag)
            return self.codec.encode(Action(INTENT_REST), utterance_tokens=[self._dir_words[s]])
        lines = r.prompt.split("\n")
        for ln in reversed(lines):
            toks = ln.split()
            if toks and toks[0] == self._food:  # percetto di cibo nel proprio campo visivo ravvicinato
                pass
            if self._food in toks and self._near in toks:
                return self.codec.encode(Action(INTENT_EAT))
        for ln in reversed(lines):
            toks = ln.split()
            if toks and toks[0] == self._heard and self._say in toks:
                heard = [t for t in toks[toks.index(self._say) + 1 :] if t in self._dir_words]
                if heard:
                    self._dir[aid] = self._dir_words.index(heard[-1])
                    return self.codec.encode(Action(INTENT_MOVE, {"dir": self._dir[aid]}))
        if aid not in self._dir:
            self._dir[aid] = int(self.rng.integers(N_DIRS))
        return self.codec.encode(Action(INTENT_MOVE, {"dir": self._dir[aid]}))

    def generate_batch(self, requests):
        out = []
        for r in requests:
            text = self._one(r)
            out.append(GenResult(r.request_id, text, "stop", prompt_tokens=len(r.prompt.split()), completion_tokens=len(text.split())))
        return out

    def close(self) -> None:
        return None
