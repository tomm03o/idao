"""Sistema 2: il LLM come deliberazione rara che *consiglia* il nucleo.

Perché consiglio e non comando (audit, primo principio)
-------------------------------------------------------
Un modello base che legge parole inventate senza il pretraining della fase 1 non
ha alcun prior sul loro significato: come politica tick per tick è inerte
(confermato in modo indipendente dall'audit del lavoro di Gemini). Se il LLM
comandasse, la popolazione erediterebbe quell'inerzia. Se consiglia, il nucleo
riceve il consiglio come parte dell'osservazione (``EncoderConfig``/``advice``:
intento, argomenti discreti, età) e PPO stabilisce *quanto* fidarsi: un
consiglio utile alza il ritorno quando viene seguito, uno inutile viene ignorato.

Il rischio simmetrico, sollevato nel confronto con Gemini, è che il nucleo
impari tutto dai sensi grezzi e scavalchi il LLM: allora il LLM è decorativo.
Non si previene per costruzione (sarebbe imporre il risultato), si **misura**
con le ablazioni di ``CoreConfig.advice_control`` a parità di costo di pensiero:

* ``zeroed``   il LLM pensa e paga energia, il nucleo non vede mai il consiglio;
* ``permuted`` il nucleo riceve il consiglio destinato a un altro individuo
  (stesse statistiche marginali, informazione sullo stato distrutta).

Contributo causale del Sistema 2 = metrica(none) − metrica(permuted); se è
nullo, il LLM non conta, qualunque cosa dica il suo testo.

Contenuto
---------
* ``LLMAdvisor``: render → memoria → scheduler per salienza → prompt → backend
  (qualunque ``Backend``: vLLM/llama.cpp via ``OpenAICompatBackend``, in-process
  via ``HFLocalBackend``) → decodifica vincolata → consiglio, con latenza e
  costo in token (``ThinkCost``) come nel ciclo ``Population``.
* ``RandomAdvisor``: consigli casuali validi (pavimento).
* ``ToyOracleAdvisor``: per il mondo di coordinamento, il consiglio ottimo dalla
  verità del mondo (tetto: verifica che il ponte trasmetta informazione).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..actioncodec import ActionCodec, CodecConfig
from ..backends.base import Backend, Constraint, GenRequest
from ..lexicon import Lexicon
from ..memory import AgentMemory, MemoryConfig
from ..prompt import AgentCard, PromptBuilder, PromptConfig
from ..render import RenderConfig, Renderer
from ..scheduler import Candidate, SchedulerConfig, ThinkCost, ThinkScheduler
from ..schema import Action, ActionSpace, AgentState, Observation
from ..tokenizer import ByteEstimator, Tokenizer


class _CostBook:
    def __init__(self) -> None:
        self._cost: dict[int, float] = {}

    def charge(self, aid: int, e: float) -> None:
        self._cost[aid] = self._cost.get(aid, 0.0) + float(e)

    def take_costs(self) -> dict[int, float]:
        out, self._cost = self._cost, {}
        return out


@dataclass
class AdvisorConfig:
    seed: int = 0
    temperature: float = 0.8
    top_p: float = 0.95
    constrain: bool = True
    scheduler: SchedulerConfig = field(default_factory=lambda: SchedulerConfig(k_min=8, k_max=32))
    cost: ThinkCost = field(default_factory=ThinkCost)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    ticks_per_day: int = 64
    sleep_phase: int = 56


@dataclass
class _Mind:
    memory: AgentMemory
    born: int
    last_think: int = -(10**9)
    due: list[tuple[int, Action]] = field(default_factory=list)


class LLMAdvisor(_CostBook):
    def __init__(self, space: ActionSpace, backend: Backend, lexicon: Lexicon, cfg: AdvisorConfig | None = None,
                 tokenizer: Tokenizer | None = None):
        super().__init__()
        self.cfg = cfg or AdvisorConfig()
        self.space = space
        self.backend = backend
        self.lex = lexicon
        self.tok = tokenizer or ByteEstimator()
        self.renderer = Renderer(lexicon, space, self.cfg.render)
        self.codec = ActionCodec(lexicon, space, CodecConfig(), tokenizer=self.tok)
        self.prompts = PromptBuilder(lexicon, self.renderer, self.codec, self.tok, self.cfg.prompt)
        self.scheduler = ThinkScheduler(self.cfg.scheduler, seed=self.cfg.seed)
        self.minds: dict[int, _Mind] = {}
        self.calls = 0
        self.parse_failures = 0
        self.backend_errors = 0
        self.last_error: str | None = None

    def _seed(self, aid: int, tick: int) -> int:
        return int((self.cfg.seed * 1_000_003 + aid * 7_919 + tick * 104_729) & 0x7FFFFFFF)

    def advise(self, tick: int, obs: Mapping[int, Observation], states: Mapping[int, AgentState]) -> dict[int, Action]:
        c = self.cfg
        for aid in [a for a in self.minds if a not in obs]:  # morti
            del self.minds[aid]
            self.renderer.forget(aid)
        rendered = {}
        for aid, o in obs.items():
            m = self.minds.get(aid)
            if m is None:
                m = self.minds[aid] = _Mind(AgentMemory(aid, c.memory, self.tok, self.lex), tick)
            r = self.renderer.render_observation(o)
            rendered[aid] = r
            st = states[aid]
            m.memory.observe(tick, r.lines, r.importance, r.tags, outcomes=r.outcomes, pos=None)
            if tick % c.ticks_per_day == c.sleep_phase:
                m.memory.sleep(tick)
        cands = {a: Candidate(rendered[a].importance, self.minds[a].last_think, bool(self.minds[a].due), states[a].stage) for a in obs}
        chosen = self.scheduler.select(tick, cands, None)
        if chosen:
            self._think(tick, chosen, obs, states, rendered)
        out: dict[int, Action] = {}
        for aid in obs:
            m = self.minds[aid]
            ready = [a for t, a in m.due if t <= tick]
            m.due = [(t, a) for t, a in m.due if t > tick]
            if ready:
                out[aid] = ready[-1]
        return out

    def _think(self, tick, chosen, obs, states, rendered) -> None:
        c = self.cfg
        budget = int(c.prompt.max_context_tokens * 0.85)
        reqs, built = [], {}
        for aid in chosen:
            m, st, r = self.minds[aid], states[aid], rendered[aid]
            ctx = m.memory.build_context(tick, budget, r.tags, None)
            card = AgentCard(aid, st.lineage, st.stage, tick - m.born, {k: float(min(1.0, max(0.0, v))) for k, v in st.traits.items()})
            p = self.prompts.build(card, ctx, r, tick)
            built[aid] = p
            reqs.append(GenRequest(
                request_id=f"{aid}:{tick}", prompt=p.text, max_tokens=self.codec.max_tokens_hint(),
                temperature=c.temperature, top_p=c.top_p, stop=tuple(p.stop), seed=self._seed(aid, tick),
                constraint=Constraint("regex", pattern=p.constraint_regex) if c.constrain and p.constraint_regex else None,
                cache_key=str(aid),
            ))
        results = self.backend.generate_batch(reqs)
        self.calls += len(reqs)
        for aid, res in zip(chosen, results):
            m = self.minds[aid]
            m.last_think = tick
            self.charge(aid, c.cost.energy(res.prompt_tokens, res.cached_tokens, res.completion_tokens))
            if not res.ok:
                self.backend_errors += 1
                self.last_error = str(res.error)[:300]
                continue
            dec = self.codec.decode(res.text, built[aid].refs)
            if not dec.valid or dec.action is None:
                self.parse_failures += 1
                continue
            a = dec.action
            # la riga di memoria usa gli indici del prompt (quelli che il modello legge)
            m.memory.record_decision(tick, self.codec.line(a, None, None).rstrip("\n"), tags=[a.intent])
            if dec.resolved:  # indici dei percetti: dall'ordine del prompt all'ordine del mondo
                args = dict(a.args)
                for name, p in dec.resolved.items():
                    k = next((i for i, q in enumerate(obs[aid].percepts) if q is p), None)
                    if k is not None:
                        args[name] = k
                a = Action(a.intent, args)
            m.due.append((tick + c.cost.delay_ticks(res.completion_tokens), a))

    def stats(self) -> dict[str, Any]:
        return {"calls": self.calls, "parse_failures": self.parse_failures, "backend_errors": self.backend_errors,
                "parse_failure_rate": self.parse_failures / self.calls if self.calls else 0.0, "last_error": self.last_error}


class RandomAdvisor(_CostBook):
    """Consigli casuali validi ogni ``every`` tick per individuo (pavimento del ponte)."""

    def __init__(self, space: ActionSpace, seed: int = 0, every: int = 16, cost_per_advice: float = 0.0):
        super().__init__()
        self.space, self.every, self.cost = space, every, cost_per_advice
        self.rng = np.random.default_rng(seed)

    def advise(self, tick, obs, states) -> dict[int, Action]:
        out = {}
        for aid, o in obs.items():
            if (tick + aid) % self.every:
                continue
            it = self.space.intents[int(self.rng.integers(len(self.space.intents)))]
            args: dict[str, Any] = {}
            for p in it.params:
                if p.kind == "choice":
                    args[p.name] = int(self.rng.integers(p.n))
                elif p.kind == "concept":
                    args[p.name] = p.options[int(self.rng.integers(len(p.options)))]
                else:
                    args[p.name] = int(self.rng.integers(max(1, len(o.percepts))))
            out[aid] = Action(it.name, args)
            if self.cost:
                self.charge(aid, self.cost)
        return out


class ToyOracleAdvisor(_CostBook):
    """Tetto per ``CoordinationWorld``: al cieco "vai verso il cibo" / "mangia" dalla
    verità del mondo, al vedente "riposa". Serve solo a provare che il ponte porta
    informazione utile fino alla politica (e che le ablazioni la tolgono)."""

    def __init__(self, world, every: int = 8, cost_per_advice: float = 0.0):
        super().__init__()
        self.w, self.every, self.cost = world, every, cost_per_advice

    def advise(self, tick, obs, states) -> dict[int, Action]:
        out = {}
        for aid in obs:
            if (tick + aid) % self.every:
                continue
            a = self.w._agents.get(aid)
            if a is None:
                continue
            if a.seer:
                out[aid] = Action("intent/rest")
            else:
                fx, fy = self.w._food[a.pair]
                dx, dy = self.w._delta(a.x, fx), self.w._delta(a.y, fy)
                if (dx * dx + dy * dy) ** 0.5 <= self.w.cfg.eat_radius:
                    out[aid] = Action("intent/eat")
                else:
                    out[aid] = Action("intent/move", {"dir": self.w._sector(dx, dy)})
            if self.cost:
                self.charge(aid, self.cost)
        return out
