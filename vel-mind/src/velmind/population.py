"""Ciclo cognitivo di una popolazione di Vel.

Per ogni tick di mondo::

    osserva → canale di campo (ascolto) → render → memoria
            → scheduler (chi pensa) → prompt → backend (batch) → decode
            → decisioni in volo (ritardo = token generati) → rilascio al mondo
            → canale di campo (emissione) → world.step(...)

Un individuo che non pensa in questo tick prosegue con l'ultimo intento (lo
esegue il controllore motorio nel mondo). Le decisioni arrivano al mondo con un
ritardo in tick proporzionale ai token generati e costano energia in funzione
dei token: *pensare è costoso e lento nel tempo del mondo*, a prescindere
dall'hardware (vedi ``scheduler.ThinkCost``).

Modalità di controllo (richieste dallo studio di emergenza): ``channel_control``
= ``"silent"`` (nessuno ascolta), ``"random_speaker"`` (frame casuali con la
stessa potenza: baseline per la somiglianza topografica), ``"scrambled"``
(i messaggi vanno a un ascoltatore sbagliato). I pesi congelati sono il
comportamento di default: velmind non modifica i pesi, lo fa solo
``learning.sleep`` quando il runner lo invoca.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .actioncodec import ActionCodec, CodecConfig, Decoded
from .backends.base import Backend, Constraint, GenRequest, GenResult, UsageMeter
from .events import EventSink, NullSink
from .field import FieldChannel
from .learning.corpus import EpisodeRecord
from .lexicon import Lexicon
from .memory import AgentMemory, MemoryConfig
from .prompt import AgentCard, PrefixTracker, PromptBuilder, PromptConfig
from .render import RenderConfig, RenderedObs, Renderer
from .scheduler import BudgetController, Candidate, SchedulerConfig, ThinkCost, ThinkScheduler
from .schema import (
    Action,
    AgentState,
    FRAME_DIM,
    MAX_FRAMES,
    MindOutput,
    N_BANDS,
    N_COMP,
    Observation,
    StepResult,
    Utterance,
    World,
)
from .tokenizer import ByteEstimator, Tokenizer
from .utterance import UtteranceCodec

CHANNEL_CONTROLS = ("none", "silent", "random_speaker", "scrambled")


@dataclass
class Sampling:
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int | None = None  # None = codec.max_tokens_hint()


@dataclass
class PopulationConfig:
    seed: int = 0
    ticks_per_day: int = 64
    sleep_phase: int = 56  # tick del giorno in cui si consolida la memoria
    sampling: Sampling = field(default_factory=Sampling)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    cost: ThinkCost = field(default_factory=ThinkCost)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    constrain: bool = True  # passa la regex del codec al backend (se lo supporta)
    say_beta: float = 0.0
    say_aim: str = "none"  # "none" | "nearest_social": il corpo si orienta (fascio) verso l'interlocutore più vicino
    aim_beta: float = 0.9
    channel_control: str = "none"
    lora_by_lineage: Mapping[int, str] = field(default_factory=dict)  # lignaggio → nome adapter
    keep_episodes: bool = True
    log_utterances: bool = True
    memory_inherit_fraction: float = 0.5
    appear_salience: float = 0.5  # salienza di un concetto comparso rispetto al tick precedente (sorpresa)
    delta_refresh_ticks: int = 16  # righe di stato invariate si ripetono solo ogni N tick (log a delta)
    listen_trial_every: int = 0  # 0 = off; altrimenti ogni N tick prova su un'emissione recente
    listen_trial_samples: int = 16

    def __post_init__(self) -> None:
        if self.channel_control not in CHANNEL_CONTROLS:
            raise ValueError(f"channel_control deve essere uno di {CHANNEL_CONTROLS}")
        if not (0 <= self.sleep_phase < self.ticks_per_day):
            raise ValueError("sleep_phase in [0, ticks_per_day)")


@dataclass
class _Pending:
    due: int
    output: MindOutput
    energy: float
    completion_tokens: int


@dataclass
class _Agent:
    agent_id: int
    memory: AgentMemory
    born_tick: int
    lineage: int = 0
    last_think: int = -(10**9)
    prev_lines: frozenset[str] = frozenset()
    prev_tags: frozenset[str] = frozenset()
    last_obs: Observation | None = None
    last_full: int = -(10**9)
    pending: _Pending | None = None
    lines: list[str] = field(default_factory=list)
    line_ticks: list[int] = field(default_factory=list)
    decisions: list[tuple[int, str]] = field(default_factory=list)
    rewards: dict[int, float] = field(default_factory=dict)
    first_tick: int | None = None
    last_tick: int = 0
    n_parse_fail: int = 0
    n_calls: int = 0


@dataclass
class MindStats:
    ticks: int = 0
    calls: int = 0
    parse_failures: int = 0
    fallback_no_action: int = 0
    wall_s: float = 0.0
    backend_s: float = 0.0
    utterances: int = 0
    max_batch: int = 0
    deliveries: int = 0

    def summary(self) -> dict[str, float]:
        t = max(self.ticks, 1)
        return {
            "ticks": self.ticks,
            "mind_calls": self.calls,
            "mind_calls_per_tick": self.calls / t,
            "mind_calls_per_s": self.calls / self.backend_s if self.backend_s > 0 else 0.0,
            "parse_failure_rate": self.parse_failures / self.calls if self.calls else 0.0,
            "wall_s_per_tick": self.wall_s / t,
            "backend_s_per_tick": self.backend_s / t,
            "max_batch": self.max_batch,
            "utterances": self.utterances,
        }


class Population:
    def __init__(
        self,
        world: World,
        backend: Backend,
        lexicon: Lexicon,
        cfg: PopulationConfig | None = None,
        tokenizer: Tokenizer | None = None,
        field_channel: FieldChannel | None = None,
        utterance_codec: UtteranceCodec | None = None,
        sink: EventSink | None = None,
        budget: BudgetController | None = None,
        generation: int = 0,
    ):
        self.world = world
        self.backend = backend
        self.lex = lexicon
        self.cfg = cfg or PopulationConfig()
        self.tok = tokenizer or ByteEstimator()
        self.channel = field_channel
        self.sink: EventSink = sink or NullSink()
        self.budget = budget
        self.generation = generation
        space = world.action_space()
        self.space = space
        self.ucodec = utterance_codec
        self.renderer = Renderer(
            lexicon, space, self.cfg.render, heard_decoder=self._heard_to_tokens if utterance_codec is not None else None
        )
        say_vocab = tuple(utterance_codec.vocab) if utterance_codec is not None else None
        self.codec = ActionCodec(lexicon, space, CodecConfig(say_vocab=say_vocab) if say_vocab else CodecConfig(), tokenizer=self.tok)
        self.prompts = PromptBuilder(lexicon, self.renderer, self.codec, self.tok, self.cfg.prompt)
        self.scheduler = ThinkScheduler(self.cfg.scheduler, seed=self.cfg.seed)
        self.agents: dict[int, _Agent] = {}
        self.stats = MindStats()
        self.meter = UsageMeter()
        self.prefix = PrefixTracker(self.tok)
        self._rng = np.random.default_rng(self.cfg.seed ^ 0x5EED)
        self._recent_utts: list[dict[str, Any]] = []
        self._last_result: StepResult | None = None
        self.finished_episodes: list[EpisodeRecord] = []

    # ------------------------------------------------------------ utilità
    def _heard_to_tokens(self, h) -> Sequence[str] | None:
        assert self.ucodec is not None
        d = self.ucodec.decode(h.frames, min_cos=0.35, min_norm=1e-3)
        toks = [t for t in d.tokens if t is not None]
        return toks or None

    def _req_seed(self, agent_id: int, tick: int) -> int:
        return int((self.cfg.seed * 1_000_003 + agent_id * 7_919 + tick * 104_729) & 0x7FFFFFFF)

    def _ensure(self, st: AgentState, tick: int, parents: Sequence[int] = ()) -> _Agent:
        ag = self.agents.get(st.agent_id)
        if ag is None:
            mem = AgentMemory(st.agent_id, self.cfg.memory, self.tok, self.lex)
            ag = _Agent(st.agent_id, mem, tick, lineage=st.lineage)
            if parents:
                pm = [self.agents[p].memory for p in parents if p in self.agents]
                if pm:
                    mem.inherit_from(pm, self.cfg.memory_inherit_fraction, np.random.default_rng(self._req_seed(st.agent_id, tick)), 0.1)
            self.agents[st.agent_id] = ag
        ag.lineage = st.lineage
        return ag

    def _card(self, st: AgentState, ag: _Agent, tick: int) -> AgentCard:
        traits = {k: float(min(1.0, max(0.0, v))) for k, v in st.traits.items()}
        return AgentCard(st.agent_id, st.lineage, st.stage, tick - ag.born_tick, traits)

    # ----------------------------------------------------------------- tick
    def tick(self) -> StepResult:
        t0 = time.perf_counter()
        w = self.world
        tick = w.tick
        states = w.agent_states()
        obs = dict(w.observe())
        alive = {i: s for i, s in states.items() if s.alive and i in obs}

        # 1) campo: ascolto
        if self.channel is not None and self.cfg.channel_control != "silent":
            heard = self.channel.receive(tick, states)
            if self.cfg.channel_control == "scrambled" and heard:
                ids = sorted(heard)
                perm = self._rng.permutation(len(ids))
                heard = {ids[k]: heard[ids[int(perm[k])]] for k in range(len(ids))}
            for i, hs in heard.items():
                if i in obs:
                    obs[i].heard = list(hs)

        # 2) render + memoria
        rendered: dict[int, RenderedObs] = {}
        parents_of: Mapping[int, Sequence[int]] = (self._last_result.info.get("parents", {}) if self._last_result else {})
        for i, st in alive.items():
            ag = self._ensure(st, tick, parents_of.get(i, ()))
            o = obs[i]
            ag.last_obs = o
            r = self.renderer.render_observation(o)
            full_lines = r.lines
            if tick - ag.last_full >= self.cfg.delta_refresh_ticks:
                ag.last_full = tick
            else:
                r = replace(r, lines=[ln for ln in full_lines if ln not in ag.prev_lines])
            ag.prev_lines = frozenset(full_lines)
            appeared = len(r.tags - ag.prev_tags)
            ag.prev_tags = frozenset(r.tags)
            if appeared and self.cfg.appear_salience > 0:
                imp = 1.0 - (1.0 - r.importance) * (1.0 - self.cfg.appear_salience * min(1.0, appeared / 2.0))
                r = replace(r, importance=float(imp))
            rendered[i] = r
            ag.memory.observe(tick, r.lines, r.importance, r.tags, outcomes=r.outcomes, pos=st.pos())
            if self.cfg.keep_episodes:
                if ag.first_tick is None:
                    ag.first_tick = tick
                ag.last_tick = tick
                for ln in r.lines:
                    ag.lines.append(ln)
                    ag.line_ticks.append(tick)
                ag.rewards[tick] = float(o.pleasure - o.pain)

        # 3) sonno (consolidazione della memoria)
        if tick % self.cfg.ticks_per_day == self.cfg.sleep_phase:
            for i in alive:
                self.agents[i].memory.sleep(tick)

        # 4) chi pensa
        cands = {
            i: Candidate(rendered[i].importance, self.agents[i].last_think, self.agents[i].pending is not None, alive[i].stage)
            for i in alive
        }
        chosen = self.scheduler.select(tick, cands, self.budget.cap if self.budget else None)
        t_back = 0.0
        if chosen:
            t_back = self._think(tick, chosen, alive, rendered)

        # 5) rilascio decisioni scadute
        outputs: dict[int, MindOutput] = {}
        cost: dict[int, float] = {}
        utts: dict[int, Utterance] = {}
        for i in alive:
            p = self.agents[i].pending
            if p is not None and p.due <= tick:
                outputs[i] = p.output
                cost[i] = cost.get(i, 0.0) + p.energy
                if p.output.utterance is not None:
                    utts[i] = p.output.utterance
                self.agents[i].pending = None
                self.stats.deliveries += 1

        # 6) campo: emissione
        if utts and self.channel is not None and self.cfg.channel_control != "silent":
            send = self._apply_control(utts)
            # timbro t+1: la parola decisa al tick t parte all'inizio del tick dopo. Con il
            # timbro t i segnali a ritardo 0 (aria entro ~v/2 celle e contatto) arrivavano
            # a un receive(t) già eseguito ed erano scartati: si perdeva il parlato vicino.
            spent = self.channel.emit(tick + 1, send, states)
            for i, e in spent.items():
                cost[i] = cost.get(i, 0.0) + float(e)
            self._log_utterances(tick, utts, spent, alive, states)

        # 7) mondo
        res = self.world.step(outputs, cost)
        self._last_result = res
        for d in res.deaths:
            self._retire(d, tick)
        self.stats.ticks += 1
        self.stats.wall_s += time.perf_counter() - t0
        if self.budget is not None and chosen:
            self.budget.update(t_back, len(chosen))
        if self.cfg.listen_trial_every and tick % self.cfg.listen_trial_every == 0:
            self.run_listen_trials(tick, obs, alive)
        return res

    # ---------------------------------------------------------------- pensare
    def _think(self, tick: int, chosen: Sequence[int], alive: Mapping[int, AgentState], rendered: Mapping[int, RenderedObs]) -> float:
        cfg = self.cfg
        budget_tokens = int(cfg.prompt.max_context_tokens * 0.85)
        reqs: list[GenRequest] = []
        built: dict[int, Any] = {}
        max_tokens = cfg.sampling.max_tokens or self.codec.max_tokens_hint()
        for i in chosen:
            ag, st, r = self.agents[i], alive[i], rendered[i]
            ctx = ag.memory.build_context(tick, budget_tokens, r.tags, st.pos())
            prompt = self.prompts.build(self._card(st, ag, tick), ctx, r, tick)
            built[i] = prompt
            self.prefix.update(i, prompt.text)
            reqs.append(
                GenRequest(
                    request_id=f"{i}:{tick}",
                    prompt=prompt.text,
                    max_tokens=max_tokens,
                    temperature=cfg.sampling.temperature,
                    top_p=cfg.sampling.top_p,
                    stop=tuple(prompt.stop),
                    seed=self._req_seed(i, tick),
                    constraint=Constraint("regex", pattern=prompt.constraint_regex) if cfg.constrain and prompt.constraint_regex else None,
                    cache_key=str(i),
                    lora=cfg.lora_by_lineage.get(st.lineage),
                )
            )
        t0 = time.perf_counter()
        results = self.backend.generate_batch(reqs)
        dt = time.perf_counter() - t0
        self.stats.backend_s += dt
        self.stats.calls += len(reqs)
        self.stats.max_batch = max(self.stats.max_batch, len(reqs))
        for i, res in zip(chosen, results):
            self.meter.add(res)
            self._absorb(tick, i, built[i], res, alive[i])
        return dt

    def _absorb(self, tick: int, aid: int, prompt, res: GenResult, st: AgentState) -> None:
        ag = self.agents[aid]
        ag.last_think = tick
        ag.n_calls += 1
        dec: Decoded = self.codec.decode(res.text, prompt.refs) if res.ok else Decoded(None, None, None, False, res.error)
        out = MindOutput(aid, tick)
        if dec.valid and dec.action is not None:
            out.action = self._world_indexed(dec, ag.last_obs)
            if dec.say_tokens and self.ucodec is not None:
                words = [w for w in dec.say_tokens if w in self.ucodec][:MAX_FRAMES]
                if words:
                    beta, theta, target = self.cfg.say_beta, 0.0, None
                    if self.cfg.say_aim == "nearest_social" and ag.last_obs is not None:
                        soc = [p for p in ag.last_obs.percepts if "entity_id" in p.attrs and p.bearing is not None and p.distance is not None]
                        if soc:
                            near = min(soc, key=lambda p: p.distance)
                            beta, theta, target = self.cfg.aim_beta, float(near.bearing), int(near.attrs["entity_id"])
                    out.utterance = self.ucodec.encode_utterance(aid, tick, words, beta=beta, theta=theta, target=target)
            line = self.codec.line(dec.action, dec.say_tokens, dec.thought).rstrip("\n")
            ag.memory.record_decision(tick, line, tags=[dec.action.intent])
            ag.decisions.append((tick, line))
        else:
            ag.n_parse_fail += 1
            self.stats.parse_failures += 1
            self.stats.fallback_no_action += 1
        energy = self.cfg.cost.energy(res.prompt_tokens, res.cached_tokens, res.completion_tokens)
        delay = self.cfg.cost.delay_ticks(res.completion_tokens)
        ag.pending = _Pending(tick + delay, out, energy, res.completion_tokens)

    @staticmethod
    def _world_indexed(dec: Decoded, obs: Observation | None) -> Action:
        """Gli argomenti ``percept`` del codec indicizzano i percetti *nell'ordine del
        prompt* (ordinati per rilevanza dal renderer); il mondo li interpreta come
        indici della propria lista ``Observation.percepts``. Si rimappa per identità."""
        a = dec.action
        assert a is not None
        if not dec.resolved or obs is None:
            return a
        args = dict(a.args)
        for name, p in dec.resolved.items():
            idx = next((k for k, q in enumerate(obs.percepts) if q is p), None)
            if idx is not None:
                args[name] = idx
        return Action(a.intent, args)

    # ----------------------------------------------------------------- campo
    def _apply_control(self, utts: Mapping[int, Utterance]) -> dict[int, Utterance]:
        if self.cfg.channel_control != "random_speaker":
            return dict(utts)
        out: dict[int, Utterance] = {}
        for i, u in utts.items():
            if u.frames is None:
                out[i] = u
                continue
            f = self._rng.standard_normal(u.frames.shape).astype(np.float32)
            f *= float(np.linalg.norm(u.frames)) / max(float(np.linalg.norm(f)), 1e-9)  # stessa potenza
            out[i] = Utterance(i, u.tick, frames=f, tokens=None, beta=u.beta, theta=u.theta, target=u.target)
        return out

    def _log_utterances(self, tick, utts, spent, alive, states) -> None:
        if not self.cfg.log_utterances:
            return
        gt = self.world.ground_truth()
        radius = self.channel.cfg.radius if self.channel is not None else 0.0
        for i, u in utts.items():
            if u.frames is None:
                continue
            sx, sy = states[i].pos()
            listeners = [
                j for j, s in alive.items() if j != i and (s.x - sx) ** 2 + (s.y - sy) ** 2 <= radius**2
            ]
            ref = self.sink.add_array("frames", u.frames.reshape(u.frames.shape[0], FRAME_DIM))
            referent = gt.per_agent.get(i, {}).get("referent")
            ev = dict(
                id=f"{i}:{tick}",
                speaker=int(i),
                listeners=listeners,
                frames=ref,
                cost=float(spent.get(i, 0.0)),
                mode="field",  # le metriche lang.* di emergence_lab leggono solo mode='field'
            )
            if referent is not None:
                ev["referent"] = referent
            if u.target is not None:
                ev["addressed"] = int(u.target)
            self.sink.emit("utterance", tick, self.generation, **ev)
            self.stats.utterances += 1
            self._recent_utts.append({"id": ev["id"], "speaker": i, "tick": tick, "listeners": listeners, "tokens": list(u.tokens or ()), "frames": u.frames})
        del self._recent_utts[:-64]

    # ---------------------------------------------------- interventi causali
    def run_listen_trials(self, tick: int, obs: Mapping[int, Observation], alive: Mapping[int, AgentState]) -> int:
        """Esperimento causale sul canale (Lowe et al.): per un'emissione recente
        e un ascoltatore vicino, stesso contesto con messaggio fattuale / mescolato /
        azzerato / sostituito; ``p_action`` = distribuzione dell'ascoltatore sugli
        intenti stimata con ``listen_trial_samples`` campioni (backend-agnostico)."""
        if self.ucodec is None or not self._recent_utts:
            return 0
        n = 0
        u = self._recent_utts[-1]
        cand = [j for j in u["listeners"] if j in obs and j in self.agents]
        if not cand:
            return 0
        j = cand[int(self._rng.integers(len(cand)))]
        base = obs[j]
        others = [x for x in self._recent_utts if x["id"] != u["id"] and x["frames"].shape == u["frames"].shape]
        subst = others[int(self._rng.integers(len(others)))] if others else None
        conds: list[tuple[str, np.ndarray | None]] = [
            ("factual", u["frames"]),
            ("shuffled", u["frames"][self._rng.permutation(u["frames"].shape[0])]),
            ("zeroed", np.zeros_like(u["frames"])),
        ]
        if subst is not None:
            conds.append(("substituted", subst["frames"]))
        from .schema import HeardSignal

        ag, st = self.agents[j], alive[j]
        space_names = self.space.names()
        for name, frames in conds:
            o = Observation(**{**base.__dict__, "heard": [HeardSignal(frames=frames, power=float(np.sum(frames**2)), via="air")]})
            r = self.renderer.render_observation(o)
            ctx = ag.memory.build_context(tick, int(self.cfg.prompt.max_context_tokens * 0.85), r.tags, st.pos())
            prompt = self.prompts.build(self._card(st, ag, tick), ctx, r, tick)
            reqs = [
                GenRequest(
                    request_id=f"lt:{j}:{tick}:{name}:{k}",
                    prompt=prompt.text,
                    max_tokens=self.codec.max_tokens_hint(),
                    temperature=self.cfg.sampling.temperature,
                    top_p=self.cfg.sampling.top_p,
                    stop=tuple(prompt.stop),
                    seed=self._req_seed(j, tick) + k,
                    constraint=Constraint("choice", choices=self.codec.choices_for_intent(len(prompt.refs))),
                    cache_key=str(j),
                )
                for k in range(self.cfg.listen_trial_samples)
            ]
            counts = dict.fromkeys(space_names, 0.0)
            for res in self.backend.generate_batch(reqs):
                if not res.ok:
                    continue
                first = res.text.strip().split()[:1]
                nm = self.lex.concept(first[0]) if first else None
                if nm in counts:
                    counts[nm] += 1.0
            tot = sum(counts.values())
            p = [counts[nm] / tot for nm in space_names] if tot else [1.0 / len(space_names)] * len(space_names)
            self.sink.emit(
                "listen_trial", tick, self.generation,
                context=f"{u['id']}:{j}", listener=int(j), utterance=u["id"], condition=name, p_action=p,
            )
            n += 1
        return n

    # ------------------------------------------------------------- episodi
    def _retire(self, aid: int, tick: int) -> None:
        ag = self.agents.pop(aid, None)
        if ag is None:
            return
        rec = self._episode(ag)
        if rec is not None:
            self.finished_episodes.append(rec)
        self.renderer.forget(aid)
        self.prefix.forget(aid)

    def _episode(self, ag: _Agent) -> EpisodeRecord | None:
        if not self.cfg.keep_episodes or ag.first_tick is None or not ag.lines:
            return None
        t0, t1 = ag.first_tick, max(ag.last_tick, ag.first_tick)
        rewards = [ag.rewards.get(t, 0.0) for t in range(t0, t1 + 1)]
        return EpisodeRecord(
            agent_id=ag.agent_id,
            lineage=ag.lineage,
            generation=self.generation,
            tick_start=t0,
            tick_end=t1,
            lines=list(ag.lines),
            decisions=list(ag.decisions),
            rewards=rewards,
            source="agent",
            line_ticks=list(ag.line_ticks),
        )

    def flush_episodes(self) -> list[EpisodeRecord]:
        """Chiude e restituisce gli episodi di tutti (vivi inclusi: l'episodio riparte)."""
        out = list(self.finished_episodes)
        self.finished_episodes.clear()
        for ag in self.agents.values():
            rec = self._episode(ag)
            if rec is not None:
                out.append(rec)
            ag.lines.clear(); ag.line_ticks.clear(); ag.decisions.clear(); ag.rewards.clear(); ag.first_tick = None
        return out

    def manifest_extra(self) -> dict[str, Any]:
        """Campi da scrivere nel manifest del run (throughput, campionamento, azioni)."""
        s = self.cfg.sampling
        return {
            "action_vocab": self.space.names(),
            "mind": {
                "sampling": {"temperature": s.temperature, "top_p": s.top_p, "seed": self.cfg.seed},
                "constrained_decoding": self.cfg.constrain,
                "channel_control": self.cfg.channel_control,
                "scheduler": {
                    "k_min": self.cfg.scheduler.k_min,
                    "k_max": self.cfg.scheduler.k_max,
                    "salience_threshold": self.cfg.scheduler.salience_threshold,
                },
                "throughput": self.stats.summary(),
                "usage": {
                    "prompt_tokens": self.meter.prompt_tokens,
                    "completion_tokens": self.meter.completion_tokens,
                    "cache_hit_rate": self.meter.cache_hit_rate,
                    "prefix_hit_rate_local": self.prefix.hit_rate,
                },
                "backend": getattr(self.backend, "name", "?"),
            },
        }
