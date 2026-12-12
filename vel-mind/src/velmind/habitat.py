"""Habitat completo (mondo + nucleo + campo + sonno) come adattatore di emergence_lab.

È l'entry point che mancava alla fase 3 (``configs/phase3_habitat.yaml`` di
emergence_lab puntava a ``da_concordare.habitat:run``)::

    world:
      adapter: "velmind.habitat:run"
      params: {world: vel, days: 300, mind: {...}, field: {...}}

``spec``:

* ``world``: ``"vel"`` (simulatore vel-world, PR #10) o ``"toy"`` (mondo di
  coordinamento: il vedente sa dov'è il cibo, solo il cieco può mangiare);
* ``seed``; ``days`` (vel) o ``ticks`` (toy); ``config``: override puntati del mondo
  (vel) o campi di ``ToyConfig`` (toy);
* ``mind``: override di ``CoreConfig`` (chiavi annidate per ``ppo``, ``net``,
  ``encoder``, ``cogmap_cfg``; es. ``{"channel_control": "silent", "ppo": {"signal_coef": 0.01}}``);
* ``field``: override di ``FieldConfig`` (es. ``alpha``: costo energetico della parola);
* ``advisor``: Sistema 2 opzionale che consiglia il nucleo (``core/advisor.py``):
  ``{"kind": "random", "every": 16}``, ``{"kind": "oracle", "every": 8}`` (solo toy) o
  ``{"kind": "llm", "backend": "hf_local", "model_path": "...", "dtype": "bfloat16",
  "max_batch": 16, "k_min": 8, "k_max": 32}`` / ``{"kind": "llm", "backend": "openai",
  "base_url": "http://localhost:8000", "model": "..."}``. Con un advisor ``mind.advice``
  è forzato a vero; l'ablazione è ``mind.advice_control`` = ``zeroed`` | ``permuted``;
* ``mind.drives``: pulsioni innate di riproduzione e cura (accese di default nel mondo Vel,
  ``null`` = ablazione); ``mind.kin_weight``: fitness inclusiva (0,5 nel mondo Vel, 0 = ablazione);
  ``mind.prior``: checkpoint del priore di specie (``velmind.phylo``);
* ``init_from`` / ``checkpoint_out``: carica / salva i pesi del nucleo (continuazione
  di un run su RTX, trasferimento tra condizioni);
* ``progress_every``: tick tra due righe di avanzamento su stderr (0 = silenzio).

Calibrazione del costo della parola (scelta esplicita, da rivedere col thread mondo):
``alpha`` è tale che un messaggio a piena potenza costi circa mezzo tick di
metabolismo di base; con ``alpha`` = 0,01 (default di ``FieldConfig``) una
parola costa ~15 tick di metabolismo nel mondo giocattolo e la politica impara
il silenzio prima di poter scoprire il canale.
"""
from __future__ import annotations

import dataclasses
import sys
import time
from typing import Any, Mapping

import numpy as np

from .core.mind import CoreConfig, CoreMind
from .core.cogmap import CogMapConfig
from .core.drives import DriveConfig
from .field import FieldChannel, FieldConfig
from .toyworld import CoordinationWorld, ToyConfig

TOY_ALPHA = 2e-4  # metabolismo 0,002/tick: piena potenza (||x||²≈6) ≈ 0,6 tick di metabolismo
VEL_ALPHA = 5e-5  # metabolismo ~5e-4/tick in vel-world


def _optional_dc(name: str) -> Any:
    """Campi opzionali di ``CoreConfig`` (default ``None``) accendibili da un dizionario."""
    if name == "iterated":
        from .core.iterated import IteratedConfig

        return IteratedConfig()
    if name == "drives":
        from .core.drives import DriveConfig

        return DriveConfig()
    return None


def _merge_dc(obj: Any, over: Mapping[str, Any]) -> Any:
    """Override ricorsivo di dataclass annidate (chiavi sconosciute = errore; un campo
    opzionale nullo si accende con un dizionario, si spegne con ``None``)."""
    if not over:
        return obj
    fields = {f.name: f for f in dataclasses.fields(obj)}
    kw: dict[str, Any] = {}
    for k, v in over.items():
        if k not in fields:
            raise KeyError(f"{type(obj).__name__} non ha il campo {k!r}")
        cur = getattr(obj, k)
        if cur is None and isinstance(v, Mapping) and _optional_dc(k) is not None:
            kw[k] = _merge_dc(_optional_dc(k), v)
        elif dataclasses.is_dataclass(cur) and isinstance(v, Mapping):
            kw[k] = _merge_dc(cur, v)
        elif isinstance(cur, tuple) and isinstance(v, list):
            kw[k] = tuple(v)
        else:
            kw[k] = v
    return dataclasses.replace(obj, **kw)


class ToyEventWorld(CoordinationWorld):
    """Mondo di coordinamento che scrive eventi dello schema v1.0 (nascite, morti,
    censimento, stati, pasti come compiti ``joint`` della coppia)."""

    def __init__(self, cfg: ToyConfig, sink=None, state_every: int = 64):
        self._sink = sink
        self._state_every = state_every
        self._reward_acc: dict[int, float] = {}
        self._task_seq = 0
        super().__init__(cfg)
        for i, a in self._agents.items():
            self._birth(i, [])

    def _emit(self, **e: Any) -> None:
        if self._sink is not None:
            self._sink(e)

    def _birth(self, i: int, parents: list[int]) -> None:
        a = self._agents[i]
        self._reward_acc[i] = 0.0
        self._emit(type="birth", t=self.tick, gen=0, agent=int(i), parents=[int(p) for p in parents], lineage=int(a.lineage),
                   group=int(a.pair), pos=[int(a.x), int(a.y)])

    def step(self, outputs, thinking_cost):
        food_before = dict(self._food)
        born_before = {i: a.born for i, a in self._agents.items()}
        res = super().step(outputs, thinking_cost)
        for p, f in food_before.items():
            if self._food[p] != f:
                members = sorted(i for i, a in self._agents.items() if a.pair == p and i not in res.births)
                self._emit(type="task", t=self.tick - 1, gen=0, id=self._task_seq, kind="joint",
                           participants=[int(i) for i in members], success=True, payoff=float(self.cfg.food_energy),
                           min_participants=2)
                self._task_seq += 1
        for d in res.deaths:
            self._emit(type="death", t=self.tick - 1, gen=0, agent=int(d), cause="starvation",
                       age_ticks=int(self.tick - 1 - born_before.get(d, 0)))
            self._reward_acc.pop(d, None)
        for b in res.births:
            self._birth(b, list(res.info.get("parents", {}).get(b, [])))
        for i, a in self._agents.items():
            pain = max(0.0, self.cfg.pain_below - a.energy) / self.cfg.pain_below
            pleasure = min(1.0, 2 * max(0.0, a.energy - a.prev_energy))
            self._reward_acc[i] = self._reward_acc.get(i, 0.0) + pleasure - pain
        if self.tick % self._state_every == 0:
            self._emit(type="census", t=self.tick, gen=0, n_alive=len(self._agents), n_deaths=self.deaths_total)
            for i, a in self._agents.items():
                pain = max(0.0, self.cfg.pain_below - a.energy) / self.cfg.pain_below
                self._emit(type="state", t=self.tick, gen=0, agent=int(i), energy=float(a.energy), integrity=1.0,
                           pain=float(pain), pleasure=0.0, reward=float(self._reward_acc.get(i, 0.0)), pos=[float(a.x), float(a.y)])
                self._reward_acc[i] = 0.0
        return res


def build_advisor(a: Mapping[str, Any], world: Any, seed: int):
    from .core.advisor import AdvisorConfig, LLMAdvisor, RandomAdvisor, ToyOracleAdvisor
    from .scheduler import SchedulerConfig

    kind = a.get("kind")
    space = world.action_space()
    if kind == "random":
        return RandomAdvisor(space, seed=seed, every=int(a.get("every", 16)), cost_per_advice=float(a.get("cost", 0.0)))
    if kind == "oracle":
        if not isinstance(world, CoordinationWorld):
            raise ValueError("advisor oracle solo per world=toy")
        return ToyOracleAdvisor(world, every=int(a.get("every", 8)), cost_per_advice=float(a.get("cost", 0.0)))
    if kind == "llm":
        from .lexicon import Lexicon

        lex = Lexicon.generate(list(world.concepts()), seed=int(a.get("lexicon_seed", 3)))
        be = a.get("backend", "hf_local")
        tok = None
        if be == "hf_local":
            from .backends.hf_local import HFLocalBackend
            from .tokenizer import HFTokenizer

            dtype = a.get("dtype")
            if isinstance(dtype, str):
                import torch

                dtype = getattr(torch, dtype)
            backend = HFLocalBackend(model_path=str(a["model_path"]), device=a.get("device"), dtype=dtype,
                                     max_batch=int(a.get("max_batch", 16)), default_seed=seed)
            tok = HFTokenizer(backend.tok)
        elif be == "openai":
            from .backends.openai_compat import OpenAICompatBackend

            # più endpoint (es. due motori vLLM, uno per GPU): ogni run usa quello del suo seme,
            # così i run paralleli si spartiscono le GPU senza un bilanciatore davanti
            urls = a["base_url"] if isinstance(a["base_url"], (list, tuple)) else [a["base_url"]]
            backend = OpenAICompatBackend(str(urls[seed % len(urls)]), str(a["model"]), api_key=a.get("api_key"))
        else:
            raise ValueError(f"backend sconosciuto: {be!r} (hf_local | openai)")
        from .prompt import PromptConfig

        acfg = AdvisorConfig(seed=seed, temperature=float(a.get("temperature", 0.8)),
                             scheduler=SchedulerConfig(k_min=int(a.get("k_min", 8)), k_max=int(a.get("k_max", 32))),
                             prompt=PromptConfig(max_context_tokens=int(a.get("max_context_tokens", 1536))))
        return LLMAdvisor(space, backend, lex, acfg, tokenizer=tok)
    raise ValueError(f"advisor sconosciuto: {kind!r} (random | oracle | llm)")


def build(spec: Mapping[str, Any], writer=None) -> tuple[Any, CoreMind, int]:
    """Costruisce mondo, canale e mente da ``spec``; ritorna (mondo, mente, tick totali)."""
    kind = spec.get("world", "vel")
    seed = int(spec.get("seed", 0))
    mind_over = dict(spec.get("mind") or {})
    field_over = dict(spec.get("field") or {})
    if kind == "toy":
        tcfg = _merge_dc(ToyConfig(seed=seed, max_ticks=10**12, role_trait=True), dict(spec.get("config") or {}))
        world = ToyEventWorld(tcfg, sink=writer)
        fcfg = _merge_dc(FieldConfig(trace_grid=(tcfg.size, tcfg.size), alpha=TOY_ALPHA, seed=seed), field_over)
        channel = FieldChannel(fcfg, world.terrain())
        base = CoreConfig(seed=seed, share="species", self_pred_key="intero/energy",
                          cogmap_cfg=CogMapConfig(motion="velocity", compass_kind=None, speed=tcfg.speed))
        base = dataclasses.replace(base, encoder=dataclasses.replace(base.encoder, max_percepts=4))
        ticks = int(spec.get("ticks", 20_000))
        gen_of = lambda aid: 0  # noqa: E731
    elif kind == "vel":
        from vel.cli import build_config
        from vel.world import VelWorld

        wcfg = build_config({"seed": seed, "config": spec.get("config") or {}})
        world = VelWorld(wcfg, sink=writer)
        n = int(world.n)
        fcfg = _merge_dc(FieldConfig(trace_grid=(n, n), alpha=VEL_ALPHA, seed=seed), field_over)
        channel = FieldChannel(fcfg, world.terrain_medium())
        # pulsioni innate accese: senza, la ricompensa non contiene la riproduzione (core/drives.py);
        # fitness inclusiva 0,5: senza, l'apprendimento impara a ferire i conspecifici (CoreConfig.kin_weight)
        base = CoreConfig(seed=seed, share="lineage", self_pred_key="energy",
                          train_every=int(wcfg.time.ticks_per_day), drives=DriveConfig(), kin_weight=0.5)
        ticks = int(spec.get("days", 120)) * int(wcfg.time.ticks_per_day)

        def gen_of(aid: int, _w=world) -> int:
            s = _w.id_to_slot.get(int(aid))
            return int(_w.generation[s]) if s is not None else 0
    else:
        raise ValueError(f"world sconosciuto: {kind!r} (vel | toy)")
    adv_spec = dict(spec.get("advisor") or {})
    if adv_spec:
        mind_over["advice"] = True
    cfg = _merge_dc(base, mind_over)
    advisor = build_advisor(adv_spec, world, seed) if adv_spec else None
    sink = writer if (writer is not None and hasattr(writer, "emit")) else None
    mind = CoreMind(world, cfg, channel, sink=sink, advisor=advisor, generation_of=gen_of)
    if spec.get("init_from"):
        mind.load(str(spec["init_from"]), load_optim=bool(spec.get("init_optim", True)))
    return world, mind, ticks


def run(spec: Mapping[str, Any], writer=None) -> dict[str, Any]:
    t0 = time.time()
    world, mind, ticks = build(spec, writer)
    if writer is not None and hasattr(writer, "manifest"):
        writer.manifest["action_vocab"] = list(mind.space.names())
    every = int(spec.get("progress_every", 0))
    done_at = None
    for k in range(ticks):
        res = mind.tick()
        if every and (k + 1) % every == 0:
            print(f"[habitat] tick {k + 1}/{ticks} vivi={len(mind.rt)} train={mind.stats.last_train.get('entropy', float('nan')):.3f} "
                  f"wall={time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        if res.done or not mind.rt and k > 0 and spec.get("world", "vel") == "vel" and not world.alive.any():
            done_at = k + 1
            break
    if spec.get("checkpoint_out"):
        mind.save(str(spec["checkpoint_out"]))
    out: dict[str, Any] = {"ticks_run": done_at or ticks, "wall_s": round(time.time() - t0, 1), "mind": mind.stats.summary()}
    if isinstance(world, ToyEventWorld):
        n_ag = 2 * world.cfg.n_pairs
        out.update(meals=int(world.eaten), deaths=int(world.deaths_total),
                   meals_per_kagent_tick=1000.0 * world.eaten / max(1, n_ag * (done_at or ticks)))
    else:
        out["final"] = world.summary()
    if mind.advisor is not None and hasattr(mind.advisor, "stats"):
        out["advisor"] = mind.advisor.stats()
    if writer is not None and hasattr(writer, "manifest"):
        writer.manifest.update(mind.manifest_extra())
    return out
