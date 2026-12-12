"""Esperimento 1: il canale di campo porta informazione utile? (mondo di coordinamento)

Condizioni (stesso mondo, stessi seed, stessa politica):
  * ``none``            canale normale
  * ``silent``          nessuno ascolta (il cieco non riceve nulla)
  * ``scrambled``       i messaggi vanno a un ascoltatore sbagliato
  * ``random_speaker``  il parlante emette frame casuali di pari potenza

Politiche (``--policy``): ``random`` (pavimento), ``oracle`` (tetto). Con un
backend vero (``--base-url``) la mente LLM entra nello stesso schema e si legge
tra pavimento e tetto. Metrica principale: pasti per 1000 individui-tick
(``meals_per_kagent_tick``), con media e deviazione tra seed, e il guadagno del
canale = ``none`` − ``silent`` con intervallo bootstrap. Quello che si può
concludere solo se ``none`` supera ``silent``, ``scrambled`` e ``random_speaker``
con intervallo che non include 0: la comunicazione è *causale* per il reward.

Uso::

    python -m velmind.experiments.coordination --policy oracle --seeds 5 --ticks 1000
    python -m velmind.experiments.coordination --base-url http://localhost:8000 --model NAME
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..baselines import OraclePolicyBackend, RandomPolicyBackend
from ..events import MemorySink
from ..field import FieldChannel, FieldConfig
from ..lexicon import Lexicon
from ..population import Population, PopulationConfig
from ..scheduler import SchedulerConfig
from ..toyworld import DIR_CONCEPTS, CoordinationWorld, ToyConfig
from ..utterance import UtteranceCodec

CONDITIONS = ("none", "silent", "scrambled", "random_speaker")


@dataclass
class RunOutcome:
    policy: str
    condition: str
    seed: int
    meals: int
    deaths: int
    agent_ticks: int
    meals_per_kagent_tick: float
    parse_failure_rate: float
    mind_calls_per_tick: float
    utterances: int


class _Delegate:
    name = "delegate"
    capabilities = None

    def __init__(self) -> None:
        self.inner = None

    def generate_batch(self, reqs):
        return self.inner.generate_batch(reqs)

    def close(self) -> None:
        return None


def run_one(policy: str, condition: str, seed: int, ticks: int, n_pairs: int, backend=None, aim: str = "nearest_social", size: int = 32) -> RunOutcome:
    w = CoordinationWorld(ToyConfig(n_pairs=n_pairs, seed=seed, size=size))
    lex = Lexicon.generate(w.concepts(), seed=3)
    uc = UtteranceCodec([lex.word(c) for c in DIR_CONCEPTS], seed=1)
    ch = FieldChannel(FieldConfig(seed=seed), w.terrain())
    cfg = PopulationConfig(seed=seed, channel_control=condition, say_aim=aim, scheduler=SchedulerConfig(k_min=2, k_max=4))
    d = _Delegate()
    pop = Population(w, d if backend is None else backend, lex, cfg, field_channel=ch, utterance_codec=uc, sink=MemorySink())
    if backend is None:
        d.inner = RandomPolicyBackend(pop.codec, uc.vocab, seed) if policy == "random" else OraclePolicyBackend(w, lex, pop.codec, seed)
    agent_ticks = 0
    for _ in range(ticks):
        agent_ticks += len(w._agents)
        pop.tick()
    s = pop.stats.summary()
    return RunOutcome(
        policy, condition, seed, w.eaten, w.deaths_total, agent_ticks,
        1000.0 * w.eaten / max(agent_ticks, 1), s["parse_failure_rate"], s["mind_calls_per_tick"], s["utterances"],
    )


def bootstrap_ci(x: np.ndarray, y: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Differenza di medie (x−y) accoppiata per seed, con IC 95% bootstrap sui seed."""
    rng = np.random.default_rng(seed)
    d = np.asarray(x, float) - np.asarray(y, float)
    boots = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(n)])
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def run_experiment(policies=("random", "oracle"), seeds: int = 5, ticks: int = 1000, n_pairs: int = 6, backend=None) -> dict[str, Any]:
    rows: list[RunOutcome] = []
    for pol in policies:
        for cond in CONDITIONS:
            for s in range(seeds):
                rows.append(run_one(pol, cond, s, ticks, n_pairs, backend))
    summary: dict[str, Any] = {}
    for pol in policies:
        by = {c: np.array([r.meals_per_kagent_tick for r in rows if r.policy == pol and r.condition == c]) for c in CONDITIONS}
        summary[pol] = {
            "mean": {c: float(v.mean()) for c, v in by.items()},
            "sd": {c: float(v.std(ddof=1)) if len(v) > 1 else 0.0 for c, v in by.items()},
            "channel_gain_vs": {
                c: dict(zip(("diff", "ci_lo", "ci_hi"), bootstrap_ci(by["none"], by[c]))) for c in CONDITIONS if c != "none"
            },
        }
    return {"seeds": seeds, "ticks": ticks, "n_pairs": n_pairs, "summary": summary, "runs": [r.__dict__ for r in rows]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="random,oracle")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ticks", type=int, default=1000)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t = time.time()
    res = run_experiment(tuple(a.policy.split(",")), a.seeds, a.ticks, a.pairs)
    res["wall_s"] = time.time() - t
    for pol, s in res["summary"].items():
        print(f"== {pol}  (pasti / 1000 individui-tick, media±sd su {a.seeds} seed)")
        for c in CONDITIONS:
            print(f"  {c:15s} {s['mean'][c]:7.3f} ± {s['sd'][c]:.3f}")
        for c, g in s["channel_gain_vs"].items():
            print(f"  guadagno none-{c:15s} {g['diff']:+.3f}  IC95 [{g['ci_lo']:+.3f}, {g['ci_hi']:+.3f}]")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
