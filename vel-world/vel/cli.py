"""Entry point: `python -m vel.cli --run-dir R --seed S [--config cfg.json] [--days D]
[--policy scripted|random|none] [--set key=value ...]`.

Anche come funzione: `vel.cli:run(spec, writer)` per l'harness di esperimenti.
`spec` = {"seed": int, "days": int, "policy": str, "config": {dotted.key: value}}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from .config import WorldConfig
from .policy import RandomPolicy, ScriptedPolicy, run_policy
from .runlog import JsonlWriter
from .world import VelWorld


def build_config(spec: dict) -> WorldConfig:
    cfg = WorldConfig(seed=int(spec.get("seed", 0)))
    overrides = spec.get("config") or {}
    return cfg.replace(**overrides) if overrides else cfg


def seed_everything(seed: int) -> None:
    """Seme globale per numpy, random e torch (se presente): il mondo usa generatori propri,
    ma le politiche e le librerie a valle (mente, canale) non devono introdurre non-determinismo."""
    import random
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def run(spec: dict, writer) -> dict:
    cfg = build_config(spec)
    seed_everything(cfg.seed)
    world = VelWorld(cfg, sink=writer)
    policy = spec.get("policy", "scripted")
    ticks = int(spec.get("days", 120)) * cfg.time.ticks_per_day
    if policy == "none":
        history = []
        for _ in range(ticks):
            world.step({}, {})
            if world.tick % cfg.time.ticks_per_day == 0:
                history.append(world.summary())
    else:
        factory = (lambda sp, aid: ScriptedPolicy(sp, aid)) if policy == "scripted" else \
                  (lambda sp, aid: RandomPolicy(sp, cfg.seed * 1000003 + aid))
        history = run_policy(world, factory, ticks, decide_every=int(spec.get("decide_every", 4)))
    return {"final": world.summary(), "history_len": len(history)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--policy", default="scripted", choices=["scripted", "random", "none"])
    ap.add_argument("--config", help="file JSON con override puntati")
    ap.add_argument("--set", action="append", default=[], help="chiave.puntata=valore")
    a = ap.parse_args(argv)
    overrides = json.load(open(a.config)) if a.config else {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v)
    spec = {"seed": a.seed, "days": a.days, "policy": a.policy, "config": overrides}
    manifest = {"spec": spec, "config": build_config(spec).to_dict(), "schema": "events-1.0"}
    t = time.time()
    with JsonlWriter(a.run_dir, manifest) as w:
        out = run(spec, w)
    print(json.dumps({**out, "events": w.count, "seconds": round(time.time() - t, 1)}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
