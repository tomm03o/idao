"""Pre-addestramento filogenetico del nucleo: il priore di specie.

Perché (misura, non ipotesi). In una sola vita di popolazione il nucleo vede
~60 mila decisioni (24 agenti, 150 giorni da 64 tick, una decisione ogni 4
tick) con una ricompensa densa ma poco informativa (dolore omeostatico ~0,6
per tick quasi costante). PPO su compiti di navigazione e foraggiamento ne
chiede 10^6-10^7. Il pilot core contro pesi congelati sul seme 3 lo conferma:
nessuna differenza di sopravvivenza in 80 giorni (12 vivi in entrambi), stesse
cause di morte. Gli animali non imparano a sopravvivere da zero: nascono con
un priore selezionato su milioni di vite. Questo modulo è quell'analogo:

* molti episodi su mondi diversi (seme del mondo = ``seed + episodio``), una
  sola rete di specie (``share="species"``) che apprende con PPO attraverso
  tutti gli episodi (pesi, Adam e scala dei ritorni passano da un episodio
  all'altro; l'esperienza no, è on-policy);
* un episodio finisce per estinzione (l'ultima finestra, tutta terminale, viene
  appresa con ``flush_terminal``) o a ``days``;
* ogni episodio scrive una riga JSONL con le misure di sopravvivenza
  (agenti-giorno, nascite vere, cause di morte, eventi delle pulsioni) e il
  checkpoint aggiornato (scrittura atomica): si può interrompere e riprendere
  con ``--resume``;
* il null è lo stesso comando con ``--no-learn`` sugli stessi semi: la
  differenza tra le due curve è l'effetto dell'apprendimento, non della fortuna
  dei mondi. Il test pulito del priore è ``--init priore.pt --no-learn`` su semi
  mai visti (``--seed`` diverso).

Il priore si usa nei run di vita con ``mind.prior: <checkpoint>``: ogni rete di
lignaggio nasce dai suoi pesi, con gli organi della comunicazione
reinizializzati (``prior_reset_comm``, default vero), così la lingua emerge
nella vita e non viene ereditata dal pre-addestramento.

Uso::

    python -m velmind.phylo --out runs/phylo_s0 --episodes 40 --days 120 --seed 1000
    python -m velmind.phylo --out runs/phylo_null --episodes 40 --days 120 --seed 1000 --no-learn
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Mapping

import numpy as np

from .habitat import build


def _episode(spec: Mapping[str, Any], state: Mapping[str, Any] | None, learn: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    world, mind, ticks = build(spec)
    if state is not None:
        mind.load(state, load_optim=True)
    n0 = int(world.alive.sum())
    t0 = time.time()
    agent_ticks = 0
    alive_curve: list[int] = []
    tpd = int(world.cfg.time.ticks_per_day)
    ent: list[float] = []
    for k in range(ticks):
        mind.tick()
        a = int(world.alive.sum())
        agent_ticks += a
        if (k + 1) % tpd == 0:
            alive_curve.append(a)
            if mind.stats.last_train:
                ent.append(float(mind.stats.last_train.get("entropy", np.nan)))
        if a == 0:
            break
    flushed = mind.flush_terminal() if learn else {}
    s = world.summary()
    rec = {
        "seed": int(spec["seed"]),
        "days": int(world.tick) // tpd,
        "extinct": bool(s["alive"] == 0),
        "agent_days": agent_ticks / tpd,
        "alive_end": int(s["alive"]),
        "births": int(s["births"]) - n0,
        "generation_max": int(s["generation_max"]),
        "deaths": int(s["deaths"]),
        "death_causes": dict(s["death_causes"]),
        "drives": dict(mind.stats.drives),
        "trains": int(mind.stats.trains) + (1 if flushed else 0),
        "agent_steps": int(mind.stats.agent_steps),
        "entropy_mean": float(np.nanmean(ent)) if ent else None,
        "last_train": {k: float(v) for k, v in (flushed or mind.stats.last_train).items()},
        "alive_by_day": alive_curve,
        "wall_s": round(time.time() - t0, 1),
    }
    return rec, mind.state_dict()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="velmind.phylo", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="cartella: curve.jsonl, prior.pt, spec.json")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1000, help="seme del primo episodio (poi +1 per episodio)")
    ap.add_argument("--no-learn", action="store_true", help="null: stessi mondi, pesi fermi")
    ap.add_argument("--init", default=None, help="checkpoint di partenza (es. un priore da valutare)")
    ap.add_argument("--resume", action="store_true", help="riprende da out/prior.pt e dal numero di righe di curve.jsonl")
    ap.add_argument("--mind", default="{}", help="override JSON di CoreConfig (share è forzato a species)")
    ap.add_argument("--config", default="{}", help="override JSON del mondo vel")
    ap.add_argument("--field", default="{}", help="override JSON del canale")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    learn = not a.no_learn
    mind_over = {"train_every": 256, "log_utterances": False, **json.loads(a.mind), "share": "species", "learn": learn}
    curve = os.path.join(a.out, "curve.jsonl")
    ckpt = os.path.join(a.out, "prior.pt")
    start = 0
    state: Any = None
    if a.resume and os.path.exists(curve):
        with open(curve) as fh:
            start = sum(1 for line in fh if line.strip())
        if learn and os.path.exists(ckpt):
            state = ckpt
    if state is None and a.init:
        state = a.init
    if isinstance(state, str):
        import torch

        state = torch.load(state, weights_only=False)
    with open(os.path.join(a.out, "spec.json"), "w") as fh:
        json.dump({"argv": sys.argv[1:] if argv is None else argv, "mind": mind_over, "config": json.loads(a.config),
                   "field": json.loads(a.field), "learn": learn, "init": a.init}, fh, indent=2)
    for e in range(start, a.episodes):
        spec = {"world": "vel", "seed": a.seed + e, "days": a.days, "mind": mind_over,
                "config": json.loads(a.config), "field": json.loads(a.field)}
        rec, st = _episode(spec, state, learn)
        rec["episode"] = e
        if learn:
            state = st
            import torch

            tmp = ckpt + ".tmp"
            torch.save(st, tmp)
            os.replace(tmp, ckpt)
        with open(curve, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[phylo] ep {e} seed {rec['seed']} days {rec['days']} agent_days {rec['agent_days']:.0f} births {rec['births']} "
              f"gen {rec['generation_max']} causes {rec['death_causes']} drives {rec['drives']} wall {rec['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
