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

Parallelo (``--workers W``, per macchine con molti core: l'host TPU v5e-8 di
Kaggle/GCP ha 224 vCPU). Ogni *round* W episodi partono dagli stessi pesi su
mondi diversi, ciascuno apprende localmente con PPO, poi i W stati si fondono:
media dei parametri pesata per passi d'esperienza (FedAvg / local-SGD, McMahan
et al. 2017; DiLoCo, Douillard et al. 2023), media dei momenti di Adam, scala
dei ritorni per unione delle statistiche, registri dei concetti riconciliati
(il master è canonico; le chiavi nuove si aggiungono in ordine). Prima del primo
round il master "scalda" i registri con un episodio breve a pesi fermi, così i
worker vedono gli stessi slot per quasi tutte le chiavi. Con W=1 è identico al
caso sequenziale.

Uso::

    python -m velmind.phylo --out runs/phylo_s0 --episodes 40 --days 120 --seed 1000
    python -m velmind.phylo --out runs/phylo_null --episodes 40 --days 120 --seed 1000 --no-learn
    python -m velmind.phylo --out runs/phylo_big --workers 200 --rounds 30 --days 120 --seed 1000
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Mapping, Sequence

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


# ------------------------------------------------------------------ fusione (FedAvg)
def _avg_arrays(xs: Sequence[Any], w: np.ndarray) -> Any:
    import torch

    if isinstance(xs[0], torch.Tensor):
        st = torch.stack([x.to(torch.float64) for x in xs])
        out = (st * torch.as_tensor(w, dtype=torch.float64).view(-1, *([1] * (st.dim() - 1)))).sum(0)
        return out.to(xs[0].dtype)
    st = np.stack([np.asarray(x, dtype=np.float64) for x in xs])
    return (st * w.reshape(-1, *([1] * (st.ndim - 1)))).sum(0).astype(np.asarray(xs[0]).dtype)


def _merge_registry(base: dict[str, int], others: Sequence[dict[str, int]]) -> dict[str, int]:
    out = dict(base)
    taken = set(out.values())
    for o in others:
        for k in sorted(o):
            if k not in out:
                # stesso slot se libero (il worker ha imparato lì), altrimenti quello del worker comunque:
                # i registri pieni passano all'hashing, che è identico ovunque
                out[k] = int(o[k])
                taken.add(int(o[k]))
    return out


def merge_states(states: Sequence[Mapping[str, Any]], weights: Sequence[float]) -> dict[str, Any]:
    """Fonde W stati di ``CoreMind.state_dict()`` con una rete di specie ciascuno."""
    import torch

    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum() if w.sum() > 0 else np.full(len(states), 1.0 / len(states))
    out = copy.deepcopy(dict(states[0]))
    key = next(iter(states[0]["nets"]))
    nets = [s["nets"][key] for s in states]
    out["nets"] = {key: {n: _avg_arrays([d[n] for d in nets], w) for n in nets[0]}}
    opts = [s["opts"].get(key) for s in states]
    if all(o is not None for o in opts):
        o0 = copy.deepcopy(opts[0])
        for pid in o0["state"]:
            if all(pid in o["state"] for o in opts):
                for f in ("exp_avg", "exp_avg_sq"):
                    o0["state"][pid][f] = _avg_arrays([o["state"][pid][f] for o in opts], w)
                o0["state"][pid]["step"] = torch.as_tensor(max(float(o["state"][pid]["step"]) for o in opts))
        out["opts"] = {key: o0}
    rms = [s["ret_rms"].get(key) for s in states if s["ret_rms"].get(key)]
    if rms:
        cnt = sum(r["count"] for r in rms)
        mean = sum(r["mean"] * r["count"] for r in rms) / cnt
        var = sum((r["var"] + (r["mean"] - mean) ** 2) * r["count"] for r in rms) / cnt
        out["ret_rms"] = {key: {"mean": mean, "var": var, "count": cnt}}
    enc = copy.deepcopy(states[0]["encoder"])
    for k in ("intero", "sky", "cell", "traits", "attrs"):
        enc[k] = _merge_registry(enc[k], [s["encoder"][k] for s in states[1:]])
    out["encoder"] = enc
    return out


def _pack(state: Mapping[str, Any] | None) -> bytes | None:
    """Stato → byte (torch.save). I tensori NON passano per il pickler di multiprocessing:
    torch li condividerebbe via descrittori di file (resource_sharer) e con
    ``maxtasksperchild=1`` il worker esce prima che il master li ritiri → stallo (misurato)."""
    if state is None:
        return None
    import io

    import torch

    buf = io.BytesIO()
    torch.save(dict(state), buf)
    return buf.getvalue()


def _unpack(b: bytes | None) -> dict[str, Any] | None:
    if b is None:
        return None
    import io

    import torch

    return torch.load(io.BytesIO(b), weights_only=False)


def _worker(args: tuple[dict[str, Any], bytes | None, bool]) -> tuple[dict[str, Any], bytes | None]:
    import torch

    torch.set_num_threads(1)
    spec, packed, learn = args
    rec, st = _episode(spec, _unpack(packed), learn)
    return rec, (_pack(st) if learn else None)


def _warm_encoder(spec: Mapping[str, Any], state: Mapping[str, Any] | None, days: int) -> dict[str, Any]:
    """Episodio breve a pesi fermi che registra le chiavi dell'osservazione prima del fork."""
    s = dict(spec)
    s["days"] = days
    s["mind"] = {**dict(spec["mind"]), "learn": False}
    world, mind, ticks = build(s)
    if state is not None:
        mind.load(state, load_optim=True)
    for _ in range(ticks):
        mind.tick()
        if not world.alive.any():
            break
    st = mind.state_dict()
    if state is not None:  # i pesi restano quelli dello stato di partenza
        st["nets"], st["opts"], st["ret_rms"] = state["nets"], state["opts"], state["ret_rms"]
    return st


def run_parallel(a: argparse.Namespace, mind_over: dict[str, Any], learn: bool, state: Any, start_round: int) -> None:
    curve = os.path.join(a.out, "curve.jsonl")
    ckpt = os.path.join(a.out, "prior.pt")
    W = a.workers
    base = lambda seed: {"world": "vel", "seed": seed, "days": a.days, "mind": mind_over,  # noqa: E731
                         "config": json.loads(a.config), "field": json.loads(a.field)}
    if learn and a.warm_days > 0:
        state = _warm_encoder(base(a.seed - 1), state, a.warm_days)
    ctx = mp.get_context("spawn")
    with ctx.Pool(W, maxtasksperchild=1) as pool:
        last = 0.0
        for r in range(start_round, a.rounds):
            if a.deadline is not None and time.time() + 1.1 * last > a.deadline:
                print(f"[phylo] scadenza: mi fermo prima del round {r}", flush=True)
                break
            t0 = time.time()
            packed = _pack(state)
            jobs = [(base(a.seed + r * W + k), packed, learn) for k in range(W)]
            res = pool.map(_worker, jobs, chunksize=1)
            recs = [x[0] for x in res]
            if learn:
                sts = [_unpack(x[1]) for x in res]
                state = merge_states(sts, [max(1, rc["agent_steps"]) for rc in recs])
                import torch

                tmp = ckpt + ".tmp"
                torch.save(state, tmp)
                os.replace(tmp, ckpt)
            with open(curve, "a") as fh:
                for k, rc in enumerate(recs):
                    rc["round"], rc["worker"], rc["episode"] = r, k, r * W + k
                    fh.write(json.dumps(rc) + "\n")
            ad = np.array([rc["agent_days"] for rc in recs])
            br = np.array([rc["births"] for rc in recs])
            cons = sum(rc["drives"].get("conceptions", 0) for rc in recs)
            print(f"[phylo] round {r} W={W} agent_days {ad.mean():.0f}±{ad.std(ddof=1) if W > 1 else 0:.0f} "
                  f"births/ep {br.mean():.2f} conceptions {cons:.0f} wall {time.time() - t0:.0f}s", flush=True)
            last = time.time() - t0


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
    ap.add_argument("--workers", type=int, default=1, help="episodi paralleli per round (FedAvg); 1 = sequenziale")
    ap.add_argument("--rounds", type=int, default=30, help="round con --workers > 1")
    ap.add_argument("--warm-days", type=int, default=6, help="giorni dell'episodio che scalda i registri dei concetti")
    ap.add_argument("--deadline", type=float, default=None,
                    help="ora unix oltre cui non si inizia un round (stima: durata dell'ultimo round)")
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
    if a.workers > 1:
        run_parallel(a, mind_over, learn, state, start // a.workers)
        return 0
    last = 0.0
    for e in range(start, a.episodes):
        if a.deadline is not None and time.time() + 1.1 * last > a.deadline:
            print(f"[phylo] scadenza: mi fermo prima dell'episodio {e}", flush=True)
            break
        t_ep = time.time()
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
        last = time.time() - t_ep
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
