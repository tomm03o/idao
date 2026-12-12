"""Scrive un run sintetico "dal vivo" nel formato di emergence_lab, per provare la dashboard senza lanciare niente di pesante.

    python tools/demo_live.py --out demo_runs/esperimento_demo/core/seed_000 --ticks 6000 --tick-rate 300

Il run ha manifest `running`, shard gzip che crescono (l'ultimo archivio resta troncato finche' il processo
vive, come nei run veri) e, a fine corsa, manifest `complete`. Eventi: census, birth, death, state, action,
interaction, harm, task, utterance, listen_trial, law_opportunity, item, item_use, self_prediction.
Non e' un simulatore: i numeri servono solo a riempire i grafici.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

CAUSES = ["starvation", "cold", "predator", "disease", "age", "violence", "salt"]
TASKS = ["forage", "drink", "craft", "build", "trade", "teach", "explore", "rest", "fight", "care"]
KINDS = ["gift", "care", "trade", "teach", "attack", "theft", "sanction", "imitate"]
LAWS = {"shelter_cold": 0.05, "fire_cold": 0.05, "salt_deposit": 0.06}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ticks", type=int, default=6000)
    ap.add_argument("--tick-rate", type=float, default=300.0, help="tick al secondo (0 = il piu' veloce possibile)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--condition", default="core")
    ap.add_argument("--experiment", default="demo")
    ap.add_argument("--seed-index", type=int, default=0)
    ap.add_argument("--world", type=int, default=256)
    ap.add_argument("--crash", action="store_true", help="termina senza chiudere il manifest (simula un processo morto)")
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    (out / "events").mkdir(parents=True)
    tpd = 64
    manifest = {"schema_version": "1.0", "status": "running", "created_unix": time.time(), "experiment": a.experiment,
                "condition": a.condition, "seed_index": a.seed_index, "seed": a.seed,
                "spec": {"seed": a.seed, "days": a.ticks // tpd, "config": {}},
                "config": {"time": {"ticks_per_day": tpd}, "terrain": {"size": a.world}}, "action_vocab": TASKS}
    mp = out / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2))
    fh = gzip.GzipFile(out / "events" / "000000.jsonl.gz", "wb", mtime=0)
    n_events = 0
    counts: dict[str, int] = {}

    def emit(typ: str, t: int, gen: int, **kw) -> None:
        nonlocal n_events
        fh.write((json.dumps({"type": typ, "t": t, "gen": gen, **kw}, separators=(",", ":")) + "\n").encode())
        n_events += 1
        counts[typ] = counts.get(typ, 0) + 1

    agents: dict[int, dict] = {}
    nid = 0
    uid = iid = tid = 0
    W = a.world

    def birth(t: int, parents: list[int], lin: int, gen: int, pos=None) -> None:
        nonlocal nid
        aid = nid
        nid += 1
        pos = pos or [rng.randrange(W // 4, 3 * W // 4), rng.randrange(W // 4, 3 * W // 4)]
        agents[aid] = {"lin": lin, "gen": gen, "pos": pos, "e": rng.uniform(0.6, 1.0), "i": 1.0, "born": t}
        emit("birth", t, gen, agent=aid, parents=parents, lineage=lin, pos=pos)

    for k in range(24):
        birth(0, [], k % 4, 0)
    t0 = time.time()
    last_flush = 0.0
    try:
        for t in range(1, a.ticks + 1):
            gen = max((x["gen"] for x in agents.values()), default=0)
            for aid, ag in list(agents.items()):
                ag["pos"] = [min(W - 1, max(0, ag["pos"][0] + rng.randint(-2, 2))), min(W - 1, max(0, ag["pos"][1] + rng.randint(-2, 2)))]
                ag["e"] = max(0.0, min(1.5, ag["e"] + rng.uniform(-0.012, 0.011)))
                if rng.random() < 0.002 + (0.02 if ag["e"] <= 0.02 else 0):
                    cause = "starvation" if ag["e"] <= 0.02 else rng.choice(CAUSES)
                    emit("death", t, ag["gen"], agent=aid, cause=cause, age_ticks=t - ag["born"])
                    del agents[aid]
            if len(agents) >= 2 and rng.random() < 0.05 * (1 - len(agents) / 70):
                p = rng.sample(list(agents), 2)
                birth(t, p, agents[p[0]]["lin"], max(agents[p[0]]["gen"], agents[p[1]]["gen"]) + 1, list(agents[p[0]]["pos"]))
            if not agents:
                break
            if t % 8 == 0:
                for aid, ag in agents.items():
                    pain = max(0.0, rng.gauss(0.3 - ag["e"] * 0.2, 0.15))
                    emit("state", t, ag["gen"], agent=aid, energy=ag["e"], integrity=ag["i"], pain=pain,
                         pleasure=max(0.0, rng.gauss(ag["e"] * 0.4, 0.1)), reward=rng.uniform(-0.1, 0.3), pos=ag["pos"])
            aid = rng.choice(list(agents))
            ag = agents[aid]
            if rng.random() < 0.3:
                emit("action", t, ag["gen"], agent=aid, task=rng.choice(TASKS), dur=rng.randint(2, 40), pos=ag["pos"])
            if rng.random() < 0.08 and len(agents) > 1:
                emit("interaction", t, ag["gen"], kind=rng.choice(KINDS), src=aid, dst=rng.choice(list(agents)))
            if rng.random() < 0.03:
                emit("harm", t, ag["gen"], agent=aid, source=rng.choice(["cold", "predator", "salt"]), intensity=rng.random(), dur=rng.randint(1, 8), first_exposure=rng.random() < 0.2)
            if rng.random() < 0.02:
                tid += 1
                emit("task", t, ag["gen"], id=tid, kind=rng.choice(["solo", "joint"]), participants=[aid], success=rng.random() < 0.55, payoff=rng.random())
            if rng.random() < 0.04:
                uid += 1
                emit("utterance", t, ag["gen"], id=uid, speaker=aid, listeners=[rng.choice(list(agents))], frames={"arr": "frames", "row": uid, "n": 1}, cost=rng.uniform(0.01, 0.1))
                ctx = uid
                base = [rng.random() for _ in range(4)]
                z = sum(base)
                base = [b / z for b in base]
                for cond in ("factual", "shuffled", "zeroed"):
                    pa = base if cond == "factual" else [(b + rng.random() * 0.4) for b in base]
                    z2 = sum(pa)
                    emit("listen_trial", t, ag["gen"], context=ctx, listener=aid, utterance=uid, condition=cond, p_action=[v / z2 for v in pa], reward=rng.random())
            if rng.random() < 0.03:
                law = rng.choice(list(LAWS))
                emit("law_opportunity", t, ag["gen"], law=law, agent=aid, exploited=rng.random() < 0.3 + 0.2 * math.sin(t / 900.0) ** 2, p_chance=LAWS[law], myth_acted=rng.random() < 0.1)
            if rng.random() < 0.01:
                iid += 1
                emit("item", t, ag["gen"], id=iid, kind=rng.choice(["artifact", "tool", "practice"]), creator=aid, parents=[] if iid < 3 else [rng.randint(1, iid - 1)])
                emit("item_eval", t, ag["gen"], item=iid, score=rng.random())
            if iid and rng.random() < 0.02:
                emit("item_use", t, ag["gen"], item=rng.randint(1, iid), agent=aid, use=rng.choice(["read", "copy", "tool"]), reward_delta=rng.uniform(-0.1, 0.3))
            if rng.random() < 0.02:
                emit("self_prediction", t, ag["gen"], agent=aid, target="energy", horizon=16, predicted=ag["e"] + rng.gauss(0, 0.05), actual=ag["e"], baseline=ag["e"] + rng.gauss(0, 0.2))
            if t % tpd == 0:
                emit("census", t, gen, n_alive=len(agents), year=t // (tpd * 80))
            now = time.time()
            if now - last_flush > 0.5:
                fh.flush()  # il gzip resta comunque troncato: nessuna chiusura dell'archivio
                last_flush = now
            if a.tick_rate > 0:
                due = t0 + t / a.tick_rate
                if due > now:
                    time.sleep(due - now)
    except KeyboardInterrupt:
        pass
    if a.crash:
        fh.flush()
        return 1
    fh.close()
    manifest.update(status="complete", n_events=n_events, event_counts=counts, last_t=t, finished_unix=time.time(), wall_s=round(time.time() - t0, 2))
    mp.write_text(json.dumps(manifest, indent=2))
    print(f"{out}: {n_events} eventi", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
