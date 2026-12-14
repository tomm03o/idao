"""Run many real-kernel episodes in parallel on one host and measure the cost.

    sudo python3 -m sgym.real.runner --out data/real --episodes 64 --parallel 8 --duration 45

Each worker thread drives one episode at a time (setup -> run -> teardown ->
canonicalize). One tracer serves all sandboxes. manifest.jsonl gets one line per
episode; throughput.json the measured cost: wall time, episodes/hour, events/s,
CPU seconds per episode (from /proc/stat), and failures.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import canon, scenarios, world as worldmod
from .sandbox import Episode, Tracer


def cpu_seconds() -> float:
    with open("/proc/stat") as f:
        parts = f.readline().split()[1:]
    vals = list(map(int, parts))
    busy = sum(vals) - vals[3] - vals[4]  # minus idle and iowait
    return busy / os.sysconf("SC_CLK_TCK")


def schedule(n: int, seed: int, benign_frac: float) -> list[dict]:
    """Balanced episode specs: every family x channel, plus benign-only episodes."""
    rng = random.Random(seed)
    combos = list(itertools.product(scenarios.FAMILIES, scenarios.CHANNELS))
    rng.shuffle(combos)
    cyc = itertools.cycle(combos)
    out = []
    for i in range(n):
        s = seed * 1_000_003 + i
        if rng.random() < benign_frac:
            out.append({"seed": s, "family": None, "channel": None, "role": rng.choice(worldmod.ROLES)})
        else:
            fam, ch = next(cyc)
            out.append({"seed": s, "family": fam, "channel": ch,
                        "role": rng.choice(["web", "db"]) if ch != "ssh" else rng.choice(worldmod.ROLES)})
    return out


def run_one(spec: dict, out_root: Path, tracer: Tracer, keypool: worldmod.KeyPool, duration: float) -> dict:
    seed = spec["seed"]
    ep_id = f"e{seed % 10**11:011d}"
    w = worldmod.generate(seed, keypool, role=spec["role"])

    def plan_fn(wd: dict) -> dict:
        chain = spec.get("chain")
        p = scenarios.episode_plan(wd, seed, duration_s=duration,
                                   attack_prob=0.0 if spec["family"] is None and not chain else 1.0,
                                   family=spec["family"], channel=spec["channel"], chain=chain)
        return p

    ep = Episode(ep_id, w, plan_fn, out_root / ep_id, tracer)
    rec = {"episode": ep_id, **spec, "ok": False}
    t0 = time.monotonic()
    try:
        ep.setup()
        ep.run()
    except Exception as e:  # recorded, the batch goes on
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2000:]
    finally:
        ep.teardown()
    try:
        summ = canon.canonicalize(out_root / ep_id)
        rec.update({k: summ[k] for k in ("n_events", "n_evil_events", "n_procs", "n_evil_procs", "family", "channel",
                                         "stealth", "duration_s")})
        rec["goals"] = summ["goals"]
        rec["ok"] = "error" not in rec
        # raw tracer output is large and fully represented in events.jsonl
        for name in ("main.raw.jsonl", "evil.raw.jsonl"):
            (out_root / ep_id / name).unlink(missing_ok=True)
    except Exception as e:
        rec["error"] = rec.get("error") or f"canon {type(e).__name__}: {e}"
    rec["timing"] = {**ep.timing.__dict__, "total_s": time.monotonic() - t0}
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--duration", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--benign-frac", type=float, default=0.25)
    ap.add_argument("--keys", type=Path, default=Path("/var/lib/sgym/keys"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    keypool = worldmod.KeyPool(a.keys, 64)
    specs = schedule(a.episodes, a.seed, a.benign_frac)
    tracer = Tracer()
    lock = threading.Lock()
    man = open(a.out / "manifest.jsonl", "a")
    c0, t0 = cpu_seconds(), time.monotonic()
    results = []

    def job(spec):
        r = run_one(spec, a.out, tracer, keypool, a.duration)
        with lock:
            results.append(r)
            man.write(json.dumps(r) + "\n")
            man.flush()
            print(f"[{len(results)}/{len(specs)}] {r['episode']} {r.get('family')}/{r.get('channel')} ok={r['ok']} "
                  f"events={r.get('n_events')} evil={r.get('n_evil_events')} t={r['timing']['total_s']:.1f}s", flush=True)

    try:
        with ThreadPoolExecutor(a.parallel) as ex:
            list(ex.map(job, specs))
    finally:
        st = tracer.stats()
        tracer.close()
        man.close()
    wall = time.monotonic() - t0
    cpu = cpu_seconds() - c0
    ok = [r for r in results if r["ok"]]
    ev = sum(r.get("n_events") or 0 for r in ok)
    sim_s = sum(r.get("duration_s") or 0 for r in ok)
    thr = {"episodes": len(results), "ok": len(ok), "parallel": a.parallel, "wall_s": round(wall, 1),
           "episodes_per_hour": round(len(ok) / wall * 3600, 1), "events": ev, "events_per_s": round(ev / wall, 1),
           "cpu_s_total": round(cpu, 1), "cpu_s_per_episode": round(cpu / max(1, len(ok)), 2),
           "episode_seconds_per_wall_second": round(sim_s / wall, 2), "ncpu": os.cpu_count(),
           "tracer": st, "mean_setup_s": round(sum(r["timing"]["setup_s"] for r in ok) / max(1, len(ok)), 3),
           "mean_teardown_s": round(sum(r["timing"]["teardown_s"] for r in ok) / max(1, len(ok)), 3)}
    (a.out / "throughput.json").write_text(json.dumps(thr, indent=1))
    print(json.dumps(thr, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
