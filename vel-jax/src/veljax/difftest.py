"""Test differenziale: mondo JAX contro vel-world, stessa politica scriptata, stessi semi.

Disegno. Per ogni seme si eseguono tre mondi che partono dallo stesso stato
(stesse mappe, stessi fondatori, stesso meteo):
  ref  = vel-world con ScriptedPolicy (generatori per individuo seme=aid);
  alt  = vel-world con generatori della politica diversi (seme=aid+10^6);
  jax  = veljax con la politica scriptata in JAX.
`alt` misura quanto due esecuzioni dello *stesso* processo differiscono solo
per il caso. Se il port è fedele, jax e alt sono scambiabili rispetto a ref:
per ogni metrica si confronta jax con alt appaiati per seme (Wilcoxon a segno
e rango, correzione di Holm) e si riporta la differenza standardizzata sulla
variabilità di (alt - ref). Il test fallisce se una metrica ha p di Holm <
0.05 oppure |differenza standardizzata| > 1.

Uso: python -m veljax.difftest --seeds 12 --days 120 --out /tmp/vjdiff
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CAUSE_MAP = {"old_age": "age", "parasite": "disease", "killed": "violence", "injury": "other", "heat": "other"}
GROUPS = ("cold", "starvation", "salt", "disease", "age", "violence", "predator", "other")
SERIES = ("alive", "eggs", "larvae", "adults", "herb", "pred", "plants", "births", "deaths", "generation_max")


def _ref_run(args) -> dict:
    seed, days, policy_offset = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from vel.config import WorldConfig
    from vel.policy import ScriptedPolicy, run_policy
    from vel.world import VelWorld
    w = VelWorld(WorldConfig(seed=seed))
    t = time.time()
    hist = run_policy(w, lambda sp, aid: ScriptedPolicy(sp, seed=aid + policy_offset), 64 * days)
    out = {k: [h[k] for h in hist] for k in SERIES}
    pad = days - len(hist)  # estinzione: run_policy si ferma, il resto è zero/costante
    for k in SERIES:
        last = out[k][-1] if out[k] else 0
        fill = last if k in ("births", "deaths", "plants", "herb", "pred", "generation_max") else 0
        out[k] = out[k] + [fill] * pad
    causes = {g: 0 for g in GROUPS}
    for c, v in w.death_causes.items():
        causes[c if c in GROUPS else "other"] += v
    out["causes"] = causes
    out["seconds"] = time.time() - t
    return out


def _jax_runs(seeds, days) -> list[dict]:
    import jax
    from vel.config import WorldConfig
    from veljax import statics as S
    from veljax.rollout import make_runner
    from veljax.state import CAUSES
    cfg = WorldConfig(seed=int(seeds[0]))
    st, s = S.build_batch(cfg, seeds, days + 1)
    run = make_runner(cfg)
    keys = jax.random.split(jax.random.PRNGKey(20261212), len(seeds))
    t = time.time()
    _, _, summ = run(st, s, keys, 0, days)
    jax.block_until_ready(summ)
    secs = time.time() - t
    out = []
    for b in range(len(seeds)):
        d = {k: np.asarray(getattr(summ, k))[:, b].tolist() for k in SERIES}
        raw = np.asarray(summ.deaths_by_cause)[-1, b]
        causes = {g: 0 for g in GROUPS}
        for name, v in zip(CAUSES, raw):
            g = CAUSE_MAP.get(name, name)
            causes[g if g in GROUPS else "other"] += int(v)
        d["causes"] = causes
        d["seconds"] = secs / len(seeds)
        out.append(d)
    return out


def _metrics(run: dict, days: int) -> dict[str, float]:
    m: dict[str, float] = {}
    marks = sorted({d for d in (days // 4, days // 2, 3 * days // 4, days) if d >= 1})
    for d in marks:
        for k in ("alive", "adults", "herb", "pred", "plants", "births", "deaths", "generation_max"):
            m[f"{k}@{d}"] = float(run[k][d - 1])
    alive = np.asarray(run["alive"], float)
    m["agent_days"] = float(alive.sum())
    for g in GROUPS:
        m[f"cause.{g}"] = float(run["causes"][g])
    return m


def compare(ref: list[dict], alt: list[dict], jx: list[dict], days: int) -> dict:
    from scipy.stats import wilcoxon
    keys = list(_metrics(ref[0], days))
    rows = []
    for k in keys:
        r = np.array([_metrics(x, days)[k] for x in ref])
        a = np.array([_metrics(x, days)[k] for x in alt])
        j = np.array([_metrics(x, days)[k] for x in jx])
        noise = np.std(a - r, ddof=1) if len(r) > 1 else 0.0
        diff = j - a
        if np.allclose(diff, 0):
            p = 1.0
        else:
            try:
                p = float(wilcoxon(j, a, zero_method="zsplit").pvalue)
            except ValueError:
                p = 1.0
        scale = noise if noise > 0 else max(np.std(r, ddof=1), 1e-9)
        rows.append(dict(metric=k, ref=float(r.mean()), alt=float(a.mean()), jax=float(j.mean()),
                         noise_sd=float(noise), smd=float(diff.mean() / scale), p=p))
    # Holm
    order = np.argsort([x["p"] for x in rows])
    m = len(rows)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * rows[i]["p"])
        running = max(running, adj)
        rows[i]["p_holm"] = running
    failed = [x["metric"] for x in rows if x["p_holm"] < 0.05 or abs(x["smd"]) > 1.0]
    return dict(rows=rows, failed=failed, passed=not failed)


def report_md(res: dict, meta: dict) -> str:
    lines = [f"# Test differenziale veljax vs vel-world", "",
             f"Semi: {meta['seeds']}; giorni: {meta['days']}; esito: **{'SUPERATO' if res['passed'] else 'FALLITO'}**",
             f"Tempo per mondo-giorno: vel-world {meta['ref_s_per_day']:.3f} s, veljax (CPU, batch) {meta['jax_s_per_day']:.3f} s",
             "", "| metrica | ref | alt | jax | rumore sd | diff. std. | p Holm |", "|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        flag = " ⚠" if r["metric"] in res["failed"] else ""
        lines.append(f"| {r['metric']}{flag} | {r['ref']:.1f} | {r['alt']:.1f} | {r['jax']:.1f} | "
                     f"{r['noise_sd']:.2f} | {r['smd']:+.2f} | {r['p_holm']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="vjdiff")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    jobs = [(s, a.days, 0) for s in seeds] + [(s, a.days, 10 ** 6) for s in seeds]
    cache = out / "ref_cache"
    cache.mkdir(exist_ok=True)
    path = lambda j: cache / f"seed{j[0]}_days{j[1]}_off{j[2]}.json"  # noqa: E731
    todo = [j for j in jobs if not path(j).exists()]
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for j, r in zip(todo, ex.map(_ref_run, todo)):
            path(j).write_text(json.dumps(r))
    res = [json.loads(path(j).read_text()) for j in jobs]
    ref, alt = res[:len(seeds)], res[len(seeds):]
    jx = _jax_runs(seeds, a.days)
    cmp_ = compare(ref, alt, jx, a.days)
    meta = dict(seeds=seeds, days=a.days,
                ref_s_per_day=float(np.mean([r["seconds"] for r in ref]) / a.days),
                jax_s_per_day=float(np.mean([r["seconds"] for r in jx]) / a.days))
    (out / "runs.json").write_text(json.dumps(dict(ref=ref, alt=alt, jax=jx, meta=meta)))
    (out / "compare.json").write_text(json.dumps(cmp_, indent=1))
    md = report_md(cmp_, meta)
    (out / "REPORT.md").write_text(md)
    print(md)
    return 0 if cmp_["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
