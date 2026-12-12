"""Esperimento completo: la comunicazione dei Vel paga quando l'informazione è asimmetrica?

Bracci (train.ARMS), ciascuno con R addestramenti indipendenti in parallelo (pmap sui chip
+ vmap), stesse risorse per braccio (stesso numero di aggiornamenti: il primo braccio fissa
U con il suo tempo, gli altri si fermano a U), poi valutazione causale su mondi mai visti
(evaluate.py). Le affermazioni da verificare sono scritte in ``claims.json`` PRIMA di
addestrare; il report le valuta con correzione di Holm, senza giudici LLM.

    python -m veljax.experiment --out runs/exp1 --runs 8 --budget-h 8 --require tpu

Riprende da dove si era fermato (checkpoint per braccio, eval.json già fatti saltati).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ORDER = ("field_asym", "silent_asym", "field_sym", "scrambled_asym", "field_asym_nokin")

CLAIMS = [
    {"id": "C1", "text": "field_asym: sentire ciò che dicono gli altri aumenta i Vel attivi (vero > azzerato)",
     "test": "paired", "arm": "field_asym", "metric": "agents", "a": "true", "b": "zeroed"},
    {"id": "C2", "text": "field_asym: conta il contenuto, non la sola presenza (vero > rimescolato)",
     "test": "paired", "arm": "field_asym", "metric": "agents", "a": "true", "b": "scrambled"},
    {"id": "C3", "text": "parlare paga: field_asym > silent_asym (Vel attivi, canale vero)",
     "test": "between", "a": "field_asym", "b": "silent_asym", "metric": "agents"},
    {"id": "C4", "text": "l'asimmetria fa pagare il canale: (vero - azzerato) più grande in field_asym che in field_sym",
     "test": "between_delta", "a": "field_asym", "b": "field_sym", "metric": "agents", "minus": "zeroed"},
    {"id": "C5", "text": "field_asym: chi parla codifica il deposito che sente (AUC sonda > nullo permutato)",
     "test": "probe", "arm": "field_asym", "label": "cache"},
    {"id": "C6", "text": "field_asym: chi parla codifica il predatore che vede (AUC sonda > nullo permutato)",
     "test": "probe", "arm": "field_asym", "label": "predator"},
    {"id": "C7", "text": "un canale addestrato con contenuto vero batte uno addestrato rimescolato (field_asym > scrambled_asym)",
     "test": "between", "a": "field_asym", "b": "scrambled_asym", "metric": "agents"},
    {"id": "C8", "text": "fitness inclusiva: field_asym > field_asym_nokin (Vel attivi)",
     "test": "between", "a": "field_asym", "b": "field_asym_nokin", "metric": "agents"},
]


def _test(c: dict, ev: dict) -> dict | None:
    from .evaluate import mannwhitney, wilcoxon
    t = c["test"]
    try:
        if t == "paired":
            e = ev[c["arm"]]
            return wilcoxon(e[c["a"]][c["metric"]], e[c["b"]][c["metric"]])
        if t == "between":
            return mannwhitney(ev[c["a"]]["true"][c["metric"]], ev[c["b"]]["true"][c["metric"]])
        if t == "between_delta":
            d = lambda e: np.subtract(e["true"][c["metric"]], e[c["minus"]][c["metric"]])  # noqa: E731
            return mannwhitney(d(ev[c["a"]]), d(ev[c["b"]]))
        if t == "probe":
            pr = [p.get(c["label"]) for p in (ev[c["arm"]]["true"]["probe"] or []) if p and p.get(c["label"])]
            if len(pr) < 2:
                return None
            return wilcoxon([p["auc"] for p in pr], [p["null_mean"] for p in pr])
    except KeyError:
        return None
    return None


def assess(evals: dict, alpha: float = 0.05) -> list[dict]:
    from .evaluate import holm
    rows = []
    for c in CLAIMS:
        r = _test(c, evals)
        rows.append({**c, "result": r})
    ps = {r["id"]: r["result"]["p"] for r in rows if r["result"]}
    ph = holm(ps)
    for r in rows:
        r["p_holm"] = ph.get(r["id"])
        r["supported"] = None if r["p_holm"] is None else bool(r["p_holm"] < alpha)
    return rows


def report(out: Path, meta: dict, evals: dict, rows: list[dict]) -> str:
    L = ["# Esperimento Vel JAX: comunicazione e asimmetria informativa", "",
         f"Dispositivo: {meta.get('device')}; run per braccio: {meta.get('runs')}; aggiornamenti per braccio: "
         f"{meta.get('updates')}; valutazione: {meta.get('eval_worlds')} mondi mai visti x {meta.get('eval_days')} giorni.",
         "", "## Bracci (Vel attivi medi per mondo, media ± sd sui run)", "",
         "| braccio | vero | azzerato | rimescolato | nascite (vero) | cibo depositi | CIC | parla |", "|---|---|---|---|---|---|---|---|"]
    f = lambda x: "—" if x is None else f"{np.mean(x):.2f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.2f}"  # noqa: E731
    for arm, e in evals.items():
        cic = [c for c in e["true"].get("cic") or [] if c is not None]
        L.append(f"| {arm} | {f(e['true']['agents'])} | {f(e.get('zeroed', {}).get('agents'))} | "
                 f"{f(e.get('scrambled', {}).get('agents'))} | {f(e['true']['births'])} | {f(e['true']['cache_food'])} | "
                 f"{(f'{np.mean(cic):.2e}' if cic else '—')} | {f(e['true']['speak_rate'])} |")
    L += ["", "## Affermazioni (fissate prima dell'addestramento, Holm su tutte)", "",
          "| id | affermazione | p | p Holm | esito |", "|---|---|---|---|---|"]
    for r in rows:
        res = r["result"]
        esito = "non valutabile" if r["supported"] is None else ("SOSTENUTA" if r["supported"] else "non sostenuta")
        p = "—" if not res else f"{res['p']:.4f}"
        ph = "—" if r["p_holm"] is None else f"{r['p_holm']:.4f}"
        L.append(f"| {r['id']} | {r['text']} | {p} | {ph} | {esito} |")
    L += ["", "Test: C1, C2 Wilcoxon appaiato sui run (stessi mondi e chiavi); C3, C4, C7, C8 Mann-Whitney tra "
          "bracci (run indipendenti); C5, C6 Wilcoxon appaiato AUC contro media del nullo permutato. "
          "Unilaterali, alpha 0,05 dopo Holm. Con 8 run il p minimo del Wilcoxon è 0,0039."]
    md = "\n".join(L) + "\n"
    (out / "REPORT.md").write_text(md)
    return md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ORDER))
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--cap", type=int, default=128)
    ap.add_argument("--pool", type=int, default=64)
    ap.add_argument("--budget-h", type=float, required=True, help="tempo totale (addestramento + valutazione)")
    ap.add_argument("--eval-frac", type=float, default=0.2, help="quota del tempo riservata alle valutazioni")
    ap.add_argument("--eval-worlds", type=int, default=16)
    ap.add_argument("--eval-days", type=int, default=30)
    ap.add_argument("--max-updates", type=int, default=100_000)
    ap.add_argument("--require", choices=["gpu", "tpu", "cpu"], default=None)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--world-overrides", default="{}", help='JSON di override puntati, es. {"terrain.size": 96}')
    ap.add_argument("--episode-days", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0, help="seme dei run (reti e scelte dei mondi); cambiarlo per repliche")
    a = ap.parse_args(argv)

    from .bench import require_device
    from .evaluate import evaluate_arm
    from .train import ARMS, TrainConfig, train_multi
    desc = require_device(a.require)
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [x for x in a.arms.split(",") if x]
    for x in arms:
        if x not in ARMS:
            raise SystemExit(f"braccio sconosciuto: {x}")
    if not (out / "claims.json").exists():   # pre-registrazione: scritta una volta, prima di tutto
        (out / "claims.json").write_text(json.dumps({"claims": CLAIMS, "arms": arms, "runs": a.runs,
                                                     "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                                                    indent=1))
    meta_p = out / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    meta.update(device=desc, runs=a.runs, eval_worlds=a.eval_worlds, eval_days=a.eval_days, arms=arms, seed=a.seed)
    budget = a.budget_h * 3600
    train_share = budget * (1 - a.eval_frac) / len(arms)
    evals = {}
    for i, arm in enumerate(arms):
        d = out / arm
        if (d / "eval.json").exists():
            evals[arm] = json.loads((d / "eval.json").read_text())
            continue
        left = budget - (time.time() - t0)
        if left < 600:
            print(f"tempo finito prima di {arm}", flush=True)
            break
        U = meta.get("updates") or a.max_updates
        tc = TrainConfig(name=arm, updates=U, worlds=a.worlds, cap=a.cap, pool=a.pool, episode_days=a.episode_days, seed=a.seed,
                         world_overrides=tuple(json.loads(a.world_overrides).items()), **ARMS[arm])
        dl = min(train_share * (1.5 if "updates" in meta else 1.0), left * (1 - a.eval_frac))
        print(f"[{time.strftime('%H:%M:%S')}] addestro {arm}: {a.runs} run, fino a {U} aggiornamenti o {dl / 60:.0f} min",
              flush=True)
        r = train_multi(tc, str(d), a.runs, log_every=a.log_every, require=a.require, deadline_s=dl)
        print(json.dumps(r), flush=True)
        if "updates" not in meta:
            meta["updates"] = int(r["updates"])  # stesso numero di aggiornamenti per tutti i bracci
        elif r["updates"] < meta["updates"]:
            meta.setdefault("short_arms", {})[arm] = int(r["updates"])
        meta_p.write_text(json.dumps(meta, indent=1))
        te = time.time()
        ev = evaluate_arm(d, a.eval_worlds, a.eval_days)
        ev["eval_seconds"] = round(time.time() - te, 1)
        (d / "eval.json").write_text(json.dumps(ev, indent=1))
        evals[arm] = ev
        rows = assess(evals)
        (out / "summary.json").write_text(json.dumps({"meta": meta, "claims": rows}, indent=1, default=str))
        print(report(out, meta, evals, rows), flush=True)
    rows = assess(evals)
    meta["seconds"] = round(time.time() - t0, 1)
    meta_p.write_text(json.dumps(meta, indent=1))
    (out / "summary.json").write_text(json.dumps({"meta": meta, "claims": rows}, indent=1, default=str))
    print(report(out, meta, evals, rows), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
