"""Riga di comando: `emergence <comando>` (o `python -m emergence.cli`).

  plan CONFIG                 elenca i run (condizione x seed) senza eseguirli
  run CONFIG [--only c1,c2] [--workers N] [--fail-fast]
  metrics CONFIG [--force] [--workers N]
  report CONFIG [--no-plots]  scrive <root>/<esperimento>/report.md e analysis.json
  all CONFIG                  run + metrics + report
  validate RUN_DIR            schema e coerenza referenziale di un run
  schema [--out FILE]         stampa/scrive la documentazione dello schema eventi
  calibrate [--seeds N]       potenza e falsi positivi delle metriche su mondo sintetico
  power --effect D            seed per condizione per rilevare un effetto standardizzato D
  budget [--calls-per-s R ...] ore di GPU di un run e del programma di fase 3 da parametri misurati
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import stats
from .config import ConfigError, Experiment


def _exp(a: argparse.Namespace) -> Experiment:
    return Experiment.from_file(a.config, root=a.root)


def cmd_plan(a: argparse.Namespace) -> int:
    exp = _exp(a)
    for rs in exp.plan(a.only.split(",") if a.only else None):
        print(f"{rs.condition:>20s} seed_{rs.seed_index:03d} seed={rs.seed:<11d} hash={rs.config_hash} {rs.run_dir}")
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    from .runner import run_experiment
    exp = _exp(a)
    res = run_experiment(exp, a.only.split(",") if a.only else None, a.workers, fail_fast=a.fail_fast)
    bad = [r for r in res if r["status"] in ("failed", "invalid")]
    return 1 if bad else 0


def cmd_metrics(a: argparse.Namespace) -> int:
    from .runner import compute_metrics
    exp = _exp(a)
    out = compute_metrics(exp, a.only.split(",") if a.only else None, a.workers, force=a.force,
                          allow_invalid=a.allow_invalid)
    return 1 if any(o.get("n_error") for o in out) else 0


def cmd_report(a: argparse.Namespace) -> int:
    from .report import write_report
    exp = _exp(a)
    p = write_report(exp, plots=not a.no_plots)
    print(p)
    return 0


def cmd_all(a: argparse.Namespace) -> int:
    rc = cmd_run(a)
    a.force = False
    a.allow_invalid = False
    rc |= cmd_metrics(a)
    a.no_plots = getattr(a, "no_plots", False)
    cmd_report(a)
    return rc


def cmd_validate(a: argparse.Namespace) -> int:
    from .validate import validate_run
    rep = validate_run(a.run_dir)
    print(rep.summary())
    for e in rep.errors:
        print("ERRORE:", e)
    for w in rep.warnings:
        print("avviso:", w)
    return 0 if rep.ok else 1


def cmd_schema(a: argparse.Namespace) -> int:
    from .schema import describe_schema_markdown
    md = describe_schema_markdown()
    if a.out:
        Path(a.out).write_text(md)
    else:
        print(md)
    return 0


def cmd_calibrate(a: argparse.Namespace) -> int:
    from .calibrate import calibrate, to_markdown
    fams = a.families.split(",") if a.families else None
    tab = calibrate(a.seeds, fams, workers=a.workers)
    md = to_markdown(tab, a.seeds)
    if a.out:
        Path(a.out).write_text(md)
    print(md)
    return 0


def cmd_power(a: argparse.Namespace) -> int:
    n = stats.n_seeds_for_power(a.effect, a.power, a.alpha)
    print(json.dumps({"effect_d": a.effect, "power": a.power, "alpha": a.alpha, "seeds_per_condition": n,
                      "note": "t-test a due campioni, approssimazione normale; con confronto appaiato servono meno seed"}))
    return 0


def cmd_budget(a: argparse.Namespace) -> int:
    from dataclasses import asdict
    from .budget import BudgetParams, program_hours, run_hours
    p = BudgetParams(n_agents=a.agents, days=a.days, ticks_per_call=a.ticks_per_call, calls_per_s=a.calls_per_s,
                     lineages=a.lineages, sleep_every_days=a.sleep_every, sleep_overhead_s=a.sleep_overhead_s,
                     epochs=a.epochs, train_tokens_per_s=a.train_tokens_per_s)
    arms = {k: k != "frozen_weights" for k in a.arms.split(",")}
    print(json.dumps({"params": asdict(p), "per_run_with_sleep": run_hours(p),
                      "program_hours_by_arm": program_hours(p, arms, a.seeds)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="emergence", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_cfg(name: str, fn, **kw):
        p = sub.add_parser(name, **kw)
        p.add_argument("config")
        p.add_argument("--root", default=None, help="cartella radice dei run (default: runs/)")
        p.add_argument("--only", default=None, help="condizioni separate da virgola")
        p.add_argument("--workers", type=int, default=None)
        p.set_defaults(fn=fn)
        return p

    with_cfg("plan", cmd_plan)
    r = with_cfg("run", cmd_run)
    r.add_argument("--fail-fast", action="store_true")
    m = with_cfg("metrics", cmd_metrics)
    m.add_argument("--force", action="store_true")
    m.add_argument("--allow-invalid", action="store_true")
    rp = with_cfg("report", cmd_report)
    rp.add_argument("--no-plots", action="store_true")
    al = with_cfg("all", cmd_all)
    al.add_argument("--fail-fast", action="store_true")
    al.add_argument("--no-plots", action="store_true")
    v = sub.add_parser("validate")
    v.add_argument("run_dir")
    v.set_defaults(fn=cmd_validate)
    s = sub.add_parser("schema")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_schema)
    c = sub.add_parser("calibrate")
    c.add_argument("--seeds", type=int, default=20)
    c.add_argument("--families", default=None)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--out")
    c.set_defaults(fn=cmd_calibrate)
    pw = sub.add_parser("power")
    pw.add_argument("--effect", type=float, required=True)
    pw.add_argument("--power", type=float, default=0.8)
    pw.add_argument("--alpha", type=float, default=0.05)
    pw.set_defaults(fn=cmd_power)
    b = sub.add_parser("budget")
    b.add_argument("--agents", type=int, default=24)
    b.add_argument("--days", type=int, default=2400)
    b.add_argument("--ticks-per-call", type=float, default=16.0)
    b.add_argument("--calls-per-s", type=float, default=100.0)
    b.add_argument("--lineages", type=int, default=4)
    b.add_argument("--sleep-every", type=float, default=10.0)
    b.add_argument("--sleep-overhead-s", type=float, default=5.0)
    b.add_argument("--epochs", type=float, default=2.0)
    b.add_argument("--train-tokens-per-s", type=float, default=5000.0)
    b.add_argument("--arms", default="core,frozen_weights,silent,scrambled,random_speaker,abundance")
    b.add_argument("--seeds", type=int, default=10)
    b.set_defaults(fn=cmd_budget)
    a = ap.parse_args(argv)
    try:
        return int(a.fn(a))
    except ConfigError as e:
        print(f"configurazione non valida: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
