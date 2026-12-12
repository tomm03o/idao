"""Report markdown di un esperimento: stato dei run, viabilita'/etica, verdetti, gate, metriche per condizione,
contrasti con il riferimento. Tutto il testo e' derivato dai dati: nessun giudizio scritto a mano.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import (
    ResultTable, all_contrasts, evaluate_claim, evaluate_gates, per_condition_summary, phase_passed,
)
from .config import Experiment

MIN_SEEDS_CONFIRM = 20


def _f(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{nd}g}"


def build_analysis(exp: Experiment, seed: int = 0) -> dict[str, Any]:
    """Calcola tutto cio' che il report mostra e lo ritorna in forma serializzabile."""
    rng = np.random.default_rng(seed)
    table = ResultTable.load(exp)
    ref = exp.control
    contrasts = all_contrasts(table, ref, rng=rng)
    claims = [evaluate_claim(table, c, rng).to_dict() for c in exp.cfg.get("claims") or []]
    gates = evaluate_gates(table, exp.cfg.get("exit_criteria") or [], ref, rng)
    summaries: dict[str, dict[str, Any]] = {}
    for c in table.conditions:
        for m in table.metrics():
            s = per_condition_summary(table, c, m, rng)
            if s:
                summaries.setdefault(m, {})[c] = s
    return {"table": table, "reference": ref, "contrasts": contrasts, "claims": claims,
            "gates": gates, "summaries": summaries}


def render_markdown(exp: Experiment, a: dict[str, Any], top_n: int = 25) -> str:
    t: ResultTable = a["table"]
    L: list[str] = []
    L.append(f"# Esperimento `{exp.name}`")
    if exp.cfg.get("description"):
        L += ["", str(exp.cfg["description"]).strip()]
    L += ["", f"Fase {exp.cfg.get('phase', '?')} · {len(exp.conditions)} condizioni · {t.n_seeds} seed per condizione "
              f"(base {exp.cfg['seeds']['base']}) · riferimento: `{a['reference']}`", ""]
    if t.n_seeds < MIN_SEEDS_CONFIRM:
        L += [f"> **Pilota.** Con {t.n_seeds} seed per condizione nessuna affermazione e' confermabile "
              f"(servono >= {MIN_SEEDS_CONFIRM}; con 5 seed la potenza di molti test e' ~50%). "
              "I numeri indicano dove guardare, non cosa e' vero.", ""]

    # --- stato dei run
    L += ["## Stato dei run", "", "| condizione | complete | stopped | failed/invalid | mancanti | con metriche |", "| --- | --- | --- | --- | --- | --- |"]
    for c in t.conditions:
        rs = [r for r in t.runs if r.condition == c]
        cnt = Counter(r.status for r in rs)
        L.append(f"| `{c}` | {cnt['complete']} | {cnt['stopped']} | {cnt['failed'] + cnt['invalid']} | "
                 f"{cnt['missing']} | {sum(r.has_metrics for r in rs)} |")
    stops = [r for r in t.runs if r.stop]
    viol = [r for r in t.runs if r.stop_violation]
    if stops:
        L += ["", "**Run arrestati dai criteri etici/di viabilita':**", ""]
        for r in stops:
            L.append(f"- `{r.condition}` seed {r.seed_index}: {r.stop.get('reason')} — {r.stop.get('detail')}")
    if viol:
        L += ["", "**VIOLAZIONI: il run ha proseguito oltre un criterio di arresto** (simulatore esterno senza monitor):", ""]
        for r in viol:
            L.append(f"- `{r.condition}` seed {r.seed_index}: {r.stop_violation.get('reason')} — {r.stop_violation.get('detail')}")
    bad = [r for r in t.runs if r.n_validation_errors]
    if bad:
        L += ["", f"**{len(bad)} run con errori di validazione del log** (le loro metriche non vanno usate): " +
              ", ".join(f"`{r.condition}/{r.seed_index}`" for r in bad[:10])]

    # --- gate
    if a["gates"]:
        ok = phase_passed(a["gates"])
        L += ["", f"## Criteri di uscita della fase: {'SUPERATI' if ok else 'NON superati'}", "",
              "| criterio | esito | dettaglio |", "| --- | --- | --- |"]
        for g in a["gates"]:
            L.append(f"| {g.name}{'' if g.required else ' (facoltativo)'} | {'ok' if g.passed else 'NO'} | {g.detail} |")

    # --- verdetti
    if a["claims"]:
        L += ["", "## Affermazioni", "", "| affermazione | metrica | verdetto | n seed | supporto vs null | ragioni |", "| --- | --- | --- | --- | --- | --- |"]
        for v in a["claims"]:
            sup = "—" if v["null_support"] is None else f"{v['null_support']:.0%}"
            L.append(f"| {v['name']} | `{v['metric']}` | **{v['verdict']}** | {v['n_seeds']} | {sup} | {'; '.join(v['reasons'])} |")
        L += ["", "Ablazioni:"]
        for v in a["claims"]:
            for ab in v["ablations"]:
                if ab.get("status") == "no_data":
                    L.append(f"- {v['name']} / `{ab['condition']}`: nessun dato")
                else:
                    L.append(f"- {v['name']} / `{ab['condition']}`: effetto rimosso={ab.get('removes_effect')}, "
                             f"diff={_f(ab['diff'])} IC95=[{_f(ab['ci'][0])},{_f(ab['ci'][1])}] g={_f(ab['hedges_g'], 2)} "
                             f"p_holm={_f(ab.get('p_holm'))}")

    # --- contrasti
    cons = [c for c in a["contrasts"] if np.isfinite(c.hedges_g) or np.isfinite(c.cliffs_delta)]
    cons.sort(key=lambda c: (np.nan_to_num(c.p_holm, nan=1.0), -abs(np.nan_to_num(c.hedges_g, nan=0.0))))
    if cons:
        L += ["", f"## Contrasti con `{a['reference']}` (i {min(top_n, len(cons))} piu' netti, p Holm sull'insieme)", "",
              "| metrica | condizione | media | rif. | diff [IC95] | g di Hedges | delta di Cliff | p | p Holm | q BH | test |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for c in cons[:top_n]:
            L.append(f"| `{c.metric}` | `{c.condition}` | {_f(c.mean_a)} | {_f(c.mean_b)} | {_f(c.diff)} [{_f(c.ci_lo)}, {_f(c.ci_hi)}] "
                     f"| {_f(c.hedges_g, 2)} | {_f(c.cliffs_delta, 2)} | {_f(c.p)} | {_f(c.p_holm)} | {_f(c.q_bh)} | {c.test} |")
        n_sig = sum(1 for c in a["contrasts"] if np.isfinite(c.p_holm) and c.p_holm < 0.05)
        L += ["", f"{n_sig} contrasti su {len(a['contrasts'])} hanno p Holm < 0.05."]

    # --- metriche per condizione
    L += ["", "## Metriche per condizione (media sui seed, IC95 bootstrap, % di seed con p<0.05 contro il null)", ""]
    conds = t.conditions
    L.append("| metrica | " + " | ".join(f"`{c}`" for c in conds) + " |")
    L.append("| --- | " + " | ".join("---" for _ in conds) + " |")
    for m in sorted(a["summaries"]):
        row = []
        for c in conds:
            s = a["summaries"][m].get(c)
            if not s:
                row.append("—")
                continue
            ci = f" [{_f(s['ci_lo'])}, {_f(s['ci_hi'])}]" if np.isfinite(s["ci_lo"]) else ""
            sup = "" if s["null_support"] is None else f" · null {s['null_support']:.0%}"
            row.append(f"{_f(s['mean'])}{ci} (n={s['n']}){sup}")
        L.append(f"| `{m}` | " + " | ".join(row) + " |")

    # --- metriche non utilizzabili
    unusable = []
    for m in t.metrics():
        for c in conds:
            st = t.status.get(c, {}).get(m, {})
            bad_ = {k: v for k, v in st.items() if k != "ok"}
            if bad_:
                unusable.append((m, c, bad_))
    if unusable:
        L += ["", "## Metriche non calcolabili (skipped/degenerate/error)", ""]
        for m, c, b in unusable[:60]:
            L.append(f"- `{m}` in `{c}`: {b}" + (f" — {t.notes.get(m, '')}" if t.notes.get(m) else ""))
        if len(unusable) > 60:
            L.append(f"- ... altre {len(unusable) - 60}")
    return "\n".join(L) + "\n"


def write_report(exp: Experiment, out: Path | None = None, seed: int = 0, plots: bool = True) -> Path:
    a = build_analysis(exp, seed)
    out = out or (exp.root / "report.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(exp, a))
    (out.parent / "analysis.json").write_text(json.dumps({
        "reference": a["reference"],
        "claims": a["claims"],
        "gates": [g.to_dict() for g in a["gates"]],
        "contrasts": [c.to_dict() for c in a["contrasts"]],
        "summaries": a["summaries"],
    }, indent=2, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else float(o)
        if isinstance(o, (np.floating, np.integer)) else str(o)))
    if plots:
        try:
            from .plots import plot_series
            plot_series(exp, a["table"], out.parent / "plots")
        except ImportError:
            pass
    return out
