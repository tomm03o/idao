"""Aggregazione tra seed, confronto tra condizioni, verdetti sulle affermazioni e gate di fase.

Principi (dalla ricerca 03, sez. 7):
  * l'unita' di replica e' il seed: ogni statistica qui e' calcolata su un valore per seed;
  * confronti appaiati per indice di seed quando i seed coincidono (stesso mondo, diversa ablazione);
  * correzione di Holm dentro ogni famiglia di contrasti e BH sull'insieme di tutte le metriche;
  * una affermazione e' 'confirmed' solo con: effetto contro il null nella maggior parte dei seed
    E assenza dell'effetto nelle ablazioni E numero di seed sufficiente. Altrimenti 'suggestive'
    o 'no_evidence'. 'confirmed' non sostituisce mai la replica con un altro osservatore.
"""
from __future__ import annotations

import json
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import stats
from .config import Experiment
from .runlog import MANIFEST

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq}


@dataclass
class RunInfo:
    condition: str
    seed_index: int
    seed: int
    status: str
    stop: dict[str, str] | None = None
    stop_violation: dict[str, str] | None = None
    n_validation_errors: int = 0
    has_metrics: bool = False


@dataclass
class ResultTable:
    """values[cond][metric] -> array (n_seeds,) con NaN dove manca; idem p e z."""

    experiment: str
    n_seeds: int
    conditions: list[str]
    values: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    p: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    z: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    excess: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    series: dict[str, dict[str, list[dict[int, float] | None]]] = field(default_factory=dict)
    status: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    runs: list[RunInfo] = field(default_factory=list)

    def metrics(self) -> list[str]:
        out: set[str] = set()
        for c in self.values.values():
            out.update(c)
        return sorted(out)

    def get(self, cond: str, metric: str) -> np.ndarray:
        return self.values.get(cond, {}).get(metric, np.full(self.n_seeds, np.nan))

    @classmethod
    def load(cls, exp: Experiment) -> "ResultTable":
        seeds = exp.seeds()
        n = len(seeds)
        t = cls(exp.name, n, exp.conditions)
        for rs in exp.plan():
            c, i = rs.condition, rs.seed_index
            for d in (t.values, t.p, t.z, t.excess, t.series, t.status):
                d.setdefault(c, {})
            mp = rs.run_dir / MANIFEST
            if not mp.exists():
                t.runs.append(RunInfo(c, i, rs.seed, "missing"))
                continue
            man = json.loads(mp.read_text())
            info = RunInfo(c, i, rs.seed, str(man.get("status")), man.get("stop"), man.get("stop_violation"),
                           int((man.get("validation") or {}).get("n_errors", 0)))
            met_path = rs.run_dir / "metrics.json"
            if met_path.exists():
                info.has_metrics = True
                data = json.loads(met_path.read_text())
                for name, d in data["metrics"].items():
                    for store in (t.values[c], t.p[c], t.z[c], t.excess[c]):
                        if name not in store:
                            store[name] = np.full(n, np.nan)
                    t.status[c].setdefault(name, {})
                    t.status[c][name][d["status"]] = t.status[c][name].get(d["status"], 0) + 1
                    if d.get("note") and name not in t.notes:
                        t.notes[name] = d["note"]
                    v = d.get("value")
                    if d["status"] == "ok" and v is not None:
                        t.values[c][name][i] = v
                        if d.get("p") is not None:
                            t.p[c][name][i] = d["p"]
                        if d.get("z") is not None:
                            t.z[c][name][i] = d["z"]
                        if d.get("null_mean") is not None:
                            t.excess[c][name][i] = v - d["null_mean"]
                        if d.get("series"):
                            lst = t.series[c].setdefault(name, [None] * n)
                            lst[i] = {int(g): x for g, x in d["series"].items() if x is not None}
            t.runs.append(info)
        return t


@dataclass
class Contrast:
    metric: str
    condition: str
    reference: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    diff: float
    ci_lo: float
    ci_hi: float
    hedges_g: float
    cliffs_delta: float
    p: float
    test: str
    paired: bool
    p_holm: float = float("nan")
    q_bh: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in self.__dict__.items()}


def contrast(
    table: ResultTable, metric: str, cond: str, ref: str, rng: np.random.Generator | None = None,
) -> Contrast | None:
    a, b = table.get(cond, metric), table.get(ref, metric)
    fa, fb = np.isfinite(a), np.isfinite(b)
    if fa.sum() < 2 or fb.sum() < 2:
        return None
    rng = rng or np.random.default_rng(0)
    both = fa & fb
    paired = bool(both.sum() >= 3 and both.sum() >= 0.8 * max(fa.sum(), fb.sum()))
    if paired:
        d = a[both] - b[both]
        lo, hi = stats.bootstrap_diff_ci(a[both], b[both], rng=rng, paired=True)
        p = stats.paired_p(a[both], b[both])
        test = "wilcoxon_paired"
        diff = float(d.mean())
    else:
        lo, hi = stats.bootstrap_diff_ci(a[fa], b[fb], rng=rng)
        p = stats.mannwhitney_p(a[fa], b[fb])
        test = "mann_whitney"
        diff = float(a[fa].mean() - b[fb].mean())
    return Contrast(
        metric, cond, ref, int(fa.sum()), int(fb.sum()), float(a[fa].mean()), float(b[fb].mean()), diff,
        lo, hi, stats.hedges_g(a[fa], b[fb]), stats.cliffs_delta(a[fa], b[fb]), p, test, paired,
    )


def all_contrasts(
    table: ResultTable, ref: str, metrics: list[str] | None = None, rng: np.random.Generator | None = None,
) -> list[Contrast]:
    rng = rng or np.random.default_rng(0)
    out: list[Contrast] = []
    for m in metrics or table.metrics():
        for c in table.conditions:
            if c == ref:
                continue
            ct = contrast(table, m, c, ref, rng)
            if ct is not None:
                out.append(ct)
    if out:
        holm = stats.holm([c.p for c in out])
        bh = stats.benjamini_hochberg([c.p for c in out])
        for c, h, q in zip(out, holm, bh):
            c.p_holm, c.q_bh = float(h), float(q)
    return out


def per_condition_summary(
    table: ResultTable, cond: str, metric: str, rng: np.random.Generator | None = None, alpha: float = 0.05,
) -> dict[str, Any] | None:
    v = table.get(cond, metric)
    f = np.isfinite(v)
    if f.sum() == 0:
        return None
    rng = rng or np.random.default_rng(0)
    lo, hi = stats.bootstrap_ci(v[f], rng=rng) if f.sum() >= 3 else (float("nan"), float("nan"))
    p = table.p.get(cond, {}).get(metric)
    sup = None
    if p is not None and np.isfinite(p).any():
        pf = np.isfinite(p)
        sup = float(np.mean(p[pf] < alpha))
    return {"n": int(f.sum()), "mean": float(v[f].mean()), "sd": float(v[f].std(ddof=1)) if f.sum() > 1 else float("nan"),
            "ci_lo": lo, "ci_hi": hi, "null_support": sup}


# ------------------------------------------------------------------ verdetti

CLAIM_KEYS = {"name", "metric", "condition", "direction", "ablations", "min_seeds", "alpha", "null_fraction",
              "require_null", "description"}


@dataclass
class Verdict:
    name: str
    metric: str
    verdict: str          # confirmed | suggestive | no_evidence | underpowered
    n_seeds: int
    null_support: float | None
    ablations: list[dict[str, Any]]
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def evaluate_claim(table: ResultTable, claim: Mapping[str, Any], rng: np.random.Generator | None = None) -> Verdict:
    bad = set(claim) - CLAIM_KEYS
    if bad:
        raise ValueError(f"claim {claim.get('name')}: chiavi sconosciute {sorted(bad)}")
    rng = rng or np.random.default_rng(0)
    metric, cond = claim["metric"], claim.get("condition") or table.conditions[0]
    direction = claim.get("direction", "greater")
    if direction not in ("greater", "lower"):
        raise ValueError("direction deve essere greater|lower")
    sgn = 1.0 if direction == "greater" else -1.0
    alpha = float(claim.get("alpha", 0.05))
    min_seeds = int(claim.get("min_seeds", 20))
    null_fraction = float(claim.get("null_fraction", 0.8))
    reasons: list[str] = []
    v = table.get(cond, metric)
    f = np.isfinite(v)
    n = int(f.sum())
    name = claim.get("name", metric)
    if n < 5:
        return Verdict(name, metric, "underpowered", n, None, [],
                       [f"solo {n} seed con valore per {metric} in {cond}: servono >= 5 per un pilota"])
    # 1) effetto contro il null, per seed, con il segno giusto
    p, z, ex = table.p[cond].get(metric), table.z[cond].get(metric), table.excess[cond].get(metric)
    support: float | None = None
    passes_null = False
    if p is not None and np.isfinite(p).any():
        sign_src = z if z is not None and np.isfinite(z).any() else ex
        ok = np.isfinite(p)
        if sign_src is not None:
            ok &= np.isfinite(sign_src)
            right = (np.sign(sign_src) == sgn) | (np.asarray(sign_src) == 0)
        else:
            right = np.ones_like(ok)
        support = float(np.mean((p[ok] < alpha) & right[ok])) if ok.any() else None
        if support is not None:
            passes_null = support >= null_fraction
            reasons.append(f"effetto contro il null in {support:.0%} dei seed (soglia {null_fraction:.0%})")
    else:
        reasons.append("la metrica non ha un null per seed: l'affermazione si regge solo sulle ablazioni")
        if claim.get("require_null", True):
            reasons.append("require_null=true: senza null non si puo' confermare")
    # 2) ablazioni
    abl_out: list[dict[str, Any]] = []
    pvals = []
    for a in claim.get("ablations") or []:
        ac = a if isinstance(a, str) else a["condition"]
        ct = contrast(table, metric, cond, ac, rng)
        if ct is None:
            abl_out.append({"condition": ac, "status": "no_data"})
            pvals.append(np.nan)
            continue
        pvals.append(ct.p)
        abl_out.append({"condition": ac, "diff": sgn * ct.diff, "ci": [min(sgn * ct.ci_lo, sgn * ct.ci_hi),
                                                                     max(sgn * ct.ci_lo, sgn * ct.ci_hi)],
                        "hedges_g": sgn * ct.hedges_g, "p": ct.p, "paired": ct.paired})
    holm = stats.holm(pvals) if pvals else []
    abl_pass = []
    for o, h in zip(abl_out, holm):
        if o.get("status") == "no_data":
            abl_pass.append(False)
            continue
        o["p_holm"] = float(h)
        ok = bool(o["diff"] > 0 and o["ci"][0] > 0 and h < alpha)
        o["removes_effect"] = ok
        abl_pass.append(ok)
    if abl_out:
        reasons.append(f"ablazioni che rimuovono l'effetto: {sum(abl_pass)}/{len(abl_out)}")
    require_null = bool(claim.get("require_null", True))
    has_null_test = support is not None
    null_ok = passes_null if has_null_test else (not require_null)
    has_abl = bool(abl_pass)
    if not has_abl:
        reasons.append("nessuna ablazione specificata: al massimo 'suggestive' (serve un controllo causale)")
    if null_ok and has_abl and all(abl_pass):
        if n >= min_seeds:
            verdict = "confirmed"
            reasons.append(f"n={n} >= {min_seeds}: serve comunque la replica con altro osservatore/blocco di seed")
        else:
            verdict = "suggestive"
            reasons.append(f"n={n} < min_seeds={min_seeds}: pilota, non confermabile")
    elif null_ok or any(abl_pass):
        verdict = "suggestive"
    else:
        verdict = "no_evidence"
    return Verdict(name, metric, verdict, n, support, abl_out, reasons)


# ------------------------------------------------------------------ gate di fase

GATE_KEYS = {"name", "metric", "condition", "op", "value", "fraction_of_seeds", "vs", "min_effect_g",
             "alpha", "required"}


@dataclass
class GateResult:
    name: str
    passed: bool
    required: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def evaluate_gates(table: ResultTable, criteria: list[Mapping[str, Any]], control: str,
                   rng: np.random.Generator | None = None) -> list[GateResult]:
    rng = rng or np.random.default_rng(0)
    out: list[GateResult] = []
    for c in criteria:
        bad = set(c) - GATE_KEYS
        if bad:
            raise ValueError(f"gate {c.get('name')}: chiavi sconosciute {sorted(bad)}")
        name, metric = c["name"], c["metric"]
        cond = c.get("condition", control)
        required = bool(c.get("required", True))
        v = table.get(cond, metric)
        f = np.isfinite(v)
        if f.sum() == 0:
            out.append(GateResult(name, False, required, f"nessun valore per {metric} in {cond}"))
            continue
        ok_all = True
        details = []
        if "op" in c:
            frac = float(c.get("fraction_of_seeds", 1.0))
            sat = float(np.mean(OPS[c["op"]](v[f], float(c["value"]))))
            ok = sat >= frac
            ok_all &= ok
            details.append(f"{metric} {c['op']} {c['value']} in {sat:.0%} dei seed (richiesto {frac:.0%}, n={int(f.sum())})")
        if "vs" in c:
            ct = contrast(table, metric, cond, c["vs"], rng)
            if ct is None:
                ok_all = False
                details.append(f"contrasto con {c['vs']} non calcolabile")
            else:
                alpha = float(c.get("alpha", 0.05))
                min_g = float(c.get("min_effect_g", 0.0))
                ok = bool(ct.diff > 0 and ct.ci_lo > 0 and ct.p < alpha and ct.hedges_g >= min_g)
                ok_all &= ok
                details.append(f"vs {c['vs']}: diff={ct.diff:.4g} IC95=[{ct.ci_lo:.3g},{ct.ci_hi:.3g}] g={ct.hedges_g:.2f} p={ct.p:.3g}")
        if "op" not in c and "vs" not in c:
            ok_all = False
            details.append("gate senza op ne' vs")
        out.append(GateResult(name, bool(ok_all), required, "; ".join(details)))
    return out


def phase_passed(gates: list[GateResult]) -> bool:
    return all(g.passed for g in gates if g.required)
