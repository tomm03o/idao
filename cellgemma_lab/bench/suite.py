"""CellGemma benchmark suite.

A *system* is anything that, for a perturbation p, returns log-scores over the gene-token vocabulary for
'first up gene' and 'first down gene' (exactly what the dense read-out produces). The baseline system reads
the cached read-outs; RL-adapted systems (rl/) apply their adapter to the cached hidden states. Every
benchmark consumes a system through the same interface, so variants are compared on identical data.

Benchmarks (all on Replogle 2022 K562 essential CRISPRi pseudobulk; the specific residual of p is
true_delta(p) minus the mean response over the OTHER evaluated perturbations, i.e. leave-one-out mean shift):
  B1 specific_response     Spearman(score, specific residual) on all genes and on the top-200 true DEGs
  B2 direction_top50       share of the system's top-50 up / top-50 down genes whose specific residual has
                           the predicted sign (chance = base rate, reported alongside)
  B3 effect_enrichment     mean specific residual of top-50 up minus that of top-50 down, in units of the
                           perturbation's mean |residual| (how strong the picked genes really move)
  B4 self_knockdown        percentile rank of the knocked-down gene in the 'down' scores (CRISPRi target
                           must go down: a sanity benchmark for whether the perturbation was understood)
  B5 calibration           Spearman(confidence = max(up, down) score, |specific residual|)
  B6 perturbation_rsa      do perturbations the system treats alike also act alike? Spearman between pairwise
                           similarities of score vectors and of measured specific residuals
  B7 kg_reliance           share of the system's top-100 genes that are KG neighbours of the target, vs the
                           same share among the true top-100 DEGs (over/under-use of the given graph)
  B8 decoder_sign          model-free: share of the official ExpressionDecoders' input grid where a '+' gene
                           gets a positive delta and a '-' gene a negative one (13 decoders)
  B9 embedding_knowledge   from forensics: KG kNN enrichment and mean R² of generic-response probes
  B10 context_interaction  K562 vs RPE1 perturbation x context interaction (if RPE1 read-outs exist)
  B11 pipeline_generation  released sample+decode pipeline scores (if eval_generation.jsonl exists)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import kg  # noqa: E402
from cg import replogle as RP  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from cg.readout import gene_id_range  # noqa: E402
from cg.vocab import gene_tokens  # noqa: E402


class System(Protocol):
    name: str

    def scores(self, pert: str) -> tuple[np.ndarray, np.ndarray]:
        """(up, down) log-scores over the full gene-token vocabulary (len = #gene tokens)."""


class CachedReadoutSystem:
    def __init__(self, dataset: str = "k562", name: str = "cellgemma_dense_readout"):
        self.name = name
        self.dir = RESULTS / f"readouts_{dataset}"

    def perts(self) -> list[str]:
        """Cached read-outs of MEASURED perturbations (the cache also holds never-measured genes)."""
        from cg import replogle as RP

        measured = set(RP.load("k562").perts)
        return sorted(f.stem for f in self.dir.glob("*.npz") if f.stem in measured)

    def scores(self, pert):
        z = np.load(self.dir / f"{pert}.npz")
        return z["lp_up"].astype(np.float32), z["lp_down"].astype(np.float32)


@dataclass
class BenchData:
    dataset: str = "k562"
    perts: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.d = RP.load(self.dataset)
        lo, _ = gene_id_range()
        gt = gene_tokens()
        self.gidx = np.array([gt[g] - lo for g in self.d.genes])
        if not self.perts:
            self.perts = CachedReadoutSystem(self.dataset).perts()
        rows = [self.d.perts.index(p) for p in self.perts]
        self.true = (self.d.X[rows] - self.d.ctrl).astype(np.float32)
        n = len(rows)
        tot = self.true.sum(0)
        self.spec = self.true - (tot - self.true) / max(n - 1, 1)  # leave-one-out mean shift
        self.g2i = {g: i for i, g in enumerate(self.d.genes)}


def _gene_scores(sys_: System, data: BenchData):
    U, D = [], []
    for p in data.perts:
        u, d = sys_.scores(p)
        U.append(u[data.gidx])
        D.append(d[data.gidx])
    return np.stack(U), np.stack(D)


def b_specific_response(U, D, data):
    z = U - D
    a, t = [], []
    for k in range(len(data.perts)):
        s = data.spec[k]
        a.append(spearmanr(z[k], s).statistic)
        top = np.argsort(-np.abs(s))[:200]
        t.append(spearmanr(z[k, top], s[top]).statistic)
    return {"spearman_all": float(np.nanmean(a)), "spearman_top200": float(np.nanmean(t))}


def b_direction(U, D, data):
    up_ok, dn_ok, base = [], [], []
    for k in range(len(data.perts)):
        s = data.spec[k]
        up_ok.append((s[np.argsort(-U[k])[:50]] > 0).mean())
        dn_ok.append((s[np.argsort(-D[k])[:50]] < 0).mean())
        base.append((s > 0).mean())
    return {"up_correct": float(np.mean(up_ok)), "down_correct": float(np.mean(dn_ok)),
            "base_rate_up": float(np.mean(base)), "balanced": float((np.mean(up_ok) + np.mean(dn_ok)) / 2)}


def b_effect(U, D, data):
    e = []
    for k in range(len(data.perts)):
        s = data.spec[k]
        e.append((s[np.argsort(-U[k])[:50]].mean() - s[np.argsort(-D[k])[:50]].mean()) / (np.abs(s).mean() + 1e-9))
    return {"effect_ratio": float(np.mean(e))}


def b_self_knockdown(U, D, data):
    pct, tested = [], 0
    for k, p in enumerate(data.perts):
        if p not in data.g2i:
            continue
        tested += 1
        j = data.g2i[p]
        pct.append(float((D[k] > D[k, j]).mean()))  # 0 = ranked first
    pct = np.array(pct)
    return {"n_tested": tested, "median_rank_pct": float(np.median(pct)) if tested else None,
            "frac_top1pct": float((pct < 0.01).mean()) if tested else None}


def b_calibration(U, D, data):
    c = np.maximum(U, D)
    r = [spearmanr(c[k], np.abs(data.spec[k])).statistic for k in range(len(data.perts))]
    return {"spearman_conf_vs_absresid": float(np.nanmean(r))}


def b_rsa(U, D, data):
    z = U - D
    z = z - z.mean(0)
    S_m = np.corrcoef(z)
    S_t = np.corrcoef(data.spec)
    iu = np.triu_indices(len(data.perts), 1)
    return {"rsa_spearman": float(spearmanr(S_m[iu], S_t[iu]).statistic)}


def b_kg_reliance(U, D, data):
    adj = kg.adjacency()
    m_share, t_share = [], []
    for k, p in enumerate(data.perts):
        nb = adj.get(p, set())
        if not nb:
            continue
        top_m = np.argsort(-np.maximum(U[k], D[k]))[:100]
        top_t = np.argsort(-np.abs(data.spec[k]))[:100]
        m_share.append(np.mean([data.d.genes[i] in nb for i in top_m]))
        t_share.append(np.mean([data.d.genes[i] in nb for i in top_t]))
    return {"model_top100_kg_share": float(np.mean(m_share)), "true_top100_kg_share": float(np.mean(t_share)),
            "reliance_ratio": float(np.mean(m_share) / (np.mean(t_share) + 1e-9))}


def b_decoder_sign():
    import torch

    from cg.decoder import load_decoder
    from cg.paths import MODEL_DIR

    out = {}
    for d in sorted((MODEL_DIR / "decoders").iterdir()):
        dec = load_decoder(d.name)
        ok, tot = 0, 0
        feats, ctrl, want = [], [], []
        for n in (10, 25, 50, 100, 200, 400):
            for b in (0.1, 0.5, 1.0, 2.0, 4.0):
                for is_up in (1.0, 0.0):
                    for r in range(0, n, max(1, n // 10)):
                        feats.append([is_up, float(r), float(n), float(n)] + [0.0] * 7 + [1.0])
                        ctrl.append(b)
                        want.append(1 if is_up else -1)
        with torch.no_grad():
            y = dec(torch.tensor(feats), torch.tensor(ctrl)).numpy().ravel()
        ok = (np.sign(y) == np.array(want)).mean()
        out[d.name] = float(ok)
    return {"per_decoder": out, "mean": float(np.mean(list(out.values()))), "worst": min(out, key=out.get)}


def b_embedding():
    f = RESULTS / "embedding_geometry.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    gen = [v["main_embedding"]["r2"] for k, v in r["probes"].items() if k.startswith("mean_delta_")]
    return {"kg_knn_enrichment": r["kg_main_embedding"]["knn_enrichment"], "kg_auroc": r["kg_main_embedding"]["auroc_vs_random"],
            "generic_response_probe_r2_mean": float(np.mean(gen))}


def b_context():
    f = RESULTS / "context_dependence.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return {k: v for k, v in r.items() if k != "per_perturbation"}


def b_pipeline():
    f = RESULTS / "eval_generation.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    keys = ["pearson_delta", "pearson_resid", "pearson_delta_top50", "list_only_spearman_resid", "meanshift_pearson_delta"]
    return {"n": len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in keys}}


SYSTEM_BENCHMARKS: dict[str, Callable] = {
    "B1_specific_response": b_specific_response, "B2_direction_top50": b_direction, "B3_effect_enrichment": b_effect,
    "B4_self_knockdown": b_self_knockdown, "B5_calibration": b_calibration, "B6_perturbation_rsa": b_rsa,
    "B7_kg_reliance": b_kg_reliance,
}
STATIC_BENCHMARKS: dict[str, Callable] = {
    "B8_decoder_sign": b_decoder_sign, "B9_embedding_knowledge": b_embedding,
    "B10_context_interaction": b_context, "B11_pipeline_generation": b_pipeline,
}


def run_system(sys_: System, data: BenchData, only: list[str] | None = None) -> dict:
    U, D = _gene_scores(sys_, data)
    return {name: fn(U, D, data) for name, fn in SYSTEM_BENCHMARKS.items() if not only or name in only}


def run_static(only: list[str] | None = None) -> dict:
    return {name: fn() for name, fn in STATIC_BENCHMARKS.items() if not only or name in only}


class ShuffledSystem:
    """Negative control: another perturbation's scores (keeps every marginal statistic, breaks identity)."""

    def __init__(self, base: CachedReadoutSystem, perts: list[str], seed: int = 0):
        self.name = "control_shuffled_perturbation"
        self.base = base
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(perts))
        self.map = {p: perts[j] for p, j in zip(perts, perm)}

    def scores(self, pert):
        return self.base.scores(self.map[pert])


def main():
    data = BenchData("k562")
    base = CachedReadoutSystem("k562")
    systems = [base, ShuffledSystem(base, data.perts)]
    extra = RESULTS / "rl" / "adapter_latest.pt"
    if extra.exists():
        from rl.adapter_system import AdapterSystem

        systems.append(AdapterSystem(extra, data.perts))
    board = {"n_perturbations": len(data.perts), "systems": {}, "static": run_static()}
    for s in systems:
        board["systems"][s.name] = run_system(s, data)
        print(s.name, json.dumps(board["systems"][s.name]), flush=True)
    out = RESULTS / "bench"
    out.mkdir(exist_ok=True)
    (out / "leaderboard.json").write_text(json.dumps(board, indent=1))
    (out / "leaderboard.md").write_text(to_markdown(board))
    print(to_markdown(board))


def to_markdown(board: dict) -> str:
    lines = [f"# CellGemma benchmark leaderboard\n\nK562 CRISPRi, {board['n_perturbations']} perturbations.\n",
             "| benchmark | metric | " + " | ".join(board["systems"]) + " |",
             "|---|---|" + "---|" * len(board["systems"])]
    first = next(iter(board["systems"].values()))
    for b, metrics in first.items():
        for m in metrics:
            vals = []
            for s in board["systems"].values():
                v = s[b].get(m)
                vals.append(f"{v:.3f}" if isinstance(v, float) else str(v))
            lines.append(f"| {b} | {m} | " + " | ".join(vals) + " |")
    lines.append("\n## Static benchmarks\n")
    for b, v in board["static"].items():
        lines.append(f"- **{b}**: " + ("not available (inputs missing)" if v is None else json.dumps(
            {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "per_decoder"})))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
