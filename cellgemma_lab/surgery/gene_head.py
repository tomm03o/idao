"""Surgery on Stage 2: replace the gene-agnostic ExpressionDecoder with a gene-aware, cell-aware head
that reads CellGemma's DENSE beliefs instead of one sampled list.

Per (perturbation p, gene g) the head sees
  readout   lp_up[g], lp_down[g], their difference, P('+' first)       <- CellGemma's calibrated beliefs
  cell      ctrl[g], mean_delta[g], baseline[g]                         <- quantitative cell state (lost in the
                                                                           rank-only prompt)
  gene      PCA-32 of CellGemma's own gene-token embedding             <- function / abundance / responsiveness
                                                                           (shown by forensics to be encoded there)
  graph     1[g == p], 1[g ~ p in the KG], #shared KG neighbours        <- knowledge-graph prior on propagation
  context   PCA-16 of the residual stream at the last prompt position   <- what the model "thinks" about (cell, p)
and predicts the residual r[p,g] = true_delta - mean_shift_delta. Prediction = mean shift + r_hat.

Evaluation is K-fold over PERTURBATIONS (a test perturbation is never seen by the head). Reported per fold:
Pearson-delta over all genes (model-card metric), residual Pearson, Pearson-delta on the top-50 true DEGs,
for: mean-shift baseline, zero-shot dense read-out (one scalar scale fit on train), and the head with
feature-group ablations (to quantify how much information each source adds).

Usage: python surgery/gene_head.py [--layer 41] [--epochs 6]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import kg  # noqa: E402
from cg import replogle as RP  # noqa: E402
from cg.paths import MODEL_DIR, RESULTS  # noqa: E402
from cg.readout import gene_id_range  # noqa: E402
from cg.st_mmap import MappedCheckpoint  # noqa: E402
from cg.vocab import gene_tokens  # noqa: E402

RD = RESULTS / "readouts_k562"
torch.set_num_threads(4)


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def load_cache():
    d = RP.load()
    from surgery.collect_readouts import k562_inputs

    ctrl, baseline, md = k562_inputs(d)
    lo, _ = gene_id_range()
    gt = gene_tokens()
    gidx = np.array([gt[g] - lo for g in d.genes])
    files = sorted(f for f in RD.glob("*.npz") if f.stem in set(d.perts))
    perts, R = [], []
    for f in files:
        z = np.load(f)
        perts.append(f.stem)
        R.append({k: z[k] for k in ("lp_up", "lp_down", "p_first_up", "h_prompt")})
    return d, ctrl, baseline, md, gidx, perts, R


def gene_embedding_pca(gidx: np.ndarray, k: int = 32) -> np.ndarray:
    ck = MappedCheckpoint(MODEL_DIR)
    lo, hi = gene_id_range()
    E = ck.get("model.embed_tokens.weight")[lo:hi].float().numpy()[gidx]
    E = E - E.mean(0)
    U, S, _ = np.linalg.svd(E, full_matrices=False)
    Z = U[:, :k] * S[:k]
    return (Z / Z.std(0)).astype(np.float32)


def build_features(d, ctrl, baseline, md, gidx, perts, R, Egene, layer: int, ctx_basis=None):
    adj = kg.adjacency()
    G = len(d.genes)
    ms = baseline - ctrl
    rows_X, rows_y, rows_ms, rows_true, ctx = [], [], [], [], []
    gene_set = [adj.get(g, set()) for g in d.genes]
    for p, r in zip(perts, R):
        pi = d.perts.index(p)
        true = d.X[pi] - d.ctrl
        up = r["lp_up"].astype(np.float32)[gidx]
        dn = r["lp_down"].astype(np.float32)[gidx]
        pu = float(r["p_first_up"])
        nb = adj.get(p, set())
        is_t = np.array([g == p for g in d.genes], np.float32)
        is_nb = np.array([g in nb for g in d.genes], np.float32)
        shared = np.array([len(nb & s) for s in gene_set], np.float32)
        F = np.stack([up, dn, up - dn, np.full(G, pu, np.float32), np.full(G, np.log(pu / (1 - pu + 1e-9) + 1e-9), np.float32),
                      ctrl, md, baseline, is_t, is_nb, np.log1p(shared)], 1)
        rows_X.append(F)
        rows_y.append(true - ms)
        rows_ms.append(ms)
        rows_true.append(true)
        ctx.append(r["h_prompt"][layer].astype(np.float32))
    return (np.stack(rows_X), np.stack(rows_y).astype(np.float32), np.stack(rows_ms), np.stack(rows_true),
            np.stack(ctx))


SCALAR_GROUPS = {"readout": [0, 1, 2, 3, 4], "cell": [5, 6, 7, 11], "graph": [8, 9, 10]}


class Head(nn.Module):
    def __init__(self, n_scalar: int, n_gene: int, n_ctx: int, hidden: int = 128):
        super().__init__()
        self.n_ctx = n_ctx
        self.inp = nn.Linear(n_scalar + n_gene + n_ctx, hidden)
        self.body = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        # bilinear gene x context interaction: low-rank "which genes respond in this condition"
        if n_ctx:
            self.bg = nn.Linear(n_gene, 16, bias=False)
            self.bc = nn.Linear(n_ctx, 16, bias=False)

    def forward(self, s, e, c):
        x = torch.cat([s, e, c] if self.n_ctx else [s, e], -1)
        out = self.body(self.inp(x)).squeeze(-1)
        if self.n_ctx:
            out = out + (self.bg(e) * self.bc(c)).sum(-1)
        return out


def train_head(Xs, Eg, C, Y, tr, groups, use_gene, use_ctx, epochs, seed=0):
    torch.manual_seed(seed)
    cols = sorted(sum((SCALAR_GROUPS[g] for g in groups), []))
    S = torch.from_numpy(Xs[..., cols])
    mu = S[tr].reshape(-1, len(cols)).mean(0)
    sd = S[tr].reshape(-1, len(cols)).std(0) + 1e-6
    S = (S - mu) / sd
    E = torch.from_numpy(Eg if use_gene else np.zeros((Eg.shape[0], 0), np.float32))
    Cn = torch.from_numpy(C if use_ctx else np.zeros((C.shape[0], 0), np.float32))
    Yt = torch.from_numpy(Y)
    model = Head(len(cols), E.shape[1], Cn.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    G = Y.shape[1]
    steps_per_epoch = max(1, len(tr) * G // 8192)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps_per_epoch)
    tr_t = torch.tensor(tr)
    for _ in range(epochs):
        for _ in range(steps_per_epoch):
            pi = tr_t[torch.randint(len(tr_t), (8192,))]
            gi = torch.randint(G, (8192,))
            pred = model(S[pi, gi], E[gi], Cn[pi])
            loss = ((pred - Yt[pi, gi]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()

    def predict(idx):
        with torch.no_grad():
            out = []
            for p in idx:
                out.append(model(S[p], E, Cn[p].expand(G, -1)).numpy())
            return np.stack(out)
    return predict


def metrics(pred_delta, true_delta, ms):
    out = {"pearson_delta": [], "pearson_resid": [], "pearson_delta_top50": [], "dir_acc_top50": []}
    for pdlt, t, m in zip(pred_delta, true_delta, ms):
        out["pearson_delta"].append(pearson(pdlt, t))
        out["pearson_resid"].append(pearson(pdlt - m, t - m))
        top = np.argsort(-np.abs(t))[:50]
        out["pearson_delta_top50"].append(pearson(pdlt[top], t[top]))
        out["dir_acc_top50"].append(float((np.sign(pdlt[top]) == np.sign(t[top])).mean()))
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=41)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    d, ctrl, baseline, md, gidx, perts, R = load_cache()
    print(f"{len(perts)} perturbations with cached read-outs, {len(d.genes)} genes")
    Eg = gene_embedding_pca(gidx)
    Xs, Y, MS, TRUE, Craw = build_features(d, ctrl, baseline, md, gidx, perts, R, Eg, args.layer)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(perts))
    configs = {
        "head_full": (["readout", "cell", "graph"], True, True),
        "head_no_readout": (["cell", "graph"], True, True),
        "head_no_graph": (["readout", "cell"], True, True),
        "head_no_gene_emb": (["readout", "cell", "graph"], False, True),
        "head_no_ctx": (["readout", "cell", "graph"], True, False),
        "head_readout_only": (["readout", "cell"], False, False),
        "head_no_lm_at_all": (["cell", "graph"], False, False),  # classical baseline: cell stats + KG prior only
    }
    res = {k: [] for k in ["mean_shift_model_md", "mean_shift_empirical", "zero_shot_readout"] + list(configs)}
    Xs_base = Xs
    for f in range(args.folds):
        te = order[f::args.folds]
        tr = np.array([i for i in order if i not in set(te)])
        # The paper's mean-shift baseline = average response over TRAINING perturbations. CellGemma's shipped
        # mean_delta_global is on a different normalisation scale (std 2x, r=0.94 with the data), so the honest
        # baseline and the residual target are both computed empirically from the training fold.
        ms_emp = TRUE[tr].mean(0).astype(np.float32)
        Y = (TRUE - ms_emp).astype(np.float32)
        MSf = np.broadcast_to(ms_emp, TRUE.shape)
        Xs = np.concatenate([Xs_base, np.broadcast_to(ms_emp, TRUE.shape)[..., None]], -1).astype(np.float32)
        # context PCA fit on train only
        Cm = Craw[tr].mean(0)
        _, _, Vt = np.linalg.svd(Craw[tr] - Cm, full_matrices=False)
        C = ((Craw - Cm) @ Vt[:16].T).astype(np.float32)
        C /= C[tr].std(0) + 1e-6
        res["mean_shift_model_md"].append(metrics(MS[te], TRUE[te], MSf[te]))
        res["mean_shift_empirical"].append(metrics(MSf[te], TRUE[te], MSf[te]))
        # zero-shot: residual = alpha * (lp_up - lp_down) centred per perturbation, alpha by least squares on train
        z = Xs[..., 2] - Xs[..., 2].mean(1, keepdims=True)
        alpha = float((z[tr] * Y[tr]).sum() / (z[tr] ** 2).sum())
        res["zero_shot_readout"].append(metrics(MSf[te] + alpha * z[te], TRUE[te], MSf[te]))
        for name, (groups, ug, uc) in configs.items():
            pred = train_head(Xs, Eg, C, Y, tr, groups, ug, uc, args.epochs, seed=f)
            res[name].append(metrics(MSf[te] + pred(te), TRUE[te], MSf[te]))
        print(f"fold {f}: " + " | ".join(f"{k} {v[-1]['pearson_delta']:.3f}/{v[-1]['pearson_resid']:.3f}" for k, v in res.items()), flush=True)
    summary = {k: {m: [float(np.mean([x[m] for x in v])), float(np.std([x[m] for x in v]))] for m in v[0]} for k, v in res.items()}
    summary["_n_perturbations"] = len(perts)
    summary["_layer"] = args.layer
    (RESULTS / f"gene_head_L{args.layer}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
