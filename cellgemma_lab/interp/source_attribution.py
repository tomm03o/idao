"""Which parts of the CELL STATE drive CellGemma's predicted response?  (gradient x input attribution)

Objective J for a prompt = mean logit (pre-softcap read-out at the '+' position) of the K genes the model
ranks highest as first up-regulated gene, minus the mean logit of K genes it ranks as most unlikely —
i.e. the strength of the predicted up-program. We back-propagate J to the input embeddings of every prompt
token (gradient checkpointing keeps memory < 3 GB on CPU) and attribute a_t = <dJ/de_t, e_t>.

Aggregated per prompt section (preamble / perturbation text / Source genes / Mean-Global genes) and per
Source gene, giving: how much the model relies on the cell's own expression ranking versus the
knowledge-graph description versus the mean-shift hint, and WHICH genes of the cell state matter.
Also an occlusion check on the top attributed Source genes (remove them from the ranking, re-read J).

Usage: python interp/source_attribution.py --perts MYC,HBS1L,MAGOH --k 50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import replogle as RP  # noqa: E402
from cg import runtime as R  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from cg.readout import gene_id_range  # noqa: E402
from cg.vocab import tokenizer  # noqa: E402
from surgery.collect_readouts import k562_inputs  # noqa: E402


def sections(ids: list[int]) -> dict[str, tuple[int, int]]:
    tok = tokenizer()
    text_pieces = tok.convert_ids_to_tokens(ids)
    joined = ""
    starts = []
    for p in text_pieces:
        starts.append(len(joined))
        joined += p.replace("▁", " ")

    def pos(s, last=True):
        # the preamble itself quotes 'Source:' and 'Mean Global prediction:', so section headers are the LAST hits
        c = joined.rfind(s) if last else joined.find(s)
        return next(i for i, st in enumerate(starts) if st >= c)

    a, b, c, d = pos("Gene knockdown", last=False), pos("Source:"), pos("Mean Global prediction:"), pos("Target:")
    return {"preamble": (0, a), "perturbation": (a, b), "source": (b, c), "mean_global": (c, d), "tail": (d, len(ids))}


def objective(model, embeds, pli, gene_w):
    out = model.model(inputs_embeds=embeds, per_layer_inputs=pli, logits_to_keep=1, use_cache=False)
    h = out.last_hidden_state[0, -1]
    lo, hi = gene_id_range()
    z = model.lm_head.weight[lo:hi].float() @ h.float()
    return (z * gene_w).sum()


def run(model, prompt: str, k: int):
    tok = tokenizer()
    lo, hi = gene_id_range()
    ids = R.encode(prompt)[0].tolist() + [tok.convert_tokens_to_ids("+")]
    x = torch.tensor([ids])
    with torch.no_grad():
        logits, _ = R.prefill(model, x)
    lp = torch.log_softmax(logits[lo:hi], -1)
    order = torch.argsort(lp, descending=True)
    w = torch.zeros(hi - lo)
    w[order[:k]] = 1.0 / k
    w[order[-k:]] = -1.0 / k
    emb_layer = model.model.embed_tokens
    with torch.no_grad():
        pli = model.model.get_per_layer_inputs(x)
    embeds = emb_layer(x).detach().float().requires_grad_(True)
    model.train()  # activates gradient checkpointing (no dropout in this model)
    J = objective(model, embeds.to(torch.bfloat16), pli, w)
    J.backward()
    model.eval()
    a = (embeds.grad[0] * embeds[0].detach()).sum(-1).numpy()
    sec = sections(ids)
    pieces = tok.convert_ids_to_tokens(ids)
    per_section = {n: {"sum_abs": float(np.abs(a[s:e]).sum()), "sum": float(a[s:e].sum()), "n_tokens": e - s}
                   for n, (s, e) in sec.items()}
    s, e = sec["source"]
    src = [(pieces[t].replace("▁", ""), float(a[t]), t - s) for t in range(s, e) if ids[t] >= lo]
    src.sort(key=lambda r: -abs(r[1]))
    s2, e2 = sec["perturbation"]
    pert_tok = [(pieces[t], float(a[t])) for t in range(s2, e2)]
    pert_tok.sort(key=lambda r: -abs(r[1]))
    return float(J), per_section, src, pert_tok, [tok.convert_ids_to_tokens(int(i) + lo) for i in order[:k]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perts", default="MYC,HBS1L,MAGOH,UQCRC1,RACGAP1")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--occlude", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(4)
    d = RP.load("k562")
    ctrl, baseline, _ = k562_inputs(d)
    model = R.load_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    res = {}
    for p in args.perts.split(","):
        prompt = R.build_prompt(f"Gene knockdown: {R.kg_sentence(p)}", d.genes, ctrl, baseline)
        J, per_sec, src, pert_tok, top_up = run(model, prompt, args.k)
        # occlusion: drop the top attributed Source genes from the cell ranking and re-measure J
        drop = {g for g, _, _ in src[: args.occlude]}
        ctrl_occ = np.array([0.0 if g in drop else v for g, v in zip(d.genes, ctrl)], np.float32)
        prompt_occ = R.build_prompt(f"Gene knockdown: {R.kg_sentence(p)}", d.genes, ctrl_occ, baseline)
        J_occ = run(model, prompt_occ, args.k)[0]
        rnd = set(np.random.default_rng(0).choice([g for g, _, _ in src], args.occlude, replace=False))
        ctrl_rnd = np.array([0.0 if g in rnd else v for g, v in zip(d.genes, ctrl)], np.float32)
        J_rnd = run(model, R.build_prompt(f"Gene knockdown: {R.kg_sentence(p)}", d.genes, ctrl_rnd, baseline), args.k)[0]
        res[p] = {"J": J, "J_occluded_top_attributed": J_occ, "J_occluded_random": J_rnd, "sections": per_sec,
                  "top_source_genes": src[:40], "top_perturbation_tokens": pert_tok[:25], "top_up_genes": top_up[:25]}
        print(p, json.dumps({"J": J, "J_occ_top": J_occ, "J_occ_rand": J_rnd,
                             "sections": {k: round(v["sum_abs"], 3) for k, v in per_sec.items()},
                             "top_src": [g for g, _, _ in src[:15]]}), flush=True)
    (RESULTS / "source_attribution.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
