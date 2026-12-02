"""Run CellGemma's dense read-out on Replogle K562 knockdowns and cache everything to disk.

For each selected perturbation p:
    Source            = K562 non-targeting pseudobulk (same normalisation as the ground truth)
    Mean Global pred. = max(0, ctrl + mean_delta_global[k562])
    Perturbation      = 'Gene knockdown: <KG sentence of p>'
Saved per perturbation (npz): lp_up, lp_down (float16, all gene tokens), p_first_up,
residual streams h_prompt/h_up/h_down (float16, 42x2560), prompt length, wall time.

Resumable: existing files are skipped. Usage:
    python surgery/collect_readouts.py --n 160 --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cg import replogle as RP  # noqa: E402
from cg import runtime as R  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from cg.readout import dense_readout  # noqa: E402

OUT = RESULTS / "readouts_k562"


def k562_inputs(d: RP.ReplogleK562, decoder: str = "k562"):
    """(ctrl, mean-shift baseline, mean_delta) for a Replogle dataset; `decoder` picks the mean_delta_global."""
    ctx = R.DatasetContext.load(decoder, d.genes)
    return d.ctrl.astype(np.float32), ctx.baseline(d.ctrl.astype(np.float32)), ctx.mean_delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--extra", type=str, default="", help="comma-separated extra perturbation symbols")
    ap.add_argument("--dataset", default="k562", choices=["k562", "rpe1"])
    ap.add_argument("--perts-from", default="", help="manifest.json of another run: reuse its perturbations "
                                                     "(those measured with a phenotype in this dataset too)")
    ap.add_argument("--genes-file", default="", help="json {'order': [...]}: arbitrary gene symbols with a KG sentence "
                                                     "(measured or not); read-outs only need the prompt")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    global OUT
    OUT = RESULTS / f"readouts_{args.dataset}"
    OUT.mkdir(parents=True, exist_ok=True)
    d = RP.load(args.dataset)
    ctrl, baseline, _ = k562_inputs(d, decoder=args.dataset)
    if args.perts_from:
        nde = d.n_de()
        wanted = json.loads(Path(args.perts_from).read_text())["order"]
        sel = [d.perts.index(p) for p in wanted if p in d.perts and nde[d.perts.index(p)] >= 10][: args.n]
    else:
        sel = RP.select_perturbations(d, args.n, seed=args.seed)
    if args.extra:
        sel = [d.perts.index(s) for s in args.extra.split(",") if s in d.perts] + sel
    names = [d.perts[i] for i in sel]
    if args.genes_file:
        from cg.kg import sentences

        ks = sentences()
        names = [g for g in json.loads(Path(args.genes_file).read_text())["order"] if g in ks][: args.n]
    model = R.load_model()
    import ctypes
    import gc

    libc = ctypes.CDLL("libc.so.6")  # return freed heap pages to the OS (RSS grew ~0.5 GB per 50 read-outs otherwise)
    manifest = {"genes": d.genes, "order": names}
    (OUT / "manifest.json").write_text(json.dumps(manifest))
    for k, p in enumerate(names):
        f = OUT / f"{p}.npz"
        if f.exists():
            continue
        prompt = R.build_prompt(f"Gene knockdown: {R.kg_sentence(p)}", d.genes, ctrl, baseline)
        t = time.time()
        ro = dense_readout(model, prompt, chunk=args.chunk)
        dt = time.time() - t
        np.savez_compressed(f, lp_up=ro.lp_up.astype(np.float16), lp_down=ro.lp_down.astype(np.float16),
                            p_first_up=ro.p_first_up, h_prompt=ro.h_prompt.astype(np.float16),
                            h_up=ro.h_up.astype(np.float16), h_down=ro.h_down.astype(np.float16),
                            n_tokens=ro.n_prompt_tokens, seconds=dt)
        if (k + 1) % 10 == 0:
            gc.collect()
            libc.malloc_trim(0)
        print(f"[{k + 1}/{len(names)}] {p}: {ro.n_prompt_tokens} tok, {dt:.1f}s, P(+first)={ro.p_first_up:.3f}", flush=True)


if __name__ == "__main__":
    main()
