"""Punteggi per evento da un checkpoint dello stadio A, per la ricerca sul rilevamento.

Per ogni posizione-target t (eventi 1..L-1 di ogni finestra) e per ogni campo f salva:
  nll[f]  = -log p_theta(x_t,f | x_<t)            (sorpresa osservata)
  H[f]    = E_p[-log p]                           (entropia predittiva: sorpresa attesa)
  V[f]    = Var_p[-log p]                         (varentropia)
Le teste sono fattorizzate per campo dato il contesto, quindi sotto il modello la sorpresa totale
S_t = sum_f w_f nll_f ha media sum_f w_f H_f e varianza sum_f w_f^2 V_f: è la base della
statistica centrata (S_t - E S_t), che è una differenza di martingala se il modello è giusto.

    python -m research.score_events --run ~/stpu_runs/calib --ckpt ~/stpu_runs/calib/micro_calib/ckpt/best.msgpack \
        --preset micro --out ~/stpu_runs/research/scores_micro.npz
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="cartella --out del training (contiene data/)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--preset", default="micro")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    from stpu.model import FIELD_WEIGHTS, EventTransformer, ModelConfig
    from stpu.tokenizer import FIELDS, Windows
    from stpu.train import load_params

    done = next((Path(a.run) / "data").glob(f"windows_L{a.seq_len}_*.done"))
    info = json.loads(done.read_text(encoding="utf-8"))
    cfg = ModelConfig.from_preset(a.preset, info["vocab_sizes"], a.seq_len, dropout=0.0, dtype=a.dtype)
    model = EventTransformer(cfg)
    tmpl = model.init({"params": jax.random.PRNGKey(0)}, jnp.zeros((1, a.seq_len, len(FIELDS)), jnp.int32),
                      jnp.ones((1, a.seq_len), bool), True)["params"]
    params = load_params(Path(a.ckpt), tmpl)
    w = np.array([FIELD_WEIGHTS[f] for f in FIELDS], np.float32)

    @jax.jit
    def fwd(p, tok, val):
        nxt, _ = model.apply({"params": p}, tok, val, deterministic=True)
        nll, H, V = [], [], []
        for i, f in enumerate(FIELDS):
            lp = jax.nn.log_softmax(nxt[f][:, :-1].astype(jnp.float32), -1)
            tgt = tok[:, 1:, i]
            nll.append(-jnp.take_along_axis(lp, tgt[..., None], -1)[..., 0])
            pr = jnp.exp(lp)
            h = -(pr * lp).sum(-1)
            H.append(h)
            V.append((pr * lp * lp).sum(-1) - h * h)
        return jnp.stack(nll, -1), jnp.stack(H, -1), jnp.stack(V, -1)

    res = {}
    for split in ("val", "test"):
        win = Windows.load(info["files"][split])
        n = len(win)
        outs = {k: np.zeros((n, a.seq_len - 1, len(FIELDS)), np.float16) for k in ("nll", "H", "V")}
        pad = int(math.ceil(n / a.batch) * a.batch)
        idx = np.arange(pad) % n
        for s in range(0, pad, a.batch):
            sl = idx[s:s + a.batch]
            r = fwd(params, jnp.asarray(win.tokens[sl]), jnp.asarray(win.valid[sl]))
            real = max(0, min(a.batch, n - s))
            for k, v in zip(("nll", "H", "V"), r):
                outs[k][s:s + real] = np.asarray(v)[:real].astype(np.float16)
        tw = win.valid[:, 1:] & win.valid[:, :-1]
        res[split] = dict(**{f"{split}_{k}": v for k, v in outs.items()},
                          **{f"{split}_mask": tw, f"{split}_evil": win.evil[:, 1:], f"{split}_sus": win.sus[:, 1:],
                             f"{split}_seq_index": win.seq_index,
                             f"{split}_seq_names": np.array(win.seq_names, dtype=object),
                             f"{split}_event_tok": win.tokens[:, 1:, 0], f"{split}_comm_tok": win.tokens[:, 1:, FIELDS.index("comm")]})
        S = (outs["nll"].astype(np.float32) * w).sum(-1)
        print(f"[score] {split}: {n} finestre, {int(tw.sum())} eventi, sorpresa media {S[tw].mean():.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, fields=np.array(FIELDS), weights=w, **{k: v for d in res.values() for k, v in d.items()})
    print("[score] salvato", a.out)


if __name__ == "__main__":
    main()
