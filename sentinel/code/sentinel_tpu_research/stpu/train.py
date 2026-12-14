"""Stadio A di Sentinel su TPU/GPU/CPU con JAX: preparazione dati, training, valutazione.

    python -m stpu.train --beth-dir /kaggle/input/beth-dataset --out /kaggle/working/run --require tpu

Passi:
 1. BETH -> parquet canonici (split per host) -> tokenizzatore costruito sul solo train ->
    finestre [W, L, NF] in npz. Tutto in cache in ``<out>/data``.
 2. Data parallel su tutti i dispositivi (mesh 1D ``data``): parametri replicati, batch shardato.
 3. Loss = next-event per campo + masked-field reconstruction sui campi mascherati.
 4. Ogni ``eval_every`` passi: perplexity del prossimo event_name sugli host di validazione
    contro la baseline Kneser-Ney trigramma sugli STESSI target (criterio dello stadio A);
    AUROC/AP/TPR@FPR sull'host d'attacco di BETH, per evento e per processo.
 5. Checkpoint (ultimo + migliore per perplexity di validazione), summary.json, grafici.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import auroc, average_precision, tpr_at_fpr
from .ngram import KneserNeyTrigram
from .tokenizer import BASE, FIELDS, MASK, PAD, Tokenizer, Windows, build_windows

PEAK_BF16_FLOPS = {  # per chip, picco dichiarato dal produttore
    "TPU v5 lite": 197e12, "TPU v5e": 197e12, "TPU v5p": 459e12, "TPU v4": 275e12,
    "TPU v3": 123e12 / 2, "TPU v6 lite": 918e12, "TPU v6e": 918e12,
}


# ---------------------------------------------------------------------------------- dati
def prepare(args) -> dict[str, Any]:
    import pandas as pd
    from .data import beth

    data_dir = Path(args.out) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tag = f"L{args.seq_len}_{'comm' if not args.no_comm else 'nocomm'}"
    done = data_dir / f"windows_{tag}.done"
    if done.exists() and not args.rebuild_data:
        return json.loads(done.read_text(encoding="utf-8"))

    canon = data_dir / "beth_canonical"
    if not (canon / "manifest.json").exists() or args.rebuild_data:
        src = Path(args.beth_dir) if args.beth_dir else beth.find_beth_dir()
        t = time.time()
        man = beth.convert(src, canon, workers=args.workers,
                           extra_val_hosts=tuple(h for h in args.extra_val_hosts.split(",") if h))
        print(f"[data] BETH convertito in {time.time() - t:.0f}s: "
              + json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'hosts'} for k, v in man['splits'].items()}),
              flush=True)
    man = json.loads((canon / "manifest.json").read_text(encoding="utf-8"))
    frames = {s: pd.read_parquet(canon / f"{s}.parquet") for s in ("train", "val", "test")}
    tok = Tokenizer(use_comm=not args.no_comm, comm_min_count=args.comm_min_count).fit(frames["train"])
    tok.save(data_dir / f"tokenizer_{tag}.json")
    info: dict[str, Any] = {"tag": tag, "manifest": man, "vocab_sizes": tok.vocab_sizes, "files": {}}
    for s, df in frames.items():
        t = time.time()
        w = build_windows(df, tok, args.seq_len)
        p = data_dir / f"{s}_{tag}.npz"
        w.save(p)
        info["files"][s] = str(p)
        info[f"{s}_windows"] = len(w)
        info[f"{s}_events"] = int(w.valid.sum())
        print(f"[data] {s}: {len(w)} finestre, {int(w.valid.sum())} eventi, {len(w.seq_names)} sequenze "
              f"({time.time() - t:.0f}s)", flush=True)
    unk = {}
    val = Windows.load(info["files"]["val"])
    for i, f in enumerate(FIELDS):
        col = val.tokens[..., i][val.valid]
        unk[f] = float((col == 3).mean())
    info["val_unk_rate"] = unk
    done.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


# ---------------------------------------------------------------------------------- jax
def setup_devices(require: str):
    import jax
    devs = jax.devices()
    plat = devs[0].platform
    kind = getattr(devs[0], "device_kind", plat)
    print(f"[hw] JAX {jax.__version__} | {len(devs)}x {plat} ({kind}) | host {platform.node()} "
          f"| CPU {os.cpu_count()}", flush=True)
    if require != "any" and plat != require:
        raise SystemExit(f"richiesto {require}, JAX vede {len(devs)}x {plat}. Sulla TPU Kaggle questo "
                         "succede quando un'altra sessione TPU dello stesso account è attiva (limite 1).")
    return devs, plat, kind


def build(args, info):
    import jax
    import jax.numpy as jnp
    import optax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from .model import FIELD_WEIGHTS, EventTransformer, ModelConfig, count_params

    devs, plat, kind = setup_devices(args.require)
    n_dev = len(devs)
    if args.batch % n_dev:
        raise SystemExit(f"--batch {args.batch} non divisibile per {n_dev} dispositivi")
    mesh = Mesh(np.array(devs), ("data",))
    rep = NamedSharding(mesh, P())
    shard = NamedSharding(mesh, P("data"))

    cfg = ModelConfig.from_preset(args.preset, info["vocab_sizes"], args.seq_len, dropout=args.dropout,
                                  dtype="bfloat16" if plat == "tpu" else args.dtype)
    model = EventTransformer(cfg)
    rng = jax.random.PRNGKey(args.seed)
    dummy = jnp.zeros((2, args.seq_len, len(FIELDS)), jnp.int32)
    params = model.init({"params": rng, "dropout": rng}, dummy, jnp.ones((2, args.seq_len), bool), True)["params"]
    n_total = count_params(params)
    n_trunk = count_params({k: v for k, v in params.items() if k.startswith("block_")})
    sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, args.warmup, max(args.steps, args.warmup + 1),
                                               end_value=args.lr * 0.05)
    tx = optax.chain(optax.clip_by_global_norm(args.clip),
                     optax.adamw(sched, b1=0.9, b2=0.98, weight_decay=args.wd,
                                 mask=lambda p: jax.tree_util.tree_map(lambda x: x.ndim > 1, p)))
    opt_state = tx.init(params)
    params, opt_state = jax.device_put((params, opt_state), rep)

    weights = {f: FIELD_WEIGHTS[f] for f in FIELDS}
    if args.no_comm:
        weights["comm"] = 0.0
    wsum = sum(weights.values())

    def ce(logits, labels):
        return optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), labels)

    def losses(p, tokens, valid, key, train: bool):
        k_mask, k_drop = jax.random.split(key)
        if train and args.mask_rate > 0:
            m = jax.random.bernoulli(k_mask, args.mask_rate, tokens.shape) & valid[..., None] & (tokens >= BASE)
            inp = jnp.where(m, MASK, tokens)
        else:
            m = jnp.zeros(tokens.shape, bool)
            inp = tokens
        nxt, rec = model.apply({"params": p}, inp, valid, deterministic=not train, rngs={"dropout": k_drop})
        tw = (valid[:, 1:] & valid[:, :-1]).astype(jnp.float32)
        out, per_pos = {}, jnp.zeros(tw.shape, jnp.float32)
        total = 0.0
        for i, f in enumerate(FIELDS):
            tgt = tokens[:, 1:, i]
            l = ce(nxt[f][:, :-1], tgt) * tw
            per_pos = per_pos + weights[f] * l
            out[f"next_{f}"] = l.sum() / jnp.maximum(tw.sum(), 1.0)
            total = total + weights[f] * out[f"next_{f}"]
            if train and args.mask_rate > 0:
                mw = m[:, :, i].astype(jnp.float32)
                r = (ce(rec[f], tokens[:, :, i]) * mw).sum() / jnp.maximum(mw.sum(), 1.0)
                out[f"recon_{f}"] = r
                total = total + args.recon_weight * weights[f] * r
        ev_logits = nxt["event"][:, :-1]
        ev_tgt = tokens[:, 1:, 0]
        out["acc_event"] = ((ev_logits.argmax(-1) == ev_tgt) * tw).sum() / jnp.maximum(tw.sum(), 1.0)
        out["loss"] = total / wsum
        ev_nll = ce(ev_logits, ev_tgt) * tw
        return out["loss"], (out, per_pos / wsum, ev_nll, tw)

    @partial(jax.jit, donate_argnums=(0, 1))
    def train_step(p, o, tokens, valid, key):
        (loss, (out, *_)), g = jax.value_and_grad(losses, has_aux=True)(p, tokens, valid, key, True)
        upd, o = tx.update(g, o, p)
        p = optax.apply_updates(p, upd)
        out["grad_norm"] = optax.global_norm(g)
        out["param_norm"] = optax.global_norm(p)
        return p, o, out

    @jax.jit
    def eval_step(p, tokens, valid):
        _, (out, per_pos, ev_nll, tw) = losses(p, tokens, valid, jax.random.PRNGKey(0), False)
        return out, per_pos, ev_nll, tw

    flops_per_event = 6 * (n_trunk + cfg.d_model * sum(info["vocab_sizes"].values()) * 2) \
        + 12 * cfg.n_layers * args.seq_len * cfg.d_model
    peak = next((v for k, v in PEAK_BF16_FLOPS.items() if k.lower() in str(kind).lower()), None)
    return dict(jax=jax, jnp=jnp, mesh=mesh, shard=shard, rep=rep, cfg=cfg, params=params, opt_state=opt_state,
                train_step=train_step, eval_step=eval_step, sched=sched, n_total=n_total, n_trunk=n_trunk,
                n_dev=n_dev, plat=plat, kind=str(kind), flops_per_event=flops_per_event,
                peak=(peak * n_dev if peak else None))


# ---------------------------------------------------------------------------------- eval
def run_eval(B, params, w: Windows, batch: int):
    """Ritorna somme e array per posizione-target (posizioni 1..L-1) su tutte le finestre."""
    jax = B["jax"]
    n = len(w)
    pad_to = int(math.ceil(n / batch) * batch)
    idx = np.arange(pad_to) % n
    sums: dict[str, float] = {}
    pp, en, tw = [], [], []
    for s in range(0, pad_to, batch):
        sl = idx[s:s + batch]
        tok = jax.device_put(w.tokens[sl], B["shard"])
        val = jax.device_put(w.valid[sl], B["shard"])
        out, per_pos, ev_nll, t = B["eval_step"](params, tok, val)
        real = min(batch, n - s) if s < n else 0
        per_pos, ev_nll, t = (np.asarray(x)[:real] for x in (per_pos, ev_nll, t))
        pp.append(per_pos); en.append(ev_nll); tw.append(t)
    per_pos, ev_nll, tw = (np.concatenate(x)[:n] for x in (pp, en, tw))
    m = tw > 0
    sums["events"] = int(m.sum())
    sums["event_nll"] = float(ev_nll[m].mean()) if m.any() else float("nan")
    sums["event_ppl"] = float(np.exp(sums["event_nll"]))
    sums["score_mean"] = float(per_pos[m].mean()) if m.any() else float("nan")
    return sums, per_pos, ev_nll, m


def anomaly_report(w: Windows, per_pos: np.ndarray, m: np.ndarray, label: str) -> dict[str, Any]:
    lab = (w.evil if label == "evil" else w.sus)[:, 1:]
    known = m & (lab >= 0)
    s, y = per_pos[known], lab[known] == 1
    rep: dict[str, Any] = {"n": int(known.sum()), "pos_rate": float(y.mean()) if y.size else None,
                           "auroc_event": auroc(s, y), "ap_event": average_precision(s, y),
                           "tpr_at_fpr1e-2_event": tpr_at_fpr(s, y, 1e-2)}
    # per processo: punteggio = max e media sugli eventi della sequenza
    seq = np.repeat(w.seq_index[:, None], per_pos.shape[1], 1)[known]
    nseq = len(w.seq_names)
    mx = np.full(nseq, -np.inf)
    np.maximum.at(mx, seq, s)
    sm = np.zeros(nseq); cnt = np.zeros(nseq)
    np.add.at(sm, seq, s); np.add.at(cnt, seq, 1)
    yl = np.zeros(nseq, bool)
    np.logical_or.at(yl, seq, y)
    ok = cnt > 0
    rep["n_proc"] = int(ok.sum())
    rep["pos_proc"] = int(yl[ok].sum())
    rep["auroc_proc_max"] = auroc(mx[ok], yl[ok])
    rep["auroc_proc_mean"] = auroc((sm / np.maximum(cnt, 1))[ok], yl[ok])
    rep["tpr_at_fpr1e-2_proc_max"] = tpr_at_fpr(mx[ok], yl[ok], 1e-2)
    return rep


# ---------------------------------------------------------------------------------- ckpt
def save_ckpt(path: Path, params, opt_state, step: int, meta: dict) -> None:
    """opt_state=None salva solo i pesi (checkpoint 'best', usato per la valutazione finale)."""
    from flax import serialization
    import jax
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = {"params": jax.device_get(params), "step": step}
    if opt_state is not None:
        tree["opt_state"] = jax.device_get(opt_state)
    blob = serialization.to_bytes(tree)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)
    path.with_suffix(".json").write_text(json.dumps({"step": step, **meta}, indent=1), encoding="utf-8")


def load_params(path: Path, template):
    """Ricarica i soli pesi da un checkpoint, usando ``template`` per forma e struttura."""
    from flax import serialization
    import jax
    raw = serialization.msgpack_restore(path.read_bytes())
    return serialization.from_state_dict(jax.device_get(template), raw["params"])


def full_eval(B, params, val_w, test_w, ngram_val_ppl, batch):
    vs, _, _, _ = run_eval(B, params, val_w, batch)
    ts, per_pos, ev_nll, m_t = run_eval(B, params, test_w, batch)
    benign_t = m_t & (test_w.evil[:, 1:] == 0) & (test_w.sus[:, 1:] != 1)
    return {"val": vs, "ngram_val_ppl": ngram_val_ppl,
            "beats_ngram": bool(vs["event_ppl"] < ngram_val_ppl),
            "test_benign_event_ppl": float(np.exp(ev_nll[benign_t].mean())) if benign_t.any() else None,
            "test_evil": anomaly_report(test_w, per_pos, m_t, "evil"),
            "test_sus": anomaly_report(test_w, per_pos, m_t, "sus")}


def plots(run_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l]
    tr = [r for r in recs if r["kind"] == "train"]
    ev = [r for r in recs if r["kind"] == "eval"]
    out = []
    if tr:
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        s = [r["step"] for r in tr]
        ax[0, 0].plot(s, [r["loss"] for r in tr]); ax[0, 0].set_title("loss di training"); ax[0, 0].set_yscale("log")
        for f in ("event", "dt", "ret", "pdir", "net"):
            ax[0, 1].plot(s, [r["next"].get(f) for r in tr], label=f)
        ax[0, 1].legend(); ax[0, 1].set_title("CE next-event per campo")
        ax[1, 0].plot(s, [r["events_per_s"] for r in tr]); ax[1, 0].set_title("eventi/s")
        ax[1, 1].plot(s, [r["grad_norm"] for r in tr]); ax[1, 1].set_title("norma del gradiente")
        for a in ax.flat:
            a.set_xlabel("step"); a.grid(alpha=0.3)
        fig.tight_layout(); p = run_dir / "plot_train.png"; fig.savefig(p, dpi=120); plt.close(fig); out.append(str(p))
    if ev:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        s = [r["step"] for r in ev]
        ax[0].plot(s, [r["val"]["event_ppl"] for r in ev], label="modello (host val)")
        ax[0].plot(s, [r["ngram_val_ppl"] for r in ev], "--", label="KN trigramma (host val)")
        ax[0].set_title("perplexity prossimo event_name"); ax[0].legend()
        et = [r for r in ev if "test_evil" in r]
        st = [r["step"] for r in et]
        ax[1].plot(st, [r["test_evil"]["auroc_event"] for r in et], "o-", label="AUROC evento")
        ax[1].plot(st, [r["test_evil"]["auroc_proc_max"] for r in et], "o-", label="AUROC processo (max)")
        ax[1].set_ylim(0, 1); ax[1].set_title("BETH host d'attacco (label evil)"); ax[1].legend()
        for a in ax:
            a.set_xlabel("step"); a.grid(alpha=0.3)
        fig.tight_layout(); p = run_dir / "plot_eval.png"; fig.savefig(p, dpi=120); plt.close(fig); out.append(str(p))
    return out


# ---------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--beth-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--require", default="tpu", choices=["tpu", "gpu", "cpu", "any"])
    ap.add_argument("--preset", default="micro", choices=["micro", "small", "base"])
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=256, help="batch globale (finestre)")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--dtype", default="float32", help="dtype attivazioni su GPU/CPU (TPU: sempre bf16)")
    ap.add_argument("--mask-rate", type=float, default=0.15)
    ap.add_argument("--recon-weight", type=float, default=0.5)
    ap.add_argument("--no-comm", action="store_true", help="ablazione: nessun campo comm in input")
    ap.add_argument("--comm-min-count", type=int, default=5)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--test-every", type=int, default=4,
                    help="valuta anche gli host d'attacco ogni N valutazioni (la validazione è sempre)")
    ap.add_argument("--stdout-every-s", type=float, default=5.0)
    ap.add_argument("--budget-min", type=float, default=0.0, help="ferma il training dopo N minuti (0 = no)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--rebuild-data", action="store_true")
    ap.add_argument("--extra-val-hosts", default="",
                    help="host benigni (virgola) spostati dal train alla validazione/calibrazione")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args(argv)

    from .logging_live import LiveLogger

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    info = prepare(args)
    run_name = args.run_name or f"stageA_{args.preset}_{info['tag']}_s{args.seed}"
    run_dir = out / run_name
    B = build(args, info)
    jax = B["jax"]
    config = {**vars(args), "n_params": B["n_total"], "n_params_trunk": B["n_trunk"], "devices": B["n_dev"],
              "platform": B["plat"], "device_kind": B["kind"], "data": {k: v for k, v in info.items() if k != "files"}}
    L = LiveLogger(run_dir, run_name, config, stdout_every_s=args.stdout_every_s, use_wandb=not args.no_wandb)
    L.log("sys", 0, {"event": "params", "total": B["n_total"], "trunk": B["n_trunk"],
                     "flops_per_event": B["flops_per_event"], "peak_flops": B["peak"]}, force_stdout=True)

    train_w = Windows.load(info["files"]["train"])
    val_w = Windows.load(info["files"]["val"])
    test_w = Windows.load(info["files"]["test"])

    # baseline n-gram sugli stessi target (fit sul train, valutata su val e sui benigni del test)
    t = time.time()
    ng = KneserNeyTrigram(info["vocab_sizes"]["event"]).fit(train_w.tokens[..., 0], train_w.valid)
    ngram_val_ppl = ng.perplexity(val_w.tokens[..., 0], val_w.valid)
    L.log("sys", 0, {"event": "ngram", "ngram_val_ppl": ngram_val_ppl, "seconds": time.time() - t}, force_stdout=True)

    rng = np.random.default_rng(args.seed)
    key = jax.random.PRNGKey(args.seed + 1)
    params, opt_state = B["params"], B["opt_state"]
    n = len(train_w)
    if n < args.batch:
        raise SystemExit(f"training con {n} finestre < batch {args.batch}")
    order = rng.permutation(n)
    cursor, epoch = 0, 0
    best_ppl, best_step, n_eval = float("inf"), 0, 0
    acc: dict[str, list] = {}
    t_win, ev_win = time.time(), 0
    budget_s = args.budget_min * 60 if args.budget_min > 0 else float("inf")
    step = 0
    for step in range(1, args.steps + 1):
        if cursor + args.batch > n:
            order, cursor, epoch = rng.permutation(n), 0, epoch + 1
        sl = order[cursor:cursor + args.batch]
        cursor += args.batch
        tok = jax.device_put(train_w.tokens[sl], B["shard"])
        val = jax.device_put(train_w.valid[sl], B["shard"])
        key, k = jax.random.split(key)
        params, opt_state, out_m = B["train_step"](params, opt_state, tok, val, k)
        ev_win += int(train_w.valid[sl].sum())
        if step % args.log_every == 0 or step == 1:
            m = jax.device_get(out_m)
            dt = time.time() - t_win
            eps = ev_win / max(dt, 1e-9)
            rec = {"loss": float(m["loss"]), "acc_event": float(m["acc_event"]),
                   "grad_norm": float(m["grad_norm"]), "param_norm": float(m["param_norm"]),
                   "lr": float(B["sched"](step)), "epoch": epoch, "events_per_s": eps,
                   "step_time_s": dt / (args.log_every if step > 1 else 1),
                   "next": {f: float(m[f"next_{f}"]) for f in FIELDS},
                   "recon": {f: float(m[f"recon_{f}"]) for f in FIELDS if f"recon_{f}" in m}}
            if B["peak"]:
                rec["mfu"] = eps * B["flops_per_event"] / B["peak"]
            try:
                ms = B["mesh"].devices.flat[0].memory_stats() or {}
                if "bytes_in_use" in ms:
                    rec["hbm_gb"] = ms["bytes_in_use"] / 2**30
                    rec["hbm_peak_gb"] = ms.get("peak_bytes_in_use", 0) / 2**30
            except Exception:  # noqa: BLE001
                pass
            if not np.isfinite(rec["loss"]):
                L.log("sys", step, {"event": "nan_loss"}, force_stdout=True)
                raise SystemExit("loss non finita: training interrotto")
            L.log("train", step, rec)
            t_win, ev_win = time.time(), 0
        last = step == args.steps or (time.time() - t_start) > budget_s
        if step % args.eval_every == 0 or last:
            te = time.time()
            n_eval += 1
            vs, _, _, _ = run_eval(B, params, val_w, args.batch)
            rec = {"val": vs, "ngram_val_ppl": ngram_val_ppl, "beats_ngram": bool(vs["event_ppl"] < ngram_val_ppl)}
            if n_eval % args.test_every == 0 or last:
                ts, per_pos, ev_nll, m_t = run_eval(B, params, test_w, args.batch)
                benign_t = m_t & (test_w.evil[:, 1:] == 0) & (test_w.sus[:, 1:] != 1)
                rec["test_benign_event_ppl"] = float(np.exp(ev_nll[benign_t].mean())) if benign_t.any() else None
                rec["test_evil"] = anomaly_report(test_w, per_pos, m_t, "evil")
                rec["test_sus"] = anomaly_report(test_w, per_pos, m_t, "sus")
            rec["eval_seconds"] = time.time() - te
            L.log("eval", step, rec, force_stdout=True)
            flat = jax.tree_util.tree_flatten_with_path(jax.device_get(params))[0]
            for path, leaf in flat:
                if leaf.ndim > 1 and "block_" in jax.tree_util.keystr(path):
                    L.histogram("weights" + jax.tree_util.keystr(path), leaf, step)
            meta = {"val_event_ppl": vs["event_ppl"], "ngram_val_ppl": ngram_val_ppl, "run": run_name}
            save_ckpt(run_dir / "ckpt" / "last.msgpack", params, opt_state, step, meta)
            if vs["event_ppl"] < best_ppl:
                best_ppl, best_step = vs["event_ppl"], step
                save_ckpt(run_dir / "ckpt" / "best.msgpack", params, None, step, meta)
                L.log("sys", step, {"event": "best_ckpt", "val_event_ppl": best_ppl}, force_stdout=True)
        if last:
            break

    best_params = jax.device_put(load_params(run_dir / "ckpt" / "best.msgpack", params), B["rep"])
    fin = full_eval(B, best_params, val_w, test_w, ngram_val_ppl, args.batch)
    L.log("eval", best_step, {**fin, "final_best": True}, force_stdout=True)
    summary = {"run": run_name, "steps_done": step, "wall_s": time.time() - t_start, "config": config,
               "best_step": best_step, "best_val_event_ppl": fin["val"]["event_ppl"],
               "ngram_val_ppl": ngram_val_ppl,
               "stage_A_criterion": {"rule": "ppl modello < ppl KN-trigramma su host di validazione mai visti",
                                     "passed": bool(fin["val"]["event_ppl"] < ngram_val_ppl)},
               "test_at_best": {"evil": fin["test_evil"], "sus": fin["test_sus"],
                                "benign_event_ppl": fin["test_benign_event_ppl"]},
               "caveat": ("Il test BETH ha pochi host d'attacco e l'host 217 è dominato da un flood di connect "
                          "(~84% eventi evil): l'AUROC per evento è facile e non rappresenta un attacco "
                          "furtivo. Guardare l'AUROC per processo, TPR@FPR e il criterio n-gram.")}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    L.log("summary", step, {k: v for k, v in summary.items() if k != "config"}, force_stdout=True)
    L.close()
    try:
        plots(run_dir)
    except Exception as e:  # noqa: BLE001
        print(f"[plot] non generati: {e}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
