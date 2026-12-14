"""Forward-only dump of per-field NLLs (v1 next; v2 next + recon) on BETH val/test. No training."""
import sys, json, math, time, os
from pathlib import Path
LAB = "/mnt/c/Users/deste/.gemini/antigravity/scratch/sentinel-stage-a-lab"
sys.path.insert(0, f"{LAB}/kaggle_v2/out/code")
import numpy as np, jax, jax.numpy as jnp, optax
from flax import serialization
import train_and_eval_v2 as T
from stpu.tokenizer import Windows, BASE, NONE, PAD, MASK, FIELDS as V1_FIELDS
from stpu.model import EventTransformer as V1M, ModelConfig as V1C

RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
V1CK = f"{RUN}/stageA_small_L256_comm_s0/ckpt/best.msgpack"
V2CK = f"{LAB}/kaggle_v2/out/v2_run/best_v2_fp16.msgpack"
OUT = Path(os.path.expanduser("~/stpu_runs/review")); OUT.mkdir(parents=True, exist_ok=True)
B = 64
info = json.loads(Path(f"{RUN}/data/windows_L256_comm.done").read_text())
v1v = dict(info["vocab_sizes"])
W = {s: Windows.load(f"{RUN}/data/{s}_L256_comm.npz") for s in ("train", "val", "test")}
print({s: len(w) for s, w in W.items()}, flush=True)
fam, port = T.build_net_luts(v1v["net"])
tok2 = {s: T.convert_tokens_v1_to_v2(W[s].tokens, fam, port) for s in W}

def ce(l, y): return optax.softmax_cross_entropy_with_integer_labels(l.astype(jnp.float32), y)
def bce(l, t): return optax.sigmoid_binary_cross_entropy(l.astype(jnp.float32), t)

# ---- v1
raw = serialization.msgpack_restore(Path(V1CK).read_bytes())
cfg1 = V1C.from_preset("small", v1v, 256, dtype="float32")
m1 = V1M(cfg1)
tm = m1.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(0)}, jnp.zeros((2,256,11),jnp.int32), jnp.ones((2,256),bool), True)["params"]
p1 = serialization.from_state_dict(jax.device_get(tm), raw["params"])
@jax.jit
def f1(p, tk, vl):
    nxt, _ = m1.apply({"params": p}, tk, vl, deterministic=True)
    tw = (vl[:,1:] & vl[:,:-1]).astype(jnp.float32)
    return {f: ce(nxt[f][:, :-1], tk[:,1:,i]) * tw for i, f in enumerate(V1_FIELDS)}

# ---- v2
r2 = serialization.msgpack_restore(Path(V2CK).read_bytes())
v2v = {f: v1v[f] for f in V1_FIELDS if f != "net"}; v2v["net_fam"] = 10; v2v["net_port"] = 68
cfg2 = T.V2Config(vocab_sizes=v2v, d_model=384, n_layers=8, n_heads=6, d_ff=1024, max_len=256, dropout=0.0, dtype="float32")
m2 = T.StageAV2Transformer(cfg2)
t2 = m2.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(0)}, jnp.zeros((2,256,12),jnp.int32), jnp.ones((2,256),bool), True)["params"]
p2 = serialization.from_state_dict(jax.device_get(t2), jax.tree_util.tree_map(lambda x: np.asarray(x, np.float32), r2["params"]))
F2, OPT = T.V2_FIELDS, T.OPTIONAL_V2
RECF = ("event","pdir","pleaf","flags","net_port","comm","uid","ret")
@jax.jit
def f2(p, tk, vl):
    nxt, rec, gates = m2.apply({"params": p}, tk, vl, deterministic=True)
    tw = (vl[:,1:] & vl[:,:-1]).astype(jnp.float32)
    out = {}
    for i, f in enumerate(F2):
        tgt = tk[:,1:,i]
        if f in OPT:
            pres = (tgt != NONE) & (tgt != PAD)
            out[f] = (bce(gates[f][:, :-1], pres.astype(jnp.float32)) * tw) + ce(nxt[f][:, :-1], tgt) * pres.astype(jnp.float32) * tw
        else:
            out[f] = ce(nxt[f][:, :-1], tgt) * tw
    return out
@jax.jit
def f2rec(p, tk, vl, i: int):
    pass
def make_rec(i):
    f = F2[i]
    @jax.jit
    def g(p, tk, vl):
        inp = tk.at[:, :, i].set(jnp.where(vl, MASK, tk[:, :, i]))
        _, rec, _ = m2.apply({"params": p}, inp, vl, deterministic=True)
        return ce(rec[f][:, 1:], tk[:, 1:, i])
    return g
recfns = {f: make_rec(F2.index(f)) for f in RECF}

def run(fn, p, tok, valid, extra=None):
    n = len(tok); bufs = None
    for s in range(0, n, B):
        tk = jnp.asarray(tok[s:s+B]); vl = jnp.asarray(valid[s:s+B])
        o = fn(p, tk, vl)
        if bufs is None: bufs = {k: [] for k in o}
        for k, v in o.items(): bufs[k].append(np.asarray(v))
    return {k: np.concatenate(v) for k, v in bufs.items()}

for s in ("val", "test"):
    t0 = time.time()
    o = run(f1, p1, W[s].tokens, W[s].valid)
    np.savez(OUT / f"v1_{s}_next.npz", **o); print("v1", s, time.time()-t0, flush=True)
    t0 = time.time()
    o = run(f2, p2, tok2[s], W[s].valid)
    np.savez(OUT / f"v2_{s}_next.npz", **o); print("v2 next", s, time.time()-t0, flush=True)
    o = {}
    for f in RECF:
        o[f] = run(lambda p, tk, vl, f=f: {f: recfns[f](p, tk, vl)}, p2, tok2[s], W[s].valid)[f]
    np.savez(OUT / f"v2_{s}_recon.npz", **o); print("v2 recon", s, time.time()-t0, flush=True)
np.savez(OUT / "tok2_test.npz", tokens=tok2["test"]); np.savez(OUT / "tok2_val.npz", tokens=tok2["val"]); np.savez(OUT / "tok2_train.npz", tokens=tok2["train"])
print("DONE", flush=True)
