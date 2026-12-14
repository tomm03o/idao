import sys, json, os
from pathlib import Path
LAB = "/mnt/c/Users/deste/.gemini/antigravity/scratch/sentinel-stage-a-lab"
sys.path.insert(0, f"{LAB}/kaggle_v2/out/code")
import numpy as np, jax, jax.numpy as jnp
from flax import serialization
import train_and_eval_v2 as T
from stpu.tokenizer import Windows
from stpu.model import EventTransformer as V1M, ModelConfig as V1C
RUN = "/mnt/c/Users/deste/.gemini/antigravity/scratch/vel-specie/sentinel_tpu/runs/sentinel-stage-a-gpu/final/run"
REV = Path(os.path.expanduser("~/stpu_runs/review"))
info = json.loads(Path(f"{RUN}/data/windows_L256_comm.done").read_text()); v1v = dict(info["vocab_sizes"])
LAY = (0, 3, 7)
def cap(mdl, name): return type(mdl).__name__ in ("Block", "RoPESwiGLUBlock") and name == "__call__"
raw = serialization.msgpack_restore(Path(f"{RUN}/stageA_small_L256_comm_s0/ckpt/best.msgpack").read_bytes())
m1 = V1M(V1C.from_preset("small", v1v, 256, dtype="float32"))
tm = m1.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(0)}, jnp.zeros((2,256,11),jnp.int32), jnp.ones((2,256),bool), True)["params"]
p1 = serialization.from_state_dict(jax.device_get(tm), raw["params"])
r2 = serialization.msgpack_restore(Path(f"{LAB}/kaggle_v2/out/v2_run/best_v2_fp16.msgpack").read_bytes())
v2v = {f: v1v[f] for f in T.V1_FIELDS if f != "net"}; v2v["net_fam"] = 10; v2v["net_port"] = 68
m2 = T.StageAV2Transformer(T.V2Config(vocab_sizes=v2v, d_model=384, n_layers=8, n_heads=6, d_ff=1024, max_len=256, dropout=0.0, dtype="float32"))
t2 = m2.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(0)}, jnp.zeros((2,256,12),jnp.int32), jnp.ones((2,256),bool), True)["params"]
p2 = serialization.from_state_dict(jax.device_get(t2), jax.tree_util.tree_map(lambda x: np.asarray(x, np.float32), r2["params"]))
def mk(m, v1):
    @jax.jit
    def f(p, tk, vl):
        out, st = m.apply({"params": p}, tk, vl, deterministic=True, capture_intermediates=cap, mutable=["intermediates"])
        inter = st["intermediates"]; hs = []
        for i in LAY:
            h = inter[f"block_{i}"]["__call__"][0].astype(jnp.float32)
            w = vl[..., None].astype(jnp.float32)
            hs.append((h * w).sum(1) / jnp.maximum(w.sum(1), 1.0))   # mean over valid events
        # also the hidden state at the LAST valid event of the window, block 7
        h = inter["block_7"]["__call__"][0].astype(jnp.float32)
        last = jnp.maximum(vl.sum(1) - 1, 0)
        hl = h[jnp.arange(h.shape[0]), last]
        return jnp.stack(hs, 1), hl
    return f
B = 64
fam, port = T.build_net_luts(v1v["net"])
for tag in ("gym", "gym2"):
    te = Windows.load(REV / f"{tag}_win.npz"); tok2 = T.convert_tokens_v1_to_v2(te.tokens, fam, port)
    for name, m, p, tk in (("v1", m1, p1, te.tokens), ("v2", m2, p2, tok2)):
        f = mk(m, name == "v1"); H, L = [], []
        for s in range(0, len(tk), B):
            a, b = f(p, jnp.asarray(tk[s:s+B]), jnp.asarray(te.valid[s:s+B])); H.append(np.asarray(a)); L.append(np.asarray(b))
        np.savez(REV / f"hid_{tag}_{name}.npz", mean=np.concatenate(H), last=np.concatenate(L)); print("hid", tag, name, flush=True)
