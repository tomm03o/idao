"""Sentinel Stage A v3: transformer causale sparse-MoE su eventi tokenizzati per campo (JAX/Flax).

Differenze rispetto alla bozza di Gemini (`model_v3_moe.py`), tutte motivate da un difetto verificato:

1. **Dispatch causale.** La bozza sceglieva, per ogni esperto, i top-C token della *sequenza intera*
   per punteggio del router (expert-choice). Se un esperto è sovra-sottoscritto, se il token t viene
   scartato dipende dai punteggi dei token t+1.. : informazione dal futuro nel passato, in training e
   in scoring. Qui la priorità è la posizione (i primi C token assegnati all'esperto vincono): il
   destino del token t dipende solo dai token <= t. `tests/test_model_v3.py` lo verifica perturbando il
   futuro e controllando che i logit passati non cambino.
2. **LUT della rete corretta.** La bozza trattava `port_class` (= 1 + porta) come se fosse la porta:
   fuori di uno per le porte note (NTP, SSH, HTTPS finivano nel bucket sbagliato o in uno grossolano).
3. **Somma, non media, di esperto condiviso e routed** (come DeepSeek-MoE): la media 0.5/0.5 dimezzava
   il contributo di entrambi senza motivo e accoppiava la scala dell'uscita al numero di esperti attivi.
4. **Contesto di processo opzionale** (`ctx_vocab > 0`): comm del processo *padre*, come embedding
   costante su tutta la finestra. Le coppie padre->figlio mai viste sono il segnale che porta THEIA da
   0,872 a 0,937 (P1); qui il modello può usarle come condizionamento, invece di sentirle solo dallo
   scorer. Resta un'ipotesi da validare con ablazione (piano E3).
5. **Domain dropout** (nel trainer): `domain_id` viene sostituito da `unknown` con probabilità p, così il
   modello funziona su un host di dominio ignoto e non impara scorciatoie legate al solo dominio.
6. **Eval senza scarti**: in `deterministic` la capacità è L, nessun token viene mai scartato.

I moduli di calcolo (attenzione, softmax, router, scatter) sono in fp32 dove serve; i pesi restano fp32.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..tokenizer import BASE, NONE, PORT_CLASSES, N_FAM

try:
    import jax
    import jax.numpy as jnp
    import flax.linen as nn
    HAS_JAX = True
except ImportError:  # pragma: no cover
    HAS_JAX = False

V3_FIELDS = (
    "event", "dt", "ret", "pdir", "pleaf",
    "net_fam", "net_port",
    "flags", "comm", "uid", "ns", "tgt",
)
OPTIONAL_V3 = ("flags", "net_fam", "net_port", "ns", "pdir", "pleaf", "tgt")
V3_WEIGHTS = {
    "event": 1.0, "dt": 0.25, "ret": 0.5, "pdir": 0.6, "pleaf": 0.6,
    "net_fam": 0.4, "net_port": 0.5, "flags": 0.6, "comm": 0.4,
    "uid": 0.35, "ns": 0.35, "tgt": 0.35,
}

# ---------------------------------------------------------------------------------------------
# net (famiglia x classe di porta) -> (net_fam, net_port)
#   net = BASE + fam * PORT_CLASSES + pc,  pc = port_class(porta):
#       0 = nessuna porta, 1 + p per p < 1024, 1025 + k per 1024 <= p < 49152 (k = min(16, bit_length)),
#       1042 = effimera.
# ---------------------------------------------------------------------------------------------
KEY_PORTS = (
    21, 22, 23, 25, 53, 67, 68, 69, 80, 110, 111, 123, 135, 137, 138, 139, 143, 161, 389, 443,
    445, 465, 514, 587, 636, 873, 993, 995,
)
_PORT_NONE = BASE                                   # slot "nessuna porta"
_PORT_KEY0 = BASE + 1                               # 28 porte note
_PORT_COARSE0 = _PORT_KEY0 + len(KEY_PORTS)         # 16 bucket p // 64 per le altre porte < 1024
_PORT_REG0 = _PORT_COARSE0 + 16                     # 17 classi registrate (log2)
_PORT_EPHEM = _PORT_REG0 + 17
NET_PORT_SIZE = _PORT_EPHEM + 1
NET_FAM_SIZE = BASE + N_FAM

DOMAIN_IDS = {"pad": 0, "unknown": 1, "beth": 2, "darpa_tc_e3_theia": 3, "dongting": 4, "sgym": 5}
N_DOMAINS = 8


def build_net_luts(net_vocab_size: int = BASE + N_FAM * PORT_CLASSES):
    """LUT esatta net_id v1 -> (net_fam, net_port) con la semantica reale di `port_class`."""
    fam_lut = np.zeros(net_vocab_size, dtype=np.int32)
    port_lut = np.zeros(net_vocab_size, dtype=np.int32)
    key_slot = {p: _PORT_KEY0 + i for i, p in enumerate(KEY_PORTS)}
    for nid in range(net_vocab_size):
        if nid < BASE:
            fam_lut[nid] = nid
            port_lut[nid] = nid
            continue
        fam, pc = divmod(nid - BASE, PORT_CLASSES)
        fam_lut[nid] = BASE + fam
        if pc == 0:
            port_lut[nid] = _PORT_NONE
        elif pc <= 1024:
            p = pc - 1
            port_lut[nid] = key_slot.get(p, _PORT_COARSE0 + min(15, p // 64))
        elif pc < 1025 + 17:
            port_lut[nid] = _PORT_REG0 + (pc - 1025)
        else:
            port_lut[nid] = _PORT_EPHEM
    return fam_lut, port_lut


def convert_tokens_v1_to_v3(tokens_v1: np.ndarray, fam_lut: np.ndarray, port_lut: np.ndarray) -> np.ndarray:
    """[W, L, 11] token v1 -> [W, L, 12] token v3 (campo `net` fattorizzato in famiglia e porta)."""
    net_col = tokens_v1[..., 5]
    return np.concatenate([
        tokens_v1[..., :5],
        fam_lut[net_col][..., None],
        port_lut[net_col][..., None],
        tokens_v1[..., 6:],
    ], axis=-1).astype(np.int32)


@dataclass(frozen=True)
class V3MoEConfig:
    vocab_sizes: dict = field(default_factory=dict)
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    n_experts: int = 8
    top_k: int = 2
    d_expert: int = 512
    capacity_factor: float = 1.5
    n_domains: int = N_DOMAINS
    ctx_vocab: int = 0            # 0: nessun contesto padre; >0: dimensione del vocabolario comm
    max_len: int = 256
    rope_theta: float = 10000.0
    dropout: float = 0.08
    dtype: str = "float32"
    aux_balance_weight: float = 0.02
    aux_z_weight: float = 0.001

    def scaled(self, **kw) -> "V3MoEConfig":
        return replace(self, **kw)


def estimate_v3_params(cfg: V3MoEConfig) -> dict[str, int]:
    """Conteggio analitico; `tests/test_model_v3.py` lo confronta con il conteggio esatto di `init`."""
    D, H, E = cfg.d_model, cfg.d_expert, cfg.n_experts
    Dh = D // cfg.n_heads
    D_kv = cfg.n_kv_heads * Dh
    attn = D * D + 2 * D * D_kv + D * D                    # q, k, v, o
    shared = 3 * D * H
    routed = E * 3 * D * H
    router = D * E
    norms = 2 * D
    trunk_total = cfg.n_layers * (attn + shared + routed + router + norms) + D
    trunk_active = cfg.n_layers * (attn + shared + cfg.top_k * 3 * D * H + router + norms) + D
    vs = cfg.vocab_sizes
    emb = sum(vs[f] * D for f in V3_FIELDS) + cfg.n_domains * D + cfg.ctx_vocab * D
    heads = 2 * D * D + 2 * sum(vs[f] for f in V3_FIELDS) + len(OPTIONAL_V3) * (D + 1)
    return {"trunk_total": trunk_total, "trunk_active": trunk_active,
            "embeddings": emb, "heads": heads,
            "total": trunk_total + emb + heads, "active_per_token": trunk_active + emb + heads}


if HAS_JAX:
    class RMSNorm(nn.Module):
        eps: float = 1e-6
        dtype: Any = jnp.float32

        @nn.compact
        def __call__(self, x):
            xf = x.astype(jnp.float32)
            scale = self.param("scale", nn.initializers.ones, (x.shape[-1],))
            rms = jnp.sqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
            return ((xf / rms) * scale).astype(self.dtype)

    def apply_rope(q, k, theta: float = 10000.0):
        L, Dh = q.shape[1], q.shape[3]
        half = Dh // 2
        freqs = 1.0 / (theta ** (jnp.arange(0, half, dtype=jnp.float32) / half))
        ang = jnp.einsum("l,d->ld", jnp.arange(L, dtype=jnp.float32), freqs)[None, :, None, :]
        cos, sin = jnp.cos(ang).astype(q.dtype), jnp.sin(ang).astype(q.dtype)

        def rot(x):
            x1, x2 = x[..., :half], x[..., half:]
            return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

        return rot(q), rot(k)

    class SharedPlusRoutedMoE(nn.Module):
        """1 esperto SwiGLU sempre attivo + E esperti routed top-k, dispatch a capacità statica CAUSALE."""
        cfg: V3MoEConfig

        @nn.compact
        def __call__(self, x, valid, deterministic: bool):
            c = self.cfg
            dt = jnp.dtype(c.dtype)
            B, L, D = x.shape
            E, H = c.n_experts, c.d_expert
            proj_init = nn.initializers.normal(0.02)
            res_init = nn.initializers.normal(0.02 / math.sqrt(2.0 * c.n_layers))

            sh_g = nn.Dense(H, use_bias=False, dtype=dt, kernel_init=proj_init, name="sh_gate")(x)
            sh_u = nn.Dense(H, use_bias=False, dtype=dt, kernel_init=proj_init, name="sh_up")(x)
            sh_out = nn.Dense(D, use_bias=False, dtype=dt, kernel_init=res_init, name="sh_down")(nn.silu(sh_g) * sh_u)

            logits = nn.Dense(E, use_bias=False, dtype=jnp.float32,
                              kernel_init=nn.initializers.normal(0.01), name="router")(x.astype(jnp.float32))
            probs = jax.nn.softmax(logits, axis=-1)
            router_ent = -jnp.sum(probs * jnp.log(jnp.maximum(probs, 1e-9)), axis=-1)

            top_vals, top_idx = jax.lax.top_k(probs, c.top_k)
            top_w = top_vals / jnp.maximum(jnp.sum(top_vals, axis=-1, keepdims=True), 1e-9)

            vm = valid.astype(jnp.float32)
            denom = jnp.maximum(vm.sum(), 1.0)
            onehot = jax.nn.one_hot(top_idx, E, dtype=jnp.float32)                 # (B,L,K,E)
            f_i = jnp.sum(onehot.sum(axis=-2) / float(c.top_k) * vm[..., None], axis=(0, 1)) / denom
            p_i = jnp.sum(probs * vm[..., None], axis=(0, 1)) / denom
            balance = float(E) * jnp.sum(f_i * p_i)
            lse = jax.scipy.special.logsumexp(logits, axis=-1)
            z_loss = jnp.sum(lse * lse * vm) / denom
            aux = c.aux_balance_weight * balance + c.aux_z_weight * z_loss

            gate = jnp.sum(onehot * top_w[..., None], axis=-2) * vm[..., None]   # (B,L,E), 0 se non assegnato

            W_gate = self.param("exp_gate", proj_init, (E, D, H)).astype(dt)
            W_up = self.param("exp_up", proj_init, (E, D, H)).astype(dt)
            W_down = self.param("exp_down", res_init, (E, H, D)).astype(dt)

            # Capacità: in training C = ceil(CF*L*K/E); in eval C = L (nessun token scartato).
            cap = L if deterministic else min(L, max(8, int(math.ceil(c.capacity_factor * L * c.top_k / float(E)))))
            gate_T = jnp.swapaxes(gate, 1, 2)                                     # (B,E,L)
            assigned = gate_T > 0.0
            # priorità = posizione invertita: vincono i token PIU' PRECOCI => dispatch causale.
            prio = jnp.where(assigned, (L - jnp.arange(L))[None, None, :], 0)
            top_prio, tok_ids = jax.lax.top_k(prio, cap)                          # (B,E,C)
            slot_gate = jnp.take_along_axis(gate_T, tok_ids, axis=-1) * (top_prio > 0)

            x_disp = jax.vmap(lambda xb, ib: xb[ib])(x, tok_ids)                  # (B,E,C,D)
            g = jnp.einsum("becd,edh->bech", x_disp, W_gate)
            u = jnp.einsum("becd,edh->bech", x_disp, W_up)
            y = jnp.einsum("bech,ehd->becd", nn.silu(g) * u, W_down)
            y = y.astype(jnp.float32) * slot_gate[..., None]

            def _scatter(yb, ib):
                return jnp.zeros((L, D), jnp.float32).at[ib.reshape(-1)].add(yb.reshape(-1, D))

            routed = jax.vmap(_scatter)(y, tok_ids).astype(dt)
            out = sh_out + routed
            return nn.Dropout(c.dropout)(out, deterministic=deterministic), aux, router_ent

    class GQAMoEBlock(nn.Module):
        cfg: V3MoEConfig

        @nn.compact
        def __call__(self, x, mask, valid, deterministic: bool):
            c = self.cfg
            dt = jnp.dtype(c.dtype)
            Dh = c.d_model // c.n_heads
            n_rep = c.n_heads // c.n_kv_heads
            proj_init = nn.initializers.normal(0.02)
            res_init = nn.initializers.normal(0.02 / math.sqrt(2.0 * c.n_layers))

            h = RMSNorm(dtype=dt, name="ln1")(x)
            q = nn.DenseGeneral((c.n_heads, Dh), use_bias=False, dtype=dt, kernel_init=proj_init, name="q")(h)
            k = nn.DenseGeneral((c.n_kv_heads, Dh), use_bias=False, dtype=dt, kernel_init=proj_init, name="k")(h)
            v = nn.DenseGeneral((c.n_kv_heads, Dh), use_bias=False, dtype=dt, kernel_init=proj_init, name="v")(h)
            q, k = apply_rope(q, k, theta=c.rope_theta)
            if n_rep > 1:
                k, v = jnp.repeat(k, n_rep, axis=2), jnp.repeat(v, n_rep, axis=2)
            lg = jnp.einsum("blhd,bshd->bhls", q.astype(jnp.float32), k.astype(jnp.float32)) / math.sqrt(Dh)
            lg = jnp.where(mask, lg, -1e9)
            w = nn.Dropout(c.dropout)(jax.nn.softmax(lg, axis=-1).astype(dt), deterministic=deterministic)
            o = jnp.einsum("bhls,bshd->blhd", w, v)
            o = nn.DenseGeneral(c.d_model, axis=(-2, -1), use_bias=False, dtype=dt, kernel_init=res_init, name="o")(o)
            x = x + nn.Dropout(c.dropout)(o, deterministic=deterministic)

            h2 = RMSNorm(dtype=dt, name="ln2")(x)
            m, aux, ent = SharedPlusRoutedMoE(c, name="moe")(h2, valid, deterministic)
            return x + m, aux, ent

    class SentinelStageAV3MoE(nn.Module):
        cfg: V3MoEConfig

        @nn.compact
        def __call__(self, tokens, valid, domain_ids=None, ctx_ids=None, deterministic: bool = True):
            c = self.cfg
            dt = jnp.dtype(c.dtype)
            B, L, _ = tokens.shape
            emb_init = nn.initializers.normal(0.02)

            x = jnp.zeros((B, L, c.d_model), jnp.float32)
            emb = {}
            for i, f in enumerate(V3_FIELDS):
                W = self.param(f"emb_{f}", emb_init, (c.vocab_sizes[f], c.d_model))
                emb[f] = W
                x = x + W[tokens[:, :, i]]
            W_dom = self.param("emb_domain", emb_init, (c.n_domains, c.d_model))
            if domain_ids is None:
                domain_ids = jnp.full((B,), DOMAIN_IDS["unknown"], dtype=jnp.int32)
            x = x + W_dom[domain_ids][:, None, :]
            n_terms = len(V3_FIELDS) + 1
            if c.ctx_vocab > 0:
                W_ctx = self.param("emb_ctx", emb_init, (c.ctx_vocab, c.d_model))
                if ctx_ids is None:
                    ctx_ids = jnp.full((B,), NONE, dtype=jnp.int32)
                x = x + W_ctx[ctx_ids][:, None, :]
                n_terms += 1
            x = nn.Dropout(c.dropout)((x / math.sqrt(float(n_terms))), deterministic=deterministic).astype(dt)

            causal = nn.make_causal_mask(jnp.ones((B, L), bool))
            mask = nn.combine_masks(causal, nn.make_attention_mask(valid, valid))

            aux_tot = jnp.array(0.0, jnp.float32)
            ent_sum = jnp.zeros((B, L), jnp.float32)
            for i in range(c.n_layers):
                x, a, e = GQAMoEBlock(c, name=f"block_{i}")(x, mask, valid, deterministic)
                aux_tot, ent_sum = aux_tot + a, ent_sum + e

            xf = RMSNorm(dtype=jnp.float32, name="ln_f")(x)
            orth = nn.initializers.orthogonal()
            h_next = nn.Dense(c.d_model, use_bias=False, dtype=jnp.float32, kernel_init=orth, name="proj_next")(xf)
            h_recon = nn.Dense(c.d_model, use_bias=False, dtype=jnp.float32, kernel_init=orth, name="proj_recon")(xf)

            nxt, rec, gates = {}, {}, {}
            for f in V3_FIELDS:
                V = c.vocab_sizes[f]
                bn = self.param(f"next_{f}_bias", nn.initializers.zeros, (V,))
                br = self.param(f"recon_{f}_bias", nn.initializers.zeros, (V,))
                nxt[f] = jnp.einsum("bld,vd->blv", h_next, emb[f]) + bn
                rec[f] = jnp.einsum("bld,vd->blv", h_recon, emb[f]) + br
                if f in OPTIONAL_V3:
                    gates[f] = nn.Dense(1, dtype=jnp.float32, name=f"gate_next_{f}")(h_next)[..., 0]
            return nxt, rec, gates, aux_tot / float(c.n_layers), ent_sum / float(c.n_layers)
