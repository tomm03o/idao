"""Il campo in JAX: la fisica di `velmind.field.FieldChannel` per il nucleo v2.

    y_j(t) = Σ_i a_ij ⊙ x_i(t - d_ij / v) + n_j
    a_ij[b] = τ_ij[b] · s_j[b] / (1 + (d_ij / r0)^2)        (aria, lobo omnidirezionale β = 0)
    τ_ij[b] = exp(-(L_acqua · w_b + L_roccia · r_b))          (assorbimento per banda lungo il segmento)
    E = α · Σ ||x||²                                          (costo in energia per chi parla)

Come in velmind: ritardo round(d / v) tick, superposizione d'aria con un solo
rumore per ascoltatore, sorgente dominante → indizio di direzione se SNR ≥ 1 e
quota ≥ 0.4; contatto (d ≤ 1.5) senza attenuazione né ritardo, un segnale per
sorgente con rumore ridotto. L'integrale sul segmento usa K campioni a punto
medio (velmind usa passo ≤ 0.5 celle; qui K fisso, passo ≤ raggio/K): il
terreno del mondo è a grandi regioni (mare, fiumi, roccia), quindi la
differenza è sotto il rumore del canale.

Controlli causali (stessi nomi di velmind): `none`, `silent` (nessuna
emissione né ricezione, costo zero), `scrambled` (i segnali ricevuti sono
permutati tra gli ascoltatori che hanno sentito qualcosa), `random_speaker`
(frame sostituiti da rumore gaussiano della stessa norma).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct

from vel.config import FieldConfig as WorldFieldConfig

from .spatial import COMPASS, wrap_angle

N_BANDS, N_COMP = 8, 4
FRAME_DIM = N_BANDS * N_COMP
N_HEARD = 4            # 1 aria + fino a 3 sorgenti a contatto (EncoderConfig.max_heard)
N_HMETA = 6            # aria, contatto, log1p potenza, ha indizio, sin, cos
CONTROLS = ("none", "silent", "scrambled", "random_speaker")


@dataclass(frozen=True)
class ChannelConfig:
    r0: float = 6.0
    v: float = 8.0
    alpha: float = 5e-5            # VEL_ALPHA di velmind.habitat
    contact_range: float = 1.5
    contact_noise_factor: float = 0.1
    cutoff_threshold: float = 0.02
    min_gain: float = 1e-4
    hint_min_snr: float = 1.0
    hint_min_share: float = 0.4
    noise_sigma: float = 0.05      # AgentState.noise_sigma del mondo
    frames: int = 2                # say_frames del nucleo
    line_samples: int = 24
    control: str = "none"

    def __post_init__(self) -> None:
        if self.control not in CONTROLS:
            raise ValueError(f"control in {CONTROLS}")

    @property
    def radius(self) -> float:
        return self.r0 * math.sqrt(1.0 / self.cutoff_threshold - 1.0)

    @property
    def max_delay(self) -> int:
        return int(math.floor(self.radius / self.v + 0.5))


@struct.dataclass
class FieldState:
    acc: jax.Array    # (D, N, T, 32) segnali d'aria in volo, per tick d'arrivo (anello)
    dpow: jax.Array   # (D, N) potenza della sorgente dominante
    dbear: jax.Array  # (D, N) direzione mondo verso la sorgente dominante
    # ultimo insieme ascoltato dall'ultima decisione (come _RT.heard nel nucleo)
    h_frames: jax.Array  # (N, H, T, 32)
    h_meta: jax.Array    # (N, H, 6)
    h_mask: jax.Array    # (N, H)

    @staticmethod
    def init(cc: ChannelConfig, N: int) -> "FieldState":
        D, T = cc.max_delay + 1, cc.frames
        return FieldState(acc=jnp.zeros((D, N, T, FRAME_DIM)), dpow=jnp.zeros((D, N)), dbear=jnp.zeros((D, N)),
                          h_frames=jnp.zeros((N, N_HEARD, T, FRAME_DIM)), h_meta=jnp.zeros((N, N_HEARD, N_HMETA)),
                          h_mask=jnp.zeros((N, N_HEARD), bool))


def _band_vectors(wf: WorldFieldConfig):
    return jnp.asarray(wf.water_attenuation, jnp.float32), jnp.asarray(wf.rock_attenuation, jnp.float32)


def transmission(cc: ChannelConfig, wf: WorldFieldConfig, water, rock, y, x):
    """τ (N_sp, N_li, 8) lungo i segmenti tra centri di cella (velmind usa x+0.5, y+0.5)."""
    K = cc.line_samples
    n = water.shape[0]
    f = (jnp.arange(K, dtype=jnp.float32) + 0.5) / K
    yf, xf = y.astype(jnp.float32) + 0.5, x.astype(jnp.float32) + 0.5
    dy = yf[None, :] - yf[:, None]
    dx = xf[None, :] - xf[:, None]
    d = jnp.sqrt(dy * dy + dx * dx)
    sy = jnp.clip(jnp.floor(yf[:, None, None] + dy[..., None] * f), 0, n - 1).astype(jnp.int32)
    sx = jnp.clip(jnp.floor(xf[:, None, None] + dx[..., None] * f), 0, n - 1).astype(jnp.int32)
    step = d / K
    Lw = water[sy, sx].astype(jnp.float32).sum(-1) * step
    Lr = rock[sy, sx].astype(jnp.float32).sum(-1) * step
    wa, ra = _band_vectors(wf)
    return jnp.exp(-(Lw[..., None] * wa + Lr[..., None] * ra)), d, dy, dx


def emit_receive(cc: ChannelConfig, wf: WorldFieldConfig, fs: FieldState, statics, alive, y, x, heading, sens,
                 tx_gain, speak, frames, decide, key, tick):
    """Un tick del canale: emissione (solo dove `speak`), consegna di ciò che arriva
    ora, aggiornamento della memoria d'ascolto. `decide` svuota la memoria prima
    della consegna (la decisione di questo tick l'ha già letta).

    Restituisce (stato, costo energetico per agente)."""
    N = alive.shape[0]
    D = cc.max_delay + 1
    T = cc.frames
    k_rs, k_air, k_touch, k_perm = jax.random.split(key, 4)
    X = frames.reshape(N, T, N_BANDS, N_COMP) * tx_gain[:, None, None, None]
    speaking = speak & alive & (cc.control != "silent")
    if cc.control == "random_speaker":
        g = jax.random.normal(k_rs, X.shape)
        norm = jnp.sqrt((X ** 2).sum((1, 2, 3), keepdims=True))
        X = g * norm / jnp.maximum(jnp.sqrt((g ** 2).sum((1, 2, 3), keepdims=True)), 1e-9)
    cost = jnp.where(speaking, cc.alpha * (X ** 2).sum((1, 2, 3)), 0.0)
    X = jnp.where(speaking[:, None, None, None], X, 0.0)
    band_e = (X ** 2).sum((1, 3))                                      # (N, 8)

    tau, d, dy, dx = transmission(cc, wf, statics.water, statics.rock, y, x)
    pair = speaking[:, None] & alive[None, :] & ~jnp.eye(N, dtype=bool) & (d <= cc.radius)
    contact = pair & (d <= cc.contact_range)
    air = pair & ~contact
    att = 1.0 / (1.0 + (d / cc.r0) ** 2)
    a_air = jnp.where(air[..., None], att[..., None] * tau * sens[None, :, :], 0.0)       # (S, L, 8)
    a_air = jnp.where((a_air.max(-1, keepdims=True) >= cc.min_gain), a_air, 0.0)
    delay = jnp.floor(d / cc.v + 0.5).astype(jnp.int32)
    ang = jnp.arctan2(-dy, dx)                    # angolo mondo da chi parla a chi ascolta
    power = (band_e[:, None, :] * a_air ** 2).sum(-1)                  # (S, L)

    acc, dpow, dbear = fs.acc, fs.dpow, fs.dbear
    for dl in range(D):
        m = (delay == dl) & (power > 0)
        A = jnp.where(m[..., None], a_air, 0.0)
        add = jnp.einsum("slb,stbc->ltbc", A, X).reshape(N, T, FRAME_DIM)
        pw = jnp.where(m, power, 0.0)
        best = jnp.argmax(pw, axis=0)
        bp = pw.max(0)
        bb = wrap_angle(ang[best, jnp.arange(N)] + jnp.pi)
        slot = (tick + dl) % D
        better = bp > dpow[slot]
        acc = acc.at[slot].add(add)
        dbear = dbear.at[slot].set(jnp.where(better, bb, dbear[slot]))
        dpow = dpow.at[slot].set(jnp.maximum(bp, dpow[slot]))

    # --- consegna dell'aria arrivata ora ----------------------------------
    now = tick % D
    a_now = acc[now]
    tot = (a_now ** 2).sum((1, 2))
    got_air = alive & (tot > 0)
    sig = cc.noise_sigma
    y_air = a_now + sig * jax.random.normal(k_air, a_now.shape)
    snr = dpow[now] / (T * FRAME_DIM * sig ** 2)
    share = jnp.where(tot > 0, dpow[now] / jnp.maximum(tot, 1e-12), 0.0)
    hint = (snr >= cc.hint_min_snr) & (share >= cc.hint_min_share) & (dpow[now] > 0)
    rel = wrap_angle(dbear[now] - COMPASS[heading])
    air_meta = jnp.stack([jnp.ones(N), jnp.zeros(N), jnp.log1p(tot), hint.astype(jnp.float32),
                          jnp.where(hint, jnp.sin(rel), 0.0), jnp.where(hint, jnp.cos(rel), 0.0)], -1)
    acc = acc.at[now].set(0.0)
    dpow = dpow.at[now].set(0.0)

    # --- contatto: un segnale per sorgente, i 3 più forti --------------------
    a_c = jnp.where(contact[..., None], sens[None, :, :], 0.0)                         # (S, L, 8)
    cpow = jnp.where(contact, (band_e[:, None, :] * a_c ** 2).sum(-1), -1.0)          # (S, L)
    top_p, top_s = jax.lax.top_k(cpow.T, N_HEARD - 1)                                 # (L, 3)
    c_ok = top_p > 0
    cf = X[top_s] * a_c.transpose(1, 0, 2)[jnp.arange(N)[:, None], top_s][:, :, None, :, None]
    cf = cf.reshape(N, N_HEARD - 1, T, FRAME_DIM)
    cf = cf + sig * cc.contact_noise_factor * jax.random.normal(k_touch, cf.shape)
    cang = wrap_angle(ang[top_s, jnp.arange(N)[:, None]] + jnp.pi - COMPASS[heading][:, None])
    c_meta = jnp.stack([jnp.zeros_like(top_p), jnp.ones_like(top_p), jnp.log1p(jnp.maximum(top_p, 0.0)),
                        jnp.ones_like(top_p), jnp.sin(cang), jnp.cos(cang)], -1)

    frames_new = jnp.concatenate([y_air[:, None], cf], 1)
    meta_new = jnp.concatenate([air_meta[:, None], c_meta], 1)
    mask_new = jnp.concatenate([got_air[:, None], c_ok & alive[:, None]], 1)
    if cc.control == "silent":
        mask_new = jnp.zeros_like(mask_new)
    heard_any = mask_new.any(1)
    if cc.control == "scrambled":
        # permutazione casuale tra gli ascoltatori che hanno sentito qualcosa
        r = jax.random.uniform(k_perm, (N,))
        shuffled = jnp.argsort(jnp.where(heard_any, 0.0, 2.0) + r)          # chi ha sentito, in ordine casuale
        in_order = jnp.argsort(jnp.where(heard_any, 0, N) + jnp.arange(N))   # chi ha sentito, in ordine di slot
        src = jnp.zeros(N, jnp.int32).at[in_order].set(shuffled.astype(jnp.int32))
        frames_new, meta_new, mask_new = frames_new[src], meta_new[src], mask_new[src]

    # memoria: svuotata a ogni decisione, rimpiazzata quando arriva qualcosa
    keep_old = ~decide & ~heard_any
    hf = jnp.where(keep_old[:, None, None, None], fs.h_frames, jnp.where(heard_any[:, None, None, None], frames_new, 0.0))
    hm = jnp.where(keep_old[:, None, None], fs.h_meta, jnp.where(heard_any[:, None, None], meta_new, 0.0))
    hk = jnp.where(keep_old[:, None], fs.h_mask, mask_new & heard_any[:, None])
    hk = hk & alive[:, None]
    return FieldState(acc=acc, dpow=dpow, dbear=dbear, h_frames=hf, h_meta=hm, h_mask=hk), cost
