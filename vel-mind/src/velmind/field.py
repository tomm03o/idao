"""Il campo: mezzo fisico in cui viaggia la lingua dei Vel.

Implementa la fisica del documento di design (sezioni "Il campo" e "Lettura e
occultamento della mente"), vettorizzata per migliaia di agenti::

    y_j(t) = sum_i a_ij (.) x_i(t - d_ij / v) + n_j
    a_ij[b] = g_i(theta_ij) * tau_ij[b] * s_j[b] / (1 + (d_ij / r0)^2)
    g_i(theta) = (1 - beta_i) + beta_i * max(cos(theta - theta_i), 0)^p
    n_j ~ N(0, sigma_j^2 I)
    E_parola = alpha * sum_t ||x_t||^2          (costo energetico, per il mondo)
    z_i = eps_i * (P_i h + Q_i u)                (emanazione involontaria)

Scelte esplicite (dove il documento lascia gradi di libertà)
------------------------------------------------------------
* **Lobo di emissione.** ``cos`` è troncato a 0 (``max(cos, 0)^p``): per ``p``
  dispari il coseno negativo invertirebbe la fase del segnale dietro chi parla,
  per ``p`` pari darebbe un lobo posteriore speculare. Con il troncamento il
  lobo è unico e ``p`` qualsiasi (anche non intero) è ammesso. Con ``beta=1``
  dietro chi parla il guadagno è esattamente 0; con ``beta=0`` è omnidirezionale.
* **Potenza di emissione.** ``AgentState.tx_gain`` scala l'*ampiezza* dei frame;
  il costo energetico è calcolato sui frame effettivamente emessi
  (già scalati). Il documento dice che sussurrare a uno solo costa di più:
  ``E`` è moltiplicato per ``1 + beam_cost * beta`` (``beam_cost=0`` riproduce
  esattamente ``alpha * sum ||x||^2``).
* **Ritardo.** ``round(d / v)`` tick (mezzo-in-su). Un segnale emesso al tick
  ``t`` arriva a ``t + ritardo``; con ritardo 0 è ricevibile nello stesso tick
  dopo ``emit``. I frame di più emittenti si sovrappongono *per indice di frame*
  (il frame k di A si somma al frame k di B).
* **Un solo segnale d'aria per ascoltatore e tick**: la superposizione
  rumorosa ``y_j`` (rumore aggiunto una volta sola). La sorgente dominante in
  potenza dà ``source_hint`` (bearing relativo al corpo di chi ascolta); è
  ``None`` se il suo SNR è sotto ``hint_min_snr`` o se contribuisce a meno di
  ``hint_min_share`` della potenza totale (segnale diffuso).
* **Contatto** (``d <= contact_range``): nessuna attenuazione di distanza né di
  terreno, nessun ritardo, rumore ``sigma * contact_noise_factor``, un
  ``HeardSignal(via="touch")`` per ciascuna sorgente a contatto. Le sorgenti a
  contatto sono escluse dal segnale d'aria. Vale anche per le emanazioni.
* **Emanazioni** (``z``, dimensione ``dz`` arbitraria, nessuna struttura a
  bande): viaggiano come il campo con attenuazione ``1/(1+(d/r0)^2)``,
  trasmissione di terreno e sensibilità *mediate sulle bande*, non
  direzionali. In aria si sommano in un unico vettore con rumore ``sigma_j``;
  a contatto una per sorgente col rumore ridotto.
* **Terreno.** Le celle sono quadrati unitari ``[i, i+1)``: si interroga
  ``band_absorption(i + 0.5, j + 0.5)`` (o, se esiste, il vettoriale
  ``band_absorption_many(xs, ys) -> [n, 8]``, molto più veloce). ``tau =
  exp(-integrale dell'assorbimento)`` con regola del punto medio a passo
  ``<= 0.5`` celle; gli indici di cella sono tagliati alla griglia
  ``trace_grid`` (= dimensioni del mondo). L'assorbimento per cella è in cache
  e riletto ogni ``terrain_cache_ticks`` tick (0 = terreno statico).
* **BLAS.** I prodotti densi del canale sono piccoli: con più thread BLAS e CPU
  condivisa diventano 10-50x più lenti. Se ``threadpoolctl`` è installato il
  canale li esegue con ``blas_threads=1``; altrimenti impostare
  ``OPENBLAS_NUM_THREADS=1`` (o ``OMP_NUM_THREADS=1``) nel processo del mondo.
* **Tracce chimiche**: griglia densa ``[W, H, 32]``, decadimento esponenziale
  ``exp(-trace_decay * dt)`` applicato in modo pigro (O(1) per tick). Si leggono
  nella cella di chi ascolta (peso 1) e nelle 8 adiacenti
  (``trace_neighbor_weight``); chi scrive legge anche la propria traccia.
* **Rumore deterministico e indipendente dall'ordine**: generatore a contatore
  (SplitMix64 + Box-Muller) con chiave ``(seed, tick, flusso, ascoltatore,
  sorgente)``; nessuno stato globale, quindi l'ordine di chiamata non conta.
* **Larve**: partecipano fisicamente come gli adulti (che le larve non sappiano
  ancora usare il campo è appreso dalla mente, non imposto dal canale). I morti
  (``alive=False``) non emettono né ricevono.
* **Ring buffer**: i segnali in volo sono indicizzati per tick di arrivo; i
  tick già scaduti vengono scartati a ogni ``receive`` e la profondità massima
  è ``ceil(raggio_taglio / v)`` tick, quindi la memoria è limitata.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .schema import (
    FRAME_DIM,
    N_BANDS,
    N_COMP,
    AgentState,
    HeardSignal,
    TerrainMedium,
    TraceWrite,
    Utterance,
)

__all__ = [
    "FieldConfig",
    "FieldChannel",
    "EmanationSignal",
    "make_emanation_matrices",
    "emanation",
    "emanation_leak_fraction",
]

try:  # opzionale: non è una dipendenza. Senza, usare OPENBLAS_NUM_THREADS=1 nel processo del mondo.
    from threadpoolctl import threadpool_limits as _threadpool_limits
except Exception:  # pragma: no cover - dipende dall'ambiente
    _threadpool_limits = None

# flussi di rumore indipendenti
_S_AIR, _S_TOUCH, _S_EMA_AIR, _S_EMA_TOUCH, _S_TRACE = 0, 1, 2, 3, 4


# --------------------------------------------------------------------------
# Rumore a contatore (deterministico, vettorizzato)
# --------------------------------------------------------------------------
_G1 = np.uint64(0x9E3779B97F4A7C15)
_G2 = np.uint64(0xC2B2AE3D27D4EB4F)
_G3 = np.uint64(0x165667B19E3779F9)
_G4 = np.uint64(0x27D4EB2F165667C5)
_G5 = np.uint64(0xD6E8FEB86659FD93)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_TWO53 = float(1 << 53)


def _u64(v: int) -> np.ndarray:
    return np.array([int(v) & 0xFFFFFFFFFFFFFFFF], dtype=np.uint64)


def _mix64(x: np.ndarray) -> np.ndarray:
    """Finalizzatore SplitMix64 (x: array uint64)."""
    x = x ^ (x >> np.uint64(30))
    x = x * _M1
    x = x ^ (x >> np.uint64(27))
    x = x * _M2
    return x ^ (x >> np.uint64(31))


def _counter_normals(seed: int, tick: int, stream: int, a: np.ndarray, b: np.ndarray | int, n: int) -> np.ndarray:
    """N(0,1) di forma ``[R, n]``, funzione pura di (seed, tick, stream, a[r], b[r])."""
    a = np.atleast_1d(np.asarray(a, dtype=np.int64)).astype(np.uint64)
    b_arr = np.broadcast_to(np.asarray(b, dtype=np.int64), a.shape).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = _mix64(_u64(seed))
        h = _mix64(h + _u64(tick) * _G1)
        h = _mix64(h + _u64(stream) * _G2)
        h1 = _mix64(h + a * _G3 + b_arr * _G4)  # [R]
        m = (n + 1) // 2
        k = np.arange(m, dtype=np.uint64)
        c1 = (np.uint64(2) * k + np.uint64(1)) * _G5
        c2 = (np.uint64(2) * k + np.uint64(2)) * _G5
        x1 = _mix64(h1[:, None] + c1[None, :])
        x2 = _mix64(h1[:, None] + c2[None, :])
    u1 = ((x1 >> np.uint64(11)).astype(np.float64) + 0.5) / _TWO53
    u2 = (x2 >> np.uint64(11)).astype(np.float64) / _TWO53
    r = np.sqrt(-2.0 * np.log(u1))
    ang = 2.0 * math.pi * u2
    z = np.concatenate([r * np.cos(ang), r * np.sin(ang)], axis=1)
    # z0 occupa le prime m colonne, z1 le seconde m: intercaliamo per avere
    # prefissi stabili (il rumore del frame t non dipende dalla lunghezza T)
    z = z.reshape(a.shape[0], 2, m).transpose(0, 2, 1).reshape(a.shape[0], 2 * m)
    return z[:, :n].astype(np.float32)


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# --------------------------------------------------------------------------
# Emanazione involontaria
# --------------------------------------------------------------------------
def make_emanation_matrices(agent_id: int, seed: int, d_model: int, d_state: int, dz: int) -> tuple[np.ndarray, np.ndarray]:
    """Matrici fisse ``P_i [dz, d_model]``, ``Q_i [dz, d_state]`` generate dal genoma.

    Deterministiche in ``(seed, agent_id)``; righe normalizzate in modo che una
    ``h`` a varianza unitaria dia una ``P h`` a varianza ~1 per componente.
    """
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(agent_id) & 0xFFFFFFFF, 0x454D414E])
    P = rng.standard_normal((dz, d_model)).astype(np.float32) / math.sqrt(max(d_model, 1))
    Q = rng.standard_normal((dz, d_state)).astype(np.float32) / math.sqrt(max(d_state, 1))
    return P, Q


def emanation(eps: float, P: np.ndarray, Q: np.ndarray, h: np.ndarray, u: np.ndarray) -> np.ndarray:
    """``z = eps * (P h + Q u)``."""
    return (float(eps) * (P @ np.asarray(h, dtype=np.float32) + Q @ np.asarray(u, dtype=np.float32))).astype(np.float32)


def emanation_leak_fraction(P: np.ndarray, v: np.ndarray) -> float:
    """Quota dell'energia di ``v`` che trapela, cioè la componente nello spazio
    delle righe di ``P`` (il resto sta nello spazio nullo ed è occultato)."""
    v = np.asarray(v, dtype=np.float64)
    nv = float(v @ v)
    if nv == 0.0:
        return 0.0
    Pd = np.asarray(P, dtype=np.float64)
    proj = Pd.T @ (np.linalg.pinv(Pd.T, rcond=1e-10) @ v)
    return float(np.clip((proj @ proj) / nv, 0.0, 1.0))


@dataclass
class EmanationSignal:
    vec: np.ndarray
    via: str  # "air" | "touch"
    power: float
    source_hint: float | None = None


# --------------------------------------------------------------------------
# Configurazione
# --------------------------------------------------------------------------
@dataclass
class FieldConfig:
    r0: float = 6.0  # scala di attenuazione (celle)
    v: float = 8.0  # velocità di propagazione (celle/tick)
    p: float = 2.0  # esponente del lobo di emissione
    alpha: float = 0.01  # energia per unità di ||x||^2
    beam_cost: float = 0.5  # sovraccosto del fascio: E *= 1 + beam_cost * beta
    base_noise: float = 0.0  # rumore ambientale (in quadratura con sigma_j)
    cutoff_threshold: float = 0.02  # ignora la sorgente dove 1/(1+(d/r0)^2) < soglia
    cutoff_radius: float | None = None  # se None, derivato da cutoff_threshold
    min_gain: float = 1e-4  # scarta le coppie con max_b a_ij[b] sotto soglia
    contact_range: float = 1.5  # distanza di contatto (celle)
    contact_noise_factor: float = 0.1  # fattore sul rumore a contatto
    hint_min_snr: float = 1.0  # SNR (potenza/elemento sul rumore) minimo per source_hint
    hint_min_share: float = 0.4  # quota minima di potenza della sorgente dominante
    trace_decay: float = 0.05  # costante di decadimento per tick (emivita ln2/trace_decay)
    trace_grid: tuple[int, int] = (256, 256)
    trace_neighbor_weight: float = 0.5
    trace_noise_factor: float = 0.5
    trace_floor: float = 1e-3  # norma minima di una traccia leggibile
    trace_alpha: float | None = None  # costo di scrittura; None -> alpha
    # ogni quanti tick rileggere l'assorbimento delle celle dal terreno (1 = ad ogni
    # tick; 0 = mai, terreno statico: usare invalidate_terrain_cache() se cambia)
    terrain_cache_ticks: int = 1
    seed: int = 0
    chunk_pairs: int = 4096  # coppie per blocco nell'integrazione del terreno
    # thread BLAS durante i prodotti densi del canale. Le matmul sono piccole
    # (~1 ms): con più thread e CPU condivisa il costo di sincronizzazione le
    # rende 10-50x più lente. Richiede threadpoolctl (opzionale); None = non toccare.
    blas_threads: int | None = 1

    def __post_init__(self) -> None:
        if self.r0 <= 0 or self.v <= 0:
            raise ValueError("r0 e v devono essere > 0")
        if not (0 < self.cutoff_threshold < 1):
            raise ValueError("cutoff_threshold in (0,1)")
        if self.contact_range < 0:
            raise ValueError("contact_range >= 0")

    @property
    def radius(self) -> float:
        if self.cutoff_radius is not None:
            return float(self.cutoff_radius)
        return self.r0 * math.sqrt(1.0 / self.cutoff_threshold - 1.0)

    @property
    def max_delay(self) -> int:
        return int(math.floor(self.radius / self.v + 0.5))


# --------------------------------------------------------------------------
# Strutture interne
# --------------------------------------------------------------------------
@dataclass
class _Snapshot:
    states: Mapping[int, AgentState]
    ids: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    sens: np.ndarray  # [N,8]
    sigma: np.ndarray  # rumore efficace (con base_noise)
    index: dict[int, int]
    id_order: np.ndarray
    id_sorted: np.ndarray
    # cell list
    order: np.ndarray
    skey: np.ndarray
    cx: np.ndarray
    cy: np.ndarray


@dataclass
class _Pairs:
    sp: np.ndarray  # indice nell'array degli emettitori
    li: np.ndarray  # indice nello snapshot (ascoltatore)
    d: np.ndarray
    ang: np.ndarray  # angolo emettitore -> ascoltatore (mondo)


class _Arrivals:
    """Segnali in volo, indicizzati per tick di arrivo (ring buffer su dict).

    Ogni record è ``(id ascoltatori [G], accumulatore [G,...], potenza della
    sorgente dominante [G], bearing ascoltatore->sorgente dominante [G])``; gli
    ascoltatori sono unici dentro un record."""

    def __init__(self) -> None:
        self.by_tick: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}

    def add(self, tick: int, listener: np.ndarray, acc: np.ndarray, dom_power: np.ndarray, dom_bearing: np.ndarray) -> None:
        self.by_tick.setdefault(int(tick), []).append((listener, acc, dom_power, dom_bearing))

    def pop(self, tick: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Record in arrivo a ``tick``; scarta quelli già scaduti."""
        recs = self.by_tick.pop(int(tick), [])
        for t in [t for t in self.by_tick if t < tick]:
            del self.by_tick[t]
        return recs

    def __len__(self) -> int:
        return sum(len(r[0]) for recs in self.by_tick.values() for r in recs)


def _merge_records(recs, snap: "_Snapshot"):
    """Somma i record per ascoltatore (indice nello snapshot, scartando i morti).

    Restituisce ``(ix [G], acc [G,...], dom_power [G], dom_bearing [G])`` oppure
    ``None``. Il merge è uno scatter-add su un array denso ``[N,...]``: i record
    hanno ascoltatori unici al loro interno, quindi non servono ``np.add.at``."""
    N = len(snap.ids)
    parts = []
    for lid, acc, dp, db in recs:
        ix = _lookup(snap, lid)
        ok = ix >= 0
        if not ok.all():
            ix, acc, dp, db = ix[ok], acc[ok], dp[ok], db[ok]
        if len(ix):
            parts.append((ix, acc, dp, db))
    if not parts:
        return None
    tail = tuple(max(p[1].shape[k] for p in parts) for k in range(1, parts[0][1].ndim))
    full = np.zeros((N,) + tail, dtype=np.float32)
    best = np.full(N, -1.0)
    bear = np.zeros(N)
    touched = np.zeros(N, dtype=bool)
    for ix, acc, dp, db in parts:
        sl = (ix,) + tuple(slice(0, n) for n in acc.shape[1:])
        full[sl] += acc
        upd = dp > best[ix]
        if upd.any():
            best[ix[upd]] = dp[upd]
            bear[ix[upd]] = db[upd]
        touched[ix] = True
    gix = np.flatnonzero(touched)
    return gix, full[gix], best[gix], bear[gix]


def _dense_group_matmul(Xb: np.ndarray, sp: np.ndarray, lg: np.ndarray, aT: np.ndarray, G: int) -> np.ndarray:
    """``out[b,g] = sum_{p: lg[p]=g} aT[b,p] * Xb[b, sp[p]]`` via matmul densa a blocchi.

    ``Xb [B,S,F]``, coppie ordinate per ``lg`` crescente. Molto più veloce di
    ``np.add.reduceat`` quando i gruppi sono piccoli (pochi ascoltatori per
    ritardo) e S moderato; la memoria della matrice densa è limitata a ~16 MB."""
    B, S, F = Xb.shape
    out = np.empty((B, G, F), dtype=np.float32)
    gmax = max(1, 4_000_000 // (B * S))
    for g0 in range(0, G, gmax):
        g1 = min(G, g0 + gmax)
        p0 = int(np.searchsorted(lg, g0, side="left"))
        p1 = int(np.searchsorted(lg, g1, side="left"))
        M = np.zeros((B, g1 - g0, S), dtype=np.float32)
        M[:, lg[p0:p1] - g0, sp[p0:p1]] = aT[:, p0:p1]
        out[:, g0:g1] = np.matmul(M, Xb)
    return out


def _dominant(power: np.ndarray, newg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per ogni gruppo (inizi segnati da ``newg``) indice della coppia più potente."""
    starts = np.flatnonzero(newg)
    gid = np.cumsum(newg) - 1
    maxg = np.maximum.reduceat(power, starts)
    cand = np.flatnonzero(power >= maxg[gid])
    first = cand[np.searchsorted(gid[cand], np.arange(len(starts)))]
    return starts, first


# --------------------------------------------------------------------------
# Canale
# --------------------------------------------------------------------------
class FieldChannel:
    """Canale fisico condiviso. Una istanza per mondo.

    Ciclo per tick: ``emit`` / ``emit_emanation`` / ``write_traces`` (anche vuoti)
    poi ``receive`` / ``receive_emanations``. ``states`` deve essere lo stesso
    oggetto passato alle chiamate dello stesso tick (la vista degli array è
    memorizzata nella cache per tick; ``invalidate()`` la azzera).
    """

    def __init__(self, cfg: FieldConfig | None = None, terrain: TerrainMedium | None = None):
        self.cfg = cfg or FieldConfig()
        self.terrain = terrain
        self._voice = _Arrivals()
        self._ema = _Arrivals()
        self._touch_voice: dict[int, list] = {}
        self._touch_ema: dict[int, list] = {}
        self._snap: _Snapshot | None = None
        self._snap_key: tuple[int, int] | None = None
        self._ab_grid: np.ndarray | None = None  # [W*H, 8] assorbimento per cella
        self._ab_known: np.ndarray | None = None  # [W*H] bool
        self._ab_stamp = 0
        # tracce
        self._tr_raw: np.ndarray | None = None
        self._tr_ref: int = 0
        self._tr_active = False

    # ---- utilità ---------------------------------------------------------
    def invalidate(self) -> None:
        self._snap = None
        self._snap_key = None

    def invalidate_terrain_cache(self) -> None:
        if self._ab_known is not None:
            self._ab_known[:] = False

    def in_flight(self) -> int:
        """Numero di gruppi (ascoltatore, tick di arrivo) in volo (diagnostica memoria)."""
        return len(self._voice) + len(self._ema)

    def _snapshot(self, tick: int, states: Mapping[int, AgentState]) -> _Snapshot:
        key = (tick, len(states))
        if self._snap is not None and self._snap_key == key and self._snap.states is states:
            return self._snap
        alive = [s for s in states.values() if s.alive]
        n = len(alive)
        ids = np.fromiter((s.agent_id for s in alive), dtype=np.int64, count=n)
        x = np.fromiter((s.x for s in alive), dtype=np.float64, count=n)
        y = np.fromiter((s.y for s in alive), dtype=np.float64, count=n)
        hd = np.fromiter((s.heading for s in alive), dtype=np.float64, count=n)
        sg = np.fromiter((s.noise_sigma for s in alive), dtype=np.float64, count=n)
        sens = np.empty((n, N_BANDS), dtype=np.float32)
        for i, s in enumerate(alive):
            sens[i] = s.band_sensitivity
        sigma = np.sqrt(sg**2 + self.cfg.base_noise**2)
        index = {int(a): i for i, a in enumerate(ids)}
        id_order = np.argsort(ids, kind="stable")
        R = max(self.cfg.radius, 1e-6)
        cx = np.floor(x / R).astype(np.int64)
        cy = np.floor(y / R).astype(np.int64)
        key_cell = _cell_key(cx, cy)
        order = np.argsort(key_cell, kind="stable")
        snap = _Snapshot(states, ids, x, y, hd, sens, sigma, index, id_order, ids[id_order], order, key_cell[order], cx, cy)
        self._snap, self._snap_key = snap, key
        return snap

    def _find_pairs(self, snap: _Snapshot, sp_idx: np.ndarray, radius: float) -> _Pairs:
        """Coppie (emettitore, ascoltatore) entro ``radius`` via cell list; esclude se stessi."""
        S = len(sp_idx)
        empty = _Pairs(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), np.empty(0))
        if S == 0 or len(snap.ids) == 0:
            return empty
        scx, scy = snap.cx[sp_idx], snap.cy[sp_idx]
        sps, lis = [], []
        ar = np.arange(S)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                k = _cell_key(scx + dx, scy + dy)
                lo = np.searchsorted(snap.skey, k, side="left")
                hi = np.searchsorted(snap.skey, k, side="right")
                cnt = hi - lo
                tot = int(cnt.sum())
                if tot == 0:
                    continue
                sp = np.repeat(ar, cnt)
                off = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                lis.append(snap.order[np.repeat(lo, cnt) + off])
                sps.append(sp)
        if not sps:
            return empty
        sp = np.concatenate(sps)
        li = np.concatenate(lis)
        spg = sp_idx[sp]
        dxv = snap.x[li] - snap.x[spg]
        dyv = snap.y[li] - snap.y[spg]
        d = np.hypot(dxv, dyv)
        keep = (d <= radius) & (li != spg)
        return _Pairs(sp[keep], li[keep], d[keep], np.arctan2(dyv[keep], dxv[keep]))

    # ---- terreno ---------------------------------------------------------
    def _query_cells(self, cells: np.ndarray) -> np.ndarray:
        """Assorbimento ``[U,8]`` per celle ``[U,2]`` (centro cella = indice + 0.5)."""
        terrain = self.terrain
        many = getattr(terrain, "band_absorption_many", None)
        if many is not None:
            return np.asarray(many(cells[:, 0] + 0.5, cells[:, 1] + 0.5), dtype=np.float32).reshape(len(cells), N_BANDS)
        out = np.empty((len(cells), N_BANDS), dtype=np.float32)
        for i, (cx, cy) in enumerate(cells.tolist()):
            out[i] = np.asarray(terrain.band_absorption(cx + 0.5, cy + 0.5), dtype=np.float32).reshape(N_BANDS)
        return out

    def _terrain_grid(self, tick: int) -> tuple[np.ndarray, np.ndarray]:
        W, H = self.cfg.trace_grid
        if self._ab_grid is None:
            self._ab_grid = np.zeros((W * H, N_BANDS), dtype=np.float32)
            self._ab_known = np.zeros(W * H, dtype=bool)
            self._ab_stamp = tick
        elif self.cfg.terrain_cache_ticks > 0 and tick - self._ab_stamp >= self.cfg.terrain_cache_ticks:
            self._ab_known[:] = False
            self._ab_stamp = tick
        return self._ab_grid, self._ab_known

    def _tau(self, tick: int, snap: _Snapshot, sp_pos: np.ndarray, pairs: _Pairs) -> np.ndarray | None:
        """Trasmissione per banda ``[P,8]`` lungo i segmenti; ``None`` se senza terreno.

        Le celle sono indicizzate come ``floor(x), floor(y)`` e tagliate alla
        griglia ``trace_grid`` (un segmento tra due punti nel mondo non esce
        mai dal rettangolo). Le coppie sono ordinate per distanza così che
        ogni blocco usi un numero di campioni vicino a ``d/0.5``."""
        if self.terrain is None or len(pairs.d) == 0:
            return None
        W, H = self.cfg.trace_grid
        grid, known = self._terrain_grid(tick)
        P = len(pairs.d)
        tau = np.empty((P, N_BANDS), dtype=np.float32)
        sx, sy = sp_pos[pairs.sp, 0], sp_pos[pairs.sp, 1]
        dxs, dys = snap.x[pairs.li] - sx, snap.y[pairs.li] - sy
        order = np.argsort(pairs.d, kind="stable")
        CH = max(256, self.cfg.chunk_pairs // 2)
        for a in range(0, P, CH):
            idx = order[a : a + CH]
            d = pairs.d[idx]
            K = max(1, int(math.ceil(float(d.max()) / 0.5)))
            f = (np.arange(K) + 0.5) / K  # punti medi
            ci = np.clip(np.floor(sx[idx, None] + dxs[idx, None] * f[None, :]), 0, W - 1).astype(np.int64)
            cj = np.clip(np.floor(sy[idx, None] + dys[idx, None] * f[None, :]), 0, H - 1).astype(np.int64)
            flat = ci * H + cj  # [Pc,K]
            mark = np.zeros(W * H, dtype=bool)
            mark[flat.ravel()] = True
            need = np.flatnonzero(mark & ~known)
            if len(need):
                grid[need] = self._query_cells(np.stack([need // H, need % H], axis=1))
                known[need] = True
            integral = grid[flat].sum(axis=1) * (d / K)[:, None]
            tau[idx] = np.exp(-integral)
        return tau

    # ---- emissione vocale --------------------------------------------------
    def emit(
        self,
        tick: int,
        utterances: Mapping[int, Utterance],
        states: Mapping[int, AgentState],
    ) -> dict[int, float]:
        """Registra le emissioni del tick; restituisce l'energia spesa per agente.

        Le emissioni di agenti morti sono ignorate. Un ``Utterance`` senza
        ``frames`` è un errore (usare ``UtteranceCodec`` per i token)."""
        cfg = self.cfg
        energy: dict[int, float] = {}
        snap = self._snapshot(tick, states)
        sp_ids, sp_idx, frames_l, beta_l, dirn_l = [], [], [], [], []
        for aid, u in utterances.items():
            st = states.get(aid)
            if st is None:
                raise KeyError(f"agente {aid} sconosciuto in states")
            if not st.alive:
                continue
            if u.frames is None:
                raise ValueError(f"Utterance dell'agente {aid} senza frames: codificare i token con UtteranceCodec")
            if u.frames.shape[0] == 0:
                continue
            fr = u.frames * np.float32(st.tx_gain)
            beta = float(min(max(u.beta, 0.0), 1.0))
            energy[aid] = float(cfg.alpha * (1.0 + cfg.beam_cost * beta) * float(np.sum(fr.astype(np.float64) ** 2)))
            sp_ids.append(aid)
            sp_idx.append(snap.index[aid])
            frames_l.append(fr)
            beta_l.append(beta)
            dirn_l.append(st.heading + u.theta)
        if not sp_ids:
            return energy
        S = len(sp_ids)
        Tm = max(f.shape[0] for f in frames_l)
        X = np.zeros((S, Tm, N_BANDS, N_COMP), dtype=np.float32)
        for i, f in enumerate(frames_l):
            X[i, : f.shape[0]] = f
        band_energy = (X.astype(np.float64) ** 2).sum(axis=(1, 3))  # [S,8]
        sp_idx_a = np.asarray(sp_idx, dtype=np.int64)
        beta_a = np.asarray(beta_l)
        dirn_a = np.asarray(dirn_l)
        sp_pos = np.stack([snap.x[sp_idx_a], snap.y[sp_idx_a]], axis=1)
        pairs = self._find_pairs(snap, sp_idx_a, cfg.radius)
        if len(pairs.d) == 0:
            return energy

        contact = pairs.d <= cfg.contact_range
        # ---- contatto: nessuna attenuazione, ritardo 0, un segnale per sorgente
        if contact.any():
            cp = _Pairs(pairs.sp[contact], pairs.li[contact], pairs.d[contact], pairs.ang[contact])
            g = _lobe(cp.ang, dirn_a[cp.sp], beta_a[cp.sp], cfg.p)
            a = (g[:, None] * snap.sens[cp.li]).astype(np.float32)  # [Pc,8]
            frames = X[cp.sp] * a[:, None, :, None]
            power = ((band_energy[cp.sp]) * a.astype(np.float64) ** 2).sum(axis=1)
            T = np.fromiter((frames_l[i].shape[0] for i in cp.sp), dtype=np.int64, count=len(cp.sp))
            self._touch_voice.setdefault(int(tick), []).append(
                (snap.ids[cp.li], np.asarray(sp_ids, dtype=np.int64)[cp.sp], frames, T, _wrap(cp.ang + math.pi), power)
            )
        # ---- aria
        air = ~contact
        if air.any():
            ap = _Pairs(pairs.sp[air], pairs.li[air], pairs.d[air], pairs.ang[air])
            tau = self._tau(tick, snap, sp_pos, ap)
            g = _lobe(ap.ang, dirn_a[ap.sp], beta_a[ap.sp], cfg.p)
            att = 1.0 / (1.0 + (ap.d / cfg.r0) ** 2)
            a = (g * att)[:, None] * snap.sens[ap.li]
            if tau is not None:
                a = a * tau
            a = a.astype(np.float32)
            keep = a.max(axis=1) >= cfg.min_gain
            if keep.any():
                delay = np.floor(ap.d[keep] / cfg.v + 0.5).astype(np.int64)
                self._accumulate_voice(tick, snap, X, band_energy, ap, a, keep, delay)
        return energy

    def _accumulate_voice(self, tick, snap, X, band_energy, ap: _Pairs, a, keep, delay) -> None:
        sp, li, ang, a, delay = ap.sp[keep], ap.li[keep], ap.ang[keep], a[keep], delay
        order = np.lexsort((li, delay))
        sp, li, ang, a, delay = sp[order], li[order], ang[order], a[order], delay[order]
        S, T = X.shape[0], X.shape[1]
        Xb = np.ascontiguousarray(X.transpose(2, 0, 1, 3)).reshape(N_BANDS, S, T * N_COMP)
        uniq, dstart = np.unique(delay, return_index=True)
        dend = np.append(dstart[1:], len(delay))
        with self._blas():
            self._accumulate_voice_slices(tick, snap, X, band_energy, Xb, sp, li, ang, a, uniq, dstart, dend, delay)

    def _blas(self):
        if _threadpool_limits is None or self.cfg.blas_threads is None:
            return contextlib.nullcontext()
        return _threadpool_limits(limits=self.cfg.blas_threads)

    def _accumulate_voice_slices(self, tick, snap, X, band_energy, Xb, sp, li, ang, a, uniq, dstart, dend, delay) -> None:
        T = X.shape[1]
        for dv, s0, s1 in zip(uniq.tolist(), dstart.tolist(), dend.tolist()):
            sp_d, li_d, ang_d, a_d = sp[s0:s1], li[s0:s1], ang[s0:s1], a[s0:s1]
            newg = np.concatenate(([True], li_d[1:] != li_d[:-1]))
            lg = np.cumsum(newg) - 1
            G = int(lg[-1]) + 1
            acc = _dense_group_matmul(Xb, sp_d, lg, a_d.T, G)  # [8,G,T*4]
            acc = np.ascontiguousarray(acc.reshape(N_BANDS, G, T, N_COMP).transpose(1, 2, 0, 3))
            power = (band_energy[sp_d] * a_d.astype(np.float64) ** 2).sum(axis=1)
            starts, first = _dominant(power, newg)
            self._voice.add(tick + dv, snap.ids[li_d[starts]], acc, power[first], _wrap(ang_d[first] + math.pi))

    # ---- emanazioni ----------------------------------------------------------
    def emit_emanation(self, tick: int, z: Mapping[int, np.ndarray], states: Mapping[int, AgentState]) -> None:
        """Registra le emanazioni involontarie ``z_i`` (tutte della stessa dimensione ``dz``).

        Il fattore ``eps_i`` è già incluso in ``z`` (vedi ``emanation``)."""
        cfg = self.cfg
        snap = self._snapshot(tick, states)
        ids, vecs = [], []
        for aid, vec in z.items():
            st = states.get(aid)
            if st is None:
                raise KeyError(f"agente {aid} sconosciuto in states")
            if not st.alive:
                continue
            ids.append(aid)
            vecs.append(np.asarray(vec, dtype=np.float32).ravel())
        if not ids:
            return
        dz = vecs[0].shape[0]
        if any(v.shape[0] != dz for v in vecs):
            raise ValueError("tutte le emanazioni devono avere la stessa dimensione")
        Z = np.stack(vecs)  # [S,dz]
        sp_idx = np.asarray([snap.index[a] for a in ids], dtype=np.int64)
        sp_pos = np.stack([snap.x[sp_idx], snap.y[sp_idx]], axis=1)
        pairs = self._find_pairs(snap, sp_idx, cfg.radius)
        if len(pairs.d) == 0:
            return
        sbar = snap.sens.mean(axis=1)  # [N]
        ids_a = np.asarray(ids, dtype=np.int64)
        contact = pairs.d <= cfg.contact_range
        if contact.any():
            cp = _Pairs(pairs.sp[contact], pairs.li[contact], pairs.d[contact], pairs.ang[contact])
            vec = Z[cp.sp] * sbar[cp.li][:, None]
            power = (vec.astype(np.float64) ** 2).sum(axis=1)
            self._touch_ema.setdefault(int(tick), []).append((snap.ids[cp.li], ids_a[cp.sp], vec, _wrap(cp.ang + math.pi), power))
        air = ~contact
        if not air.any():
            return
        ap = _Pairs(pairs.sp[air], pairs.li[air], pairs.d[air], pairs.ang[air])
        tau = self._tau(tick, snap, sp_pos, ap)
        a = (1.0 / (1.0 + (ap.d / cfg.r0) ** 2)) * sbar[ap.li]
        if tau is not None:
            a = a * tau.mean(axis=1)
        keep = a >= cfg.min_gain
        if not keep.any():
            return
        sp, li, ang, a = ap.sp[keep], ap.li[keep], ap.ang[keep], a[keep].astype(np.float32)
        delay = np.floor(ap.d[keep] / cfg.v + 0.5).astype(np.int64)
        order = np.lexsort((li, delay))
        sp, li, ang, a, delay = sp[order], li[order], ang[order], a[order], delay[order]
        Xb = np.ascontiguousarray(Z)[None]  # [1,S,dz]
        uniq, dstart = np.unique(delay, return_index=True)
        dend = np.append(dstart[1:], len(delay))
        with self._blas():
            self._accumulate_ema(tick, snap, Z, Xb, sp, li, ang, a, uniq, dstart, dend)

    def _accumulate_ema(self, tick, snap, Z, Xb, sp, li, ang, a, uniq, dstart, dend) -> None:
        for dv, s0, s1 in zip(uniq.tolist(), dstart.tolist(), dend.tolist()):
            sp_d, li_d, ang_d, a_d = sp[s0:s1], li[s0:s1], ang[s0:s1], a[s0:s1]
            newg = np.concatenate(([True], li_d[1:] != li_d[:-1]))
            lg = np.cumsum(newg) - 1
            G = int(lg[-1]) + 1
            acc = _dense_group_matmul(Xb, sp_d, lg, a_d[None, :], G)[0]  # [G,dz]
            power = (Z[sp_d].astype(np.float64) ** 2).sum(axis=1) * a_d.astype(np.float64) ** 2
            starts, first = _dominant(power, newg)
            self._ema.add(tick + dv, snap.ids[li_d[starts]], acc, power[first], _wrap(ang_d[first] + math.pi))

    # ---- tracce ------------------------------------------------------------
    def _trace_mult(self, tick: int) -> float:
        return math.exp(-self.cfg.trace_decay * (tick - self._tr_ref))

    def write_traces(self, tick: int, traces: Sequence[TraceWrite], states: Mapping[int, AgentState]) -> dict[int, float]:
        """Imprime frame ``[8,4]`` nella cella dell'autore. Restituisce l'energia spesa."""
        cfg = self.cfg
        W, H = cfg.trace_grid
        cost: dict[int, float] = {}
        alpha = cfg.alpha if cfg.trace_alpha is None else cfg.trace_alpha
        for tw in traces:
            st = states.get(tw.agent_id)
            if st is None:
                raise KeyError(f"agente {tw.agent_id} sconosciuto in states")
            if not st.alive:
                continue
            frame = np.asarray(tw.frame, dtype=np.float32)
            if frame.shape != (N_BANDS, N_COMP):
                raise ValueError(f"frame di traccia deve essere [{N_BANDS},{N_COMP}]")
            if self._tr_raw is None:
                self._tr_raw = np.zeros((W, H, FRAME_DIM), dtype=np.float32)
                self._tr_ref = tick
            m = self._trace_mult(tick)
            if m < 1e-6:  # rinormalizza per tenere i valori grezzi in un intervallo sicuro
                self._tr_raw *= np.float32(m)
                self._tr_ref = tick
                m = 1.0
            cx = int(min(max(math.floor(st.x), 0), W - 1))
            cy = int(min(max(math.floor(st.y), 0), H - 1))
            self._tr_raw[cx, cy] += (frame.ravel() * np.float32(tw.strength / m))
            self._tr_active = True
            cost[tw.agent_id] = cost.get(tw.agent_id, 0.0) + float(alpha * (tw.strength**2) * float(np.sum(frame.astype(np.float64) ** 2)))
        return cost

    def trace_at(self, tick: int, x: float, y: float) -> np.ndarray:
        """Ampiezza corrente della traccia nella cella ``(x, y)`` (``[8,4]``), senza rumore."""
        if self._tr_raw is None:
            return np.zeros((N_BANDS, N_COMP), dtype=np.float32)
        W, H = self.cfg.trace_grid
        cx = int(min(max(math.floor(x), 0), W - 1))
        cy = int(min(max(math.floor(y), 0), H - 1))
        return (self._tr_raw[cx, cy] * np.float32(self._trace_mult(tick))).reshape(N_BANDS, N_COMP)

    # ---- ricezione -----------------------------------------------------------
    def receive(self, tick: int, states: Mapping[int, AgentState]) -> dict[int, list[HeardSignal]]:
        """Segnali che arrivano a ciascun ascoltatore vivo in questo tick."""
        cfg = self.cfg
        snap = self._snapshot(tick, states)
        out: dict[int, list[HeardSignal]] = {}

        # ---- aria
        merged = _merge_records(self._voice.pop(tick), snap)
        if merged is not None:
            ix, acc, dpow, dbear = merged
            lid = snap.ids[ix]
            G, T = acc.shape[0], acc.shape[1]
            sig = snap.sigma[ix]
            noise = _counter_normals(cfg.seed, tick, _S_AIR, lid, 0, T * FRAME_DIM).reshape(G, T, N_BANDS, N_COMP)
            y = acc + noise * sig[:, None, None, None].astype(np.float32)
            tot = (acc.astype(np.float64) ** 2).sum(axis=(1, 2, 3))
            noise_pe = sig**2
            with np.errstate(divide="ignore", invalid="ignore"):
                snr = np.where(noise_pe > 0, dpow / (T * FRAME_DIM * noise_pe), np.inf)
                share = np.where(tot > 0, dpow / tot, 0.0)
            has_hint = (snr >= cfg.hint_min_snr) & (share >= cfg.hint_min_share) & (dpow > 0)
            rel = _wrap(dbear - snap.heading[ix])
            for g in range(G):
                out.setdefault(int(lid[g]), []).append(
                    HeardSignal(frames=y[g], power=float(tot[g]), source_hint=float(rel[g]) if has_hint[g] else None, via="air")
                )
        # ---- contatto (voce)
        for t in [t for t in self._touch_voice if t <= tick]:
            recs = self._touch_voice.pop(t)
            if t < tick:
                continue
            for lid_a, sid_a, frames, T, bear, power in recs:
                ix = _lookup(snap, lid_a)
                for k in range(len(lid_a)):
                    if ix[k] < 0:
                        continue
                    Tk = int(T[k])
                    n = _counter_normals(cfg.seed, tick, _S_TOUCH, lid_a[k : k + 1], int(sid_a[k]), Tk * FRAME_DIM).reshape(Tk, N_BANDS, N_COMP)
                    sg = float(snap.sigma[ix[k]]) * cfg.contact_noise_factor
                    y = frames[k, :Tk] + n * np.float32(sg)
                    rel = float(_wrap(np.asarray(bear[k] - snap.heading[ix[k]])))
                    out.setdefault(int(lid_a[k]), []).append(HeardSignal(frames=y, power=float(power[k]), source_hint=rel, via="touch"))
        # ---- tracce
        if self._tr_active and self._tr_raw is not None and len(snap.ids):
            self._read_traces(tick, snap, out)
        return out

    def _read_traces(self, tick: int, snap: _Snapshot, out: dict[int, list[HeardSignal]]) -> None:
        cfg = self.cfg
        W, H = cfg.trace_grid
        cx = np.clip(np.floor(snap.x).astype(np.int64), 0, W - 1)
        cy = np.clip(np.floor(snap.y).astype(np.int64), 0, H - 1)
        m = np.float32(self._trace_mult(tick))
        raw = self._tr_raw
        v = raw[cx, cy].copy()
        w = np.float32(cfg.trace_neighbor_weight)
        if w != 0.0:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = cx + dx, cy + dy
                    ok = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
                    if ok.any():
                        v[ok] += w * raw[nx[ok], ny[ok]]
        v *= m
        norm = np.sqrt((v.astype(np.float64) ** 2).sum(axis=1))
        sel = np.flatnonzero(norm >= cfg.trace_floor)
        if len(sel) == 0:
            return
        ids = snap.ids[sel]
        noise = _counter_normals(cfg.seed, tick, _S_TRACE, ids, 0, FRAME_DIM)
        y = v[sel] + noise * (snap.sigma[sel] * cfg.trace_noise_factor).astype(np.float32)[:, None]
        for k in range(len(sel)):
            out.setdefault(int(ids[k]), []).append(
                HeardSignal(frames=y[k].reshape(1, N_BANDS, N_COMP), power=float(norm[sel[k]] ** 2), source_hint=None, via="trace")
            )

    def receive_emanations_detailed(self, tick: int, states: Mapping[int, AgentState]) -> dict[int, list[EmanationSignal]]:
        cfg = self.cfg
        snap = self._snapshot(tick, states)
        out: dict[int, list[EmanationSignal]] = {}
        merged = _merge_records(self._ema.pop(tick), snap)
        if merged is not None:
            ix, acc, dpow, dbear = merged
            lid = snap.ids[ix]
            dz = acc.shape[1]
            sig = snap.sigma[ix].astype(np.float32)
            noise = _counter_normals(cfg.seed, tick, _S_EMA_AIR, lid, 0, dz)
            y = acc + noise * sig[:, None]
            tot = (acc.astype(np.float64) ** 2).sum(axis=1)
            rel = _wrap(dbear - snap.heading[ix])
            for g in range(len(lid)):
                out.setdefault(int(lid[g]), []).append(
                    EmanationSignal(vec=y[g], via="air", power=float(tot[g]), source_hint=float(rel[g]) if dpow[g] > 0 else None)
                )
        for t in [t for t in self._touch_ema if t <= tick]:
            recs = self._touch_ema.pop(t)
            if t < tick:
                continue
            for lid_a, sid_a, vec, bear, power in recs:
                ix = _lookup(snap, lid_a)
                for k in range(len(lid_a)):
                    if ix[k] < 0:
                        continue
                    n = _counter_normals(cfg.seed, tick, _S_EMA_TOUCH, lid_a[k : k + 1], int(sid_a[k]), vec.shape[1])[0]
                    sg = np.float32(snap.sigma[ix[k]] * cfg.contact_noise_factor)
                    rel = float(_wrap(np.asarray(bear[k] - snap.heading[ix[k]])))
                    out.setdefault(int(lid_a[k]), []).append(EmanationSignal(vec=vec[k] + n * sg, via="touch", power=float(power[k]), source_hint=rel))
        return out

    def receive_emanations(self, tick: int, states: Mapping[int, AgentState]) -> dict[int, list[np.ndarray]]:
        """Come ``receive_emanations_detailed`` ma solo i vettori (aria prima, poi contatto)."""
        return {k: [s.vec for s in v] for k, v in self.receive_emanations_detailed(tick, states).items()}


# --------------------------------------------------------------------------
# Funzioni di supporto
# --------------------------------------------------------------------------
def _cell_key(cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    return (np.asarray(cx, dtype=np.int64) + (1 << 20)) * (1 << 22) + (np.asarray(cy, dtype=np.int64) + (1 << 20))


def _lobe(ang_world: np.ndarray, dir_world: np.ndarray, beta: np.ndarray, p: float) -> np.ndarray:
    """g(theta) = (1-beta) + beta * max(cos(theta - theta_i), 0)^p."""
    c = np.maximum(np.cos(ang_world - dir_world), 0.0)
    return (1.0 - beta) + beta * (c**p)


def _lookup(snap: _Snapshot, ids: np.ndarray) -> np.ndarray:
    """Indice nello snapshot per ciascun id (``-1`` se assente/morto)."""
    if len(snap.id_sorted) == 0:
        return np.full(len(ids), -1, dtype=np.int64)
    pos = np.searchsorted(snap.id_sorted, ids)
    pos = np.clip(pos, 0, len(snap.id_sorted) - 1)
    found = snap.id_sorted[pos] == ids
    return np.where(found, snap.id_order[pos], -1)
