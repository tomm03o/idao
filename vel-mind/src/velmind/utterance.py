"""Codec parola → frame di campo: ablazione "dizionario quantizzato".

Il documento prevede un canale continuo appreso (teste S e L) e, come
ablazione, un dizionario quantizzato. Qui il dizionario: ogni parola della
lingua inventata corrisponde a un frame ``[8,4]`` (una parola per frame, al
massimo ``MAX_FRAMES`` parole per emissione) preso da un codebook di vettori
unitari quasi ortogonali, ciascuno **sparso su poche bande**, così che parole
diverse occupino bande diverse (e quindi sopravvivano diversamente a un mezzo
che smorza alcune bande).

Costruzione del codebook (deterministica in ``seed`` e nell'ordine del
vocabolario): per ogni nuova parola si generano ``pool`` candidati (``active_bands``
bande scelte a caso, componenti gaussiane, norma 1) e si sceglie quello con
il massimo coseno minore verso le parole già presenti (selezione max-min).
Le parole già assegnate non cambiano mai se si aggiungono parole con
``extend``; ``to_dict`` salva il codebook intero, quindi resta stabile tra
generazioni anche se questo algoritmo cambiasse.

Decodifica: filtro adattato (correlazione) frame per frame = parola più vicina
in distanza euclidea; con frame sovrapposti (più parlanti) c'è la
cancellazione successiva con raffinamento ai minimi quadrati
(``decode_layers``). Limite noto: il ricevitore non conosce l'attenuazione per
banda del percorso, quindi un mezzo che smorza molto una banda sposta il
punto di decisione (la correlazione normalizzata lo tollera solo in parte).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .schema import FRAME_DIM, MAX_FRAMES, N_BANDS, N_COMP, Utterance

__all__ = ["UtteranceCodec", "DecodeResult", "FrameStats", "frame_stats", "encode_utterance"]


@dataclass
class DecodeResult:
    tokens: list[str | None]  # None: frame sotto soglia (silenzio/rumore)
    confidence: np.ndarray  # [T] coseno(1°) - coseno(2°), in [0,1]
    cosine: np.ndarray  # [T] coseno col codeword scelto
    amplitude: np.ndarray  # [T] coefficiente di proiezione (ampiezza stimata)


@dataclass
class FrameStats:
    band_power: np.ndarray  # [8] potenza media per frame in ciascuna banda
    comp_power: np.ndarray  # [4]
    frame_power: np.ndarray  # [T]
    total_power: float  # somma di ||x_t||^2
    centroid: float | None  # baricentro spettrale (indice di banda), None se silenzio
    spread: float | None  # deviazione standard in indici di banda
    dominant_band: int | None


def frame_stats(frames: np.ndarray) -> FrameStats:
    """Statistiche spettrali di ``[T,8,4]`` (o ``[8,4]``), utili ai renderer."""
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim == 2:
        f = f[None]
    if f.ndim != 3 or f.shape[1:] != (N_BANDS, N_COMP):
        raise ValueError(f"frames deve essere [T,{N_BANDS},{N_COMP}]")
    sq = f**2
    frame_power = sq.sum(axis=(1, 2))
    band_power = sq.sum(axis=2).mean(axis=0) if f.shape[0] else np.zeros(N_BANDS)
    comp_power = sq.sum(axis=1).mean(axis=0) if f.shape[0] else np.zeros(N_COMP)
    total = float(frame_power.sum())
    if total <= 0.0:
        return FrameStats(band_power, comp_power, frame_power, 0.0, None, None, None)
    w = band_power / band_power.sum()
    idx = np.arange(N_BANDS)
    centroid = float((w * idx).sum())
    spread = float(math.sqrt(max(float((w * (idx - centroid) ** 2).sum()), 0.0)))
    return FrameStats(band_power, comp_power, frame_power, total, centroid, spread, int(np.argmax(band_power)))


def _q(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2.0))


class UtteranceCodec:
    def __init__(
        self,
        vocab: Sequence[str],
        seed: int = 0,
        amplitude: float = 1.0,
        active_bands: int = 3,
        pool: int = 32,
        _codebook: np.ndarray | None = None,
    ):
        if not (1 <= active_bands <= N_BANDS):
            raise ValueError("active_bands in 1..8")
        if amplitude <= 0:
            raise ValueError("amplitude > 0")
        self.seed = int(seed)
        self.amplitude = float(amplitude)
        self.active_bands = int(active_bands)
        self.pool = int(pool)
        self.vocab: list[str] = []
        self._index: dict[str, int] = {}
        self._cb = np.zeros((0, FRAME_DIM), dtype=np.float64)  # unitario
        if _codebook is not None:
            if len(vocab) != len(_codebook):
                raise ValueError("vocab e codebook di lunghezza diversa")
            cb = np.asarray(_codebook, dtype=np.float64).reshape(len(vocab), FRAME_DIM)
            if not np.allclose(np.linalg.norm(cb, axis=1), 1.0, atol=1e-6):
                raise ValueError("codeword non unitari")
            for w in vocab:
                self._register(w)
            self._cb = cb
        else:
            self.extend(vocab)

    # ---- vocabolario ---------------------------------------------------------
    def _register(self, w: str) -> None:
        if w in self._index:
            raise ValueError(f"parola duplicata: {w!r}")
        self._index[w] = len(self.vocab)
        self.vocab.append(w)

    def extend(self, words: Iterable[str]) -> None:
        """Aggiunge parole senza alterare i codeword esistenti."""
        words = list(words)
        for w in words:
            self._register(w)
        n0 = self._cb.shape[0]
        new = np.zeros((len(words), FRAME_DIM), dtype=np.float64)
        cb = self._cb
        for i, _ in enumerate(words):
            idx = n0 + i
            rng = np.random.default_rng([self.seed & 0xFFFFFFFF, idx, 0x434F4445])
            cand = np.zeros((self.pool, N_BANDS, N_COMP))
            for c in range(self.pool):
                bands = rng.choice(N_BANDS, size=self.active_bands, replace=False)
                cand[c, bands] = rng.standard_normal((self.active_bands, N_COMP))
            cand = cand.reshape(self.pool, FRAME_DIM)
            cand /= np.linalg.norm(cand, axis=1, keepdims=True)
            if cb.shape[0] == 0:
                best = 0
            else:
                best = int(np.argmin((cand @ cb.T).max(axis=1)))
            new[i] = cand[best]
            cb = np.concatenate([cb, new[i : i + 1]], axis=0)
        self._cb = cb

    def __len__(self) -> int:
        return len(self.vocab)

    def __contains__(self, w: object) -> bool:
        return w in self._index

    def index(self, w: str) -> int:
        return self._index[w]

    @property
    def codebook(self) -> np.ndarray:
        """Codeword unitari ``[V, 8, 4]`` (copia)."""
        return self._cb.reshape(-1, N_BANDS, N_COMP).astype(np.float32)

    def max_coherence(self) -> float:
        """Massimo coseno tra due codeword distinti."""
        if len(self) < 2:
            return 0.0
        g = self._cb @ self._cb.T
        np.fill_diagonal(g, -1.0)
        return float(g.max())

    # ---- codifica ----------------------------------------------------------------
    def encode(self, tokens: Sequence[str]) -> np.ndarray:
        """``[T,8,4]`` con un frame per parola, ampiezza ``amplitude``."""
        if len(tokens) > MAX_FRAMES:
            raise ValueError(f"max {MAX_FRAMES} parole per emissione, ricevute {len(tokens)}")
        try:
            ix = [self._index[t] for t in tokens]
        except KeyError as e:
            raise KeyError(f"parola fuori vocabolario: {e.args[0]!r}") from None
        if not ix:
            return np.zeros((0, N_BANDS, N_COMP), dtype=np.float32)
        return (self.amplitude * self._cb[ix]).reshape(len(ix), N_BANDS, N_COMP).astype(np.float32)

    def encode_utterance(
        self,
        agent_id: int,
        tick: int,
        tokens: Sequence[str],
        beta: float = 0.0,
        theta: float = 0.0,
        target: int | None = None,
    ) -> Utterance:
        return Utterance(
            agent_id=agent_id,
            tick=tick,
            frames=self.encode(tokens),
            tokens=list(tokens),
            beta=beta,
            theta=theta,
            target=target,
        )

    # ---- decodifica -----------------------------------------------------------------
    def decode(self, frames: np.ndarray, min_cos: float = 0.0, min_norm: float = 0.0) -> DecodeResult:
        """Parola più vicina per frame (filtro adattato).

        ``None`` se la norma del frame è ``<= min_norm`` (o nulla) o il coseno
        col migliore è ``< min_cos``."""
        f = self._flat(frames)
        T = f.shape[0]
        if T == 0 or len(self) == 0:
            z = np.zeros(T)
            return DecodeResult([None] * T, z, z.copy(), z.copy())
        norm = np.linalg.norm(f, axis=1)
        scores = f @ self._cb.T  # [T,V], codeword unitari
        top = np.argmax(scores, axis=1)
        cosn = scores / np.maximum(norm, 1e-12)[:, None]
        c1 = cosn[np.arange(T), top]
        if len(self) > 1:
            tmp = cosn.copy()
            tmp[np.arange(T), top] = -np.inf
            c2 = tmp.max(axis=1)
        else:
            c2 = np.zeros(T)
        conf = np.clip(c1 - c2, 0.0, 1.0)
        amp = scores[np.arange(T), top] / self.amplitude if self.amplitude else scores[np.arange(T), top]
        tokens: list[str | None] = []
        for t in range(T):
            if norm[t] <= max(min_norm, 1e-12) or c1[t] < min_cos:
                tokens.append(None)
            else:
                tokens.append(self.vocab[int(top[t])])
        return DecodeResult(tokens, conf, c1, amp)

    def decode_layers(
        self, frames: np.ndarray, max_layers: int = 2, stop_ratio: float = 0.25, min_norm: float = 0.0
    ) -> list[list[tuple[str, float, float]]]:
        """Decodifica di frame sovrapposti: per ogni frame, lista ``(parola,
        ampiezza relativa, confidenza)`` in ordine di ampiezza decrescente.

        Cancellazione successiva: si prende il codeword con proiezione massima,
        lo si sottrae, si ripete; a ogni passo le ampiezze dell'insieme scelto
        sono rifatte ai minimi quadrati (e un codeword con ampiezza stimata
        negativa o sotto ``stop_ratio`` volte la prima viene scartato). Due
        parlanti che dicono la *stessa* parola nello stesso frame non sono
        separabili (si vede una sola parola con ampiezza doppia)."""
        f = self._flat(frames)
        out: list[list[tuple[str, float, float]]] = []
        C = self._cb
        for t in range(f.shape[0]):
            r = f[t].copy()
            if len(self) == 0 or np.linalg.norm(r) <= max(min_norm, 1e-12):
                out.append([])
                continue
            chosen: list[int] = []
            coef = np.zeros(0)
            for _ in range(max_layers):
                s = C @ r
                s[chosen] = -np.inf
                k = int(np.argmax(s))
                if not np.isfinite(s[k]) or s[k] <= 0:
                    break
                trial = chosen + [k]
                A = C[trial].T  # [32,m]
                c, *_ = np.linalg.lstsq(A, f[t], rcond=None)
                if chosen and (c.min() <= 0 or c.max() <= 0 or c.min() < stop_ratio * c.max()):
                    break
                chosen, coef = trial, c
                r = f[t] - A @ coef
            if not chosen:
                out.append([])
                continue
            order = np.argsort(-coef)
            layer: list[tuple[str, float, float]] = []
            ftn = max(float(np.linalg.norm(f[t])), 1e-12)
            for o in order:
                k = chosen[o]
                cos_k = float(C[k] @ f[t]) / ftn
                others = np.delete(C @ f[t], k)
                gap = cos_k - (float(others.max()) / ftn if len(others) else 0.0)
                layer.append((self.vocab[k], float(coef[o] / self.amplitude), float(np.clip(gap, 0.0, 1.0))))
            out.append(layer)
        return out

    @staticmethod
    def _flat(frames: np.ndarray) -> np.ndarray:
        f = np.asarray(frames, dtype=np.float64)
        if f.ndim == 2:
            f = f[None]
        if f.ndim != 3 or f.shape[1:] != (N_BANDS, N_COMP):
            raise ValueError(f"frames deve essere [T,{N_BANDS},{N_COMP}]")
        return f.reshape(f.shape[0], FRAME_DIM)

    # ---- capacità -------------------------------------------------------------------
    def word_error_bound(self, sigma: float) -> np.ndarray:
        """Limite dell'unione sull'errore per parola con rumore gaussiano
        ``sigma`` per componente: ``sum_j Q(amp * ||u_i - u_j|| / (2 sigma))``."""
        V = len(self)
        if V < 2:
            return np.zeros(V)
        if sigma <= 0:
            return np.zeros(V)
        d = np.linalg.norm(self._cb[:, None, :] - self._cb[None, :, :], axis=2) * self.amplitude
        bound = np.zeros(V)
        for i in range(V):
            bound[i] = sum(_q(d[i, j] / (2.0 * sigma)) for j in range(V) if j != i)
        return np.minimum(bound, 1.0)

    def reliable_words(self, sigma: float, target_error: float = 0.01) -> list[str]:
        """Parole il cui limite d'errore per frame è ``<= target_error``."""
        b = self.word_error_bound(sigma)
        return [w for w, e in zip(self.vocab, b) if e <= target_error]

    def capacity(self, sigma: float, target_error: float = 0.01) -> int:
        """Quante parole del vocabolario sono distinguibili a quel rumore."""
        return len(self.reliable_words(sigma, target_error))

    # ---- serializzazione -------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "seed": self.seed,
            "amplitude": self.amplitude,
            "active_bands": self.active_bands,
            "pool": self.pool,
            "vocab": list(self.vocab),
            "codebook": self._cb.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "UtteranceCodec":
        if d.get("version") != 1:
            raise ValueError(f"versione codebook non supportata: {d.get('version')!r}")
        return cls(
            d["vocab"],
            seed=d["seed"],
            amplitude=d["amplitude"],
            active_bands=d["active_bands"],
            pool=d["pool"],
            _codebook=np.asarray(d["codebook"], dtype=np.float64),
        )


def encode_utterance(
    codec: UtteranceCodec,
    agent_id: int,
    tick: int,
    tokens: Sequence[str],
    beta: float = 0.0,
    theta: float = 0.0,
    target: int | None = None,
) -> Utterance:
    """Scorciatoia funzionale per ``codec.encode_utterance``."""
    return codec.encode_utterance(agent_id, tick, tokens, beta=beta, theta=theta, target=target)
