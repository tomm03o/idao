"""Genoma di Vel: 32 geni in [0,1] mappati su tratti fenotipici.

Il genoma decide corpo, sensi, bande del campo, quanto la mente traspare,
metabolismo, durata della vita e i pesi di dolore, piacere, curiosità e legame.
Le matrici di emanazione P_i e Q_i sono combinazioni di basi fisse del mondo
pesate da tre geni: sono quindi ereditabili e variano con continuità.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GENES = (
    "size", "speed_land", "speed_water", "strength", "metabolism", "lifespan",
    "fertility", "cold_tolerance", "parasite_resistance",
    "range_chem", "range_vibration", "range_light",
    "field_power", "emanation",
    "band0", "band1", "band2", "band3", "band4", "band5", "band6", "band7",
    "w_pain_energy", "w_pain_salt", "w_pain_integrity", "w_pain_temp", "w_pleasure",
    "curiosity", "social_bond",
    "eman_basis0", "eman_basis1", "eman_basis2",
)
G = {name: i for i, name in enumerate(GENES)}
assert len(GENES) == 32
BAND_SLICE = slice(G["band0"], G["band7"] + 1)
EMAN_BASIS_SLICE = slice(G["eman_basis0"], G["eman_basis2"] + 1)

# (min, max) del tratto fenotipico per ogni gene, interpolazione lineare.
TRAIT_RANGES: dict[str, tuple[float, float]] = {
    "size": (0.6, 1.4),
    "speed_land": (0.30, 0.65),      # celle per tick: lenta a terra
    "speed_water": (0.60, 1.00),     # più veloce in acqua
    "strength": (0.6, 1.4),
    "metabolism": (0.75, 1.25),      # moltiplicatore del metabolismo basale
    "lifespan": (6.0, 10.0),         # stagioni: media 8
    "fertility": (0.5, 1.5),
    "cold_tolerance": (0.0, 5.0),    # gradi di abbassamento della soglia letale
    "parasite_resistance": (0.0, 0.7),
    "range_chem": (1.0, 3.0),        # celle
    "range_vibration": (4.0, 12.0),
    "range_light": (2.0, 4.0),
    "field_power": (0.5, 2.0),       # potenza massima di emissione
    "emanation": (0.02, 0.25),       # epsilon_i
    "w_pain_energy": (0.5, 2.0),
    "w_pain_salt": (0.5, 2.0),
    "w_pain_integrity": (0.5, 2.5),
    "w_pain_temp": (0.5, 2.0),
    "w_pleasure": (0.5, 1.5),
    "curiosity": (0.0, 1.0),
    "social_bond": (0.0, 1.0),
}


def express(genomes: np.ndarray) -> dict[str, np.ndarray]:
    """Fenotipo da genomi (N, 32). Le bande restano in [0.05, 1]."""
    g = np.asarray(genomes, dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for name, (lo, hi) in TRAIT_RANGES.items():
        out[name] = lo + (hi - lo) * g[:, G[name]]
    out["band_sensitivity"] = 0.05 + 0.95 * g[:, BAND_SLICE]
    # Firma di banda (voce): il profilo di emissione segue la sensibilità genetica,
    # normalizzato a energia unitaria. Parenti hanno voci e orecchie simili.
    voice = out["band_sensitivity"] ** 1.5
    out["voice"] = voice / np.linalg.norm(voice, axis=1, keepdims=True) * np.sqrt(voice.shape[1])
    out["eman_coeffs"] = 2.0 * g[:, EMAN_BASIS_SLICE] - 1.0
    return out


def random_genomes(rng: np.random.Generator, n: int, center: np.ndarray | None = None,
                   spread: float = 0.15) -> np.ndarray:
    """Popolazione fondatrice: attorno a un centro (default 0.5) con varianza limitata."""
    c = np.full(32, 0.5) if center is None else np.asarray(center)
    return np.clip(c + spread * rng.standard_normal((n, 32)), 0.0, 1.0)


def crossover(rng: np.random.Generator, a: np.ndarray, b: np.ndarray, sigma: float,
              rate: float) -> np.ndarray:
    """Uniforme per gene con miscela lineare, più mutazione gaussiana sparsa."""
    mask = rng.random(a.shape) < 0.5
    mix = rng.uniform(0.0, 0.25, size=a.shape)
    child = np.where(mask, a * (1 - mix) + b * mix, b * (1 - mix) + a * mix)
    mutate = rng.random(a.shape) < rate
    child = child + mutate * rng.normal(0.0, sigma, size=a.shape)
    return np.clip(child, 0.0, 1.0)


@dataclass
class EmanationBasis:
    """Basi fisse del mondo per costruire P_i (out x d_h) e Q_i (out x d_u)."""
    B: np.ndarray  # (3, out, d_h)
    C: np.ndarray  # (3, out, d_u)

    @classmethod
    def generate(cls, rng: np.random.Generator, out_dim: int, d_h: int, d_u: int) -> "EmanationBasis":
        B = rng.standard_normal((3, out_dim, d_h)) / np.sqrt(d_h)
        C = rng.standard_normal((3, out_dim, d_u)) / np.sqrt(d_u)
        return cls(B=B.astype(np.float32), C=C.astype(np.float32))

    def matrices(self, coeffs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """coeffs (N, 3) -> P (N, out, d_h), Q (N, out, d_u), con una base costante
        (B[0]) sempre presente perché ogni mente trasparisca almeno un po'."""
        w = np.concatenate([np.ones((coeffs.shape[0], 1)), coeffs[:, 1:]], axis=1) * \
            np.concatenate([np.ones((coeffs.shape[0], 1)), np.ones((coeffs.shape[0], 2))], axis=1)
        w[:, 0] = 0.6 + 0.4 * coeffs[:, 0]
        P = np.einsum("nk,kod->nod", w, self.B).astype(np.float32)
        Q = np.einsum("nk,kod->nod", w, self.C).astype(np.float32)
        return P, Q
