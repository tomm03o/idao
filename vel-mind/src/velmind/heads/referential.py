"""Giochi di coordinamento con contenuto strutturato (passi 2, 3, 5 del documento).

Scena: ``K`` oggetti; A conosce l'oggetto bersaglio ``obj`` (0..K-1), le sue
``n_properties`` proprietà (ciascuna con ``n_values`` valori) e la sua cella
``(px, py)`` su una griglia ``grid × grid`` (dove si trova il cibo). B, senza
vedere alcun testo, deve ricostruire il contenuto strutturato; a B si chiede
anche, nella fase di avvio, la **frase-obiettivo** in una lingua giocattolo
(:class:`ToyLanguage`).

Modalità:

* ``"oneway"``: A sa tutti i campi, B nessuno; un solo turno A→B.
* ``"exchange"``: A conosce ``obj`` e le proprietà, B conosce ``px, py``;
  ciascuno deve ricostruire i campi dell'altro. Servono ≥ 2 turni
  (A parla, B risponde, A risponde, ...) e il gradiente attraversa tutti i turni.

La lingua giocattolo ha grammatica compositiva e non banale: ordine dei campi
fisso ma permutato dal seed (la "sintassi") e ``n_syn`` sinonimi per valore
scelti a caso a ogni episodio, quindi la frase contiene più informazione
superficiale del contenuto (se fosse identica, azzerare λ non cambierebbe nulla).

Vocabolario di gioco (interi): 0=BOS, 1=SLOT, 2=EVT, 3=QRY, poi un blocco
contiguo per campo. Il trainer lo trasla nel vocabolario del modello con un
offset (o usa un ``ContextBuilder`` proprio per prompt reali).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

__all__ = ["BOS", "SLOT", "EVT", "QRY", "N_SPECIAL", "FieldSpec", "ToyLanguage", "GameBatch", "ReferentialGame"]

BOS, SLOT, EVT, QRY = 0, 1, 2, 3
N_SPECIAL = 4


@dataclass(frozen=True)
class FieldSpec:
    name: str
    card: int


class ToyLanguage:
    """Frase = una parola per campo, in ordine ``order`` (permutazione del seed)."""

    def __init__(self, fields: Sequence[FieldSpec], n_syn: int = 2, seed: int = 0):
        self.fields = list(fields)
        self.n_syn = n_syn
        rng = np.random.default_rng(seed + 7919)
        self.order = rng.permutation(len(self.fields))  # slot j descrive il campo order[j]
        self.base = np.concatenate([[0], np.cumsum([f.card * n_syn for f in self.fields])]).astype(np.int64)
        self.vocab = int(self.base[-1])

    def words(self, content: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """``content`` [B,F] → parole [B,F] per slot (slot j ↔ campo order[j])."""
        B, F = content.shape
        syn = rng.integers(0, self.n_syn, size=(B, F))
        out = np.empty((B, F), dtype=np.int64)
        for j, f in enumerate(self.order):
            out[:, j] = self.base[f] + content[:, f] * self.n_syn + syn[:, f]
        return out

    def slot_field(self) -> np.ndarray:
        return self.order.copy()

    def decode_value(self, word: int) -> tuple[int, int]:
        """parola → (campo, valore)."""
        f = int(np.searchsorted(self.base, word, side="right") - 1)
        return f, int((word - self.base[f]) // self.n_syn)


@dataclass
class GameBatch:
    content: torch.Tensor  # [B,F] long, verità
    words: torch.Tensor  # [B,F] long, frase-obiettivo per slot
    obs_next: torch.Tensor  # [B] long, prossima osservazione (tipo di cella)


class ReferentialGame:
    def __init__(
        self,
        K: int = 4,
        n_properties: int = 3,
        grid: int = 3,
        n_values: int = 3,
        seed: int = 0,
        mode: str = "oneway",
        n_cell_types: int = 4,
        n_syn: int = 2,
    ):
        if mode not in ("oneway", "exchange"):
            raise ValueError(mode)
        self.K, self.n_properties, self.grid, self.n_values = K, n_properties, grid, n_values
        self.mode = mode
        self.fields = [FieldSpec("obj", K)] + [FieldSpec(f"prop{i}", n_values) for i in range(n_properties)] + [FieldSpec("px", grid), FieldSpec("py", grid)]
        F = len(self.fields)
        self.n_fields = F
        names = [f.name for f in self.fields]
        if mode == "oneway":
            self.a_idx = tuple(range(F))
            self.b_idx: tuple[int, ...] = ()
        else:
            pos = (names.index("px"), names.index("py"))
            self.b_idx = pos
            self.a_idx = tuple(i for i in range(F) if i not in pos)
        self.cards = np.array([f.card for f in self.fields], dtype=np.int64)
        self.field_base = np.concatenate([[0], np.cumsum(self.cards)]).astype(np.int64)
        self.vocab_size = N_SPECIAL + int(self.field_base[-1])
        self.n_cell_types = n_cell_types
        self._rng = np.random.default_rng(seed)
        # mappa del mondo fissa: tipo di cella in (px,py); B la impara, non la riceve
        self.cell_type = np.random.default_rng(seed + 104729).integers(0, n_cell_types, size=(grid, grid))
        self.language = ToyLanguage(self.fields, n_syn=n_syn, seed=seed)

    # ------------------------------------------------------------------
    def reconstruct_idx(self, role: str) -> tuple[int, ...]:
        """Campi che l'agente ``role`` ("A" o "B") deve ricostruire (quelli dell'altro)."""
        return self.b_idx if role == "A" else self.a_idx

    def known_idx(self, role: str) -> tuple[int, ...]:
        return self.a_idx if role == "A" else self.b_idx

    def predicts_obs(self, role: str) -> bool:
        """Chi non conosce la posizione predice la propria prossima osservazione."""
        pos = {self.fields.index(f) for f in self.fields if f.name in ("px", "py")}
        return pos.issubset(set(self.reconstruct_idx(role)))

    def chance(self) -> np.ndarray:
        return 1.0 / self.cards

    # ------------------------------------------------------------------
    def sample(self, batch: int, rng: np.random.Generator | None = None) -> GameBatch:
        rng = rng or self._rng
        content = np.stack([rng.integers(0, c, size=batch) for c in self.cards], axis=1).astype(np.int64)
        px = content[:, self.fields.index(FieldSpec("px", self.grid))]
        py = content[:, self.fields.index(FieldSpec("py", self.grid))]
        obs = self.cell_type[px, py]
        words = self.language.words(content, rng)
        return GameBatch(torch.from_numpy(content), torch.from_numpy(words), torch.from_numpy(obs.astype(np.int64)))

    def context_tokens(self, content: torch.Tensor, idx: Sequence[int]) -> torch.Tensor:
        """[BOS, tok(f_i, v_i)...] → [B, 1+len(idx)] (ids di gioco)."""
        B = content.shape[0]
        cols = [torch.full((B,), BOS, dtype=torch.long)]
        for f in idx:
            cols.append(N_SPECIAL + int(self.field_base[f]) + content[:, f])
        return torch.stack(cols, dim=1)

    def turn_speaker(self, turn: int) -> str:
        """Turno 0-indicizzato: A parla ai turni pari, B ai dispari."""
        return "A" if turn % 2 == 0 else "B"

    def roles_reading(self) -> tuple[str, ...]:
        return ("B",) if self.mode == "oneway" else ("A", "B")

    def check_turns(self, n_turns: int) -> None:
        if not 1 <= n_turns <= 8:
            raise ValueError("n_turns in [1,8]")
        if self.mode == "oneway" and n_turns != 1:
            raise ValueError("oneway ha un solo turno (A→B); usa mode='exchange' per il dialogo")
        if self.mode == "exchange" and n_turns < 2:
            raise ValueError("exchange richiede n_turns >= 2")
