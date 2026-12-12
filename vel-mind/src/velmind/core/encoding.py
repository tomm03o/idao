"""Codifica strutturata delle osservazioni per il nucleo (Sistema 1).

Il LLM legge testo; il nucleo legge **insiemi di vettori**. Ogni senso entra con
la sua geometria invece di passare da parole quantizzate:

* percetti → un token ciascuno: embedding del tipo (id di concetto opaco),
  embedding del senso, ``log1p(magnitudine)``, bearing come ``(cos, sin)``,
  ``log1p(distanza)``, attributi numerici in slot stabili e attributi-concetto
  come embedding. L'ordine dei percetti è quello del mondo: l'indice di un token
  È l'argomento ``percept`` dell'azione (puntatore), senza rimappature.
* segnali di campo ascoltati → un token ciascuno con i frame grezzi ``[T,32]``
  (la testa d'ascolto è nella rete), potenza, bearing della sorgente, via.
* ricordi della mappa cognitiva → un token per sito ricordato (``cogmap``).
* tutto il resto (interocezione, dolore, piacere, cielo, cella, genoma, stadio,
  inventario, esito dell'ultima azione, consiglio del Sistema 2) → un vettore
  globale più un sacchetto di id di concetto.

Le chiavi a dizionario del mondo (interocezione, cielo, cella, attributi, tratti)
ricevono uno slot alla prima apparizione, in ordine deterministico; oltre la
capienza vanno in uno slot per hashing stabile (blake2b). Lo stato dei registri
fa parte del checkpoint (``state_dict``): stesso slot per la stessa chiave in
tutta la vita della specie, come un organo di senso che non si ricabla.

Niente verità del mondo entra qui: solo ``Observation`` e ``AgentState.traits``.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..schema import (
    ActionSpace,
    FRAME_DIM,
    MAX_FRAMES,
    Observation,
    SENSES,
)

PAD, UNK = 0, 1
VIA = ("air", "touch", "trace")
STAGES = ("larva", "adult", "elder")


def stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


@dataclass
class EncoderConfig:
    max_percepts: int = 24
    max_heard: int = 4
    max_frames: int = MAX_FRAMES
    max_memory: int = 12  # token della mappa cognitiva
    n_hash_concepts: int = 64  # bucket per concetti mai visti nel vocabolario iniziale
    intero_slots: int = 16
    sky_slots: int = 8
    cell_slots: int = 16
    trait_slots: int = 16
    attr_slots: int = 8
    attr_concepts: int = 3  # attributi-concetto per percetto
    bag_size: int = 16  # id di concetto nel sacchetto globale
    dist_scale: float = 32.0  # log1p(d)/log1p(dist_scale) ~ [0,1]
    power_scale: float = 1.0
    # "all": il parametro ``percept`` indicizza tutta la lista ``Observation.percepts``
    # (semantica di vel-world); "max_refs": solo i primi ``ActionSpace.max_refs``.
    target_scope: str = "all"

    def __post_init__(self) -> None:
        if self.target_scope not in ("all", "max_refs"):
            raise ValueError("target_scope deve essere 'all' o 'max_refs'")
        if self.max_percepts < 1 or self.max_heard < 0 or self.max_frames < 1:
            raise ValueError("dimensioni dell'encoder non valide")


class _Registry:
    """Chiave → slot: assegnazione alla prima apparizione, poi hashing."""

    def __init__(self, n: int, reserve_hash: int | None = None):
        self.n = n
        self.n_direct = n if reserve_hash is None else max(1, n - reserve_hash)
        self.map: dict[str, int] = {}

    def slot(self, key: str) -> int:
        s = self.map.get(key)
        if s is not None:
            return s
        if len(self.map) < self.n_direct:
            s = len(self.map)
        else:
            s = self.n_direct + stable_hash(key) % max(1, self.n - self.n_direct) if self.n > self.n_direct else stable_hash(key) % self.n
        self.map[key] = s
        return s

    def state(self) -> dict[str, int]:
        return dict(self.map)

    def load(self, d: Mapping[str, int]) -> None:
        self.map = {str(k): int(v) for k, v in d.items()}


@dataclass
class EncodedBatch:
    """Osservazioni di B individui. Tutti array numpy (la rete li converte)."""

    agent_ids: list[int]
    p_kind: np.ndarray  # int64 [B,P]
    p_sense: np.ndarray  # int64 [B,P]
    p_attr_c: np.ndarray  # int64 [B,P,Ac]
    p_cont: np.ndarray  # float32 [B,P,Fp]
    p_mask: np.ndarray  # bool [B,P]
    m_kind: np.ndarray  # int64 [B,M]
    m_cont: np.ndarray  # float32 [B,M,Fm]
    m_mask: np.ndarray  # bool [B,M]
    h_frames: np.ndarray  # float32 [B,H,T,32]
    h_fmask: np.ndarray  # bool [B,H,T]
    h_meta: np.ndarray  # float32 [B,H,Fh]
    h_mask: np.ndarray  # bool [B,H]
    g_cont: np.ndarray  # float32 [B,Fg]
    g_bag: np.ndarray  # int64 [B,G]
    target_mask: np.ndarray  # bool [B,P]: percetti indirizzabili dall'azione

    def __len__(self) -> int:
        return len(self.agent_ids)

    FIELDS = ("p_kind", "p_sense", "p_attr_c", "p_cont", "p_mask", "m_kind", "m_cont", "m_mask",
              "h_frames", "h_fmask", "h_meta", "h_mask", "g_cont", "g_bag", "target_mask")

    def rows(self, idx: Sequence[int] | np.ndarray) -> "EncodedBatch":
        idx = np.asarray(idx, dtype=np.int64)
        return EncodedBatch([self.agent_ids[i] for i in idx], *(getattr(self, f)[idx] for f in self.FIELDS))

    @classmethod
    def concat(cls, parts: Sequence["EncodedBatch"]) -> "EncodedBatch":
        if not parts:
            raise ValueError("concat di zero batch")
        ids: list[int] = []
        for p in parts:
            ids.extend(p.agent_ids)
        return cls(ids, *(np.concatenate([getattr(p, f) for p in parts], axis=0) for f in cls.FIELDS))

    def with_heard(self, i: int, frames: Sequence[np.ndarray], meta: Sequence[np.ndarray] | None = None) -> "EncodedBatch":
        """Copia della riga ``i`` con i segnali ascoltati sostituiti (interventi causali)."""
        b = self.rows([i])
        b.h_frames[:] = 0.0
        b.h_fmask[:] = False
        b.h_meta[:] = 0.0
        b.h_mask[:] = False
        T = b.h_frames.shape[2]
        for k, fr in enumerate(list(frames)[: b.h_frames.shape[1]]):
            f = np.asarray(fr, dtype=np.float32).reshape(-1, FRAME_DIM)[:T]
            b.h_frames[0, k, : f.shape[0]] = f
            b.h_fmask[0, k, : f.shape[0]] = True
            b.h_mask[0, k] = True
            if meta is not None:
                b.h_meta[0, k] = meta[k]
            else:
                b.h_meta[0, k] = self.h_meta[i, min(k, self.h_meta.shape[1] - 1)]
        return b


class ObsEncoder:
    """Osservazione → array. Un encoder per specie (vocabolario e slot condivisi)."""

    N_PCONT_BASE = 7  # log1p mag, cos b, sin b, has_b, dist, has_d, contact
    N_MCONT = 6  # cos b, sin b, dist, has_d, age, confidence
    N_HMETA = 4 + len(VIA)  # log1p power, cos, sin, has_hint, via onehot

    def __init__(self, concepts: Iterable[str], action_space: ActionSpace, cfg: EncoderConfig | None = None,
                 advice: bool = False):
        self.cfg = cfg or EncoderConfig()
        c = self.cfg
        self.space = action_space
        vocab = sorted(set(concepts) | {it.name for it in action_space.intents}
                       | {o for it in action_space.intents for p in it.params for o in p.options}
                       | {f"stage/{s}" for s in STAGES} | {"item/none"})
        self.concepts = vocab
        self._c2i = {cn: i + 2 for i, cn in enumerate(vocab)}
        self.n_concepts = 2 + len(vocab) + c.n_hash_concepts
        self.intero = _Registry(c.intero_slots)
        self.sky = _Registry(c.sky_slots)
        self.cell = _Registry(c.cell_slots)
        self.traits = _Registry(c.trait_slots)
        self.attrs = _Registry(c.attr_slots)
        self.intent_names = [it.name for it in action_space.intents]
        self._intent_index = {n: i for i, n in enumerate(self.intent_names)}
        self.advice = advice
        # consiglio del Sistema 2: intento one-hot + età + argomenti discreti one-hot,
        # uno slot per (nome, tipo, cardinalità) come le teste d'azione della rete
        self._adv_arg: dict[tuple[str, str], tuple[int, str, int, tuple[str, ...]]] = {}
        sigs: dict[tuple, int] = {}
        width = 0
        for it in action_space.intents:
            for p in it.params:
                if p.kind == "percept":
                    continue
                n = p.n if p.kind == "choice" else len(p.options)
                sig = (p.name, p.kind, n, p.options)
                if sig not in sigs:
                    sigs[sig] = width
                    width += n
                self._adv_arg[(it.name, p.name)] = (sigs[sig], p.kind, n, p.options)
        self.n_advice = len(self.intent_names) + 1 + width
        self.n_pcont = self.N_PCONT_BASE + c.attr_slots
        # globale: intero, pain, pleasure, sky sin/cos, cell, traits, stage(3), inv_count,
        # last_result (successo ±1, moved), advice (n_intents + età)
        self.n_gcont = (c.intero_slots + 2 + 2 * c.sky_slots + c.cell_slots + c.trait_slots + 3 + 1 + 2
                        + (self.n_advice if advice else 0))

    # ------------------------------------------------------------- concetti
    def concept_id(self, cn: str) -> int:
        i = self._c2i.get(cn)
        if i is not None:
            return i
        return 2 + len(self.concepts) + stable_hash(cn) % self.cfg.n_hash_concepts

    def intent_index(self, name: str) -> int:
        return self._intent_index[name]

    def _encode_advice(self, out: np.ndarray, action: Any, age: float) -> None:
        ni = len(self.intent_names)
        k = self._intent_index.get(action.intent)
        if k is None:
            return
        out[k] = 1.0
        out[ni] = float(np.clip(age, 0.0, 1.0))
        for pname, v in action.args.items():
            slot = self._adv_arg.get((action.intent, pname))
            if slot is None:
                continue
            o, kind, n, options = slot
            j = (options.index(v) if v in options else -1) if kind == "concept" else (int(v) if isinstance(v, (int, np.integer)) else -1)
            if 0 <= j < n:
                out[ni + 1 + o + j] = 1.0

    # ---------------------------------------------------------------- stato
    def state_dict(self) -> dict[str, Any]:
        return {"intero": self.intero.state(), "sky": self.sky.state(), "cell": self.cell.state(),
                "traits": self.traits.state(), "attrs": self.attrs.state(), "concepts": list(self.concepts)}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        if list(d["concepts"]) != list(self.concepts):
            raise ValueError("vocabolario di concetti diverso da quello del checkpoint")
        for k in ("intero", "sky", "cell", "traits", "attrs"):
            getattr(self, k).load(d[k])

    # ---------------------------------------------------------------- batch
    def empty(self, n: int) -> EncodedBatch:
        c = self.cfg
        P, M, H, T = c.max_percepts, c.max_memory, c.max_heard, c.max_frames
        Hh = max(H, 1)
        return EncodedBatch(
            agent_ids=[-1] * n,
            p_kind=np.zeros((n, P), np.int64),
            p_sense=np.zeros((n, P), np.int64),
            p_attr_c=np.zeros((n, P, c.attr_concepts), np.int64),
            p_cont=np.zeros((n, P, self.n_pcont), np.float32),
            p_mask=np.zeros((n, P), bool),
            m_kind=np.zeros((n, M), np.int64),
            m_cont=np.zeros((n, M, self.N_MCONT), np.float32),
            m_mask=np.zeros((n, M), bool),
            h_frames=np.zeros((n, Hh, T, FRAME_DIM), np.float32),
            h_fmask=np.zeros((n, Hh, T), bool),
            h_meta=np.zeros((n, Hh, self.N_HMETA), np.float32),
            h_mask=np.zeros((n, Hh), bool),
            g_cont=np.zeros((n, self.n_gcont), np.float32),
            g_bag=np.zeros((n, c.bag_size), np.int64),
            target_mask=np.zeros((n, P), bool),
        )

    def encode(
        self,
        obs: Sequence[Observation],
        traits: Sequence[Mapping[str, float]] | None = None,
        stages: Sequence[str] | None = None,
        memory: Sequence[Sequence[tuple[str, float, float, float, float]]] | None = None,
        advice: Sequence[tuple[Any, float]] | None = None,
    ) -> EncodedBatch:
        """``memory[i]`` = lista di (kind, bearing_rel, distanza, età_norm, confidenza);
        ``advice[i]`` = (``Action`` consigliata o None, età normalizzata del consiglio)."""
        c = self.cfg
        n = len(obs)
        b = self.empty(n)
        P, Hn, T = c.max_percepts, b.h_frames.shape[1], c.max_frames
        ldist = math.log1p(c.dist_scale)
        for i, o in enumerate(obs):
            b.agent_ids[i] = int(o.agent_id)
            # ---- percetti (ordine del mondo = indice d'azione)
            for k, p in enumerate(o.percepts[:P]):
                b.p_mask[i, k] = True
                b.p_kind[i, k] = self.concept_id(p.kind)
                b.p_sense[i, k] = 1 + SENSES.index(p.sense)
                pc = b.p_cont[i, k]
                pc[0] = math.log1p(max(0.0, float(p.magnitude)))
                if p.bearing is not None:
                    pc[1], pc[2], pc[3] = math.cos(p.bearing), math.sin(p.bearing), 1.0
                if p.distance is not None:
                    pc[4] = math.log1p(max(0.0, float(p.distance))) / ldist
                    pc[5] = 1.0
                    pc[6] = 1.0 if p.distance <= 1.5 else 0.0
                ac = 0
                for key in sorted(p.attrs):
                    v = p.attrs[key]
                    if key == "entity_id":
                        continue  # maniglia opaca dell'individuo: nessun significato fisico
                    if isinstance(v, str):
                        if ac < c.attr_concepts:
                            b.p_attr_c[i, k, ac] = self.concept_id(v)
                            ac += 1
                    elif isinstance(v, bool):
                        pc[self.N_PCONT_BASE + self.attrs.slot(key)] = 1.0 if v else -1.0
                    else:
                        pc[self.N_PCONT_BASE + self.attrs.slot(key)] = float(np.clip(v, -4.0, 4.0))
            np.copyto(b.target_mask[i], b.p_mask[i])
            if c.target_scope == "max_refs":
                b.target_mask[i, self.space.max_refs:] = False
            # ---- campo
            for k, h in enumerate(o.heard[:Hn] if c.max_heard else []):
                fr = np.asarray(h.frames, np.float32).reshape(-1, FRAME_DIM)[:T]
                b.h_frames[i, k, : fr.shape[0]] = fr
                b.h_fmask[i, k, : fr.shape[0]] = True
                b.h_mask[i, k] = True
                hm = b.h_meta[i, k]
                hm[0] = math.log1p(max(0.0, float(h.power)) / c.power_scale)
                if h.source_hint is not None:
                    hm[1], hm[2], hm[3] = math.cos(h.source_hint), math.sin(h.source_hint), 1.0
                hm[4 + (VIA.index(h.via) if h.via in VIA else 0)] = 1.0
            # ---- mappa cognitiva
            if memory is not None:
                for k, (kind, bear, dist, age, conf) in enumerate(memory[i][: c.max_memory]):
                    b.m_mask[i, k] = True
                    b.m_kind[i, k] = self.concept_id(kind)
                    mc = b.m_cont[i, k]
                    mc[0], mc[1] = math.cos(bear), math.sin(bear)
                    mc[2] = math.log1p(max(0.0, dist)) / ldist
                    mc[3] = 1.0
                    mc[4] = float(np.clip(age, 0.0, 1.0))
                    mc[5] = float(np.clip(conf, 0.0, 1.0))
            # ---- globale
            g = b.g_cont[i]
            off = 0
            for key, v in o.intero.items():
                g[off + self.intero.slot(key)] = 2.0 * (float(v) - 0.5)
            off += c.intero_slots
            g[off] = float(np.clip(o.pain, 0.0, 8.0))
            g[off + 1] = float(np.clip(o.pleasure, 0.0, 8.0))
            off += 2
            for key, v in o.sky.items():
                s = self.sky.slot(key)
                g[off + 2 * s] = math.cos(2 * math.pi * float(v))
                g[off + 2 * s + 1] = math.sin(2 * math.pi * float(v))
            off += 2 * c.sky_slots
            bag: list[int] = []
            for key in sorted(o.cell):
                v = o.cell[key]
                if isinstance(v, str):
                    bag.append(self.concept_id(v))
                elif isinstance(v, bool):
                    g[off + self.cell.slot(key)] = 1.0 if v else -1.0
                else:
                    g[off + self.cell.slot(key)] = float(np.clip(v, -4.0, 4.0))
            off += c.cell_slots
            if traits is not None:
                for key, v in traits[i].items():
                    g[off + self.traits.slot(key)] = 2.0 * (float(np.clip(v, 0.0, 1.0)) - 0.5)
            off += c.trait_slots
            st = stages[i] if stages is not None else "adult"
            if st in STAGES:
                g[off + STAGES.index(st)] = 1.0
            bag.append(self.concept_id(f"stage/{st}"))
            off += 3
            inv = [x for x in o.inventory if x != "item/none"]
            g[off] = len(inv) / 4.0
            bag.extend(self.concept_id(x) for x in inv)
            off += 1
            lr = o.last_result
            if lr is not None:
                g[off] = 1.0 if lr.success else -1.0
                g[off + 1] = float(lr.detail.get("moved", 0)) if isinstance(lr.detail.get("moved", 0), (int, float)) else 0.0
                bag.append(self.concept_id(lr.intent))
            off += 2
            if self.advice:
                if advice is not None and advice[i][0] is not None:
                    self._encode_advice(g[off : off + self.n_advice], advice[i][0], advice[i][1])
                off += self.n_advice
            assert off == self.n_gcont, (off, self.n_gcont)
            for k, cid in enumerate(bag[: c.bag_size]):
                b.g_bag[i, k] = cid
        return b
