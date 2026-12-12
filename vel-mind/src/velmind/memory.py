"""Memoria per individuo: finestra di lavoro, episodica, semantica.

Tre strati con costo e funzione diversi (tutto numpy, nessun modello esterno):

``finestra``   righe recenti in ordine cronologico, **append-only a pagine**:
               si scartano le righe vecchie solo quando il totale supera
               ``window_tokens`` e per una pagina intera (``window_page_tokens``),
               così tra due tagli il testo del prompt cresce soltanto in coda e
               la prefix cache del server resta valida.
``episodica``  episodi con importanza; recupero alla Generative Agents:
               ``score = w_rec·exp(-Δt/τ) + w_imp·importanza + w_rel·coseno + w_spa·exp(-d/s)``
               dove il coseno è fra vettori di *feature hashing* (con segno) dei
               tag di concetto (più il namespace con peso 0.5, cioè "tipo").
               Episodi quasi uguali si fondono (contatore); a capacità piena
               si espelle il minimo di ``importanza·recency·(1+0.1·ln(1+n-1))``.
``semantica``  fatti consolidati nel sonno: coppie (contesto → esito) contate
               fra osservazioni consecutive (il contesto include le azioni
               scelte), mostrate solo se la frequenza ha limite inferiore di
               Wilson ≥ ``min_conf`` e supera di ``lift_min`` il tasso di base.
               I conteggi decadono ad ogni sonno (``semantic_decay``) così un
               mito smentito dall'esperienza viene abbandonato.

La lunghezza della memoria è un parametro dello studio (TerraLingua: memoria
lunga ⇒ vite brevi): ``capacity``, ``window_tokens``, ``retrieve_k``.
"""
from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .lexicon import Lexicon
from .tokenizer import ByteEstimator, Tokenizer


@dataclass
class MemoryConfig:
    capacity: int = 256
    window_tokens: int = 1024
    window_page_tokens: int = 256
    retrieve_k: int = 4
    retrieve_lines_per_episode: int = 4
    hash_dim: int = 256
    tau_recency: float = 192.0  # ticks (3 giorni da 64 tick)
    tau_forget: float = 1280.0  # ticks (20 giorni)
    w_rec: float = 1.0
    w_imp: float = 1.0
    w_rel: float = 1.0
    w_spa: float = 0.25
    spatial_scale: float = 8.0  # celle
    store_threshold: float = 0.2  # sotto questa importanza l'osservazione resta solo in finestra
    window_min_importance: float = 0.0
    dedup_window: int = 64
    dedup_cos: float = 0.95
    dedup_imp_delta: float = 0.25
    recent_frac: float = 0.6
    retrieve_frac: float = 0.25
    semantic_frac: float = 0.25
    ticks_per_day: int = 64
    min_support: int = 4
    min_conf: float = 0.45
    lift_min: float = 1.5
    max_facts: int = 48
    semantic_decay: float = 0.95
    max_pairs: int = 2000
    max_ctx_tags: int = 12
    transfer_weight: float = 1.0
    summary_importance: float = 0.9
    summary_max_tokens: int = 256
    summary_lines: int = 24

    def __post_init__(self) -> None:
        if self.capacity < 1 or self.hash_dim < 8:
            raise ValueError("capacity>=1 e hash_dim>=8")
        if self.window_page_tokens > self.window_tokens:
            raise ValueError("window_page_tokens deve essere <= window_tokens")


@dataclass
class MemoryContext:
    semantic_lines: list[str]
    retrieved_lines: list[str]
    recent_lines: list[str]
    n_tokens: int
    window_start_tick: int | None = None
    n_retrieved_episodes: int = 0


@dataclass
class SleepReport:
    tick: int
    n_day_episodes: int
    n_facts: int
    n_new_facts: int
    n_total_episodes: int
    summary: str | None = None


@dataclass(frozen=True)
class SemanticFact:
    ctx: str
    outcome: str
    n_ctx: float
    n_pair: float
    p: float
    wilson_lower: float
    lift: float


def wilson_lower(k: float, n: float, z: float = 1.96) -> float:
    """Limite inferiore dell'intervallo di Wilson per una proporzione k/n."""
    if n <= 0:
        return 0.0
    p = min(1.0, max(0.0, k / n))
    den = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(max(0.0, p * (1 - p) / n + z * z / (4 * n * n)))
    return max(0.0, (centre - margin) / den)


@lru_cache(maxsize=65536)
def _hash(feature: str) -> tuple[int, int]:
    h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
    return h >> 1, 1 if (h & 1) else -1


def hash_vector(tags: Iterable[str], dim: int) -> np.ndarray:
    """Vettore L2-normalizzato di feature hashing: tag (peso 1) e namespace (0.5)."""
    v = np.zeros(dim, dtype=np.float32)
    for t in tags:
        base = t.rsplit(":", 1)[0] if ":" in t else t
        i, s = _hash("t|" + t)
        v[i % dim] += s
        if "/" in base:
            i, s = _hash("n|" + base.split("/", 1)[0])
            v[i % dim] += 0.5 * s
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _tag_rank(tag: str) -> int:
    return _hash("r|" + tag)[0]


class AgentMemory:
    def __init__(
        self,
        agent_id: int,
        cfg: MemoryConfig | None = None,
        tokenizer: Tokenizer | None = None,
        lexicon: Lexicon | None = None,
    ):
        self.agent_id = agent_id
        self.cfg = cfg or MemoryConfig()
        self.tok: Tokenizer = tokenizer or ByteEstimator()
        self.lex = lexicon
        c = self.cfg
        # finestra
        self._win: list[tuple[int, str, int, int]] = []  # (tick, riga, token, offset cumulativo di inizio)
        self._win_tokens = 0
        self._cum = 0  # token totali mai inseriti in finestra (àncora delle pagine)
        # episodica (slot a capacità fissa)
        self._vec = np.zeros((c.capacity, c.hash_dim), dtype=np.float32)
        self._imp = np.zeros(c.capacity)
        self._last = np.zeros(c.capacity)
        self._first = np.zeros(c.capacity)
        self._cnt = np.zeros(c.capacity)
        self._pos = np.full((c.capacity, 2), np.nan)
        self._alive = np.zeros(c.capacity, dtype=bool)
        self._seq = np.zeros(c.capacity, dtype=np.int64)
        self._meta: list[dict[str, Any] | None] = [None] * c.capacity
        self._seq_counter = 0
        self._recent: deque[tuple[int, int]] = deque(maxlen=c.dedup_window)
        # semantica
        self._ctx: dict[str, float] = {}
        self._pair: dict[tuple[str, str], float] = {}
        self._out: dict[str, float] = {}
        self._total = 0.0
        self._day_ctx: dict[str, float] = {}
        self._day_pair: dict[tuple[str, str], float] = {}
        self._day_out: dict[str, float] = {}
        self._day_total = 0.0
        self._pending: set[str] = set()
        self._last_sleep_tick = -1
        self._known_facts: set[tuple[str, str]] = set()

    # ------------------------------------------------------------------ write
    def observe(
        self,
        tick: int,
        lines: Sequence[str],
        importance: float,
        tags: Iterable[str],
        outcomes: Iterable[str] = (),
        pos: tuple[float, float] | None = None,
        to_window: bool = True,
    ) -> None:
        c = self.cfg
        tags = frozenset(tags)
        outcomes = frozenset(outcomes)
        if to_window and lines and importance >= c.window_min_importance:
            for ln in lines:
                self._push_window(tick, ln)
        # conteggi giornalieri (contesto = tag dell'osservazione/decisione precedente)
        self._day_total += 1
        for o in outcomes:
            self._day_out[o] = self._day_out.get(o, 0.0) + 1
        for t in self._pending:
            self._day_ctx[t] = self._day_ctx.get(t, 0.0) + 1
            for o in outcomes:
                key = (t, o)
                self._day_pair[key] = self._day_pair.get(key, 0.0) + 1
        self._pending = set(sorted(tags, key=_tag_rank)[: c.max_ctx_tags])
        if importance >= c.store_threshold and tags:
            self._store(tick, tuple(lines), float(importance), tags, pos, "obs")

    def record_decision(self, tick: int, text: str, tags: Iterable[str] = ()) -> None:
        """Registra la riga di decisione nella finestra e i suoi tag nel contesto
        che precede il prossimo esito."""
        line = text.rstrip("\n")
        if line:
            self._push_window(tick, line)
        self._pending |= set(tags)

    def _push_window(self, tick: int, line: str) -> None:
        n = self.tok.count(line + "\n")
        self._win.append((tick, line, n, self._cum))
        self._cum += n
        self._win_tokens += n
        c = self.cfg
        if self._win_tokens > c.window_tokens:
            target = c.window_tokens - c.window_page_tokens
            drop = 0
            while drop < len(self._win) and self._win_tokens > target:
                self._win_tokens -= self._win[drop][2]
                drop += 1
            del self._win[:drop]

    # --------------------------------------------------------------- episodic
    def _store(self, tick, lines, importance, tags, pos, kind, dedup: bool = True) -> int | None:
        c = self.cfg
        vec = hash_vector(tags, c.hash_dim)
        if dedup:
            best, best_cos = None, c.dedup_cos
            for slot, seq in self._recent:
                if not self._alive[slot] or self._seq[slot] != seq or self._meta[slot]["kind"] != kind:
                    continue
                cos = float(self._vec[slot] @ vec)
                if cos >= best_cos and abs(self._imp[slot] - importance) <= c.dedup_imp_delta:
                    best, best_cos = slot, cos
            if best is not None:
                self._cnt[best] += 1
                self._last[best] = tick
                self._imp[best] = max(self._imp[best], importance)
                self._meta[best]["lines"] = lines
                if pos is not None:
                    self._pos[best] = pos
                return best
        slot = self._free_slot(tick)
        self._vec[slot] = vec
        self._imp[slot] = importance
        self._last[slot] = self._first[slot] = tick
        self._cnt[slot] = 1
        self._pos[slot] = pos if pos is not None else (np.nan, np.nan)
        self._alive[slot] = True
        self._seq_counter += 1
        self._seq[slot] = self._seq_counter
        self._meta[slot] = {"lines": lines, "tags": tags, "kind": kind}
        self._recent.append((slot, self._seq_counter))
        return slot

    def _free_slot(self, tick: int) -> int:
        free = np.flatnonzero(~self._alive)
        if free.size:
            return int(free[0])
        alive = np.flatnonzero(self._alive)
        recency = np.exp(-(tick - self._last[alive]) / self.cfg.tau_forget)
        forget = self._imp[alive] * recency * (1.0 + 0.1 * np.log1p(self._cnt[alive] - 1))
        order = np.lexsort((self._seq[alive], self._last[alive], forget))  # minimo oblio, a parità il più vecchio
        victim = int(alive[order[0]])
        self._alive[victim] = False
        self._meta[victim] = None
        return victim

    def __len__(self) -> int:
        return int(self._alive.sum())

    def retrieve(
        self, tick: int, query_tags: Iterable[str], k: int | None = None, pos: tuple[float, float] | None = None, exclude_from_tick: int | None = None
    ) -> list[int]:
        """Slot dei migliori episodi per punteggio (decrescente, deterministico)."""
        c = self.cfg
        k = c.retrieve_k if k is None else k
        mask = self._alive.copy()
        if exclude_from_tick is not None:
            mask &= self._last < exclude_from_tick
        idx = np.flatnonzero(mask)
        if idx.size == 0 or k <= 0:
            return []
        s = self.scores(tick, query_tags, pos, idx)
        order = np.lexsort((self._seq[idx], -self._last[idx], -s))
        return [int(idx[i]) for i in order[:k]]

    def scores(self, tick: int, query_tags: Iterable[str], pos: tuple[float, float] | None, idx: np.ndarray | None = None) -> np.ndarray:
        c = self.cfg
        if idx is None:
            idx = np.flatnonzero(self._alive)
        rec = np.exp(-np.maximum(0.0, tick - self._last[idx]) / c.tau_recency)
        q = hash_vector(query_tags, c.hash_dim)
        rel = np.maximum(self._vec[idx] @ q, 0.0) if q.any() else np.zeros(idx.size)
        spa = np.zeros(idx.size)
        if pos is not None:
            d = np.hypot(self._pos[idx, 0] - pos[0], self._pos[idx, 1] - pos[1])
            known = ~np.isnan(d)
            spa[known] = np.exp(-d[known] / c.spatial_scale)
        return c.w_rec * rec + c.w_imp * self._imp[idx] + c.w_rel * rel + c.w_spa * spa

    # --------------------------------------------------------------- semantic
    def facts(self) -> list[SemanticFact]:
        c = self.cfg
        out: list[SemanticFact] = []
        total = max(self._total, 1.0)
        for (ctx, o), k in self._pair.items():
            n = self._ctx.get(ctx, 0.0)
            if n < c.min_support:
                continue
            k = min(k, n)
            p = k / n
            lo = wilson_lower(k, n)
            base = max(self._out.get(o, 0.0) / total, 1e-6)
            lift = p / base
            if lo >= c.min_conf and lift >= c.lift_min:
                out.append(SemanticFact(ctx, o, n, k, p, lo, lift))
        out.sort(key=lambda f: (-f.wilson_lower, -f.n_ctx, f.ctx, f.outcome))
        return out[: c.max_facts]

    def _tag_words(self, tag: str) -> list[str]:
        assert self.lex is not None
        if ":" in tag:
            base, lvl = tag.rsplit(":", 1)
            return [self.lex.ensure(base), self.lex.ensure("meta/level_low" if lvl == "low" else "meta/level_high")]
        return [self.lex.ensure(tag)]

    def format_fact(self, f: SemanticFact) -> str:
        lex = self.lex
        assert lex is not None
        level = "meta/level_high" if f.wilson_lower >= 0.8 else "meta/level_ok" if f.wilson_lower >= 0.6 else "meta/level_low"
        parts = [lex.ensure("meta/fact")] + self._tag_words(f.ctx) + [lex.ensure("meta/leads")] + self._tag_words(f.outcome) + [lex.ensure(level)]
        return " ".join(parts)

    def semantic_lines(self, query_tags: Iterable[str] = ()) -> list[str]:
        if self.lex is None:
            return []
        q = set(query_tags)
        fs = self.facts()
        fs.sort(key=lambda f: 0 if f.ctx in q else 1)  # stabile: i fatti sul contesto presente prima
        return [self.format_fact(f) for f in fs]

    # ---------------------------------------------------------------- context
    def build_context(
        self,
        tick: int,
        budget_tokens: int,
        query_tags: Iterable[str] = (),
        pos: tuple[float, float] | None = None,
    ) -> MemoryContext:
        """Priorità: recente → recuperato → semantico; ciascuno ha un tetto in
        frazione del budget. Taglio deterministico (vedi docstring modulo)."""
        c = self.cfg
        tok = self.tok
        query_tags = list(query_tags)
        used = 0
        # recente: l'inizio è una riga che apre una pagina (offset cumulativo che
        # supera un multiplo di window_page_tokens), la più vecchia che entra nel
        # tetto: così il testo cresce solo in coda finché il tetto non impone un
        # salto di pagina. Se nessuna pagina entra, si scende a riga singola.
        cap = int(budget_tokens * c.recent_frac)
        recent: list[str] = []
        start_tick = None
        t_used = 0
        if self._win:
            page = max(1, c.window_page_tokens)
            suffix = np.cumsum([w[2] for w in reversed(self._win)])[::-1]  # token da i alla fine
            start = None
            prev_cum = None
            for i, (_, _, _, cum) in enumerate(self._win):
                is_start = i == 0 or (prev_cum is not None and cum // page > prev_cum // page)
                prev_cum = cum
                if is_start and suffix[i] <= cap:
                    start = i
                    break
            if start is None:
                start = len(self._win)
                while start > 0 and (suffix[start - 1] <= cap):
                    start -= 1
            if start < len(self._win):
                recent = [w[1] for w in self._win[start:]]
                start_tick = self._win[start][0]
                t_used = int(suffix[start])
        used += t_used
        # recuperato
        retrieved: list[str] = []
        n_ep = 0
        cap_r = min(int(budget_tokens * c.retrieve_frac), budget_tokens - used)
        r_used = 0
        slots = self.retrieve(tick, query_tags, c.retrieve_k, pos, exclude_from_tick=start_tick)
        blocks = []
        for slot in sorted(slots, key=lambda s: (self._last[s], self._seq[s])):
            blocks.append(self._episode_block(slot, tick))
        for blk in blocks:
            n = sum(tok.count(ln + "\n") for ln in blk)
            if r_used + n > cap_r:
                continue
            retrieved.extend(blk)
            r_used += n
            n_ep += 1
        used += r_used
        # semantico
        sem: list[str] = []
        cap_s = min(int(budget_tokens * c.semantic_frac), budget_tokens - used)
        s_used = 0
        for ln in self.semantic_lines(query_tags):
            n = tok.count(ln + "\n")
            if s_used + n > cap_s:
                break
            sem.append(ln)
            s_used += n
        used += s_used
        return MemoryContext(sem, retrieved, recent, used, start_tick, n_ep)

    def _episode_block(self, slot: int, tick: int) -> list[str]:
        meta = self._meta[slot]
        lines = list(meta["lines"][: self.cfg.retrieve_lines_per_episode])
        if self.lex is None:
            return lines
        days = max(0, int((tick - self._last[slot]) // self.cfg.ticks_per_day))
        head = [self.lex.ensure("meta/memory"), self.lex.ensure("meta/ago"), self.lex.number_word(days)]
        if self._cnt[slot] > 1:
            head += [self.lex.ensure("meta/times"), self.lex.number_word(int(self._cnt[slot]))]
        return [" ".join(head)] + lines

    # ------------------------------------------------------------------ sleep
    def sleep(self, tick: int, summarizer: Callable[[str], str] | None = None) -> SleepReport:
        c = self.cfg
        # decadimento e fusione dei conteggi del giorno
        d = c.semantic_decay
        self._ctx = {k: v * d for k, v in self._ctx.items()}
        self._pair = {k: v * d for k, v in self._pair.items()}
        self._out = {k: v * d for k, v in self._out.items()}
        self._total *= d
        for k, v in self._day_ctx.items():
            self._ctx[k] = self._ctx.get(k, 0.0) + v
        for k, v in self._day_pair.items():
            self._pair[k] = self._pair.get(k, 0.0) + v
        for k, v in self._day_out.items():
            self._out[k] = self._out.get(k, 0.0) + v
        self._total += self._day_total
        self._ctx = {k: v for k, v in self._ctx.items() if v >= 0.05}
        self._pair = {k: v for k, v in self._pair.items() if v >= 0.05 and k[0] in self._ctx}
        if len(self._pair) > c.max_pairs:
            keep = sorted(self._pair.items(), key=lambda kv: (-kv[1], kv[0]))[: c.max_pairs]
            self._pair = dict(keep)
        self._day_ctx, self._day_pair, self._day_out, self._day_total = {}, {}, {}, 0.0

        facts = {(f.ctx, f.outcome) for f in self.facts()}
        n_new = len(facts - self._known_facts)
        self._known_facts = facts

        day = np.flatnonzero(self._alive & (self._last > self._last_sleep_tick))
        summary = None
        if summarizer is not None and day.size:
            order = np.lexsort((self._seq[day], -self._last[day], -self._imp[day]))
            lines: list[str] = []
            used = 0
            tags: set[str] = set()
            for i in order[: c.summary_lines]:
                slot = int(day[i])
                for ln in self._meta[slot]["lines"]:
                    n = self.tok.count(ln + "\n")
                    if used + n > c.summary_max_tokens:
                        break
                    lines.append(ln)
                    used += n
                tags |= set(self._meta[slot]["tags"])
            s = summarizer("\n".join(lines)).strip()
            if s:
                summary = s
                keep_tags = frozenset(sorted(tags, key=_tag_rank)[:24])
                self._store(tick, tuple(s.splitlines()[:3]), c.summary_importance, keep_tags, None, "summary", dedup=False)
        self._win, self._win_tokens = [], 0
        self._pending = set()
        self._last_sleep_tick = tick
        return SleepReport(tick, int(day.size), len(facts), n_new, len(self), summary)

    # ------------------------------------------------------------- inheritance
    def inherit_from(
        self,
        others: Sequence["AgentMemory"],
        fraction: float,
        rng: np.random.Generator,
        noise: float = 0.0,
    ) -> int:
        """Trasmissione culturale in-context: copia una frazione dei fatti
        semantici dei genitori (con rumore moltiplicativo sulla frequenza e
        peso ``transfer_weight``). Ritorna il numero di fatti copiati."""
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction in [0,1]")
        w = self.cfg.transfer_weight
        copied = 0
        seen_ctx: set[str] = set()
        for o in others:
            for f in o.facts():
                if rng.random() >= fraction:
                    continue
                p = float(np.clip(f.p * (1.0 + noise * rng.standard_normal()), 0.02, 1.0))
                if f.ctx not in seen_ctx:
                    seen_ctx.add(f.ctx)
                    self._ctx[f.ctx] = self._ctx.get(f.ctx, 0.0) + f.n_ctx * w
                key = (f.ctx, f.outcome)
                self._pair[key] = self._pair.get(key, 0.0) + p * f.n_ctx * w
                copied += 1
        return copied

    # ----------------------------------------------------------------- state
    def state_dict(self) -> dict[str, Any]:
        eps = []
        for slot in np.flatnonzero(self._alive):
            m = self._meta[slot]
            eps.append(
                {
                    "seq": int(self._seq[slot]),
                    "first": float(self._first[slot]),
                    "last": float(self._last[slot]),
                    "imp": float(self._imp[slot]),
                    "count": float(self._cnt[slot]),
                    "pos": None if np.isnan(self._pos[slot, 0]) else [float(self._pos[slot, 0]), float(self._pos[slot, 1])],
                    "lines": list(m["lines"]),
                    "tags": sorted(m["tags"]),
                    "kind": m["kind"],
                }
            )
        eps.sort(key=lambda e: e["seq"])
        return {
            "agent_id": self.agent_id,
            "cfg": asdict(self.cfg),
            "window": [[t, ln, n, cum] for t, ln, n, cum in self._win],
            "cum": self._cum,
            "episodes": eps,
            "seq_counter": self._seq_counter,
            "recent_seq": [int(s) for _, s in self._recent],
            "ctx": dict(sorted(self._ctx.items())),
            "pair": [[a, b, v] for (a, b), v in sorted(self._pair.items())],
            "out": dict(sorted(self._out.items())),
            "total": self._total,
            "day_ctx": dict(sorted(self._day_ctx.items())),
            "day_pair": [[a, b, v] for (a, b), v in sorted(self._day_pair.items())],
            "day_out": dict(sorted(self._day_out.items())),
            "day_total": self._day_total,
            "pending": sorted(self._pending),
            "last_sleep_tick": self._last_sleep_tick,
            "known_facts": sorted([a, b] for a, b in self._known_facts),
        }

    @classmethod
    def from_state_dict(
        cls, d: Mapping[str, Any], tokenizer: Tokenizer | None = None, lexicon: Lexicon | None = None
    ) -> "AgentMemory":
        cfg = MemoryConfig(**d["cfg"])
        m = cls(int(d["agent_id"]), cfg, tokenizer, lexicon)
        m._win = [(int(t), ln, int(n), int(cum)) for t, ln, n, cum in d["window"]]
        m._win_tokens = sum(w[2] for w in m._win)
        m._cum = int(d["cum"])
        slot_of: dict[int, int] = {}
        for slot, e in enumerate(d["episodes"]):
            tags = frozenset(e["tags"])
            m._vec[slot] = hash_vector(tags, cfg.hash_dim)
            m._imp[slot] = e["imp"]
            m._last[slot] = e["last"]
            m._first[slot] = e["first"]
            m._cnt[slot] = e["count"]
            m._pos[slot] = e["pos"] if e["pos"] is not None else (np.nan, np.nan)
            m._alive[slot] = True
            m._seq[slot] = e["seq"]
            m._meta[slot] = {"lines": tuple(e["lines"]), "tags": tags, "kind": e["kind"]}
            slot_of[e["seq"]] = slot
        m._seq_counter = int(d["seq_counter"])
        m._recent = deque(((slot_of[s], s) for s in d["recent_seq"] if s in slot_of), maxlen=cfg.dedup_window)
        m._ctx = {k: float(v) for k, v in d["ctx"].items()}
        m._pair = {(a, b): float(v) for a, b, v in d["pair"]}
        m._out = {k: float(v) for k, v in d["out"].items()}
        m._total = float(d["total"])
        m._day_ctx = {k: float(v) for k, v in d["day_ctx"].items()}
        m._day_pair = {(a, b): float(v) for a, b, v in d["day_pair"]}
        m._day_out = {k: float(v) for k, v in d["day_out"].items()}
        m._day_total = float(d["day_total"])
        m._pending = set(d["pending"])
        m._last_sleep_tick = int(d["last_sleep_tick"])
        m._known_facts = {(a, b) for a, b in d["known_facts"]}
        return m
