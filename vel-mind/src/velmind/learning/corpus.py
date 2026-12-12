"""Corpus culturale che si ACCUMULA tra generazioni.

Motivazione. Addestrare ogni generazione solo sul testo prodotto dalla
precedente fa perdere le code della distribuzione (Shumailov et al., Nature
2024). Gerstgrasser et al., *Is Model Collapse Inevitable? Breaking the Curse
of Recursion by Accumulating Real and Synthetic Data* (arXiv:2404.01413,
ICML 2024 workshop), mostrano che se i dati sintetici si *accumulano* accanto
a quelli precedenti, invece di sostituirli, l'errore resta limitato. Qui:

* nessuna generazione viene mai scartata né riscritta (``AccumulatingCorpus``);
* il campionamento del mix di pretraining pesca SEMPRE da tutte le generazioni
  passate, privilegiando le recenti ma con un pavimento per le vecchie;
* una frazione ancora (``anchor_frac``) è testo ``source='world'``, cioè reso
  dal simulatore e quindi vero per costruzione.

Il modulo include le metriche di collasso (massa della coda, ritenzione dei
tipi, KL tra distribuzioni di unigrammi/bigrammi di generazioni consecutive).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Protocol, Sequence

import numpy as np

SOURCES = ("world", "agent")
MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1


class TokenCounter(Protocol):
    """Contratto minimo di tokenizzatore per il corpus."""

    def count(self, text: str) -> int: ...


class WhitespaceCounter:
    """Contatore a parole (stima grezza, deterministica, senza dipendenze)."""

    def count(self, text: str) -> int:
        return len(text.split())


class HFCounter:
    """Adatta un tokenizer Hugging Face (o qualunque oggetto con ``encode``)."""

    def __init__(self, tokenizer):
        self.tok = tokenizer

    def count(self, text: str) -> int:
        try:
            ids = self.tok.encode(text, add_special_tokens=False)
        except TypeError:
            ids = self.tok.encode(text)
        return len(ids)


# --------------------------------------------------------------------------
# Record
# --------------------------------------------------------------------------
Claim = tuple[str, str, str]


@dataclass
class EpisodeRecord:
    """Un episodio di vita (o un frammento) di un individuo.

    * ``lines``: testo reso dal mondo (osservazioni), con ``line_ticks``
      paralleli. Se ``line_ticks`` è vuoto si assume una riga per tick a
      partire da ``tick_start`` (saturando a ``tick_end``).
    * ``decisions``: ``(tick, testo)`` emesso dall'agente.
    * ``rewards``: un valore per tick da ``tick_start`` a ``tick_end``
      compresi, ``pleasure - pain``. I tick mancanti valgono 0.
    * ``claims``: affermazioni strutturate ``(soggetto, relazione, oggetto)``
      con id opachi, con ``claim_ticks`` paralleli opzionali (altrimenti
      l'intera finestra dell'episodio).
    * ``source``: ``'world'`` (testo reso dal simulatore) o ``'agent'``
      (testo prodotto dalla mente).
    """

    agent_id: int
    lineage: int
    generation: int
    tick_start: int
    tick_end: int
    lines: list[str] = field(default_factory=list)
    decisions: list[tuple[int, str]] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    source: str = "agent"
    line_ticks: list[int] = field(default_factory=list)
    claim_ticks: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source deve essere uno di {SOURCES}, non {self.source!r}")
        if self.tick_end < self.tick_start:
            raise ValueError("tick_end < tick_start")
        self.decisions = [(int(t), str(s)) for t, s in self.decisions]
        self.claims = [(str(s), str(r), str(o)) for s, r, o in self.claims]
        self.rewards = [float(r) for r in self.rewards]
        if self.lines and not self.line_ticks:
            self.line_ticks = [min(self.tick_start + i, self.tick_end) for i in range(len(self.lines))]
        if len(self.line_ticks) != len(self.lines):
            raise ValueError("line_ticks deve avere la stessa lunghezza di lines")
        if self.claim_ticks and len(self.claim_ticks) != len(self.claims):
            raise ValueError("claim_ticks deve avere la stessa lunghezza di claims")
        if len(self.rewards) > self.tick_end - self.tick_start + 1:
            raise ValueError("rewards più lungo della finestra dell'episodio")

    # -- accesso ---------------------------------------------------------
    def reward_at(self, tick: int) -> float:
        i = tick - self.tick_start
        return self.rewards[i] if 0 <= i < len(self.rewards) else 0.0

    def total_reward(self) -> float:
        return float(sum(self.rewards))

    def timeline(self) -> list[tuple[int, str, str]]:
        """Sequenza ordinata ``(tick, kind, testo)`` con kind ``'obs'|'act'``.

        A parità di tick le osservazioni precedono la decisione (l'agente
        decide dopo aver percepito). Ordine stabile.
        """
        items: list[tuple[int, int, int, str, str]] = []
        for i, (t, s) in enumerate(zip(self.line_ticks, self.lines)):
            items.append((t, 0, i, "obs", s))
        for i, (t, s) in enumerate(self.decisions):
            items.append((t, 1, i, "act", s))
        items.sort(key=lambda x: (x[0], x[1], x[2]))
        return [(t, k, s) for t, _, _, k, s in items]

    def text(self) -> str:
        """Rendering canonico: una riga per elemento, in ordine temporale."""
        return "\n".join(s for _, _, s in self.timeline())

    # -- serializzazione ---------------------------------------------------
    def to_json(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "lineage": self.lineage,
            "generation": self.generation,
            "tick_start": self.tick_start,
            "tick_end": self.tick_end,
            "lines": list(self.lines),
            "line_ticks": list(self.line_ticks),
            "decisions": [[t, s] for t, s in self.decisions],
            "rewards": list(self.rewards),
            "claims": [list(c) for c in self.claims],
            "claim_ticks": list(self.claim_ticks),
            "source": self.source,
        }

    @classmethod
    def from_json(cls, d: Mapping) -> "EpisodeRecord":
        return cls(
            agent_id=int(d["agent_id"]),
            lineage=int(d["lineage"]),
            generation=int(d["generation"]),
            tick_start=int(d["tick_start"]),
            tick_end=int(d["tick_end"]),
            lines=list(d.get("lines", [])),
            line_ticks=[int(x) for x in d.get("line_ticks", [])],
            decisions=[(int(t), str(s)) for t, s in d.get("decisions", [])],
            rewards=[float(x) for x in d.get("rewards", [])],
            claims=[tuple(c) for c in d.get("claims", [])],  # type: ignore[misc]
            claim_ticks=[int(x) for x in d.get("claim_ticks", [])],
            source=d.get("source", "agent"),
        )

    def digest(self) -> str:
        blob = json.dumps(self.to_json(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Shard e manifest
# --------------------------------------------------------------------------
def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ShardInfo:
    file: str
    generation: int
    n_records: int
    n_tokens: int
    tokens: list[int]  # token per record
    sources: str  # un carattere per record: 'w' o 'a'
    sha256: str

    def to_json(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_json(cls, d: Mapping) -> "ShardInfo":
        return cls(**{k: d[k] for k in ("file", "generation", "n_records", "n_tokens", "tokens", "sources", "sha256")})


class CorpusWriter:
    """Scrittore di shard ``jsonl.gz`` con manifest, a prova di interruzione.

    Ogni shard viene scritto in un file ``.part`` e reso visibile (rename
    atomico + aggiornamento atomico del manifest) solo alla chiusura. Un
    ``.part`` rimasto da un crollo viene eliminato all'apertura: i record non
    ancora chiusi in uno shard non esistono, quelli già nel manifest non
    vengono mai toccati (append-only).
    """

    def __init__(
        self,
        root: str | os.PathLike,
        counter: TokenCounter | None = None,
        shard_max_records: int = 1000,
        shard_max_tokens: int | None = None,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.counter = counter or WhitespaceCounter()
        if shard_max_records <= 0:
            raise ValueError("shard_max_records > 0")
        self.shard_max_records = shard_max_records
        self.shard_max_tokens = shard_max_tokens
        for stale in self.root.glob("*.part"):
            stale.unlink()
        self._shards: list[ShardInfo] = read_manifest(self.root)
        self._open_gen: int | None = None
        self._buf: list[str] = []
        self._buf_tokens: list[int] = []
        self._buf_sources: list[str] = []

    # -- API ---------------------------------------------------------------
    def write(self, record: EpisodeRecord, generation: int | None = None) -> int:
        """Aggiunge un record; restituisce i suoi token. ``generation`` di
        default è ``record.generation``."""
        gen = record.generation if generation is None else generation
        if self._open_gen is not None and gen != self._open_gen:
            self._close_shard()
        self._open_gen = gen
        n_tok = self.counter.count(record.text())
        self._buf.append(json.dumps(record.to_json(), ensure_ascii=False, separators=(",", ":")))
        self._buf_tokens.append(n_tok)
        self._buf_sources.append("w" if record.source == "world" else "a")
        if len(self._buf) >= self.shard_max_records or (
            self.shard_max_tokens is not None and sum(self._buf_tokens) >= self.shard_max_tokens
        ):
            self._close_shard()
        return n_tok

    def flush(self) -> None:
        self._close_shard()

    def close(self) -> None:
        self._close_shard()

    def __enter__(self) -> "CorpusWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def shards(self) -> list[ShardInfo]:
        return list(self._shards)

    # -- interni -----------------------------------------------------------
    def _next_index(self, gen: int) -> int:
        n = 0
        for s in self._shards:
            if s.generation == gen:
                n += 1
        return n

    def _close_shard(self) -> None:
        if not self._buf:
            return
        gen = self._open_gen
        assert gen is not None
        idx = self._next_index(gen)
        name = f"shard-g{gen:04d}-{idx:05d}.jsonl.gz"
        final = self.root / name
        if final.exists():
            raise FileExistsError(f"shard già esistente (corpus corrotto?): {final}")
        part = self.root / (name + ".part")
        # mtime=0 rende il gzip byte-identico tra run con gli stessi record
        with open(part, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
                for line in self._buf:
                    gz.write(line.encode("utf-8"))
                    gz.write(b"\n")
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(part, final)
        info = ShardInfo(
            file=name,
            generation=gen,
            n_records=len(self._buf),
            n_tokens=int(sum(self._buf_tokens)),
            tokens=list(self._buf_tokens),
            sources="".join(self._buf_sources),
            sha256=_sha256_file(final),
        )
        self._shards.append(info)
        write_manifest(self.root, self._shards)
        self._buf, self._buf_tokens, self._buf_sources = [], [], []


def read_manifest(root: str | os.PathLike) -> list[ShardInfo]:
    p = Path(root) / MANIFEST_NAME
    if not p.exists():
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("version") != MANIFEST_VERSION:
        raise ValueError(f"versione manifest non supportata: {d.get('version')}")
    return [ShardInfo.from_json(s) for s in d["shards"]]


def write_manifest(root: str | os.PathLike, shards: Sequence[ShardInfo]) -> None:
    d = {"version": MANIFEST_VERSION, "shards": [s.to_json() for s in shards]}
    _atomic_write_text(Path(root) / MANIFEST_NAME, json.dumps(d, separators=(",", ":")))


def iter_shard(root: str | os.PathLike, info: ShardInfo, verify: bool = False) -> Iterator[EpisodeRecord]:
    path = Path(root) / info.file
    if verify and _sha256_file(path) != info.sha256:
        raise ValueError(f"checksum errato per {path}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield EpisodeRecord.from_json(json.loads(line))


# --------------------------------------------------------------------------
# Corpus accumulante
# --------------------------------------------------------------------------
@dataclass
class AddReport:
    generation: int
    n_added: int
    n_dropped_budget: int
    tokens_added: int
    tokens_total_generation: int


@dataclass
class MixtureReport:
    n_tokens_requested: int
    n_tokens_realized: int
    shares: dict[int, float]  # quota per generazione (somma 1, pavimento rispettato)
    realized: dict[str, dict[int, int]]  # pool -> generazione -> token campionati
    anchor_frac_target: float
    anchor_frac_realized: float
    duplication: dict[str, float]  # pool -> token campionati / token distinti campionati


@dataclass
class MixtureSample:
    records: list[EpisodeRecord]
    report: MixtureReport


def generation_shares(generations: Sequence[int], w_recent: float, floor_old: float, decay: float = 0.5) -> dict[int, float]:
    """Quote di mix per generazione.

    La generazione più recente riceve ``w_recent`` della massa; le più vecchie
    si dividono ``1 - w_recent`` con peso geometrico ``decay**(età-1)`` (le
    più recenti tra le vecchie pesano di più). Ogni generazione vecchia riceve
    comunque almeno ``floor_old``: le generazioni sotto soglia sono portate al
    pavimento e la massa mancante è tolta proporzionalmente alle altre (water
    filling). Con una sola generazione la quota è 1.
    """
    gens = sorted(set(generations))
    if not gens:
        raise ValueError("nessuna generazione")
    if not (0.0 <= w_recent <= 1.0):
        raise ValueError("w_recent in [0,1]")
    if floor_old < 0:
        raise ValueError("floor_old >= 0")
    if not (0.0 < decay <= 1.0):
        raise ValueError("decay in (0,1]")
    G = len(gens)
    if G == 1:
        return {gens[0]: 1.0}
    if floor_old * (G - 1) > 1.0 + 1e-12:
        raise ValueError(f"pavimenti incompatibili: {G - 1} generazioni vecchie x {floor_old} > 1")
    newest = gens[-1]
    olds = gens[:-1][::-1]  # dalla più recente tra le vecchie
    raw_old = np.array([decay**a for a in range(len(olds))], dtype=np.float64)
    raw_old = raw_old / raw_old.sum() * (1.0 - w_recent)
    shares = {newest: w_recent}
    for g, w in zip(olds, raw_old):
        shares[g] = float(w)
    # water filling: porta al pavimento chi è sotto e ricalcola il resto
    fixed: set[int] = set()
    for _ in range(G + 1):
        low = [g for g in olds if g not in fixed and shares[g] < floor_old - 1e-15]
        if not low:
            break
        for g in low:
            shares[g] = floor_old
            fixed.add(g)
        free = [g for g in shares if g not in fixed]
        remaining = 1.0 - floor_old * len(fixed)
        tot_free = sum(max(shares[g], 0.0) for g in free)
        if not free or tot_free <= 0:
            raise ValueError("water filling impossibile")
        scale = remaining / tot_free
        for g in free:
            shares[g] = shares[g] * scale
    s = sum(shares.values())
    return {g: shares[g] / s for g in gens}


class AccumulatingCorpus:
    """Corpus append-only per generazione, con campionamento di mix.

    ``token_budget_per_generation`` limita quanto testo ogni generazione può
    contribuire (per evitare che le più recenti, più numerose, annegano le
    vecchie), ma NON elimina mai nulla di ciò che è già stato scritto.
    """

    def __init__(
        self,
        root: str | os.PathLike,
        counter: TokenCounter | None = None,
        shard_max_records: int = 1000,
        token_budget_per_generation: int | None = None,
    ):
        self.root = Path(root)
        self.counter = counter or WhitespaceCounter()
        self.shard_max_records = shard_max_records
        self.budget = token_budget_per_generation
        self.root.mkdir(parents=True, exist_ok=True)

    # -- indice --------------------------------------------------------------
    def shards(self) -> list[ShardInfo]:
        return read_manifest(self.root)

    def generations(self) -> list[int]:
        return sorted({s.generation for s in self.shards()})

    def tokens_in_generation(self, generation: int) -> int:
        return sum(s.n_tokens for s in self.shards() if s.generation == generation)

    def stats(self) -> dict:
        out: dict = {"generations": {}, "n_records": 0, "n_tokens": 0}
        for s in self.shards():
            g = out["generations"].setdefault(
                s.generation, {"n_records": 0, "n_tokens": 0, "world_tokens": 0, "agent_tokens": 0, "shards": 0}
            )
            g["n_records"] += s.n_records
            g["n_tokens"] += s.n_tokens
            g["shards"] += 1
            for t, c in zip(s.tokens, s.sources):
                g["world_tokens" if c == "w" else "agent_tokens"] += t
            out["n_records"] += s.n_records
            out["n_tokens"] += s.n_tokens
        return out

    # -- scrittura -----------------------------------------------------------
    def add_generation(self, generation: int, records: Iterable[EpisodeRecord]) -> AddReport:
        """Aggiunge record alla generazione (anche in più chiamate).

        I record che farebbero superare il budget cumulativo vengono saltati
        (ma i successivi più piccoli possono entrare): l'ordine di arrivo
        decide, quindi chi chiama ordina per priorità se vuole.
        """
        existing = self.tokens_in_generation(generation)
        used = existing
        n_added = n_drop = tok_added = 0
        with CorpusWriter(self.root, self.counter, self.shard_max_records) as w:
            for rec in records:
                n_tok = self.counter.count(rec.text())
                if self.budget is not None and used + n_tok > self.budget:
                    n_drop += 1
                    continue
                if rec.generation != generation:
                    rec = EpisodeRecord.from_json({**rec.to_json(), "generation": generation})
                w.write(rec, generation)
                used += n_tok
                tok_added += n_tok
                n_added += 1
        return AddReport(generation, n_added, n_drop, tok_added, used)

    # -- lettura -------------------------------------------------------------
    def iter_records(self, generation: int | None = None, source: str | None = None) -> Iterator[EpisodeRecord]:
        for info in self.shards():
            if generation is not None and info.generation != generation:
                continue
            for rec in iter_shard(self.root, info):
                if source is None or rec.source == source:
                    yield rec

    def verify(self) -> None:
        for info in self.shards():
            path = self.root / info.file
            if _sha256_file(path) != info.sha256:
                raise ValueError(f"checksum errato per {path}")

    # -- campionamento ---------------------------------------------------------
    def sample_mixture(
        self,
        rng: np.random.Generator,
        n_tokens: int,
        w_recent: float = 0.5,
        floor_old: float = 0.05,
        anchor_frac: float = 0.3,
        decay: float = 0.5,
    ) -> MixtureSample:
        """Campiona ~``n_tokens`` di testo da TUTTE le generazioni.

        Struttura del mix: prima si divide il budget in due pool,
        ``anchor_frac`` per record ``source='world'`` (testo vero reso dal
        simulatore) e il resto per ``source='agent'``. In ciascun pool le
        generazioni ricevono le quote di ``generation_shares`` (restringendo
        la distribuzione alle generazioni che hanno record in quel pool, in
        modo che il pavimento valga per ogni generazione presente). Dentro
        ogni cella (pool, generazione) i record sono presi per permutazioni
        successive (epoche) finché la quota in token è coperta: ciò evita
        duplicati finché non servono. Può sforare la quota al massimo di un
        record per cella. Se un pool è vuoto la sua quota passa all'altro.
        """
        if n_tokens <= 0:
            raise ValueError("n_tokens > 0")
        if not (0.0 <= anchor_frac <= 1.0):
            raise ValueError("anchor_frac in [0,1]")
        shards = self.shards()
        if not shards:
            raise ValueError("corpus vuoto")
        # indice per (pool, generazione): lista di (shard_i, line_i, tokens)
        cells: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
        for si, s in enumerate(shards):
            for li, (t, c) in enumerate(zip(s.tokens, s.sources)):
                pool = "world" if c == "w" else "agent"
                cells.setdefault((pool, s.generation), []).append((si, li, t))
        all_gens = sorted({g for (_, g) in cells})
        pool_gens = {p: sorted(g for (pp, g) in cells if pp == p) for p in SOURCES}
        have = [p for p in SOURCES if pool_gens[p]]
        pool_frac = {"world": anchor_frac, "agent": 1.0 - anchor_frac}
        if len(have) == 1:
            pool_frac = {p: (1.0 if p == have[0] else 0.0) for p in SOURCES}
        # quote globali per generazione (sulle generazioni presenti nel corpus)
        shares = generation_shares(all_gens, w_recent, floor_old, decay)
        picks: list[tuple[int, int]] = []  # (shard_i, line_i)
        realized: dict[str, dict[int, int]] = {p: {} for p in SOURCES}
        distinct: dict[str, int] = {p: 0 for p in SOURCES}
        for pool in SOURCES:
            gens_p = pool_gens[pool]
            if not gens_p or pool_frac[pool] <= 0:
                continue
            sub = generation_shares(gens_p, w_recent, floor_old, decay) if len(gens_p) > 1 else {gens_p[0]: 1.0}
            for g in gens_p:
                quota = int(round(n_tokens * pool_frac[pool] * sub[g]))
                if quota <= 0:
                    continue
                cell = cells[(pool, g)]
                got = 0
                seen: set[tuple[int, int]] = set()
                while got < quota:
                    order = rng.permutation(len(cell))
                    progressed = False
                    for k in order:
                        si, li, t = cell[int(k)]
                        picks.append((si, li))
                        seen.add((si, li))
                        got += t
                        progressed = True
                        if got >= quota:
                            break
                    if not progressed:  # cella senza record: impossibile (cell non vuota)
                        break
                realized[pool][g] = got
                distinct[pool] += sum(cell[i][2] for i in range(len(cell)) if (cell[i][0], cell[i][1]) in seen)
        # recupero record: un solo passaggio per shard
        need: dict[int, set[int]] = {}
        for si, li in picks:
            need.setdefault(si, set()).add(li)
        fetched: dict[tuple[int, int], EpisodeRecord] = {}
        for si, lines in need.items():
            for li, rec in enumerate(iter_shard(self.root, shards[si])):
                if li in lines:
                    fetched[(si, li)] = rec
        order = rng.permutation(len(picks))
        records = [fetched[picks[int(i)]] for i in order]
        tot = sum(sum(v.values()) for v in realized.values())
        wtot = sum(realized["world"].values())
        dup = {}
        for p in SOURCES:
            r = sum(realized[p].values())
            dup[p] = (r / distinct[p]) if distinct[p] else 0.0
        report = MixtureReport(
            n_tokens_requested=n_tokens,
            n_tokens_realized=tot,
            shares=shares,
            realized=realized,
            anchor_frac_target=anchor_frac if len(have) == 2 else float(have[0] == "world"),
            anchor_frac_realized=(wtot / tot) if tot else 0.0,
            duplication=dup,
        )
        return MixtureSample(records, report)


# --------------------------------------------------------------------------
# Metriche di collasso
# --------------------------------------------------------------------------
def unigram_counts(records: Iterable[EpisodeRecord], tokenize=str.split) -> Counter:
    c: Counter = Counter()
    for r in records:
        for _, _, s in r.timeline():
            c.update(tokenize(s))
    return c


def bigram_counts(records: Iterable[EpisodeRecord], tokenize=str.split) -> Counter:
    """Bigrammi dentro ogni riga (non attraversano i confini di riga)."""
    c: Counter = Counter()
    for r in records:
        for _, _, s in r.timeline():
            toks = tokenize(s)
            c.update(zip(toks[:-1], toks[1:]))
    return c


def tail_types(counts: Mapping, q: float) -> list:
    """I ``q``·|tipi| tipi più rari (a parità di conteggio, ordine lessicografico)."""
    if not (0.0 < q <= 1.0):
        raise ValueError("q in (0,1]")
    types = sorted(counts, key=lambda t: (counts[t], str(t)))
    k = max(1, int(math.ceil(q * len(types)))) if types else 0
    return types[:k]


def tail_mass(counts: Mapping, q: float) -> float:
    """Massa di probabilità occupata dalla frazione ``q`` di tipi più rari."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return sum(counts[t] for t in tail_types(counts, q)) / total


def tail_preservation(ref: Mapping, new: Mapping, q: float) -> float:
    """Quanta massa dei tipi rari di ``ref`` sopravvive in ``new``.

    Rapporto tra la probabilità, in ``new``, dei tipi in coda a ``ref`` e la
    loro probabilità in ``ref``. 1 = conservata, <1 = coda erosa (segnale del
    collasso). Restituisce 0.0 se ``ref`` è vuoto.
    """
    tr, tn = sum(ref.values()), sum(new.values())
    if tr == 0 or tn == 0:
        return 0.0
    tail = tail_types(ref, q)
    m_ref = sum(ref[t] for t in tail) / tr
    m_new = sum(new.get(t, 0) for t in tail) / tn
    return m_new / m_ref if m_ref > 0 else 0.0


def type_token_retention(ref: Mapping, new: Mapping) -> float:
    """Frazione dei tipi di ``ref`` ancora presenti in ``new``."""
    if not ref:
        return 0.0
    return sum(1 for t in ref if new.get(t, 0) > 0) / len(ref)


def kl_divergence(p_counts: Mapping, q_counts: Mapping, alpha: float = 1e-3) -> float:
    """KL(P‖Q) in nats su supporto unione con smoothing additivo ``alpha``.

    Lo smoothing è necessario perché ``q`` può non avere alcuni tipi di ``p``
    (è proprio il collasso): senza, la KL sarebbe infinita. ``alpha`` piccolo
    mantiene la penalità alta ma finita.
    """
    keys = set(p_counts) | set(q_counts)
    if not keys:
        return 0.0
    V = len(keys)
    tp = sum(p_counts.values()) + alpha * V
    tq = sum(q_counts.values()) + alpha * V
    kl = 0.0
    for k in keys:
        p = (p_counts.get(k, 0) + alpha) / tp
        q = (q_counts.get(k, 0) + alpha) / tq
        kl += p * math.log(p / q)
    return kl


def entropy(counts: Mapping) -> float:
    tot = sum(counts.values())
    if tot == 0:
        return 0.0
    return -sum((c / tot) * math.log(c / tot) for c in counts.values() if c > 0)


def collapse_report(
    gen_a: Sequence[EpisodeRecord], gen_b: Sequence[EpisodeRecord], q: float = 0.5, alpha: float = 1e-3
) -> dict:
    """Confronto ``gen_a`` (riferimento, generazione precedente) → ``gen_b``.

    Chiavi: ``tail_mass_a/b`` (massa delle code), ``tail_preservation_uni/bi``
    (coda di A conservata in B), ``type_retention_uni/bi``, ``kl_ab_uni/bi`` e
    ``kl_ba_uni/bi``, entropie. Segnali di collasso: preservazione e ritenzione
    in calo, entropia in calo, KL(A‖B) alta (B ha perso ciò che A diceva).
    """
    ua, ub = unigram_counts(gen_a), unigram_counts(gen_b)
    ba, bb = bigram_counts(gen_a), bigram_counts(gen_b)
    return {
        "n_types_a_uni": len(ua),
        "n_types_b_uni": len(ub),
        "tail_mass_a": tail_mass(ua, q),
        "tail_mass_b": tail_mass(ub, q),
        "tail_preservation_uni": tail_preservation(ua, ub, q),
        "tail_preservation_bi": tail_preservation(ba, bb, q),
        "type_retention_uni": type_token_retention(ua, ub),
        "type_retention_bi": type_token_retention(ba, bb),
        "kl_ab_uni": kl_divergence(ua, ub, alpha),
        "kl_ba_uni": kl_divergence(ub, ua, alpha),
        "kl_ab_bi": kl_divergence(ba, bb, alpha),
        "kl_ba_bi": kl_divergence(bb, ba, alpha),
        "entropy_a_uni": entropy(ua),
        "entropy_b_uni": entropy(ub),
        "entropy_a_bi": entropy(ba),
        "entropy_b_bi": entropy(bb),
    }
