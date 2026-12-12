"""Ancoraggio delle affermazioni degli agenti alla verità del simulatore.

Il simulatore espone in ``GroundTruth.facts`` i fatti veri del tick come
triple ``(soggetto, relazione, oggetto)`` con id opachi. Un individuo può
affermare cose false (errore o inganno): il filtro non lo impedisce ma lo
rende *distinguibile e tracciato*, così che il corpus di pretraining della
generazione successiva tenga solo ciò che è legato a eventi reali (mitigazione
del collasso del ciclo culturale, vedi ``corpus.py``).

Tre esiti per ogni affermazione, ``Verdict``:

* ``grounded``: la tripla compare nei fatti veri entro la finestra temporale;
* ``contradicted``: la relazione è *chiusa* (``closed_relations``: il mondo
  elenca tutti i suoi fatti veri) e la tripla non c'è → falsa con certezza;
* ``unverifiable``: relazione aperta e tripla assente → non possiamo dire se
  sia falsa: non è evidenza e viene scartata dal filtro, ma non contata come
  menzogna nelle metriche di precisione "dura".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Collection, Iterable, Mapping, Sequence

from ..schema import GroundTruth
from .corpus import Claim, EpisodeRecord

GROUNDED = "grounded"
CONTRADICTED = "contradicted"
UNVERIFIABLE = "unverifiable"


@dataclass
class ClaimStats:
    """Contatori cumulativi di precisione e richiamo delle affermazioni."""

    n_claims: int = 0
    n_grounded: int = 0
    n_contradicted: int = 0
    n_unverifiable: int = 0
    n_facts_window: int = 0  # fatti veri distinti nelle finestre valutate
    n_facts_covered: int = 0  # di cui affermati almeno una volta (e veri)

    @property
    def precision(self) -> float:
        """grounded / affermazioni totali (unverifiable contate come non evidenza)."""
        return self.n_grounded / self.n_claims if self.n_claims else 0.0

    @property
    def hard_precision(self) -> float:
        """grounded / (grounded + contradicted): ignora ciò che non si può giudicare."""
        d = self.n_grounded + self.n_contradicted
        return self.n_grounded / d if d else 0.0

    @property
    def recall(self) -> float:
        return self.n_facts_covered / self.n_facts_window if self.n_facts_window else 0.0

    def as_dict(self) -> dict:
        return {
            "n_claims": self.n_claims,
            "n_grounded": self.n_grounded,
            "n_contradicted": self.n_contradicted,
            "n_unverifiable": self.n_unverifiable,
            "precision": self.precision,
            "hard_precision": self.hard_precision,
            "n_facts_window": self.n_facts_window,
            "n_facts_covered": self.n_facts_covered,
            "recall": self.recall,
        }


@dataclass
class GroundedRecord:
    """Esito del filtro su un record."""

    record: EpisodeRecord  # record filtrato (copia)
    verdicts: list[str]  # uno per claim del record originale
    grounded_fraction: float  # grounded / n_claims (1.0 se nessuna claim)
    dropped_decisions: int
    dropped_lines: int
    kept: bool  # False se sotto la soglia min_grounded_fraction o vuoto
    stats: ClaimStats = field(default_factory=ClaimStats)


class GroundingFilter:
    """Filtro di grounding su una storia di ``GroundTruth``.

    Parametri:
      * ``time_tolerance``: una claim al tick ``t`` è verificata contro i
        fatti dei tick ``[t - tol, t + tol]`` (la verità può cambiare tra il
        momento in cui l'agente parla e quello in cui il mondo la registra);
      * ``closed_relations``: relazioni per cui il mondo è completo;
      * ``min_grounded_fraction``: sotto questa frazione di claim grounded
        un record ``source='agent'`` è scartato per intero;
      * ``drop_lines_on_taint``: se vero elimina anche le righe di
        osservazione ai tick con claim non grounded (default falso: le righe
        rese dal mondo sono vere per costruzione);
      * ``keep_unclaimed_decisions``: tiene le decisioni ai tick senza claim
        (azioni, non asserzioni); con ``False`` richiede evidenza esplicita.
      * ``max_history``: se settato, tiene in memoria solo gli ultimi tick.
    """

    def __init__(
        self,
        time_tolerance: int = 0,
        closed_relations: Collection[str] = (),
        min_grounded_fraction: float = 0.0,
        drop_lines_on_taint: bool = False,
        keep_unclaimed_decisions: bool = True,
        max_history: int | None = None,
    ):
        if time_tolerance < 0:
            raise ValueError("time_tolerance >= 0")
        self.tol = time_tolerance
        self.closed = frozenset(closed_relations)
        self.min_frac = min_grounded_fraction
        self.drop_lines = drop_lines_on_taint
        self.keep_unclaimed = keep_unclaimed_decisions
        self.max_history = max_history
        self._facts: dict[int, frozenset[Claim]] = {}
        self.stats = ClaimStats()

    # -- storia ------------------------------------------------------------
    def add(self, gt: GroundTruth) -> None:
        """Registra la verità di un tick (idempotente: sostituisce)."""
        self._facts[gt.tick] = frozenset((str(s), str(r), str(o)) for s, r, o in gt.facts)
        if self.max_history is not None and len(self._facts) > self.max_history:
            for t in sorted(self._facts)[: len(self._facts) - self.max_history]:
                del self._facts[t]

    def extend(self, history: Iterable[GroundTruth]) -> None:
        for gt in history:
            self.add(gt)

    def facts_between(self, t0: int, t1: int) -> frozenset[Claim]:
        out: set[Claim] = set()
        for t in range(t0, t1 + 1):
            f = self._facts.get(t)
            if f:
                out |= f
        return frozenset(out)

    # -- verifica ------------------------------------------------------------
    def verify_claim(self, claim: Claim, tick: int) -> str:
        window = self.facts_between(tick - self.tol, tick + self.tol)
        if tuple(claim) in window:
            return GROUNDED
        if claim[1] in self.closed:
            # per essere "contraddetta" serve avere almeno un tick di verità nella finestra
            if any((t in self._facts) for t in range(tick - self.tol, tick + self.tol + 1)):
                return CONTRADICTED
        return UNVERIFIABLE

    def _claim_ticks(self, rec: EpisodeRecord) -> list[tuple[int, int]]:
        """Finestra ``(t0, t1)`` per ogni claim: tick esplicito o intero episodio."""
        if rec.claim_ticks:
            return [(t, t) for t in rec.claim_ticks]
        return [(rec.tick_start, rec.tick_end)] * len(rec.claims)

    def verify_record(self, rec: EpisodeRecord) -> list[str]:
        out = []
        for claim, (t0, t1) in zip(rec.claims, self._claim_ticks(rec)):
            if t0 == t1:
                out.append(self.verify_claim(claim, t0))
            else:  # finestra intera: vale se vera in un tick qualsiasi dell'episodio
                window = self.facts_between(t0 - self.tol, t1 + self.tol)
                if tuple(claim) in window:
                    out.append(GROUNDED)
                elif claim[1] in self.closed and any(t in self._facts for t in range(t0 - self.tol, t1 + self.tol + 1)):
                    out.append(CONTRADICTED)
                else:
                    out.append(UNVERIFIABLE)
        return out

    def filter_record(self, rec: EpisodeRecord, update_stats: bool = True) -> GroundedRecord:
        """Applica il filtro. I record ``source='world'`` passano invariati."""
        local = ClaimStats()
        if rec.source == "world":
            return GroundedRecord(rec, [], 1.0, 0, 0, True, local)
        verdicts = self.verify_record(rec)
        windows = self._claim_ticks(rec)
        local.n_claims = len(verdicts)
        local.n_grounded = verdicts.count(GROUNDED)
        local.n_contradicted = verdicts.count(CONTRADICTED)
        local.n_unverifiable = verdicts.count(UNVERIFIABLE)
        # recall: fatti veri distinti nella finestra dell'episodio, coperti da claim grounded
        lo, hi = rec.tick_start - self.tol, rec.tick_end + self.tol
        window_facts = self.facts_between(lo, hi)
        covered = {c for c, v in zip(rec.claims, verdicts) if v == GROUNDED and c in window_facts}
        local.n_facts_window = len(window_facts)
        local.n_facts_covered = len(covered)

        # tick "contaminati": hanno almeno una claim non grounded
        tainted: set[int] = set()
        evidenced: set[int] = set()
        whole_window_tainted = False
        for v, (t0, t1) in zip(verdicts, windows):
            if t0 == t1:
                (evidenced if v == GROUNDED else tainted).add(t0)
            elif v != GROUNDED:
                # claim senza tick preciso e non verificata: contamina l'intero episodio
                whole_window_tainted = True
        # ticks con claim sia grounded sia non: contaminato prevale
        evidenced -= tainted

        def decision_ok(t: int) -> bool:
            if whole_window_tainted or t in tainted:
                return False
            if t in evidenced:
                return True
            return self.keep_unclaimed

        decisions = [(t, s) for t, s in rec.decisions if decision_ok(t)]
        if self.drop_lines:
            keep_idx = [i for i, t in enumerate(rec.line_ticks) if not (whole_window_tainted or t in tainted)]
        else:
            keep_idx = list(range(len(rec.lines)))
        lines = [rec.lines[i] for i in keep_idx]
        line_ticks = [rec.line_ticks[i] for i in keep_idx]
        good = [i for i, v in enumerate(verdicts) if v == GROUNDED]
        claims = [rec.claims[i] for i in good]
        claim_ticks = [rec.claim_ticks[i] for i in good] if rec.claim_ticks else []
        filtered = EpisodeRecord(
            agent_id=rec.agent_id,
            lineage=rec.lineage,
            generation=rec.generation,
            tick_start=rec.tick_start,
            tick_end=rec.tick_end,
            lines=lines,
            line_ticks=line_ticks,
            decisions=decisions,
            rewards=list(rec.rewards),
            claims=claims,
            claim_ticks=claim_ticks,
            source=rec.source,
        )
        frac = (local.n_grounded / local.n_claims) if local.n_claims else 1.0
        kept = frac >= self.min_frac and bool(filtered.lines or filtered.decisions)
        if update_stats:
            self.stats.n_claims += local.n_claims
            self.stats.n_grounded += local.n_grounded
            self.stats.n_contradicted += local.n_contradicted
            self.stats.n_unverifiable += local.n_unverifiable
            self.stats.n_facts_window += local.n_facts_window
            self.stats.n_facts_covered += local.n_facts_covered
        return GroundedRecord(
            record=filtered,
            verdicts=verdicts,
            grounded_fraction=frac,
            dropped_decisions=len(rec.decisions) - len(decisions),
            dropped_lines=len(rec.lines) - len(lines),
            kept=kept,
            stats=local,
        )

    def filter_records(self, records: Iterable[EpisodeRecord]) -> list[EpisodeRecord]:
        """Filtra e restituisce solo i record tenuti (statistiche aggiornate)."""
        out = []
        for r in records:
            g = self.filter_record(r)
            if g.kept:
                out.append(g.record)
        return out


__all__ = [
    "GROUNDED",
    "CONTRADICTED",
    "UNVERIFIABLE",
    "ClaimStats",
    "GroundedRecord",
    "GroundingFilter",
]
