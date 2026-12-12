"""Ciclo di fine generazione: selezione, accumulo culturale, riproduzione.

Alla fine di una generazione ``g``, ``GenerationManager``:

1. ``select_survivors``: sceglie i sopravvissuti per fitness data dal mondo;
2. ``close_generation``: accumula nel corpus gli episodi dei sopravvissuti
   (filtrati per grounding) più il testo reso dal mondo; nulla di quanto già
   nel corpus viene scartato (vedi ``corpus.py``);
3. ``build_pretraining_set``: mix accumulato per il (pre)training continuato
   della mente della generazione ``g+1``;
4. ``plan_matings`` / ``breed_adapters``: accoppia i sopravvissuti con
   probabilità legata alla fitness e produce per ogni figlio l'adapter LoRA
   del suo lignaggio ricombinando quelli dei genitori (``lora_merge``);
5. ``teaching_dataset``: esempi di imitazione per le larve dagli adulti con
   più successo (passo 7 del documento: apprendimento iterato).

Ogni passo scrive una riga nel ledger ``ledger.jsonl`` (JSON canonico,
catena di hash, nessun timestamp né percorso assoluto): a parità di seed e di
input il ledger è byte-identico, e ``verify_ledger`` rileva alterazioni.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .corpus import AccumulatingCorpus, EpisodeRecord, MixtureSample
from .grounding import GroundingFilter
from .lora_merge import Adapter, MergeReport, load_adapter, recombine_pair, save_adapter
from .sleep import ExampleConfig, SleepExample, build_examples


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=_default)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"non serializzabile: {type(o)}")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _draw_without_replacement(rng: np.random.Generator, p: np.ndarray, k: int) -> list[int]:
    """``k`` indici distinti estratti con probabilità ``p`` (senza reinserimento).

    ``p`` è ordinata per preferenza decrescente. Con fitness molto distanti (o
    temperatura molto bassa) ``exp`` sottoflussa a 0 e ``Generator.choice``
    rifiuta di estrarre più indici di quelli a probabilità non nulla: in quel
    caso si estraggono tutti gli indici a probabilità non nulla e si completa
    con i primi (i migliori) tra gli altri. Deterministico dato ``rng``.
    """
    n_nz = int(np.count_nonzero(p))
    sel = [int(j) for j in rng.choice(len(p), size=min(k, n_nz), replace=False, p=p)]
    if len(sel) < k:
        taken = set(sel)
        sel += [j for j in range(len(p)) if j not in taken][: k - len(sel)]
    return sel


def digest_records(records: Sequence[EpisodeRecord]) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(r.digest().encode("ascii"))
    return h.hexdigest()


# --------------------------------------------------------------------------
# Ledger
# --------------------------------------------------------------------------
class Ledger:
    """Registro append-only con catena di hash."""

    GENESIS = "0" * 64

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._prev = self.GENESIS
        if self.path.exists():
            entries = self.read()
            if entries:
                self._seq = entries[-1]["seq"] + 1
                self._prev = entries[-1]["hash"]

    def append(self, kind: str, payload: Mapping) -> dict:
        body = {"seq": self._seq, "kind": kind, "payload": json.loads(_canon(payload)), "prev": self._prev}
        body["hash"] = _sha(_canon(body))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(_canon(body) + "\n")
            f.flush()
        self._seq += 1
        self._prev = body["hash"]
        return body

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def verify(self) -> bool:
        prev = self.GENESIS
        for i, e in enumerate(self.read()):
            body = {k: e[k] for k in ("seq", "kind", "payload", "prev")}
            if e["seq"] != i or e["prev"] != prev or e["hash"] != _sha(_canon(body)):
                return False
            prev = e["hash"]
        return True


# --------------------------------------------------------------------------
# Adapter per lignaggio
# --------------------------------------------------------------------------
class AdapterStore:
    """Cartella ``root/g{gen}/l{lineage}`` con un adapter PEFT per lignaggio."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, generation: int, lineage: int) -> Path:
        return self.root / f"g{generation:04d}" / f"l{lineage:06d}"

    def has(self, generation: int, lineage: int) -> bool:
        return (self.path(generation, lineage) / "adapter_model.safetensors").exists()

    def get(self, generation: int, lineage: int) -> Adapter:
        if not self.has(generation, lineage):
            raise FileNotFoundError(f"adapter mancante: generazione {generation}, lignaggio {lineage}")
        return load_adapter(self.path(generation, lineage))

    def put(self, generation: int, lineage: int, adapter: Adapter) -> Path:
        p = self.path(generation, lineage)
        save_adapter(adapter, p)
        return p

    def weights_sha256(self, generation: int, lineage: int) -> str:
        h = hashlib.sha256()
        with open(self.path(generation, lineage) / "adapter_model.safetensors", "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()


@dataclass(frozen=True)
class Mating:
    """Accoppiamento: lignaggi dei genitori, peso di ``parent_a`` (``alpha``)."""

    child_lineage: int
    parent_a: int  # lignaggio
    parent_b: int  # lignaggio
    alpha: float = 0.5


@dataclass
class GenerationSummary:
    generation: int
    survivors: list[int]
    n_records_added: int
    n_records_dropped_grounding: int
    n_records_dropped_budget: int
    tokens_added: int
    corpus_tokens_total: int
    grounding: dict


@dataclass
class BredAdapter:
    child_lineage: int
    path: str
    mating: Mating
    max_truncation_err: float
    mean_truncation_err: float
    weights_sha256: str


class GenerationManager:
    """Orchestra il passaggio da una generazione alla successiva."""

    def __init__(
        self,
        workdir: str | Path,
        corpus: AccumulatingCorpus,
        grounding: GroundingFilter | None = None,
        adapters: AdapterStore | None = None,
        seed: int = 0,
        lora_rank: int | None = None,
        mutation_sigma: float = 0.0,
        mutation_space: str = "factors",
    ):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.corpus = corpus
        self.grounding = grounding
        self.adapters = adapters or AdapterStore(self.workdir / "adapters")
        self.seed = int(seed)
        self.rank = lora_rank
        self.sigma = mutation_sigma
        self.space = mutation_space
        self.ledger = Ledger(self.workdir / "ledger.jsonl")

    # -- rng deterministici per (fase, generazione, chiave) -----------------------
    def _rng(self, *key: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, *[int(k) & 0xFFFFFFFF for k in key]])

    # -- 1) selezione ---------------------------------------------------------------
    def select_survivors(
        self,
        generation: int,
        fitness: Mapping[int, float],
        n: int | None = None,
        fraction: float = 0.5,
        method: str = "truncation",
        temperature: float = 1.0,
        min_fitness: float | None = None,
    ) -> list[int]:
        """Sopravvissuti (id individuo) ordinati per fitness decrescente.

        ``truncation``: i migliori ``n`` (default ``ceil(fraction·N)``, almeno 1).
        ``softmax``: campionamento senza reinserimento con probabilità
        ``∝ exp((f − f_max)/T)``. ``min_fitness`` esclude chi sta sotto soglia
        (ma ne resta sempre almeno uno: il migliore).
        """
        if not fitness:
            raise ValueError("fitness vuota")
        if method not in ("truncation", "softmax"):
            raise ValueError(method)
        ids = sorted(fitness, key=lambda i: (-fitness[i], i))
        pool = [i for i in ids if min_fitness is None or fitness[i] >= min_fitness] or ids[:1]
        k = n if n is not None else max(1, math.ceil(fraction * len(ids)))
        k = max(1, min(k, len(pool)))
        if method == "truncation":
            chosen = pool[:k]
        else:
            f = np.array([fitness[i] for i in pool], dtype=np.float64)
            p = np.exp((f - f.max()) / max(temperature, 1e-9))
            p /= p.sum()
            sel = _draw_without_replacement(self._rng(generation, 1), p, k)
            chosen = sorted((pool[int(j)] for j in sel), key=lambda i: (-fitness[i], i))
        self.ledger.append(
            "select_survivors",
            {
                "generation": generation,
                "method": method,
                "n_population": len(ids),
                "survivors": chosen,
                "fitness": {str(i): fitness[i] for i in chosen},
            },
        )
        return chosen

    # -- 2) accumulo culturale --------------------------------------------------------
    def close_generation(
        self,
        generation: int,
        episodes: Sequence[EpisodeRecord],
        fitness: Mapping[int, float],
        n_survivors: int | None = None,
        survivor_fraction: float = 0.5,
        anchor_from_all: bool = True,
        method: str = "truncation",
        temperature: float = 1.0,
    ) -> GenerationSummary:
        """Chiude ``generation``: selezione + accumulo nel corpus.

        Gli episodi ``source='agent'`` entrano solo se dei sopravvissuti e
        dopo il filtro di grounding. Quelli ``source='world'`` (testo reso dal
        simulatore, vero per costruzione) entrano di tutti se
        ``anchor_from_all``, altrimenti solo dei sopravvissuti. L'ordine di
        ingresso (rilevante per il budget per generazione) è: fitness
        decrescente dell'agente, poi ``agent_id``, poi ``tick_start``.
        """
        survivors = self.select_survivors(
            generation, fitness, n=n_survivors, fraction=survivor_fraction, method=method, temperature=temperature
        )
        sset = set(survivors)
        agent_recs, world_recs = [], []
        for e in episodes:
            if e.source == "world":
                if anchor_from_all or e.agent_id in sset:
                    world_recs.append(e)
            elif e.agent_id in sset:
                agent_recs.append(e)
        key = lambda r: (-fitness.get(r.agent_id, -math.inf), r.agent_id, r.tick_start, r.digest())  # noqa: E731
        agent_recs.sort(key=key)
        world_recs.sort(key=key)
        n_drop_g = 0
        if self.grounding is not None:
            kept = self.grounding.filter_records(agent_recs)
            n_drop_g = len(agent_recs) - len(kept)
            agent_recs = kept
        to_add = world_recs + agent_recs
        rep = self.corpus.add_generation(generation, to_add)
        gstats = self.grounding.stats.as_dict() if self.grounding is not None else {}
        summary = GenerationSummary(
            generation=generation,
            survivors=survivors,
            n_records_added=rep.n_added,
            n_records_dropped_grounding=n_drop_g,
            n_records_dropped_budget=rep.n_dropped_budget,
            tokens_added=rep.tokens_added,
            corpus_tokens_total=self.corpus.stats()["n_tokens"],
            grounding=gstats,
        )
        self.ledger.append(
            "close_generation",
            {
                "generation": generation,
                "survivors": survivors,
                "records_digest": digest_records(to_add),
                "n_records_added": rep.n_added,
                "n_dropped_grounding": n_drop_g,
                "n_dropped_budget": rep.n_dropped_budget,
                "tokens_added": rep.tokens_added,
                "corpus_tokens_total": summary.corpus_tokens_total,
                "grounding": gstats,
            },
        )
        return summary

    # -- 3) pretraining della mente successiva -------------------------------------------
    def build_pretraining_set(
        self,
        generation: int,
        n_tokens: int,
        w_recent: float = 0.5,
        floor_old: float = 0.05,
        anchor_frac: float = 0.3,
        decay: float = 0.5,
    ) -> MixtureSample:
        """Mix accumulato per la mente della generazione ``generation`` (la prossima)."""
        s = self.corpus.sample_mixture(self._rng(generation, 3), n_tokens, w_recent, floor_old, anchor_frac, decay)
        rep = s.report
        self.ledger.append(
            "pretraining_mixture",
            {
                "generation": generation,
                "params": {
                    "n_tokens": n_tokens,
                    "w_recent": w_recent,
                    "floor_old": floor_old,
                    "anchor_frac": anchor_frac,
                    "decay": decay,
                },
                "records_digest": digest_records(s.records),
                "n_records": len(s.records),
                "realized": {p: {str(g): t for g, t in d.items()} for p, d in rep.realized.items()},
                "anchor_frac_realized": rep.anchor_frac_realized,
                "tokens_realized": rep.n_tokens_realized,
            },
        )
        return s

    # -- 4) riproduzione -------------------------------------------------------------------
    def plan_matings(
        self,
        generation: int,
        survivors: Sequence[int],
        fitness: Mapping[int, float],
        lineage_of: Mapping[int, int],
        n_offspring: int,
        first_child_lineage: int,
        method: str = "rank",
        temperature: float = 1.0,
        alpha_mode: str = "fitness",
    ) -> list[Mating]:
        """Pianifica ``n_offspring`` accoppiamenti tra i sopravvissuti.

        Probabilità di scelta del genitore: ``rank`` (lineare sul rango:
        ``n − rango``) o ``softmax`` sulla fitness. I due genitori sono
        individui distinti (se i sopravvissuti sono ≥ 2). ``alpha_mode``:
        ``fitness`` (``α = w_a/(w_a+w_b)``), ``half`` (0,5) o ``beta``
        (Beta(2,2)). Con un solo sopravvissuto il figlio è un clone mutato
        (``α=1`` dello stesso lignaggio). I figli ricevono lignaggi
        consecutivi da ``first_child_lineage``.
        """
        if n_offspring < 0:
            raise ValueError("n_offspring >= 0")
        if method not in ("rank", "softmax") or alpha_mode not in ("fitness", "half", "beta"):
            raise ValueError("method/alpha_mode non validi")
        surv = sorted(survivors, key=lambda i: (-fitness[i], i))
        n = len(surv)
        if n == 0:
            raise ValueError("nessun sopravvissuto")
        if method == "rank":
            w = np.array([n - r for r in range(n)], dtype=np.float64)
        else:
            f = np.array([fitness[i] for i in surv], dtype=np.float64)
            w = np.exp((f - f.max()) / max(temperature, 1e-9))
        p = w / w.sum()
        rng = self._rng(generation, 5)
        out: list[Mating] = []
        for c in range(n_offspring):
            if n == 1:
                la = lineage_of[surv[0]]
                out.append(Mating(first_child_lineage + c, la, la, 1.0))
                continue
            ia, ib = _draw_without_replacement(rng, p, 2)
            wa, wb = w[ia], w[ib]
            if alpha_mode == "fitness":
                alpha = float(wa / (wa + wb))
            elif alpha_mode == "half":
                alpha = 0.5
            else:
                alpha = float(rng.beta(2.0, 2.0))
            out.append(Mating(first_child_lineage + c, lineage_of[surv[int(ia)]], lineage_of[surv[int(ib)]], alpha))
        self.ledger.append(
            "plan_matings",
            {
                "generation": generation,
                "method": method,
                "alpha_mode": alpha_mode,
                "matings": [asdict(m) for m in out],
            },
        )
        return out

    def breed_adapters(
        self,
        generation: int,
        matings: Sequence[Mating],
        rank: int | None = None,
        mutation_sigma: float | None = None,
    ) -> list[BredAdapter]:
        """Per ogni accoppiamento scrive l'adapter figlio in ``generation + 1``.

        I genitori sono letti dall'``AdapterStore`` alla ``generation``. La
        mutazione di ogni figlio usa un rng derivato da ``(seed, generation,
        lignaggio figlio)``: il risultato non dipende dall'ordine degli
        accoppiamenti.
        """
        sigma = self.sigma if mutation_sigma is None else mutation_sigma
        rk = self.rank if rank is None else rank
        cache: dict[int, Adapter] = {}

        def parent(lin: int) -> Adapter:
            if lin not in cache:
                cache[lin] = self.adapters.get(generation, lin)
            return cache[lin]

        out: list[BredAdapter] = []
        for m in matings:
            a, b = parent(m.parent_a), parent(m.parent_b)
            rng = self._rng(generation, 11, m.child_lineage) if sigma > 0 else None
            child, rep = recombine_pair(
                a, b, alpha=m.alpha, rank=rk, mutation_sigma=sigma, mutation_space=self.space, rng=rng
            )
            path = self.adapters.put(generation + 1, m.child_lineage, child)
            out.append(
                BredAdapter(
                    child_lineage=m.child_lineage,
                    path=str(path),
                    mating=m,
                    max_truncation_err=rep.max_truncation_err,
                    mean_truncation_err=rep.mean_truncation_err,
                    weights_sha256=self.adapters.weights_sha256(generation + 1, m.child_lineage),
                )
            )
        self.ledger.append(
            "breed_adapters",
            {
                "generation": generation,
                "rank": rk,
                "mutation_sigma": sigma,
                "mutation_space": self.space,
                "children": [
                    {
                        "child_lineage": b.child_lineage,
                        "parent_a": b.mating.parent_a,
                        "parent_b": b.mating.parent_b,
                        "alpha": b.mating.alpha,
                        "max_truncation_err": round(b.max_truncation_err, 9),
                        "weights_sha256": b.weights_sha256,
                    }
                    for b in out
                ],
            },
        )
        return out

    # -- 5) insegnamento alle larve ----------------------------------------------------------
    def teaching_dataset(
        self,
        generation: int,
        adult_episodes: Sequence[EpisodeRecord],
        tokenizer,
        cfg: ExampleConfig | None = None,
        top_frac: float = 0.25,
        min_decisions: int = 1,
        decision_filter: Callable[[str], bool] | None = None,
    ) -> list[SleepExample]:
        ex = teaching_dataset(adult_episodes, tokenizer, cfg, top_frac, min_decisions, decision_filter)
        self.ledger.append(
            "teaching_dataset",
            {
                "generation": generation,
                "n_input": len(adult_episodes),
                "top_frac": top_frac,
                "min_decisions": min_decisions,
                "n_examples": len(ex),
                "n_policy_tokens": int(sum(e.n_policy() for e in ex)),
                "examples_sha256": _sha(
                    "".join(hashlib.sha256(e.input_ids.tobytes() + e.kind.tobytes()).hexdigest() for e in ex)
                ),
            },
        )
        return ex


def episode_success(rec: EpisodeRecord) -> float:
    """Successo di un episodio: ricompensa media per tick della finestra."""
    n = rec.tick_end - rec.tick_start + 1
    return rec.total_reward() / n


def teaching_dataset(
    adult_episodes: Sequence[EpisodeRecord],
    tokenizer,
    cfg: ExampleConfig | None = None,
    top_frac: float = 0.25,
    min_decisions: int = 1,
    decision_filter: Callable[[str], bool] | None = None,
) -> list[SleepExample]:
    """Esempi di imitazione per le larve dagli adulti con più successo.

    Si tengono gli episodi ``source='agent'`` con almeno ``min_decisions``
    decisioni (dopo ``decision_filter``, p.es. per isolare i dialoghi), si
    ordinano per successo (ricompensa media per tick, a parità ``agent_id``
    poi ``tick_start``) e si prende la frazione ``top_frac`` migliore (almeno
    un episodio). Pesi uniformi di default (imitazione pura: le larve
    copiano ciò che ha funzionato, senza stimare vantaggi propri); passa un
    ``cfg`` con ``weighting='awr'`` per ripesarli comunque.
    """
    if not (0.0 < top_frac <= 1.0):
        raise ValueError("top_frac in (0,1]")
    cand: list[EpisodeRecord] = []
    for e in adult_episodes:
        if e.source != "agent":
            continue
        decs = [(t, s) for t, s in e.decisions if decision_filter is None or decision_filter(s)]
        if len(decs) < min_decisions:
            continue
        cand.append(
            EpisodeRecord(
                agent_id=e.agent_id,
                lineage=e.lineage,
                generation=e.generation,
                tick_start=e.tick_start,
                tick_end=e.tick_end,
                lines=list(e.lines),
                line_ticks=list(e.line_ticks),
                decisions=decs,
                rewards=list(e.rewards),
                claims=list(e.claims),
                claim_ticks=list(e.claim_ticks),
                source=e.source,
            )
        )
    if not cand:
        return []
    cand.sort(key=lambda r: (-episode_success(r), r.agent_id, r.tick_start))
    k = max(1, math.ceil(top_frac * len(cand)))
    cfg = cfg or ExampleConfig(weighting="uniform")
    return build_examples(cand[:k], tokenizer, cfg)


def verify_ledger(path: str | Path) -> bool:
    return Ledger(path).verify()
