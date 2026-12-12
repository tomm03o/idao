"""Quando pensa un individuo, e quanto costa pensare.

Principio (first principles): il controllore motorio agisce a ogni tick, la mente
LLM è la risorsa scarsa. Una chiamata costa ~(token nuovi di prompt + token
generati) di calcolo; la banda utile è la **salienza**, non l'orologio. Quindi:

* un individuo pensa quando qualcosa è cambiato abbastanza (importanza della
  osservazione ≥ soglia) **oppure** quando è scaduto un timer personale (``k_max``
  con jitter deterministico per agente, per evitare la mandria sincronizzata che
  satura il server in un solo tick);
* mai più spesso di ``k_min`` tick (la mente ha un tempo refrattario);
* il numero di chiamate per tick è limitato da un budget; se i candidati lo
  superano si serve per priorità = salienza + ritardo relativo;
* il budget si adatta (AIMD) alla latenza reale del backend quando si gira in
  tempo reale: ``BudgetController``.

Il *costo di pensare* nel mondo è una funzione dei token, non dei secondi di
parete: ``ThinkCost`` converte token in energia metabolica e in ritardo di tick.
Così l'esperimento è riproducibile indipendentemente dall'hardware e il vincolo
"pensare e parlare consumano energia" del documento è una meccanica del mondo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


def _unit_hash(agent_id: int, salt: int = 0) -> float:
    """Numero in [0,1) deterministico per agente (splitmix64)."""
    z = (agent_id * 0x9E3779B97F4A7C15 + salt * 0xBF58476D1CE4E5B9 + 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z ^= z >> 31
    return (z >> 11) / float(1 << 53)


@dataclass
class SchedulerConfig:
    k_min: int = 4
    k_max: int = 32
    salience_threshold: float = 0.45
    jitter: float = 0.25  # k_max_i = k_max * (1 + jitter * u_i), u_i in [-1,1)
    max_calls_per_tick: int | None = None  # tetto rigido (None = illimitato)
    stage_k_scale: tuple[tuple[str, float], ...] = (("larva", 2.0), ("elder", 1.5))

    def __post_init__(self) -> None:
        if not (1 <= self.k_min <= self.k_max):
            raise ValueError("1 <= k_min <= k_max")
        if not (0.0 <= self.jitter < 1.0):
            raise ValueError("jitter in [0,1)")


@dataclass
class Candidate:
    importance: float
    last_think: int  # tick dell'ultimo pensiero (anche iniziato); -inf equivalente: -10**9
    busy: bool = False  # ha già una decisione in volo
    stage: str = "adult"


class ThinkScheduler:
    def __init__(self, cfg: SchedulerConfig | None = None, seed: int = 0):
        self.cfg = cfg or SchedulerConfig()
        self.seed = int(seed)
        self._stage = dict(self.cfg.stage_k_scale)

    def k_max_of(self, agent_id: int, stage: str = "adult") -> float:
        c = self.cfg
        u = 2.0 * _unit_hash(agent_id, self.seed) - 1.0
        return c.k_max * (1.0 + c.jitter * u) * self._stage.get(stage, 1.0)

    def due(self, tick: int, agent_id: int, cand: Candidate) -> tuple[bool, float]:
        """(deve pensare?, priorità). Priorità più alta = prima."""
        c = self.cfg
        if cand.busy:
            return False, 0.0
        since = tick - cand.last_think
        if since < c.k_min:
            return False, 0.0
        km = self.k_max_of(agent_id, cand.stage)
        overdue = since / km
        salient = cand.importance >= c.salience_threshold
        if not salient and overdue < 1.0:
            return False, 0.0
        return True, cand.importance + overdue

    def select(self, tick: int, candidates: Mapping[int, Candidate], budget: int | None = None) -> list[int]:
        out: list[tuple[float, int]] = []
        for aid, cand in candidates.items():
            ok, pri = self.due(tick, aid, cand)
            if ok:
                out.append((-pri, aid))
        out.sort()  # priorità decrescente, parità per id: deterministico
        cap = self.cfg.max_calls_per_tick
        if budget is not None:
            cap = budget if cap is None else min(cap, budget)
        ids = [aid for _, aid in out]
        return ids if cap is None else ids[: max(0, cap)]


@dataclass
class ThinkCost:
    """Conversione token → energia e ritardo, in unità del mondo.

    ``energy_per_new_prompt_token``: solo i token *non* serviti dalla prefix
    cache sono lavoro (leggere costa meno di ciò che si legge già). Il costo di
    generazione è per token emesso. ``tokens_per_tick``: quanti token generati
    dalla mente "ci stanno" in un tick di mondo: il pensiero lungo ritarda
    l'azione.
    """

    energy_per_new_prompt_token: float = 2e-5
    energy_per_completion_token: float = 2e-4
    tokens_per_tick: float = 24.0
    min_delay_ticks: int = 1

    def energy(self, prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
        new = max(0, prompt_tokens - cached_tokens)
        return new * self.energy_per_new_prompt_token + completion_tokens * self.energy_per_completion_token

    def delay_ticks(self, completion_tokens: int) -> int:
        return max(self.min_delay_ticks, int(math.ceil(completion_tokens / self.tokens_per_tick)))


class BudgetController:
    """AIMD sul numero di chiamate per tick, dalla latenza misurata del passo mente.

    Se la latenza del passo supera ``target_s`` il tetto scende
    moltiplicativamente; se è sotto ``0.7*target`` e il tetto era saturato sale
    additivamente. Converge al massimo carico sostenibile senza sforare il tempo
    reale per tick.
    """

    def __init__(self, target_s: float, start: int = 64, lo: int = 1, hi: int = 100_000, decrease: float = 0.7, increase: int = 8):
        if target_s <= 0 or not (0 < decrease < 1) or increase < 1 or not (1 <= lo <= start <= hi):
            raise ValueError("parametri non validi")
        self.target_s, self.lo, self.hi = target_s, lo, hi
        self.decrease, self.increase = decrease, increase
        self.cap = start

    def update(self, step_latency_s: float, calls_made: int) -> int:
        if step_latency_s > self.target_s:
            self.cap = max(self.lo, int(self.cap * self.decrease))
        elif step_latency_s < 0.7 * self.target_s and calls_made >= self.cap:
            self.cap = min(self.hi, self.cap + self.increase)
        return self.cap
