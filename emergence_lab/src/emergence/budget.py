"""Budget di calcolo di un run di fase 3 in ore di GPU, da PARAMETRI MISURATI (non da stime a occhio).

Modello (ordini di grandezza, ogni parametro va sostituito col valore misurato):

  chiamate     = N * ticks / ticks_per_call            (la mente e' consultata per salienza: ticks_per_call
                                                        e' la media osservata, non un K fisso)
  t_inferenza  = chiamate / calls_per_s
  token_sonno  = lineages * days * tokens_per_lineage_day * epochs     (episodi pooled per lignaggio)
  t_sonno      = n_sonni * overhead_s + token_sonno / train_tokens_per_s
  n_sonni      = lineages * days / sleep_every_days     (UN adapter per lignaggio, come velmind.learning.sleep)

Il costo dei token e' indipendente da sleep_every_days (stessi episodi, solo raggruppati diversamente);
sleep_every_days cambia solo l'overhead fisso per sonno (caricamento/salvataggio adapter, ottimizzatore).
La condizione `frozen_weights` non ha sonno. Da misurare con velmind.bench e con un sonno di prova:
calls_per_s, train_tokens_per_s, overhead_s, tokens_per_call, ticks_per_call.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BudgetParams:
    n_agents: int = 24
    days: int = 2400
    ticks_per_day: int = 64
    ticks_per_call: float = 16.0
    calls_per_s: float = 100.0
    lineages: int = 4
    sleep_every_days: float = 10.0
    sleep_overhead_s: float = 5.0
    tokens_per_call: float = 112.0          # ~100 di prompt nuovo + ~12 generati (ARCHITETTURA.md del thread mente)
    epochs: float = 2.0
    train_tokens_per_s: float = 5000.0      # 0,5B LoRA su RTX: ~2 GFLOP/token a ~10 TFLOP/s effettivi
    sleeping: bool = True


def run_hours(p: BudgetParams) -> dict[str, float]:
    ticks = p.days * p.ticks_per_day
    calls = p.n_agents * ticks / p.ticks_per_call
    t_inf = calls / p.calls_per_s
    out = {"ticks": float(ticks), "calls": calls, "inference_h": t_inf / 3600.0,
           "sleeps": 0.0, "sleep_tokens": 0.0, "sleep_h": 0.0}
    if p.sleeping:
        episode_tokens = calls * p.tokens_per_call            # tutti gli episodi del run
        sleep_tokens = episode_tokens * p.epochs
        n_sleeps = p.lineages * p.days / p.sleep_every_days
        out.update(sleeps=n_sleeps, sleep_tokens=sleep_tokens,
                   sleep_h=(n_sleeps * p.sleep_overhead_s + sleep_tokens / p.train_tokens_per_s) / 3600.0)
    out["total_h"] = out["inference_h"] + out["sleep_h"]
    return out


def program_hours(p: BudgetParams, arms: dict[str, bool], seeds: int) -> dict[str, float]:
    """arms: {nome: con_sonno}. Ritorna ore per braccio (tutti i seed) e totale."""
    res: dict[str, float] = {}
    for name, sleeps in arms.items():
        q = BudgetParams(**{**asdict(p), "sleeping": sleeps})
        res[name] = run_hours(q)["total_h"] * seeds
    res["TOTALE"] = sum(res.values())
    return res
