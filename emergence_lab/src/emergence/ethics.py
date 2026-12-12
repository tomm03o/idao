"""Criteri di arresto online: benessere degli individui e viabilita' dell'esperimento.

Il progetto dichiara che gli individui hanno centri del dolore e credono di
essere una specie: i limiti si decidono PRIMA dei run e si applicano
automaticamente, non a posteriori. Il monitor legge ogni evento mentre il
simulatore lo scrive; al superamento di un limite solleva StopRun, il runner
chiude il run con status 'stopped' e scrive un evento run_stop con la ragione.

Chiavi di `stop` (tutte opzionali; assenti = criterio disattivato):

  pain_max: float                    arresto se un qualunque state ha pain > valore
  pain_time_above:
    threshold: float                 soglia di dolore 'alto'
    max_fraction: float              massima quota di agente-tick sopra soglia
    window_ticks: int                finestra mobile (default 2000)
    min_agent_ticks: int             minimo di agente-tick in finestra per valutare (default 500)
  pain_cum_per_agent_max: float      arresto se l'integrale del dolore di un agente supera il valore
  extinction: bool                   arresto se la popolazione si estingue (default true)
  min_population: int                arresto se n_alive scende sotto la soglia dopo `grace_ticks`
  grace_ticks: int                   tick iniziali in cui min_population non vale (default 0)
  max_ticks: int                     budget di tempo simulato
  max_events: int                    budget di eventi (protegge il disco)

L'integrale del dolore usa dt = tick trascorsi dallo state precedente dello stesso agente
(il primo state di un agente conta dt=1): e' una stima, vale quanto la cadenza degli state.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Mapping

STOP_KEYS = {
    "pain_max", "pain_time_above", "pain_cum_per_agent_max", "extinction",
    "min_population", "grace_ticks", "max_ticks", "max_events",
}
PTA_KEYS = {"threshold", "max_fraction", "window_ticks", "min_agent_ticks"}


class StopRun(Exception):
    """Sollevata dal monitor (via writer) per interrompere il simulatore in modo pulito."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


def validate_stop(stop: Mapping[str, Any] | None) -> list[str]:
    errs: list[str] = []
    for k in (stop or {}):
        if k not in STOP_KEYS:
            errs.append(f"stop.{k} sconosciuta")
    pta = (stop or {}).get("pain_time_above")
    if pta is not None:
        for k in pta:
            if k not in PTA_KEYS:
                errs.append(f"stop.pain_time_above.{k} sconosciuta")
        if "threshold" not in pta or "max_fraction" not in pta:
            errs.append("stop.pain_time_above richiede threshold e max_fraction")
        elif not 0 < float(pta["max_fraction"]) <= 1:
            errs.append("stop.pain_time_above.max_fraction in (0,1]")
    return errs


class StopMonitor:
    def __init__(self, stop: Mapping[str, Any] | None) -> None:
        errs = validate_stop(stop)
        if errs:
            raise ValueError("; ".join(errs))
        s = dict(stop or {})
        self.pain_max = s.get("pain_max")
        pta = s.get("pain_time_above")
        self.pta = None if pta is None else {
            "threshold": float(pta["threshold"]), "max_fraction": float(pta["max_fraction"]),
            "window": int(pta.get("window_ticks", 2000)), "min_at": float(pta.get("min_agent_ticks", 500)),
        }
        self.cum_max = s.get("pain_cum_per_agent_max")
        self.extinction = bool(s.get("extinction", True))
        self.min_pop = s.get("min_population")
        self.grace = int(s.get("grace_ticks", 0))
        self.max_ticks = s.get("max_ticks")
        self.max_events = s.get("max_events")
        self._last_state_t: dict[int, int] = {}
        self._cum: dict[int, float] = {}
        self._win: deque[tuple[int, float, float]] = deque()  # (t, agent_ticks, ticks_above)
        self._win_at = 0.0
        self._win_above = 0.0
        self._alive = 0
        self._census_seen = False
        self._ever_alive = False
        self.n_events = 0
        self.stats: dict[str, float] = {"pain_peak": 0.0, "pain_cum_peak": 0.0, "frac_above_peak": 0.0}

    # chiamato dal writer a ogni evento gia' validato
    def observe(self, ev: Mapping[str, Any]) -> None:
        self.n_events += 1
        t = int(ev["t"])
        if self.max_events is not None and self.n_events > int(self.max_events):
            raise StopRun("max_events", f">{self.max_events} eventi")
        if self.max_ticks is not None and t > int(self.max_ticks):
            raise StopRun("max_ticks", f"t={t} > {self.max_ticks}")
        typ = ev["type"]
        if typ == "state":
            self._on_state(ev, t)
        elif typ == "census":
            self._census_seen = True
            self._alive = int(ev["n_alive"])
            self._check_pop(t)
        elif typ == "birth":
            if not self._census_seen:
                self._alive += 1
                self._ever_alive = True
        elif typ == "death":
            if not self._census_seen:
                self._alive -= 1
                self._check_pop(t)

    def _check_pop(self, t: int) -> None:
        if self._alive > 0:
            self._ever_alive = True
        if self.extinction and self._alive <= 0 and (self._ever_alive or self._census_seen):
            raise StopRun("extinction", f"n_alive=0 a t={t}")
        if self.min_pop is not None and t >= self.grace and self._alive < int(self.min_pop) and self._alive > 0:
            raise StopRun("min_population", f"n_alive={self._alive} < {self.min_pop} a t={t}")

    def _on_state(self, ev: Mapping[str, Any], t: int) -> None:
        pain = float(ev["pain"])
        a = int(ev["agent"])
        self.stats["pain_peak"] = max(self.stats["pain_peak"], pain)
        if self.pain_max is not None and pain > float(self.pain_max):
            raise StopRun("pain_max", f"agente {a} pain={pain:.3f} > {self.pain_max} a t={t}")
        dt = max(1, t - self._last_state_t[a]) if a in self._last_state_t else 1
        self._last_state_t[a] = t
        c = self._cum.get(a, 0.0) + pain * dt
        self._cum[a] = c
        self.stats["pain_cum_peak"] = max(self.stats["pain_cum_peak"], c)
        if self.cum_max is not None and c > float(self.cum_max):
            raise StopRun("pain_cum_per_agent_max", f"agente {a} integrale={c:.1f} > {self.cum_max} a t={t}")
        if self.pta is not None:
            above = dt if pain > self.pta["threshold"] else 0.0
            self._win.append((t, float(dt), float(above)))
            self._win_at += dt
            self._win_above += above
            lo = t - self.pta["window"]
            while self._win and self._win[0][0] < lo:
                _, d0, a0 = self._win.popleft()
                self._win_at -= d0
                self._win_above -= a0
            if self._win_at >= self.pta["min_at"]:
                frac = self._win_above / self._win_at
                self.stats["frac_above_peak"] = max(self.stats["frac_above_peak"], frac)
                if frac > self.pta["max_fraction"]:
                    raise StopRun(
                        "pain_time_above",
                        f"{frac:.3f} > {self.pta['max_fraction']} (soglia {self.pta['threshold']}) a t={t}",
                    )
