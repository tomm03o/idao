"""Tempo e cielo: calendario, sole, due lune, maree.

Leggi esatte (note solo a noi):
- giorno di 64 tick, stagione di 30 giorni, anno di 4 stagioni;
- fase lunare k = frazione di (t / periodo_k), periodi 17 e 29 giorni;
- marea = somma dei contributi delle lune, massima quando entrambe sono in fase 0,
  quindi le maree massime ricorrono ogni lcm(17, 29) = 493 giorni;
- il sole ha elevazione diurna e un'inclinazione stagionale.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np

from .config import TimeConfig

TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class SkyState:
    tick: int
    day: int                 # giorno assoluto
    tick_of_day: int
    day_of_year: int
    season: int              # 0 primavera, 1 estate, 2 autunno, 3 inverno
    year: int
    day_phase: float         # [0,1) frazione del giorno
    year_phase: float        # [0,1) frazione dell'anno
    sun_elevation: float     # [-1,1]: >0 di giorno
    sun_azimuth: float       # radianti
    light: float             # [0,1] luce ambiente (sole più contributo lunare)
    moon_phases: tuple[float, float]  # [0,1): 0 = luna piena
    moon_visible: tuple[bool, bool]
    tide: float              # [-1,1] normalizzata, 1 = marea massima del grande ciclo


def lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


class Sky:
    def __init__(self, cfg: TimeConfig, tide_amplitude: float = 0.012):
        self.cfg = cfg
        self.tide_amplitude = tide_amplitude  # in unità di quota
        self.great_tide_days = lcm(*cfg.moon_periods_days)

    def state(self, tick: int) -> SkyState:
        c = self.cfg
        day, tod = divmod(tick, c.ticks_per_day)
        year, doy = divmod(day, c.days_per_year)
        season = doy // c.days_per_season
        day_phase = tod / c.ticks_per_day
        t_days = tick / c.ticks_per_day
        year_phase = (t_days % c.days_per_year) / c.days_per_year

        # Sole: mezzogiorno a day_phase 0.5. Stagione: giornate più lunghe in estate.
        declination = 0.35 * np.sin(TWO_PI * (year_phase - 0.125))  # max a metà estate
        hour_angle = TWO_PI * (day_phase - 0.5)
        sun_elev = float(np.clip(np.cos(hour_angle) * 0.85 + declination, -1.0, 1.0))
        sun_az = float(np.mod(hour_angle + np.pi, TWO_PI))

        phases = tuple(float((t_days / p) % 1.0) for p in c.moon_periods_days)
        # Una luna è visibile quando è "sopra l'orizzonte": sfasata col sole di 2π·fase.
        visible = []
        moonlight = 0.0
        for ph in phases:
            # A fase 0 (piena) la luna è opposta al sole: visibile di notte.
            vis = bool(np.cos(hour_angle - TWO_PI * ph) < 0.0)
            visible.append(vis)
            illum = 0.5 * (1.0 + np.cos(TWO_PI * ph))  # 1 a fase 0 (piena)
            if vis:
                moonlight += 0.08 * illum
        light = float(np.clip(max(sun_elev, 0.0) * 1.1 + 0.03 + moonlight, 0.0, 1.0))
        tide = self.tide_at(t_days)
        return SkyState(
            tick=tick, day=day, tick_of_day=tod, day_of_year=doy, season=season, year=year,
            day_phase=day_phase, year_phase=year_phase, sun_elevation=sun_elev, sun_azimuth=sun_az,
            light=light, moon_phases=phases, moon_visible=(visible[0], visible[1]), tide=tide,
        )

    def tide_at(self, t_days: float) -> float:
        """Marea normalizzata in [-1, 1]. Ogni luna contribuisce cos(2π·fase);
        la marea semidiurna è modulata dalla somma. Il valore 1 si raggiunge solo
        quando le due lune sono entrambe in fase 0, cioè ogni 493 giorni."""
        p1, p2 = self.cfg.moon_periods_days
        a = np.cos(TWO_PI * t_days / p1)
        b = np.cos(TWO_PI * t_days / p2)
        semidiurnal = np.cos(2.0 * TWO_PI * t_days)  # due alte maree al giorno
        envelope = 0.5 * (a + b)                       # [-1,1]
        return float(0.5 * (envelope + 1.0) * (0.6 + 0.4 * semidiurnal) * 2.0 - 1.0)

    def tide_height(self, t_days: float) -> float:
        return self.tide_amplitude * self.tide_at(t_days)
