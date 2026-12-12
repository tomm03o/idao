"""Clima: temperatura e umidità di cella, siccità con ciclo nascosto.

Leggi esatte:
- T(cella, t) = media + stagionale(t)·(1 - moderazione) + diurna(t)·(1 - moderazione)
                - lapse·max(quota - mare, 0) + meteo(cella, giorno)
- le siccità seguono un ciclo nascosto di periodo non intero in anni (default 3,7)
  con fase segreta: colpiscono la stagione calda e abbattono l'umidità.
- la pressione (per la chimica) scende linearmente con la quota.
"""
from __future__ import annotations

import numpy as np

from .config import ClimateConfig
from .sky import SkyState, TWO_PI
from .terrain import Terrain, smooth_noise, CAVE, SEA, RIVER, POND


class Climate:
    N_WEATHER_BASES = 8

    def __init__(self, cfg: ClimateConfig, terrain: Terrain, rng: np.random.Generator):
        self.cfg = cfg
        self.terrain = terrain
        n = terrain.size
        cell = terrain.cell
        water = (cell == SEA) | (cell == RIVER) | (cell == POND)
        self.moderation = np.zeros((n, n), dtype=np.float32)
        self.moderation[water] = cfg.water_moderation
        self.moderation[cell == CAVE] = cfg.cave_moderation
        self.altitude_offset = (-cfg.lapse_rate
                                * np.maximum(terrain.height - terrain.sea_level, 0.0)).astype(np.float32)
        # Basi di rumore lisce combinate ogni giorno: meteo spazialmente coerente
        # senza rigenerare rumore frattale a ogni passo.
        bases = np.stack([smooth_noise(rng, n, 4, 4, 0.5) for _ in range(self.N_WEATHER_BASES)])
        bases -= bases.mean(axis=(1, 2), keepdims=True)
        bases /= bases.std(axis=(1, 2), keepdims=True)
        self.weather_bases = bases.astype(np.float32)
        self.drought_phase = float(rng.random())     # segreto
        self._weather_rng = np.random.default_rng(rng.integers(2**63))
        self._weather_cache_day = -1
        self._weather_field = np.zeros((n, n), dtype=np.float32)
        self._weights_by_day: dict[int, np.ndarray] = {}
        self.pressure = (1.0 - terrain.height).astype(np.float32)

    # -- leggi globali -------------------------------------------------------
    def seasonal(self, sky: SkyState) -> float:
        # massimo a metà estate (year_phase 0.375), minimo a metà inverno (0.875)
        return self.cfg.seasonal_amplitude * float(np.cos(TWO_PI * (sky.year_phase - 0.375)))

    def diurnal(self, sky: SkyState) -> float:
        return self.cfg.diurnal_amplitude * float(np.cos(TWO_PI * (sky.day_phase - 0.6)))

    def drought(self, t_years: float, season: int) -> float:
        """Intensità di siccità in [0, strength]. Solo in primavera/estate."""
        if season not in (0, 1):
            return 0.0
        c = np.cos(TWO_PI * (t_years / self.cfg.drought_period_years + self.drought_phase))
        return float(self.cfg.drought_strength * max(0.0, c) ** 6)

    def humidity(self, sky: SkyState, t_years: float) -> float:
        """Umidità globale [0,1]: più alta in primavera e autunno, abbattuta dalla siccità."""
        seasonal = 0.15 * np.cos(TWO_PI * 2 * (sky.year_phase - 0.125))
        h = self.cfg.base_humidity + seasonal
        h *= 1.0 - self.drought(t_years, sky.season)
        return float(np.clip(h, 0.02, 1.0))

    # -- campi di cella ------------------------------------------------------
    def weather(self, day: int) -> np.ndarray:
        if day != self._weather_cache_day:
            w = self._weights_for_day(day)
            self._weather_field = (self.cfg.weather_noise
                                   * np.tensordot(w, self.weather_bases, axes=1)).astype(np.float32)
            self._weather_cache_day = day
        return self._weather_field

    def _weights_for_day(self, day: int) -> np.ndarray:
        # Pesi AR(1) deterministici: il meteo di oggi assomiglia a quello di ieri.
        # Generati in ordine per garantire determinismo indipendente dall'accesso.
        if day in self._weights_by_day:
            return self._weights_by_day[day]
        last = max(self._weights_by_day) if self._weights_by_day else -1
        if day < last:
            raise ValueError(f"il meteo avanza solo in avanti: richiesto giorno {day} dopo {last}")
        prev = self._weights_by_day.get(last, np.zeros(self.N_WEATHER_BASES))
        for d in range(last + 1, day + 1):
            prev = 0.8 * prev + 0.6 * self._weather_rng.standard_normal(self.N_WEATHER_BASES) / np.sqrt(
                self.N_WEATHER_BASES)
            self._weights_by_day[d] = prev
        # tieni in memoria solo l'ultimo giorno
        keep = self._weights_by_day[day]
        self._weights_by_day = {day: keep}
        return keep

    def temperature_field(self, sky: SkyState) -> np.ndarray:
        excursion = self.seasonal(sky) + self.diurnal(sky)
        return (self.cfg.mean_temp + excursion * (1.0 - self.moderation)
                + self.altitude_offset + self.weather(sky.day))

    def temperature_at(self, sky: SkyState, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        excursion = self.seasonal(sky) + self.diurnal(sky)
        return (self.cfg.mean_temp + excursion * (1.0 - self.moderation[y, x])
                + self.altitude_offset[y, x] + self.weather(sky.day)[y, x])
