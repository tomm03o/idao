"""Cielo e clima in JAX: stesse leggi di `vel.sky` e `vel.climate`."""
from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from vel.config import WorldConfig

TWO_PI = 2.0 * jnp.pi


@struct.dataclass
class Sky:
    day: object
    season: object
    year: object
    day_phase: object
    year_phase: object
    sun_elevation: object
    light: object
    moon1: object
    moon2: object
    humidity: object
    light_season: object


def sky(cfg: WorldConfig, statics, tick) -> Sky:
    c = cfg.time
    tick = jnp.asarray(tick, jnp.int32)
    day = tick // c.ticks_per_day
    tod = tick % c.ticks_per_day
    year = day // c.days_per_year
    doy = day % c.days_per_year
    season = doy // c.days_per_season
    day_phase = tod.astype(jnp.float32) / c.ticks_per_day
    t_days = tick.astype(jnp.float32) / c.ticks_per_day
    year_phase = jnp.mod(t_days, c.days_per_year) / c.days_per_year
    declination = 0.35 * jnp.sin(TWO_PI * (year_phase - 0.125))
    hour = TWO_PI * (day_phase - 0.5)
    sun = jnp.clip(jnp.cos(hour) * 0.85 + declination, -1.0, 1.0)
    p1, p2 = c.moon_periods_days
    phases = (jnp.mod(t_days / p1, 1.0), jnp.mod(t_days / p2, 1.0))
    moonlight = 0.0
    for ph in phases:
        vis = jnp.cos(hour - TWO_PI * ph) < 0.0
        moonlight = moonlight + jnp.where(vis, 0.08 * 0.5 * (1.0 + jnp.cos(TWO_PI * ph)), 0.0)
    light = jnp.clip(jnp.maximum(sun, 0.0) * 1.1 + 0.03 + moonlight, 0.0, 1.0)
    # umidità con siccità a ciclo nascosto (Climate.humidity / drought)
    cl = cfg.climate
    t_years = tick.astype(jnp.float32) / c.ticks_per_year
    dc = jnp.cos(TWO_PI * (t_years / cl.drought_period_years + statics.drought_phase))
    drought = jnp.where(season <= 1, cl.drought_strength * jnp.maximum(0.0, dc) ** 6, 0.0)
    h = (cl.base_humidity + 0.15 * jnp.cos(TWO_PI * 2 * (year_phase - 0.125))) * (1.0 - drought)
    humidity = jnp.clip(h, 0.02, 1.0)
    light_season = jnp.clip(0.55 + 0.45 * jnp.cos(TWO_PI * (year_phase - 0.375)), 0.1, 1.0)
    return Sky(day=day, season=season, year=year, day_phase=day_phase, year_phase=year_phase,
               sun_elevation=sun, light=light, moon1=phases[0], moon2=phases[1], humidity=humidity,
               light_season=light_season)


def drought(cfg: WorldConfig, statics, tick):
    c, cl = cfg.time, cfg.climate
    tick = jnp.asarray(tick, jnp.int32)
    season = (tick // c.ticks_per_day % c.days_per_year) // c.days_per_season
    t_years = tick.astype(jnp.float32) / c.ticks_per_year
    dc = jnp.cos(TWO_PI * (t_years / cl.drought_period_years + statics.drought_phase))
    return jnp.where(season <= 1, cl.drought_strength * jnp.maximum(0.0, dc) ** 6, 0.0)


def temperature_field(cfg: WorldConfig, statics, sk: Sky):
    cl = cfg.climate
    seasonal = cl.seasonal_amplitude * jnp.cos(TWO_PI * (sk.year_phase - 0.375))
    diurnal = cl.diurnal_amplitude * jnp.cos(TWO_PI * (sk.day_phase - 0.6))
    day = jnp.minimum(sk.day, statics.weather_w.shape[0] - 1)
    w = statics.weather_w[day]
    weather = cl.weather_noise * jnp.tensordot(w, statics.weather_bases, axes=1)
    return cl.mean_temp + (seasonal + diurnal) * (1.0 - statics.moderation) + statics.altitude_offset + weather
