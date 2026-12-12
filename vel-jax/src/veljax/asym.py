"""Meccaniche di asimmetria informativa (estensione del mondo, spente per default).

Perché: nell'audit del port di Gemini parlare costava e non rendeva (silenzio >
campo, sonda referenziale al caso). Lettura: in vel-world ogni Vel percepisce da
sé tutto ciò che gli serve (piante diffuse, predatori nel proprio raggio), quindi
non c'è nulla da dire. Qui si introducono due situazioni classiche di segnale
referenziale, con un controllo simmetrico che toglie l'asimmetria e lascia
identico tutto il resto:

* **fioriture**: chiazze di cibo ricco ed effimero che compaiono a caso su terra
  fertile e svaniscono in pochi giorni; si sentono solo con la chimica (raggio
  1-3 celle), quindi chi le trova sa qualcosa che gli altri non sanno. Nel
  controllo simmetrico ogni Vel sente la fioritura più vicina entro `bloom_sense`.
* **vigilanza**: mentre si muove, mangia o lavora il raggio di vibrazione è
  ridotto (`busy_vib_mult`); da fermi (riposo, calma) resta pieno. Chi fa la
  sentinella vede i predatori prima degli altri. Nel controllo simmetrico il
  moltiplicatore è 1.

Con i default (tutto spento) il mondo coincide con vel-world.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class AsymConfig:
    blooms_per_day: float = 0.0
    bloom_max_per_day: int = 4
    bloom_radius: int = 2
    bloom_amount: float = 1.5
    bloom_decay_per_day: float = 0.5
    bloom_efficiency: float = 0.9
    bloom_min_fertility: float = 0.3
    bloom_sense: int = 0
    busy_vib_mult: float = 1.0
    plant_capacity_mult: float = 1.0

    @property
    def active(self) -> bool:
        return self.blooms_per_day > 0 or self.busy_vib_mult != 1.0 or self.plant_capacity_mult != 1.0

    @staticmethod
    def asymmetric(**kw) -> "AsymConfig":
        base = dict(blooms_per_day=3.0, busy_vib_mult=0.5, plant_capacity_mult=0.6)
        base.update(kw)
        return AsymConfig(**base)

    @staticmethod
    def symmetric(**kw) -> "AsymConfig":
        base = dict(blooms_per_day=3.0, busy_vib_mult=1.0, plant_capacity_mult=0.6, bloom_sense=24)
        base.update(kw)
        return AsymConfig(**base)


def apply_to_statics(ac: AsymConfig, st, s):
    """Scarsità di base (capacità delle piante) applicata a mappe e stato iniziale."""
    if ac.plant_capacity_mult == 1.0:
        return st, s
    st = st.replace(plant_capacity=st.plant_capacity * ac.plant_capacity_mult)
    s = s.replace(plants=s.plants * ac.plant_capacity_mult)
    return st, s


def _disc(r: int) -> np.ndarray:
    return np.array([(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= r * r],
                    np.int32)


def bloom_daily(ac: AsymConfig, st, bloom, key):
    """Decadimento giornaliero e nuove fioriture (numero ~ Poisson, al più bloom_max_per_day)."""
    bloom = bloom * (1.0 - ac.bloom_decay_per_day)
    bloom = jnp.where(bloom < 0.05, 0.0, bloom)
    if ac.blooms_per_day <= 0:
        return bloom
    n = st.cell.shape[0]
    k1, k2 = jax.random.split(key)
    m = jnp.minimum(jax.random.poisson(k1, ac.blooms_per_day), ac.bloom_max_per_day)
    ok = (st.fertility > ac.bloom_min_fertility) & st.land_walkable
    logits = jnp.where(ok.reshape(-1), 0.0, -jnp.inf)
    c = jax.random.categorical(k2, logits, shape=(ac.bloom_max_per_day,))
    cy, cx = c // n, c % n
    off = jnp.asarray(_disc(ac.bloom_radius))
    yy = cy[:, None] + off[None, :, 0]
    xx = cx[:, None] + off[None, :, 1]
    inb = (yy >= 0) & (yy < n) & (xx >= 0) & (xx < n)
    yc, xc = jnp.clip(yy, 0, n - 1), jnp.clip(xx, 0, n - 1)
    use = inb & (jnp.arange(ac.bloom_max_per_day)[:, None] < m) & st.land_walkable[yc, xc]
    add = jnp.zeros(n * n).at[jnp.where(use, yc * n + xc, n * n)].max(ac.bloom_amount, mode="drop")
    return jnp.maximum(bloom, add.reshape(n, n))
