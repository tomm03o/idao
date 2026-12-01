"""Physiological motion of abdominal organs.

Respiratory waveform: Lujan et al. (1999) model
    z(t) = z0 - b * cos^(2n)(pi * t / T - phi)
which reproduces the asymmetric breathing cycle (longer dwell at exhale) and
is the standard parametric model in radiotherapy motion management.  We extend
it with cycle-to-cycle variability of amplitude and period (spontaneously
breathing patients are irregular; mechanically ventilated patients much less
so) and with an additive cardiac component.

Amplitudes: liver superior-inferior excursion in quiet breathing was measured
at 10 +/- 8 mm (range 5-17 mm) by Davies et al. 1994 (Br J Radiol,
doi:10.1259/0007-1285-67-803-1096).  Anterior-posterior motion is smaller;
the AP/SI ratio is a sampled assumption.  Organs far from the diaphragm move
less; that attenuation is an organ-preset parameter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RespiratoryParams:
    amplitude_si_m: float  # peak-to-peak SI excursion b
    ap_ratio: float  # AP amplitude / SI amplitude
    period_s: float  # mean breathing period T
    shape_n: int = 2  # Lujan exponent (1..3)
    amplitude_cv: float = 0.1  # cycle-to-cycle coefficient of variation
    period_cv: float = 0.08
    phase0: float = 0.0  # initial phase in cycles [0, 1)

    def __post_init__(self) -> None:
        if self.amplitude_si_m < 0 or self.period_s <= 0:
            raise ValueError("invalid respiratory parameters")
        if self.shape_n < 1:
            raise ValueError("Lujan exponent must be >= 1")


@dataclass(frozen=True)
class CardiacParams:
    amplitude_m: float  # peak-to-peak transmitted pulsation
    heart_rate_bpm: float

    @property
    def period_s(self) -> float:
        return 60.0 / self.heart_rate_bpm


@dataclass(frozen=True)
class CoughEvent:
    """Sudden involuntary displacement (cough, hiccup, light anaesthesia)."""

    start_s: float
    duration_s: float
    displacement_m: np.ndarray  # peak displacement vector (3,)


class OrganMotion:
    """Stateful generator of the organ base displacement (world frame, metres).

    Axis convention for the simulator: x = patient left-right, y = superior-
    inferior (cranial positive), z = anterior-posterior (up, out of abdomen).
    Exhale is the reference (zero) position.
    """

    def __init__(
        self,
        resp: RespiratoryParams,
        cardiac: CardiacParams | None,
        attenuation: float,
        rng: np.random.Generator,
    ) -> None:
        if not 0.0 <= attenuation <= 1.0:
            raise ValueError("attenuation must be in [0, 1]")
        self.resp = resp
        self.cardiac = cardiac
        self.attenuation = attenuation
        self.rng = rng
        self.events: list[CoughEvent] = []
        self._t = 0.0
        self._cycle_start = -resp.phase0 * resp.period_s
        self._cycle_T, self._cycle_b = self._draw_cycle()

    def _draw_cycle(self) -> tuple[float, float]:
        T = self.resp.period_s * max(0.3, 1.0 + self.resp.period_cv * self.rng.standard_normal())
        b = self.resp.amplitude_si_m * max(0.0, 1.0 + self.resp.amplitude_cv * self.rng.standard_normal())
        return T, b

    def add_event(self, event: CoughEvent) -> None:
        self.events.append(event)

    @property
    def time(self) -> float:
        return self._t

    def breathing_phase(self) -> float:
        """Phase of the current cycle in [0, 1) (0 = start of inhale)."""
        return float(((self._t - self._cycle_start) / self._cycle_T) % 1.0)

    def advance(self, dt: float) -> np.ndarray:
        if dt <= 0:
            raise ValueError("dt must be positive")
        self._t += dt
        while self._t - self._cycle_start >= self._cycle_T:
            self._cycle_start += self._cycle_T
            self._cycle_T, self._cycle_b = self._draw_cycle()
        return self.displacement()

    def displacement(self) -> np.ndarray:
        tau = (self._t - self._cycle_start) / self._cycle_T
        # Lujan: z = z0 - b cos^2n(pi t/T - phi); with phi = pi/2 the cycle starts at exhale
        # Exhale is z0 and peak inhale is z0 - b; we express the excursion from
        # exhale, which is b * cos^2n(.) (0 at exhale, b at peak inhale).
        c = np.cos(np.pi * tau - np.pi / 2.0)
        inhale = self._cycle_b * c ** (2 * self.resp.shape_n)
        d = np.array([0.0, -inhale, self.resp.ap_ratio * inhale])  # diaphragm pushes organs caudally
        if self.cardiac is not None:
            ph = 2.0 * np.pi * self._t / self.cardiac.period_s
            d[2] += 0.5 * self.cardiac.amplitude_m * (1.0 - np.cos(ph))
        d *= self.attenuation
        for ev in self.events:
            s = (self._t - ev.start_s) / ev.duration_s
            if 0.0 <= s <= 1.0:
                d = d + np.asarray(ev.displacement_m) * np.sin(np.pi * s) ** 2
        return d
