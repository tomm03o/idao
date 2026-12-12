"""Canale di campo differenziabile (torch) per l'addestramento delle teste.

Equazioni del documento (sezione "Il campo"):

    g_i(θ)      = (1-β_i) + β_i · cos^p(θ - θ_i)
    a_ij[b]     = g_i(θ_ij) · τ_ij[b] · s_j[b] / (1 + (d_ij / r0)²)
    y_j(t)      = Σ_i a_ij ⊙ x_i(t - d_ij / v) + n_j ,   n_j ~ N(0, σ_j² I)
    E_parola    = α Σ_t ||x_t||²

CONVENZIONI (devono coincidere con ``velmind.field``, il canale numpy):

* **Angolo.** ``theta`` passato a ``attenuation``/``directivity`` è già l'angolo
  *relativo al lobo*: ``theta = bearing(i→j) - theta_i`` in radianti, dove
  ``bearing(i→j) = atan2(y_j - y_i, x_j - x_i)`` nel riferimento del mondo e
  ``theta_i`` è la direzione del lobo di emissione nello stesso riferimento.
  Positivo = antiorario. Solo ``cos(theta)`` conta, quindi l'avvolgimento a 2π
  è irrilevante.
* **cos^p troncato.** ``cos^p`` è calcolato come ``max(cos(theta), 0) ** p``:
  nessun lobo posteriore e nessun segno negativo per p dispari. Per
  ``beta = 0`` il guadagno è 1 in ogni direzione. ``p >= 0`` reale.
* **Ordine delle bande.** L'indice ``b`` (0..7) è l'ultimo asse di ``tau`` e
  ``s`` e il penultimo asse di ``x`` ([..., T, 8, 4]); le 4 componenti di una
  banda condividono lo stesso fattore ``a[b]``.
* **Distanza** ``d`` in celle (>= 0), ``r0 > 0`` in celle. Con d=0 si ha
  attenuazione geometrica 1.
* **Ritardo.** ``delay_ticks(d, v) = floor(d / v + 0.5)`` (arrotondamento
  all'intero più vicino, metà verso l'alto), in tick. Il ritardo non agisce
  *dentro* il tensore: il chiamante raggruppa le sorgenti che **arrivano nello
  stesso tick** all'ascoltatore e passa solo quelle a ``propagate`` (le altre
  hanno ``mask=False``). I T frame di un'emissione arrivano insieme come blocco
  [T,8,4]; la sovrapposizione somma frame con lo stesso indice t.
* **Rumore.** ``n`` ha la forma di ``y`` ([T,8,4]) con σ_j uguale su tutti gli
  elementi; è riparametrizzato ``n = σ · ε`` con ε ~ N(0, I), quindi il
  gradiente passa attraverso σ e x.
* **Costo energetico.** ``energy(x) = Σ_{t,b,c} x²`` per emissione (senza α;
  α si applica nel chiamante/nella loss).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from ..schema import MAX_FRAMES, N_BANDS, N_COMP

__all__ = [
    "directivity",
    "attenuation",
    "delay_ticks",
    "energy",
    "propagate",
    "ChannelParams",
    "ChannelSampler",
    "DifferentiableChannel",
]


def directivity(theta: torch.Tensor, beta: torch.Tensor | float, p: torch.Tensor | float) -> torch.Tensor:
    """g(θ) = (1-β) + β · max(cos θ, 0)^p. ``theta`` relativo al lobo (rad)."""
    theta = torch.as_tensor(theta)
    beta = torch.as_tensor(beta, dtype=theta.dtype, device=theta.device)
    p = torch.as_tensor(p, dtype=theta.dtype, device=theta.device)
    c = torch.clamp(torch.cos(theta), min=0.0)
    # 0**0 = 1 in torch.pow: per p=0 il lobo diventa omnidirezionale pieno (g=1), come atteso.
    return (1.0 - beta) + beta * torch.pow(c, p)


def attenuation(
    d: torch.Tensor,
    theta: torch.Tensor,
    beta: torch.Tensor | float,
    p: torch.Tensor | float,
    r0: float,
    tau: torch.Tensor,
    s: torch.Tensor,
) -> torch.Tensor:
    """a_ij[b] = g(θ) · τ[b] · s[b] / (1 + (d/r0)²).

    Forme: ``d``, ``theta``, ``beta``, ``p`` broadcastabili tra loro con forma
    ``[...]``; ``tau`` e ``s`` ``[..., 8]`` (o broadcastabili). Restituisce
    ``[..., 8]``.
    """
    d = torch.as_tensor(d)
    g = directivity(theta, beta, p)
    geo = 1.0 / (1.0 + (d / r0) ** 2)
    scale = (g * geo).unsqueeze(-1)
    return scale * torch.as_tensor(tau, dtype=scale.dtype) * torch.as_tensor(s, dtype=scale.dtype)


def delay_ticks(d: torch.Tensor | float, v: float) -> torch.Tensor:
    """Ritardo intero in tick = floor(d/v + 0.5)."""
    d = torch.as_tensor(d)
    if not d.is_floating_point():
        d = d.to(torch.float32)
    # si mantiene la precisione dell'ingresso (float64 come in field.py): a float32 una distanza appena
    # sotto il confine d/v+0.5 = n verrebbe arrotondata sopra e darebbe un tick di troppo
    return torch.floor(d / v + 0.5).to(torch.long)


def energy(x: torch.Tensor) -> torch.Tensor:
    """Σ_{t,b,c} x² sugli ultimi tre assi ([..., T, 8, 4]) → [...]."""
    return x.pow(2).sum(dim=(-3, -2, -1))


def propagate(
    x: torch.Tensor,
    a: torch.Tensor,
    sigma: torch.Tensor | float,
    mask: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """y = Σ_s a_s ⊙ x_s + σ ε.

    ``x`` [B,S,T,8,4]; ``a`` [B,S,8]; ``sigma`` scalare o [B]; ``mask`` [B,S]
    (bool, False = sorgente assente/non arrivata); ``noise`` [B,T,8,4] già
    campionato (se None si campiona N(0,1) con ``generator``). → [B,T,8,4].
    """
    if x.ndim != 5 or x.shape[-2:] != (N_BANDS, N_COMP):
        raise ValueError(f"x deve essere [B,S,T,{N_BANDS},{N_COMP}], ricevuto {tuple(x.shape)}")
    w = a[..., :, None]  # [B,S,8,1]
    if mask is not None:
        w = w * mask.to(w.dtype)[..., None, None]
    y = (x * w[:, :, None]).sum(dim=1)  # [B,T,8,4]
    if noise is None:
        noise = torch.randn(y.shape, generator=generator, dtype=y.dtype, device=y.device)
    sigma_t = torch.as_tensor(sigma, dtype=y.dtype, device=y.device)
    if sigma_t.ndim == 1:
        sigma_t = sigma_t.view(-1, 1, 1, 1)
    return y + sigma_t * noise


@dataclass
class ChannelParams:
    """Condizioni fisiche di un batch: sorgente 0 = parlante voluto, 1.. = interferenti."""

    d: torch.Tensor  # [B,S]
    theta: torch.Tensor  # [B,S] relativo al lobo
    beta: torch.Tensor  # [B,S]
    p: torch.Tensor  # [B,S]
    tau: torch.Tensor  # [B,S,8]
    s: torch.Tensor  # [B,8]
    sigma: torch.Tensor  # [B]
    mask: torch.Tensor  # [B,S] bool


@dataclass
class ChannelSampler:
    """Campiona condizioni fisiche casuali (augmentation fisica di addestramento)."""

    r0: float = 4.0
    d_range: tuple[float, float] = (0.0, 6.0)
    sigma_range: tuple[float, float] = (0.05, 0.4)
    beta_range: tuple[float, float] = (0.0, 0.5)
    p_range: tuple[float, float] = (1.0, 4.0)
    tau_min: float = 0.5  # trasmissività minima per banda
    s_range: tuple[float, float] = (0.8, 1.2)
    n_interferers: int = 0
    interferer_p_present: float = 0.5

    def sample(self, batch: int, generator: torch.Generator | None = None, sigma: float | None = None) -> ChannelParams:
        S = 1 + self.n_interferers
        g = generator

        def u(lo: float, hi: float, *shape: int) -> torch.Tensor:
            return lo + (hi - lo) * torch.rand(*shape, generator=g)

        d = u(*self.d_range, batch, S)
        # il parlante voluto resta nel lobo: theta piccolo; gli interferenti ovunque
        theta = u(-math.pi, math.pi, batch, S)
        theta[:, 0] = u(-0.5, 0.5, batch)
        beta = u(*self.beta_range, batch, S)
        p = u(*self.p_range, batch, S)
        tau = u(self.tau_min, 1.0, batch, S, N_BANDS)
        s = u(*self.s_range, batch, N_BANDS)
        sig = torch.full((batch,), float(sigma)) if sigma is not None else u(*self.sigma_range, batch)
        mask = torch.ones(batch, S, dtype=torch.bool)
        if S > 1:
            mask[:, 1:] = torch.rand(batch, S - 1, generator=g) < self.interferer_p_present
        return ChannelParams(d, theta, beta, p, tau, s, sig, mask)


class DifferentiableChannel(nn.Module):
    """Wrapper nn.Module: emissione → segnale ricevuto + energia."""

    def __init__(self, r0: float = 4.0, interferer_amp: float = 1.0):
        super().__init__()
        self.r0 = r0
        self.interferer_amp = interferer_amp

    def forward(
        self,
        x: torch.Tensor,
        params: ChannelParams,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` [B,T,8,4] emissione del parlante voluto → (y [B,T,8,4], energia [B])."""
        B, T = x.shape[0], x.shape[1]
        if T > MAX_FRAMES:
            raise ValueError(f"T={T} > MAX_FRAMES={MAX_FRAMES}")
        S = params.d.shape[1]
        if S > 1:
            noise_src = self.interferer_amp * torch.randn(B, S - 1, T, N_BANDS, N_COMP, generator=generator, dtype=x.dtype, device=x.device)
            xs = torch.cat([x.unsqueeze(1), noise_src], dim=1)
        else:
            xs = x.unsqueeze(1)
        a = attenuation(params.d, params.theta, params.beta, params.p, self.r0, params.tau, params.s.unsqueeze(1))
        y = propagate(xs, a, params.sigma, mask=params.mask, generator=generator)
        return y, energy(x)
