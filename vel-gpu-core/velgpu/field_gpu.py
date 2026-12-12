"""Vectorized GPU Physical Field Channel (8 bands x 4 components x T frames).

Implements:
- Exact t+1 emission delay so close-range signals are NEVER lost (fixing PR 11).
- Pairwise [W, C, C] distance attenuation 1 / (1 + (r / r0)^2), terrain band
  attenuation (water dampens high bands, rock blocks odd bands), genetic voice
  and band_sensitivity matching.
- Metabolic emission cost: alpha * sum ||x||^2.
- All 4 causal controls from velmind.core:
    - "none": true physical field
    - "silent": no emissions, no receptions, zero cost
    - "scrambled": receiver assignments permuted among alive agents in each world
    - "random_speaker": emitted frames replaced by norm-matched Gaussian noise
"""
from __future__ import annotations

import torch

from .config import FieldConfigGPU
from .world_gpu import BatchedVelWorldGPU


class PhysicalFieldGPU:
    H_META_DIM = 5  # [power, sin_bearing, cos_bearing, dist_norm, same_lineage]

    def __init__(self, cfg: FieldConfigGPU, W: int, C: int, max_heard: int, device: torch.device, seed: int = 0):
        self.cfg = cfg
        self.W = W
        self.C = C
        self.T = cfg.say_frames
        self.F = cfg.frame_dim  # 32
        self.H_max = max_heard
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed((seed * 2_654_435_761 + 0xF1E1D) & 0x7FFFFFFF)

        self.water_att = torch.tensor(cfg.water_attenuation, dtype=torch.float32, device=device)  # [8]
        self.rock_att = torch.tensor(cfg.rock_attenuation, dtype=torch.float32, device=device)    # [8]

        # Pending buffer for t+1 delivery (set at end of tick t, delivered at start of tick t+1)
        self.pending_speak = torch.zeros((W, C), dtype=torch.bool, device=device)
        self.pending_frames = torch.zeros((W, C, self.T, self.F), dtype=torch.float32, device=device)
        self.pending_y = torch.zeros((W, C), dtype=torch.long, device=device)
        self.pending_x = torch.zeros((W, C), dtype=torch.long, device=device)
        self.pending_lin = torch.zeros((W, C), dtype=torch.long, device=device)
        self.pending_gain = torch.ones((W, C), dtype=torch.float32, device=device)
        self.pending_voice = torch.ones((W, C, cfg.bands), dtype=torch.float32, device=device)

        # Telemetry
        self.total_utterances = torch.zeros(W, dtype=torch.long, device=device)
        self.total_receptions = torch.zeros(W, dtype=torch.long, device=device)

    @torch.no_grad()
    def emit_for_next_tick(
        self,
        world: BatchedVelWorldGPU,
        speak: torch.Tensor,          # [W, C] bool
        frames: torch.Tensor,         # [W, C, T*32] float
    ) -> torch.Tensor:
        """Buffer utterances emitted at tick t for delivery at tick t+1; return energy cost [W, C]."""
        c = self.cfg
        active = world.active_mask()
        if c.channel_control == "silent":
            self.pending_speak.zero_()
            return torch.zeros((self.W, self.C), dtype=torch.float32, device=self.device)

        em = speak & active
        fr = frames.view(self.W, self.C, self.T, self.F)
        if c.channel_control == "random_speaker" and em.any():
            noise = torch.randn(fr.shape, generator=self.gen, device=self.device)
            norm_orig = fr.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            norm_noise = noise.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            fr = torch.where(em[..., None, None], noise * (norm_orig / norm_noise), torch.zeros_like(fr))

        cost = torch.where(em, c.energy_cost_alpha * (fr ** 2).sum(dim=(-2, -1)), torch.zeros((self.W, self.C), device=self.device))
        self.pending_speak = em
        self.pending_frames = torch.where(em[..., None, None], fr, torch.zeros_like(fr))
        self.pending_y = world.y.clone()
        self.pending_x = world.x.clone()
        self.pending_lin = world.lineage.clone()
        self.pending_gain = world.ph_field_power.clone()
        self.pending_voice = world.ph_voice.clone()
        self.total_utterances += em.long().sum(dim=1)
        return cost

    @torch.no_grad()
    def receive(self, world: BatchedVelWorldGPU) -> dict[str, torch.Tensor]:
        """Deliver buffered t-1 utterances to alive agents at tick t [W, C, H_max, ...]."""
        c = self.cfg
        W, C, Hm, T, F = self.W, self.C, self.H_max, self.T, self.F
        zero_frames = torch.zeros((W, C, Hm, T, F), dtype=torch.float32, device=self.device)
        zero_meta = torch.zeros((W, C, Hm, self.H_META_DIM), dtype=torch.float32, device=self.device)
        zero_mask = torch.zeros((W, C, Hm), dtype=torch.bool, device=self.device)

        if c.channel_control == "silent" or not self.pending_speak.any():
            return {"h_frames": zero_frames, "h_meta": zero_meta, "h_mask": zero_mask}

        active = world.active_mask()
        # Pairwise distances between receiver (dim 1) and emitter (dim 2): [W, C_rx, C_tx]
        dy = (self.pending_y.unsqueeze(1) - world.y.unsqueeze(2)).float()
        dx = (self.pending_x.unsqueeze(1) - world.x.unsqueeze(2)).float()
        dist = torch.sqrt(dy * dy + dx * dx + 1e-8)
        not_self = ~torch.eye(C, dtype=torch.bool, device=self.device).unsqueeze(0)
        can_hear = active.unsqueeze(2) & self.pending_speak.unsqueeze(1) & not_self & (dist <= c.max_range)

        # Geometric attenuation: gain / (1 + (r / r0)^2)
        att_geom = self.pending_gain.unsqueeze(1) / (1.0 + (dist / c.r0) ** 2)
        # Midpoint terrain attenuation along segment (fast 3-point sample on GPU)
        H = world.H
        wi3 = world.world_arange[:, None, None]
        mid_y = ((world.y.unsqueeze(2) + self.pending_y.unsqueeze(1)) // 2).clamp(0, H - 1)
        mid_x = ((world.x.unsqueeze(2) + self.pending_x.unsqueeze(1)) // 2).clamp(0, H - 1)
        mid_water = world.water_mask[wi3, mid_y, mid_x].float()  # [W, C, C]
        mid_rock = world.rock_mask[wi3, mid_y, mid_x].float()    # [W, C, C]

        # Score emitters per receiver by received geometric power -> pick top H_max
        score = torch.where(can_hear, att_geom, torch.full_like(att_geom, -1.0))
        top_sc, top_tx = torch.topk(score, k=Hm, dim=-1)  # [W, C, Hm]
        h_mask = top_sc > 0.0

        # Gather emitter frames, voice, and terrain flags for top Hm emitters
        # pending_frames: [W, C_tx, T, F] -> gather along C_tx
        tx_exp = top_tx.view(W, C * Hm)
        fr_g = self.pending_frames.gather(
            1, tx_exp[:, :, None, None].expand(W, C * Hm, T, F)
        ).view(W, C, Hm, T, c.bands, c.components)
        voice_g = self.pending_voice.gather(
            1, tx_exp[:, :, None].expand(W, C * Hm, c.bands)
        ).view(W, C, Hm, c.bands)  # [W, C, Hm, 8]

        # Band modulation: voice * rx_band_sensitivity * exp(-terrain_att)
        mw_g = mid_water.gather(2, top_tx).unsqueeze(-1)  # [W, C, Hm, 1]
        mr_g = mid_rock.gather(2, top_tx).unsqueeze(-1)   # [W, C, Hm, 1]
        tau = mw_g * self.water_att.view(1, 1, 1, c.bands) + mr_g * self.rock_att.view(1, 1, 1, c.bands)
        band_gain = (
            voice_g
            * world.ph_band_sens.unsqueeze(2)
            * torch.exp(-tau)
            * top_sc.clamp(min=0.0).unsqueeze(-1)
        )  # [W, C, Hm, 8]

        rx_frames = (fr_g * band_gain[:, :, :, None, :, None]).reshape(W, C, Hm, T, F)
        if c.noise_sigma > 0.0:
            rx_frames = rx_frames + torch.randn(rx_frames.shape, generator=self.gen, device=self.device) * c.noise_sigma
        rx_frames = torch.where(h_mask[:, :, :, None, None], rx_frames, torch.zeros_like(rx_frames))

        # Relative bearing & metadata
        dy_g = dy.gather(2, top_tx)
        dx_g = dx.gather(2, top_tx)
        dist_g = dist.gather(2, top_tx)
        head_ang = world.compass_ang[world.heading].unsqueeze(-1)
        bear = torch.atan2(-dy_g, dx_g) - head_ang
        same_lin = (self.pending_lin.unsqueeze(1).expand(W, C, C).gather(2, top_tx) == world.lineage.unsqueeze(-1)).float()

        h_meta = torch.stack(
            [
                top_sc.clamp(0.0, 2.0),
                torch.sin(bear),
                torch.cos(bear),
                (dist_g / c.max_range).clamp(0.0, 1.0),
                same_lin,
            ],
            dim=-1,
        )
        h_meta = torch.where(h_mask.unsqueeze(-1), h_meta, torch.zeros_like(h_meta))

        # Causal control: "scrambled" permutes received bundles across active agents in each world!
        if c.channel_control == "scrambled":
            # Random permutation across slot dimension C per world (restricted to alive agents)
            rand_key = torch.rand((W, C), generator=self.gen, device=self.device)
            rand_key = torch.where(active, rand_key, torch.full_like(rand_key, 2.0))
            perm = rand_key.argsort(dim=1)  # [W, C]
            # Keep dead slots unpermuted / zeroed
            p_f = perm[:, :, None, None, None].expand_as(rx_frames)
            p_m = perm[:, :, None, None].expand_as(h_meta)
            p_k = perm[:, :, None].expand_as(h_mask)
            rx_frames = torch.where(active[:, :, None, None, None], rx_frames.gather(1, p_f), zero_frames)
            h_meta = torch.where(active[:, :, None, None], h_meta.gather(1, p_m), zero_meta)
            h_mask = torch.where(active[:, :, None], h_mask.gather(1, p_k), zero_mask)

        self.total_receptions += h_mask.any(dim=-1).long().sum(dim=1)
        return {"h_frames": rx_frames, "h_meta": h_meta, "h_mask": h_mask}
