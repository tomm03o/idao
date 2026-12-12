"""Vectorized GPU Cognitive Map (non-inherited spatial dead-reckoning memory).

Faithfully mirrors `velmind/core/cogmap.py`:
- Estimates ego pose (x_est, y_est, phi_est) purely from magnetic compass
  (north_bearing) + proprioceptive `last_moved`, never reading world coords.
- Tracks salient resource & predator percepts (plant, meat, salt, water, predator).
- Merges nearby detections within `merge_radius`, applies confidence decay
  `conf_decay` per tick and negative evidence within `negative_radius`.
- Completely private: reset on death and birth (culture must travel via field).
"""
from __future__ import annotations

import math
import torch

from .config import (
    CogMapConfigGPU,
    PK_MEAT,
    PK_PAD,
    PK_PLANT,
    PK_PREDATOR,
    PK_SALT,
    PK_WATER,
)


class BatchedCogMapGPU:
    M_CONT_DIM = 5  # [sin_bear, cos_bear, dist_norm, age_norm, conf]

    def __init__(self, cfg: CogMapConfigGPU, W: int, C: int, device: torch.device):
        self.cfg = cfg
        self.W = W
        self.C = C
        self.M = cfg.max_sites
        self.K = cfg.max_tokens
        self.device = device

        # Estimated private ego pose [W, C]
        self.x = torch.zeros((W, C), dtype=torch.float32, device=device)
        self.y = torch.zeros((W, C), dtype=torch.float32, device=device)
        self.phi = torch.zeros((W, C), dtype=torch.float32, device=device)

        # Remembered sites [W, C, M]
        self.site_kind = torch.zeros((W, C, self.M), dtype=torch.long, device=device)
        self.site_x = torch.zeros((W, C, self.M), dtype=torch.float32, device=device)
        self.site_y = torch.zeros((W, C, self.M), dtype=torch.float32, device=device)
        self.site_t = torch.zeros((W, C, self.M), dtype=torch.float32, device=device)
        self.site_conf = torch.zeros((W, C, self.M), dtype=torch.float32, device=device)

        self.tracked_kinds = torch.tensor(
            [PK_PLANT, PK_MEAT, PK_SALT, PK_WATER, PK_PREDATOR],
            dtype=torch.long,
            device=device,
        )

    @torch.no_grad()
    def reset_slots(self, mask: torch.Tensor) -> None:
        """Wipe private memory for dead or newly born agents [W, C] bool."""
        if not mask.any():
            return
        self.x = torch.where(mask, torch.zeros_like(self.x), self.x)
        self.y = torch.where(mask, torch.zeros_like(self.y), self.y)
        self.phi = torch.where(mask, torch.zeros_like(self.phi), self.phi)
        m3 = mask.unsqueeze(-1)
        self.site_kind = torch.where(m3, torch.zeros_like(self.site_kind), self.site_kind)
        self.site_conf = torch.where(m3, torch.zeros_like(self.site_conf), self.site_conf)

    @torch.no_grad()
    def update(
        self,
        tick: int,
        north_bearing: torch.Tensor,   # [W, C]
        last_moved: torch.Tensor,      # [W, C] bool
        p_kind: torch.Tensor,          # [W, C, P]
        p_cont: torch.Tensor,          # [W, C, P, 8] ([mag, dist/12, sin_b, cos_b, ...])
        p_mask: torch.Tensor,          # [W, C, P]
    ) -> None:
        c = self.cfg
        if not c.enabled:
            return

        # 1. Pose integration from magnetic compass + moved flag
        self.phi = math.pi / 2.0 - north_bearing
        cos_p = torch.cos(self.phi)
        sin_p = torch.sin(self.phi)
        step = (1.0 / torch.maximum(cos_p.abs(), sin_p.abs()).clamp_min(1e-6)).clamp(max=math.sqrt(2.0))
        mv = last_moved.float()
        self.x = self.x + mv * step * cos_p
        self.y = self.y + mv * step * sin_p

        # 2. Confidence decay
        self.site_conf = self.site_conf * c.conf_decay
        stale = self.site_conf < c.min_conf
        self.site_conf = torch.where(stale, torch.zeros_like(self.site_conf), self.site_conf)
        self.site_kind = torch.where(stale, torch.zeros_like(self.site_kind), self.site_kind)

        # 3. Insert / merge up to 4 most salient tracked percepts (indices 0,2,4,6,14 -> plant,meat,salt,water,predator)
        # Pick top-1 of each key category: idx 0 (plant), 2 (meat), 4 (salt), 6 (water), 14 (predator)
        pick_indices = (0, 2, 4, 6, 14)
        for pi in pick_indices:
            if pi >= p_kind.shape[-1]:
                continue
            valid = p_mask[..., pi]
            if not valid.any():
                continue
            kd = p_kind[..., pi]  # [W, C]
            dist = p_cont[..., pi, 1] * 12.0
            bear = torch.atan2(p_cont[..., pi, 2], p_cont[..., pi, 3])
            ang = self.phi + bear
            px = self.x + dist * torch.cos(ang)  # [W, C]
            py = self.y + dist * torch.sin(ang)

            # Check merge with existing same-kind site within merge_radius
            same_k = (self.site_kind == kd.unsqueeze(-1)) & (self.site_conf > 0)
            sd = torch.sqrt((self.site_x - px.unsqueeze(-1)) ** 2 + (self.site_y - py.unsqueeze(-1)) ** 2 + 1e-8)
            d_masked = torch.where(same_k, sd, torch.full_like(sd, 1e4))
            min_d, best_m = d_masked.min(dim=-1)  # [W, C]
            has_merge = valid & (min_d <= c.merge_radius)

            # Target slot: merged slot if close, else lowest-confidence slot
            weak_m = self.site_conf.argmin(dim=-1)  # [W, C]
            slot = torch.where(has_merge, best_m, weak_m).unsqueeze(-1)  # [W, C, 1]

            old_x = self.site_x.gather(-1, slot).squeeze(-1)
            old_y = self.site_y.gather(-1, slot).squeeze(-1)
            new_x = torch.where(has_merge, 0.5 * (old_x + px), px)
            new_y = torch.where(has_merge, 0.5 * (old_y + py), py)

            # Scatter update only where valid
            sel_mask = torch.zeros_like(self.site_conf, dtype=torch.bool)
            sel_mask.scatter_(-1, slot, valid.unsqueeze(-1))
            self.site_kind = torch.where(sel_mask, kd.unsqueeze(-1).expand_as(self.site_kind), self.site_kind)
            self.site_x = torch.where(sel_mask, new_x.unsqueeze(-1).expand_as(self.site_x), self.site_x)
            self.site_y = torch.where(sel_mask, new_y.unsqueeze(-1).expand_as(self.site_y), self.site_y)
            self.site_t = torch.where(sel_mask, torch.full_like(self.site_t, float(tick)), self.site_t)
            self.site_conf = torch.where(sel_mask, torch.ones_like(self.site_conf), self.site_conf)

        # 4. Negative evidence: sites within negative_radius not updated this tick lose confidence
        dist_self = torch.sqrt((self.site_x - self.x.unsqueeze(-1)) ** 2 + (self.site_y - self.y.unsqueeze(-1)) ** 2 + 1e-8)
        neg = (self.site_conf > 0) & (dist_self <= c.negative_radius) & (self.site_t < float(tick))
        self.site_conf = torch.where(neg, self.site_conf * c.negative_factor, self.site_conf)

    @torch.no_grad()
    def tokens(self, tick: int) -> dict[str, torch.Tensor]:
        """Export top K memory tokens [W, C, K, ...] in ego frame."""
        c = self.cfg
        W, C, K = self.W, self.C, self.K
        if not c.enabled:
            return {
                "m_kind": torch.zeros((W, C, K), dtype=torch.long, device=self.device),
                "m_cont": torch.zeros((W, C, K, self.M_CONT_DIM), dtype=torch.float32, device=self.device),
                "m_mask": torch.zeros((W, C, K), dtype=torch.bool, device=self.device),
            }

        dx = self.site_x - self.x.unsqueeze(-1)
        dy = self.site_y - self.y.unsqueeze(-1)
        dist = torch.sqrt(dx * dx + dy * dy + 1e-8)
        valid = (self.site_conf >= c.min_conf) & (self.site_kind != PK_PAD)
        score = torch.where(valid, self.site_conf / (1.0 + dist / 8.0), torch.full_like(dist, -1.0))
        top_sc, idx = torch.topk(score, k=K, dim=-1)
        m_mask = top_sc > 0.0
        m_kind = torch.where(m_mask, self.site_kind.gather(-1, idx), torch.zeros_like(idx))
        dx_g = dx.gather(-1, idx)
        dy_g = dy.gather(-1, idx)
        dist_g = dist.gather(-1, idx)
        bear = torch.atan2(dy_g, dx_g) - self.phi.unsqueeze(-1)
        age = ((float(tick) - self.site_t.gather(-1, idx)) / c.age_scale).clamp(0.0, 5.0)
        conf = self.site_conf.gather(-1, idx)
        m_cont = torch.stack(
            [
                torch.sin(bear),
                torch.cos(bear),
                (dist_g / 24.0).clamp(0.0, 2.0),
                age,
                conf,
            ],
            dim=-1,
        )
        m_cont = torch.where(m_mask.unsqueeze(-1), m_cont, torch.zeros_like(m_cont))
        return {"m_kind": m_kind, "m_cont": m_cont, "m_mask": m_mask}
