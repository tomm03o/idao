"""CoreNetGPU: System-1 neural core on CUDA faithfully matching velmind/core/net.py.

Architecture:
- Set-based TransformerEncoder over [global_token, percept_tokens, cogmap_tokens, heard_tokens]
- ListenHead over continuous field frames [T, 32]
- Recurrent GRU(d_model, d_hidden)
- Factored autoregressive heads: intent -> (dir, slot, slot2, substance, target_ptr)
  with exact pointer attention over percept tokens and action masking
- Gaussian SpeechHead (gate, mu, log_std) + closed-form Eccles et al. (2019)
  `signalling_info` and `gate_info`
- Value critic V(h) and self-prediction head s_{t+1} = f(z, intent)
- Kirby Iterated Learning bottleneck (`reset_comm` + `transmit_iterated_gpu`)
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cogmap_gpu import BatchedCogMapGPU
from .config import (
    CoreNetConfigGPU,
    INTENT_IDX,
    IteratedConfigGPU,
    N_INTENTS,
    N_PERCEPT_KINDS,
    N_SENSES,
)
from .field_gpu import PhysicalFieldGPU
from .world_gpu import BatchedVelWorldGPU

NEG = -1e9
FRAME_DIM = 32


def _ortho(m: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain)
        nn.init.zeros_(m.bias)
    return m


class ListenHeadGPU(nn.Module):
    """Maps received field frames [..., T, 32] -> vector d (mean + max pooling)."""

    def __init__(self, d: int, max_frames: int = 2):
        super().__init__()
        self.inp = _ortho(nn.Linear(FRAME_DIM, d))
        self.pos = nn.Parameter(torch.zeros(max_frames, d))
        self.mix = _ortho(nn.Linear(d, d))
        self.out = _ortho(nn.Linear(2 * d, d))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: [..., T, 32]
        T = frames.shape[-2]
        z = F.gelu(self.inp(frames) + self.pos[:T])
        z = F.gelu(self.mix(z))
        mean = z.mean(dim=-2)
        mx = z.amax(dim=-2)
        return self.out(torch.cat([mean, mx], dim=-1))


class CoreNetGPU(nn.Module):
    """Exact System-1 neural architecture of velmind/core/net.py running natively on CUDA."""

    N_PRED = 9  # 7 intero slots + pain + pleasure (first 9 dims of g_cont)

    def __init__(self, cfg: CoreNetConfigGPU | None = None):
        super().__init__()
        self.cfg = c = cfg or CoreNetConfigGPU()
        d = c.d_model
        H = c.d_hidden

        # Intents that require a valid adjacent Vel target (mate, feed, give, attack)
        needs_target = torch.zeros(N_INTENTS, dtype=torch.bool)
        for name in ("intent/mate", "intent/feed", "intent/give", "intent/attack"):
            needs_target[INTENT_IDX[name]] = True
        self.register_buffer("needs_target", needs_target)

        # Which argument heads apply to each intent
        use_dir = torch.zeros(N_INTENTS, dtype=torch.bool)
        use_dir[INTENT_IDX["intent/move"]] = True
        use_slot = torch.zeros(N_INTENTS, dtype=torch.bool)
        for name in ("intent/combine", "intent/use", "intent/shelter", "intent/fire", "intent/give"):
            use_slot[INTENT_IDX[name]] = True
        use_slot2 = torch.zeros(N_INTENTS, dtype=torch.bool)
        use_slot2[INTENT_IDX["intent/combine"]] = True
        use_sub = torch.zeros(N_INTENTS, dtype=torch.bool)
        use_sub[INTENT_IDX["intent/gather"]] = True
        self.register_buffer("use_dir", use_dir)
        self.register_buffer("use_slot", use_slot)
        self.register_buffer("use_slot2", use_slot2)
        self.register_buffer("use_sub", use_sub)
        self.register_buffer("use_ptr", needs_target.clone())

        # Token encoders
        self.kind_emb = nn.Embedding(N_PERCEPT_KINDS, d, padding_idx=0)
        self.sense_emb = nn.Embedding(N_SENSES, d, padding_idx=0)
        self.typ = nn.Parameter(torch.zeros(4, d))  # [global, percept, memory, heard]

        self.g_lin = _ortho(nn.Linear(BatchedVelWorldGPU.G_CONT_DIM, d))
        self.p_lin = _ortho(nn.Linear(BatchedVelWorldGPU.P_CONT_DIM, d))
        self.m_lin = _ortho(nn.Linear(BatchedCogMapGPU.M_CONT_DIM, d))
        self.h_meta = _ortho(nn.Linear(PhysicalFieldGPU.H_META_DIM, d))
        self.listen = ListenHeadGPU(d, max_frames=c.say_frames)

        layer = nn.TransformerEncoderLayer(
            d, c.n_heads, c.ff, dropout=0.0, batch_first=True, norm_first=True, activation="gelu"
        )
        self.attn = nn.TransformerEncoder(layer, c.n_layers, enable_nested_tensor=False)
        self.pool = _ortho(nn.Linear(2 * d, d))
        self.gru = nn.GRU(d, H, batch_first=True)
        self.trunk = nn.Sequential(_ortho(nn.Linear(H, d)), nn.GELU())

        # Factored action heads (gain=0.01 per Andrychowicz et al. 2021)
        self.intent_head = _ortho(nn.Linear(d, N_INTENTS), 0.01)
        self.intent_emb = nn.Embedding(N_INTENTS, d)
        self.arg_trunk = nn.Sequential(_ortho(nn.Linear(d, d)), nn.GELU())
        self.dir_head = _ortho(nn.Linear(d, 8), 0.01)
        self.slot_head = _ortho(nn.Linear(d, 4), 0.01)
        self.slot2_head = _ortho(nn.Linear(d, 4), 0.01)
        self.sub_head = _ortho(nn.Linear(d, 8), 0.01)
        self.ptr_q = _ortho(nn.Linear(d, d), 0.01)
        self.ptr_k = _ortho(nn.Linear(d, d))

        # Value critic (gain=1.0)
        self.value = nn.Sequential(_ortho(nn.Linear(H, d)), nn.GELU(), _ortho(nn.Linear(d, 1), 1.0))

        # Gaussian SpeechHead
        self.say_gate = _ortho(nn.Linear(d, 1), 0.01)
        self.say_mu = _ortho(nn.Linear(d, c.say_frames * FRAME_DIM), 0.01)
        self.say_log_std = nn.Parameter(torch.full((c.say_frames * FRAME_DIM,), float(c.say_log_std_init)))

        # Self-prediction head
        self.pred = nn.Sequential(_ortho(nn.Linear(2 * d, d)), nn.GELU(), _ortho(nn.Linear(d, self.N_PRED), 1.0))

    def encode_set(self, obs: dict[str, torch.Tensor], drop_heard: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode flattened batch [N, ...] -> (x [N, d], ptok [N, P, d])."""
        g = self.g_lin(obs["g_cont"]) + self.typ[0]
        pt = self.kind_emb(obs["p_kind"]) + self.sense_emb(obs["p_sense"]) + self.p_lin(obs["p_cont"]) + self.typ[1]
        mt = self.kind_emb(obs["m_kind"]) + self.m_lin(obs["m_cont"]) + self.typ[2]

        h_mask = obs["h_mask"]
        if self.cfg.listen and not drop_heard:
            ht = self.listen(obs["h_frames"]) + self.h_meta(obs["h_meta"]) + self.typ[3]
        else:
            ht = torch.zeros(h_mask.shape[0], h_mask.shape[1], g.shape[-1], device=g.device, dtype=g.dtype)
            h_mask = torch.zeros_like(h_mask)

        tokens = torch.cat([g.unsqueeze(1), pt, mt, ht], dim=1)
        ones = torch.ones((g.shape[0], 1), dtype=torch.bool, device=g.device)
        valid = torch.cat([ones, obs["p_mask"], obs["m_mask"], h_mask], dim=1)

        out = self.attn(tokens, src_key_padding_mask=~valid)
        rest = out[:, 1:]
        vm = valid[:, 1:].unsqueeze(-1).to(out.dtype)
        mean = (rest * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
        x = F.gelu(self.pool(torch.cat([out[:, 0], mean], dim=-1)))
        P = obs["p_mask"].shape[1]
        return x, out[:, 1 : 1 + P]

    def intent_mask(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        has_t = obs["target_mask"].any(dim=-1, keepdim=True)
        return ~(self.needs_target.unsqueeze(0) & ~has_t)

    def forward_seq(
        self, obs: dict[str, torch.Tensor], h0: torch.Tensor, N: int, L: int, drop_heard: bool = False
    ) -> dict[str, torch.Tensor]:
        """Forward pass on flattened [N*L, ...] sequence with initial hidden state h0 [N, H]."""
        x, ptok = self.encode_set(obs, drop_heard=drop_heard)
        hs, _ = self.gru(x.view(N, L, -1), h0.unsqueeze(0).contiguous())
        h_flat = hs.reshape(N * L, -1)
        z = self.trunk(h_flat)
        logits = self.intent_head(z)
        mask = self.intent_mask(obs)
        logits = torch.where(mask, logits, torch.full_like(logits, NEG))
        return {
            "z": z,
            "ptok": ptok,
            "intent_logits": logits,
            "value": self.value(h_flat).squeeze(-1),
            "h": hs,
            "x": x,
        }

    def arg_logits(
        self, z: torch.Tensor, ptok: torch.Tensor, target_mask: torch.Tensor, intent: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        za = self.arg_trunk(z + self.intent_emb(intent))
        k = self.ptr_k(ptok)
        q = self.ptr_q(za)
        ptr_lg = torch.einsum("nd,npd->np", q, k) / math.sqrt(k.shape[-1])
        ptr_lg = torch.where(target_mask, ptr_lg, torch.full_like(ptr_lg, NEG))
        no_tgt = ~target_mask.any(dim=-1, keepdim=True)
        ptr_lg = torch.where(no_tgt, torch.zeros_like(ptr_lg), ptr_lg)
        return {
            "dir": self.dir_head(za),
            "slot": self.slot_head(za),
            "slot2": self.slot2_head(za),
            "sub": self.sub_head(za),
            "ptr": ptr_lg,
        }

    def speech(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.cfg
        gate = self.say_gate(z).squeeze(-1)
        mu = c.say_amp * torch.tanh(self.say_mu(z))
        log_std = self.say_log_std.clamp(c.say_log_std_min, c.say_log_std_max)
        return gate, mu, log_std

    def predict_self(self, z: torch.Tensor, intent: torch.Tensor) -> torch.Tensor:
        return self.pred(torch.cat([z, self.intent_emb(intent)], dim=-1))

    @torch.no_grad()
    def sample_actions(
        self,
        obs: dict[str, torch.Tensor],
        h0: torch.Tensor,
        gen: torch.Generator,
    ) -> dict[str, torch.Tensor]:
        """Single-step batched action sampling [B, ...]."""
        B = h0.shape[0]
        out = self.forward_seq(obs, h0, B, 1)

        def cat(lg: torch.Tensor) -> torch.Tensor:
            p = F.softmax(lg, dim=-1)
            return torch.multinomial(p, 1, generator=gen).squeeze(-1)

        intent = cat(out["intent_logits"])
        alg = self.arg_logits(out["z"], out["ptok"], obs["target_mask"], intent)
        arg_dir = cat(alg["dir"])
        arg_slot = cat(alg["slot"])
        arg_slot2 = cat(alg["slot2"])
        arg_sub = cat(alg["sub"])
        arg_ptr = cat(alg["ptr"])

        T = self.cfg.say_frames
        if self.cfg.speak:
            gate, mu, log_std = self.speech(out["z"])
            speak = torch.bernoulli(torch.sigmoid(gate), generator=gen)
            eps = torch.randn(mu.shape, generator=gen, device=mu.device, dtype=mu.dtype)
            frames = torch.where(speak.bool().unsqueeze(-1), mu + log_std.exp() * eps, torch.zeros_like(mu))
        else:
            speak = torch.zeros(B, device=h0.device)
            frames = torch.zeros((B, T * FRAME_DIM), device=h0.device)

        lpe = self.log_prob_entropy(
            out, obs, intent, arg_dir, arg_slot, arg_slot2, arg_sub, arg_ptr, speak, frames
        )
        return {
            "intent": intent,
            "arg_dir": arg_dir,
            "arg_slot": arg_slot,
            "arg_slot2": arg_slot2,
            "arg_sub": arg_sub,
            "arg_ptr": arg_ptr,
            "speak": speak,
            "frames": frames,
            "logp": lpe["logp"],
            "entropy": lpe["entropy"],
            "value": out["value"],
            "h_new": out["h"][:, -1],
            "intent_logits": out["intent_logits"],
        }

    def log_prob_entropy(
        self,
        out: dict[str, torch.Tensor],
        obs: dict[str, torch.Tensor],
        intent: torch.Tensor,
        arg_dir: torch.Tensor,
        arg_slot: torch.Tensor,
        arg_slot2: torch.Tensor,
        arg_sub: torch.Tensor,
        arg_ptr: torch.Tensor,
        speak: torch.Tensor,
        frames: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        lp_int = F.log_softmax(out["intent_logits"], dim=-1)
        p_int = lp_int.exp()
        logp = lp_int.gather(-1, intent.unsqueeze(-1)).squeeze(-1)
        ent = -(p_int * torch.where(p_int > 0, lp_int, torch.zeros_like(lp_int))).sum(dim=-1)

        alg = self.arg_logits(out["z"], out["ptok"], obs["target_mask"], intent)
        pairs = (
            (alg["dir"], arg_dir, self.use_dir[intent]),
            (alg["slot"], arg_slot, self.use_slot[intent]),
            (alg["slot2"], arg_slot2, self.use_slot2[intent]),
            (alg["sub"], arg_sub, self.use_sub[intent]),
            (alg["ptr"], arg_ptr, self.use_ptr[intent]),
        )
        for lg, act_v, on_b in pairs:
            lsm = F.log_softmax(lg, dim=-1)
            lpj = lsm.gather(-1, act_v.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            on = on_b.to(lpj.dtype)
            logp = logp + on * lpj
            pj = lsm.exp()
            ent = ent + on * (-(pj * torch.where(pj > 0, lsm, torch.zeros_like(lsm))).sum(dim=-1))

        if self.cfg.speak:
            gate, mu, log_std = self.speech(out["z"])
            s = speak.to(gate.dtype)
            logp = logp + s * F.logsigmoid(gate) + (1.0 - s) * F.logsigmoid(-gate)
            std = log_std.exp()
            fl = frames.reshape(frames.shape[0], -1)
            gl = (-0.5 * ((fl - mu) / std) ** 2 - log_std - 0.5 * math.log(2.0 * math.pi)).sum(dim=-1)
            logp = logp + s * gl
            pg = torch.sigmoid(gate)
            ent = ent - (pg * F.logsigmoid(gate) + (1.0 - pg) * F.logsigmoid(-gate))

        return {"logp": logp, "entropy": ent}

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def signalling_info(mu: torch.Tensor, log_std: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Closed-form Gaussian channel MI (Eccles et al. 2019): 0.5 * sum log(1 + Var(mu)/sigma^2)."""
    if weight is None:
        weight = torch.ones(mu.shape[0], device=mu.device, dtype=mu.dtype)
    w = weight / weight.sum().clamp_min(1e-6)
    m = (w.unsqueeze(-1) * mu).sum(dim=0)
    var = (w.unsqueeze(-1) * (mu - m) ** 2).sum(dim=0)
    return 0.5 * torch.log1p(var / (2.0 * log_std).exp()).sum()


def gate_info(gate_logits: torch.Tensor) -> torch.Tensor:
    """I(speak; state) = H(mean p) - mean H(p) for Bernoulli speech gate."""
    p = torch.sigmoid(gate_logits)
    def h(q: torch.Tensor) -> torch.Tensor:
        q = q.clamp(1e-6, 1.0 - 1e-6)
        return -(q * q.log() + (1.0 - q) * (1.0 - q).log())
    return h(p.mean()) - h(p).mean()


def reset_comm_gpu(net: CoreNetGPU, seed: int) -> None:
    """Reinitialize communication organs (say_gate, say_mu, listen, h_meta) on same device."""
    dev = next(net.parameters()).device
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(int(seed) & 0x7FFFFFFF)
        d = net.cfg.d_model
        net.say_gate = _ortho(nn.Linear(d, 1), 0.01).to(dev)
        net.say_mu = _ortho(nn.Linear(d, net.cfg.say_frames * FRAME_DIM), 0.01).to(dev)
        net.say_log_std.data.fill_(float(net.cfg.say_log_std_init))
        net.listen = ListenHeadGPU(d, max_frames=net.cfg.say_frames).to(dev)
        net.h_meta = _ortho(nn.Linear(PhysicalFieldGPU.H_META_DIM, d)).to(dev)


def transmit_iterated_gpu(
    net: CoreNetGPU,
    obs_flat: dict[str, torch.Tensor],
    h_flat: torch.Tensor,
    valid_flat: torch.Tensor,
    cfg: IteratedConfigGPU,
    generation: int,
) -> dict[str, float]:
    """Kirby Iterated Learning bottleneck transmission directly on GPU tensors."""
    dev = h_flat.device
    idx_valid = valid_flat.nonzero(as_tuple=True)[0]
    if idx_valid.numel() < 16:
        return {"nil_samples": 0.0}

    gen = torch.Generator(device=dev).manual_seed((generation * 104_729 + 7_919) & 0x7FFFFFFF)
    N = min(cfg.n_samples, int(idx_valid.numel()))
    perm = torch.randperm(idx_valid.numel(), generator=gen, device=dev)[:N]
    sel = idx_valid[perm]
    sub_obs = {k: v[sel].detach() for k, v in obs_flat.items()}
    sub_h = h_flat[sel].detach()

    with torch.no_grad():
        out_old = net.forward_seq(sub_obs, sub_h, N, 1)
        gate_t, mu_t, _ = net.speech(out_old["z"])
        p_gate_t = torch.sigmoid(gate_t)
        lp_int_t = F.log_softmax(out_old["intent_logits"], dim=-1)
        z_det = out_old["z"].detach()
        heard = sub_obs["h_mask"].any(dim=-1)

    reset_comm_gpu(net, generation * 1_000_003 + 104_729)
    net.train()
    stats: dict[str, float] = {"nil_samples": float(N)}

    # 1. Imitate speaker through bottleneck
    sp_params = list(net.say_gate.parameters()) + list(net.say_mu.parameters())
    opt_sp = torch.optim.Adam(sp_params, lr=cfg.lr)
    bs = min(cfg.batch, N)
    for _ in range(cfg.steps):
        bi = torch.randint(0, N, (bs,), generator=gen, device=dev)
        g, mu, _ = net.speech(z_det[bi])
        loss = F.mse_loss(mu, mu_t[bi]) + F.binary_cross_entropy_with_logits(g, p_gate_t[bi])
        opt_sp.zero_grad(set_to_none=True)
        loss.backward()
        opt_sp.step()
    with torch.no_grad():
        stats["nil_speaker_mse"] = float(F.mse_loss(net.speech(z_det)[1], mu_t).item())

    # 2. Imitate listener with rest of network frozen
    if cfg.listener and heard.any():
        h_idx = heard.nonzero(as_tuple=True)[0]
        M = int(h_idx.numel())
        obs_h = {k: v[h_idx] for k, v in sub_obs.items()}
        hh = sub_h[h_idx]
        lp_t_h = lp_int_t[h_idx]
        lp_params = list(net.listen.parameters()) + list(net.h_meta.parameters())
        lp_ids = {id(p) for p in lp_params}
        frozen = [p for p in net.parameters() if id(p) not in lp_ids]
        req = [p.requires_grad for p in frozen]
        for p in frozen:
            p.requires_grad_(False)
        opt_ls = torch.optim.Adam(lp_params, lr=cfg.lr)
        bs_h = min(cfg.batch, M)
        try:
            last_kl = 0.0
            for _ in range(cfg.steps):
                bi = torch.randint(0, M, (bs_h,), generator=gen, device=dev)
                o = net.forward_seq({k: v[bi] for k, v in obs_h.items()}, hh[bi], bs_h, 1)
                lp_s = F.log_softmax(o["intent_logits"], dim=-1)
                pt = lp_t_h[bi].exp()
                kl = (pt * (lp_t_h[bi] - lp_s)).sum(dim=-1).mean()
                opt_ls.zero_grad(set_to_none=True)
                kl.backward()
                opt_ls.step()
                last_kl = float(kl.item())
            stats["nil_listener_kl"] = last_kl
        finally:
            for p, r in zip(frozen, req):
                p.requires_grad_(r)

    return stats
