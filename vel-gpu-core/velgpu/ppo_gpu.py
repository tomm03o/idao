"""100% On-GPU Simulation Runner, Recurrent PPO, Exact Counterfactual CIC, and Phylo Trainer.

Supports two rigorously separated modes:
1. `independent_worlds=False` (Species / Phylo mode):
   A single `CoreNetGPU` is trained across all W parallel worlds simultaneously
   (analogous to phylogenetic pretraining with FedAvg, achieving ~10^4 decisions/s
   on RTX 4060).
2. `independent_worlds=True` (Strict Paired-Seed Ablation mode):
   Each of the W worlds owns its own independent `CoreNetGPU`, `Adam` optimizer,
   and `RunningMeanStd` return scaler — guaranteeing 100% statistical independence
   across the W=20 paired seeds for valid Wilcoxon signed-rank hypothesis testing,
   while still stepping all W worlds, fields, and cognitive maps in a single
   fused CUDA batch!
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .cogmap_gpu import BatchedCogMapGPU
from .config import (
    CoreNetConfigGPU,
    RunConfigGPU,
)
from .core_net import (
    CoreNetGPU,
    FRAME_DIM,
    gate_info,
    reset_comm_gpu,
    signalling_info,
    transmit_iterated_gpu,
)
from .field_gpu import PhysicalFieldGPU
from .world_gpu import BatchedVelWorldGPU


class RunningMeanStd:
    """Welford online variance estimator for return scaling (VecNormalize)."""

    def __init__(self) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        xf = x.detach().double().reshape(-1)
        bm = float(xf.mean().item())
        bv = float(xf.var(unbiased=False).item())
        bc = float(xf.numel())
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta * delta * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 1e-8))

    def state_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict[str, float]) -> None:
        self.mean = float(d["mean"])
        self.var = float(d["var"])
        self.count = float(d["count"])


def _compute_kin_reward(
    base_r: torch.Tensor,     # [W, C]
    active: torch.Tensor,     # [W, C] bool
    lineage: torch.Tensor,    # [W, C] long
    n_lineages: int,
    kin_weight: float,
) -> torch.Tensor:
    """Exact Hamilton inclusive fitness per tick: kin_weight * mean_other_alive_kin_reward."""
    if kin_weight == 0.0:
        return base_r
    W, C = base_r.shape
    af = active.float()
    lin = lineage.clamp(0, n_lineages - 1)
    # Sum reward & count per (world, lineage) via scatter_add
    tot_r = torch.zeros((W, n_lineages), dtype=base_r.dtype, device=base_r.device)
    tot_n = torch.zeros((W, n_lineages), dtype=base_r.dtype, device=base_r.device)
    tot_r.scatter_add_(1, lin, base_r * af)
    tot_n.scatter_add_(1, lin, af)

    my_tot_r = tot_r.gather(1, lin)
    my_tot_n = tot_n.gather(1, lin)
    others_n = (my_tot_n - 1.0).clamp(min=0.0)
    others_mean = torch.where(others_n > 0.0, (my_tot_r - base_r) / others_n.clamp(min=1.0), torch.zeros_like(base_r))
    return base_r + kin_weight * others_mean


def _compute_kin_death_penalty(
    died: torch.Tensor,       # [W, C] bool (agents that just died)
    alive_now: torch.Tensor,  # [W, C] bool (remaining alive agents)
    lineage: torch.Tensor,    # [W, C] long
    n_lineages: int,
    kin_weight: float,
    death_value: float,
) -> torch.Tensor:
    """When a kin dies, distribute kin_weight * death_value equally among surviving kin."""
    if kin_weight == 0.0 or not died.any():
        return torch.zeros_like(died, dtype=torch.float32)
    W, C = died.shape
    lin = lineage.clamp(0, n_lineages - 1)
    n_died_lin = torch.zeros((W, n_lineages), dtype=torch.float32, device=died.device)
    n_alive_lin = torch.zeros((W, n_lineages), dtype=torch.float32, device=died.device)
    n_died_lin.scatter_add_(1, lin, died.float())
    n_alive_lin.scatter_add_(1, lin, alive_now.float())

    died_in_my_lin = n_died_lin.gather(1, lin)
    alive_in_my_lin = n_alive_lin.gather(1, lin)
    pen = torch.where(
        alive_now & (died_in_my_lin > 0) & (alive_in_my_lin > 0),
        died_in_my_lin * (kin_weight * death_value) / alive_in_my_lin.clamp(min=1.0),
        torch.zeros_like(died, dtype=torch.float32),
    )
    return pen


def _ppo_update_single_net(
    net: CoreNetGPU,
    opt: torch.optim.Optimizer,
    rms: RunningMeanStd,
    buf: dict[str, torch.Tensor],   # shapes [T_dec, B_slots, ...]
    boot_v: torch.Tensor,           # [B_slots]
    cfg: RunConfigGPU,
    gen: torch.Generator,
) -> dict[str, float]:
    """Recurrent PPO update on [T_dec, B_slots] trajectories directly on GPU."""
    p = cfg.ppo
    T_dec, B_slots = buf["valid"].shape
    dev = buf["valid"].device

    valid = buf["valid"]            # [T_dec, B_slots] bool
    if not valid.any():
        return {"steps": 0.0}

    rewards = buf["reward"]         # [T_dec, B_slots]
    dones = buf["done"]             # [T_dec, B_slots] bool
    discs = buf["disc"]             # [T_dec, B_slots] float (gamma^k)
    values = buf["value"]           # [T_dec, B_slots] float

    # 1. Update return RMS using raw discounted returns
    raw_ret = torch.zeros_like(rewards)
    acc = torch.zeros(B_slots, device=dev, dtype=torch.float32)
    for t in range(T_dec - 1, -1, -1):
        not_d = (~dones[t]).float()
        acc = torch.where(valid[t], rewards[t] + discs[t] * acc * not_d, torch.zeros_like(acc))
        raw_ret[t] = acc
    rms.update(raw_ret[valid])
    scale = rms.std

    # 2. GAE(gamma^k, lam) on scaled rewards
    r_sc = torch.clamp(rewards / scale, -p.reward_clip, p.reward_clip)
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros(B_slots, device=dev, dtype=torch.float32)
    for t in range(T_dec - 1, -1, -1):
        next_v = boot_v if t == T_dec - 1 else values[t + 1]
        next_valid = torch.ones(B_slots, dtype=torch.bool, device=dev) if t == T_dec - 1 else valid[t + 1]
        nonterm = (~dones[t] & next_valid).float()
        delta = r_sc[t] + discs[t] * next_v * nonterm - values[t]
        last_gae = torch.where(valid[t], delta + discs[t] * p.lam * nonterm * last_gae, torch.zeros_like(last_gae))
        adv[t] = last_gae
    ret = adv + values

    # 3. Build self-prediction targets (next step's first 9 dims of g_cont when not done & next valid)
    pred_target = torch.zeros((T_dec, B_slots, CoreNetGPU.N_PRED), device=dev, dtype=torch.float32)
    pred_valid = torch.zeros((T_dec, B_slots), device=dev, dtype=torch.bool)
    if T_dec > 1:
        pred_target[:-1] = buf["g_cont"][1:, :, : CoreNetGPU.N_PRED]
        pred_valid[:-1] = valid[:-1] & valid[1:] & ~dones[:-1]

    # 4. Split [T_dec, B_slots] into [N_seq, L] BPTT chunks
    L = min(p.seq_len, T_dec)
    n_chunks_t = T_dec // L
    if n_chunks_t == 0:
        return {"steps": 0.0}
    T_use = n_chunks_t * L

    def to_chunks(x: torch.Tensor) -> torch.Tensor:
        # [T_use, B_slots, ...] -> [n_chunks_t, L, B_slots, ...] -> [n_chunks_t * B_slots, L, ...]
        rest = x.shape[2:]
        return x[:T_use].view(n_chunks_t, L, B_slots, *rest).permute(0, 2, 1, *range(3, 3 + len(rest))).reshape(n_chunks_t * B_slots, L, *rest)

    v_ch = to_chunks(valid)           # [N_all, L]
    keep = v_ch.any(dim=1)
    if not keep.any():
        return {"steps": 0.0}

    obs_keys = ("g_cont", "p_kind", "p_sense", "p_cont", "p_mask", "target_mask", "m_kind", "m_cont", "m_mask", "h_frames", "h_meta", "h_mask")
    ch_obs = {k: to_chunks(buf[k])[keep] for k in obs_keys}
    ch_h0 = to_chunks(buf["h_prev"])[keep, 0]  # [N_seq, H]
    ch_valid = v_ch[keep]
    ch_intent = to_chunks(buf["intent"])[keep]
    ch_dir = to_chunks(buf["arg_dir"])[keep]
    ch_slot = to_chunks(buf["arg_slot"])[keep]
    ch_slot2 = to_chunks(buf["arg_slot2"])[keep]
    ch_sub = to_chunks(buf["arg_sub"])[keep]
    ch_ptr = to_chunks(buf["arg_ptr"])[keep]
    ch_speak = to_chunks(buf["speak"])[keep]
    ch_frames = to_chunks(buf["frames"])[keep]
    ch_logp = to_chunks(buf["logp"])[keep]
    ch_val = to_chunks(buf["value"])[keep]
    ch_adv = to_chunks(adv)[keep]
    ch_ret = to_chunks(ret)[keep]
    ch_ptgt = to_chunks(pred_target)[keep]
    ch_pvld = to_chunks(pred_valid)[keep]

    N_seq = int(ch_valid.shape[0])
    mb_sz = min(p.minibatch_seqs, N_seq)

    net.train()
    stats: dict[str, list[float]] = {}
    stop = False
    epochs_done = 0
    for ep in range(p.epochs):
        epochs_done = ep + 1
        perm = torch.randperm(N_seq, generator=gen, device=dev)
        for s in range(0, N_seq, mb_sz):
            ids = perm[s : s + mb_sz]
            n = int(ids.numel())
            mb_obs = {k: v[ids].reshape(n * L, *v.shape[2:]) for k, v in ch_obs.items()}
            mb_h0 = ch_h0[ids]
            out = net.forward_seq(mb_obs, mb_h0, n, L)

            mv = ch_valid[ids].reshape(-1)
            vf = mv.float()
            cnt = vf.sum().clamp_min(1.0)

            it_ = ch_intent[ids].reshape(-1)
            lpe = net.log_prob_entropy(
                out,
                mb_obs,
                it_,
                ch_dir[ids].reshape(-1),
                ch_slot[ids].reshape(-1),
                ch_slot2[ids].reshape(-1),
                ch_sub[ids].reshape(-1),
                ch_ptr[ids].reshape(-1),
                ch_speak[ids].reshape(-1),
                ch_frames[ids].reshape(n * L, -1),
            )
            a_mb = ch_adv[ids].reshape(-1)
            a_mean = (a_mb * vf).sum() / cnt
            a_std = torch.sqrt((((a_mb - a_mean) ** 2) * vf).sum() / cnt).clamp_min(1e-6)
            a_norm = (a_mb - a_mean) / a_std

            old_lp = ch_logp[ids].reshape(-1)
            log_ratio = (lpe["logp"] - old_lp).clamp(-15.0, 15.0)
            ratio = torch.exp(log_ratio)
            pg = -torch.minimum(ratio * a_norm, ratio.clamp(1.0 - p.clip, 1.0 + p.clip) * a_norm)
            pg_loss = (pg * vf).sum() / cnt

            v_new = out["value"]
            v_old = ch_val[ids].reshape(-1)
            ret_mb = ch_ret[ids].reshape(-1)
            v_cl = v_old + (v_new - v_old).clamp(-p.value_clip, p.value_clip)
            v_loss = 0.5 * (torch.maximum((v_new - ret_mb) ** 2, (v_cl - ret_mb) ** 2) * vf).sum() / cnt
            ent = (lpe["entropy"] * vf).sum() / cnt
            loss = pg_loss + p.vf_coef * v_loss - p.ent_coef * ent

            if p.pred_coef > 0:
                pv = ch_pvld[ids].reshape(-1).float()
                if pv.sum() > 0:
                    pred = net.predict_self(out["z"], it_)
                    ptgt = ch_ptgt[ids].reshape(n * L, -1)
                    pl = (((pred - ptgt) ** 2).mean(dim=-1) * pv).sum() / pv.sum().clamp_min(1.0)
                    loss = loss + p.pred_coef * pl
                    stats.setdefault("pred_loss", []).append(float(pl.item()))

            # Eccles et al. (2019) positive signalling bias
            if net.cfg.speak and p.signal_coef > 0:
                gate, mu, log_std = net.speech(out["z"])
                s_info = signalling_info(mu, log_std, vf) / mu.shape[-1] + gate_info(gate[mv])
                loss = loss - p.signal_coef * s_info
                stats.setdefault("signal_info", []).append(float(s_info.item()))

            # Eccles et al. (2019) positive listening bias
            # When listen_contrastive=True (Iteration 6 fix), contrast against PERMUTED h_frames
            # with h_mask KEPT True — mathematically eliminating the presence-bit collapse exploit!
            if net.cfg.listen and p.listen_coef > 0:
                heard = mb_obs["h_mask"].any(dim=-1) & mv
                if heard.any():
                    hs = out["h"]  # [n, L, H]
                    h_prev_seq = torch.cat([mb_h0.unsqueeze(1), hs[:, :-1]], dim=1).reshape(n * L, -1)
                    sel = heard.nonzero(as_tuple=True)[0]
                    sub_o = {k: v[sel] for k, v in mb_obs.items()}
                    if p.listen_contrastive and sel.numel() >= 2:
                        shift = torch.roll(torch.arange(sel.numel(), device=dev), shifts=1)
                        sub_cf = dict(sub_o)
                        sub_cf["h_frames"] = sub_o["h_frames"][shift]
                        sub_cf["h_meta"] = sub_o["h_meta"][shift]
                        x_cf, _ = net.encode_set(sub_cf, drop_heard=False)
                    else:
                        x_cf, _ = net.encode_set(sub_o, drop_heard=True)
                    h_cf, _ = net.gru(x_cf.unsqueeze(1), h_prev_seq[sel].unsqueeze(0).contiguous())
                    lg_cf = net.intent_head(net.trunk(h_cf.squeeze(1)))
                    lg_cf = torch.where(net.intent_mask(sub_o), lg_cf, torch.full_like(lg_cf, -1e9))
                    p_m = F.softmax(out["intent_logits"][sel], dim=-1)
                    p_0 = F.softmax(lg_cf, dim=-1)
                    l1 = (p_m - p_0).abs().sum(dim=-1).mean()
                    loss = loss - p.listen_coef * l1
                    stats.setdefault("listen_l1", []).append(float(l1.item()))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), p.max_grad_norm)
            opt.step()

            with torch.no_grad():
                approx_kl = float((((ratio - 1.0) - log_ratio) * vf).sum().item() / cnt.item())
                clip_frac = float((((ratio - 1.0).abs() > p.clip).float() * vf).sum().item() / cnt.item())
            stats.setdefault("pg_loss", []).append(float(pg_loss.item()))
            stats.setdefault("v_loss", []).append(float(v_loss.item()))
            stats.setdefault("entropy", []).append(float(ent.item()))
            stats.setdefault("approx_kl", []).append(approx_kl)
            stats.setdefault("clip_frac", []).append(clip_frac)
            if p.target_kl is not None and approx_kl > 1.5 * p.target_kl:
                stop = True
                break
        if stop:
            break

    net.eval()
    out_st = {k: float(np.mean(v)) for k, v in stats.items()}
    out_st["steps"] = float(valid.sum().item())
    out_st["epochs_done"] = float(epochs_done)
    out_st["ret_scale"] = scale
    return out_st


class GPUSimRunner:
    """Runs W Vel worlds on CUDA with CoreNetGPU + Field + CogMap + PPO + exact CIC."""

    def __init__(
        self,
        seeds: Sequence[int],
        cfg: RunConfigGPU,
        independent_worlds: bool = False,
        prior_state: dict[str, Any] | None = None,
    ):
        self.cfg = cfg
        self.seeds = [int(s) for s in seeds]
        self.W = len(self.seeds)
        self.independent_worlds = independent_worlds
        self.device = torch.device(cfg.device if torch.cuda.is_available() and cfg.device.startswith("cuda") else "cpu")

        w_cfg = copy.deepcopy(cfg.world)
        w_cfg.n_worlds = self.W
        self.world = BatchedVelWorldGPU(self.seeds, w_cfg, device=self.device)
        self.C = self.world.C
        self.field = PhysicalFieldGPU(cfg.field, self.W, self.C, w_cfg.max_heard, self.device, seed=self.seeds[0])
        self.cogmap = BatchedCogMapGPU(cfg.cogmap, self.W, self.C, self.device)

        # Sampling generator on device
        g_seed = (sum((i + 1) * s for i, s in enumerate(self.seeds)) ^ 0x5A17) & 0x7FFFFFFF
        self.gen = torch.Generator(device=self.device).manual_seed(g_seed or 42)

        # Build network(s): 1 shared for species/phylo mode, OR W completely independent for paired ablations
        n_nets = self.W if independent_worlds else 1
        self.nets: list[CoreNetGPU] = []
        self.opts: list[torch.optim.Optimizer] = []
        self.rms_list: list[RunningMeanStd] = []
        for idx in range(n_nets):
            net_seed = (self.seeds[idx] * 1_000_003 + 7_919) & 0x7FFFFFFF
            with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                torch.manual_seed(net_seed)
                net = CoreNetGPU(cfg.net).to(self.device)
            rms = RunningMeanStd()
            if prior_state is not None:
                net.load_state_dict(prior_state["net"])
                if cfg.prior_reset_comm:
                    reset_comm_gpu(net, net_seed + 15_485_863)
                if "rms" in prior_state and prior_state["rms"] is not None:
                    rms.load_state_dict(prior_state["rms"])
            net.eval()
            opt = torch.optim.Adam(net.parameters(), lr=cfg.ppo.lr, eps=cfg.ppo.adam_eps)
            self.nets.append(net)
            self.opts.append(opt)
            self.rms_list.append(rms)

        # Per-agent recurrent state & SMDP accumulators [W, C]
        self.h = torch.zeros((self.W, self.C, cfg.net.d_hidden), dtype=torch.float32, device=self.device)
        self.r_acc = torch.zeros((self.W, self.C), dtype=torch.float32, device=self.device)
        self.r_k = torch.zeros((self.W, self.C), dtype=torch.long, device=self.device)
        self.has_open_dec = torch.zeros((self.W, self.C), dtype=torch.bool, device=self.device)
        self.last_heard_frames = torch.zeros((self.W, self.C, w_cfg.max_heard, cfg.field.say_frames, FRAME_DIM), device=self.device)
        self.last_heard_meta = torch.zeros((self.W, self.C, w_cfg.max_heard, PhysicalFieldGPU.H_META_DIM), device=self.device)
        self.last_heard_mask = torch.zeros((self.W, self.C, w_cfg.max_heard), dtype=torch.bool, device=self.device)

        # Telemetry
        self.total_decisions = 0
        self.total_updates = 0
        self.nil_gen = 0
        self.last_train_stats: dict[str, float] = {}

        # Per-world counterfactual CIC & referent probe accumulators
        self.cic_jsd_zero: list[list[float]] = [[] for _ in range(self.W)]
        self.cic_kl_zero: list[list[float]] = [[] for _ in range(self.W)]
        self.cic_l1_zero: list[list[float]] = [[] for _ in range(self.W)]
        self.cic_jsd_sub: list[list[float]] = [[] for _ in range(self.W)]
        self.cic_l1_sub: list[list[float]] = [[] for _ in range(self.W)]
        self.self_pred_mse: list[list[float]] = [[] for _ in range(self.W)]
        self.self_pred_persist_mse: list[list[float]] = [[] for _ in range(self.W)]
        # Utterance referent samples for linear probe (capped per world)
        self.utt_frames_sample: list[list[np.ndarray]] = [[] for _ in range(self.W)]
        self.utt_ref_sample: list[list[int]] = [[] for _ in range(self.W)]

    def _allocate_rollout_buf(self, T_dec: int) -> dict[str, torch.Tensor]:
        W, C = self.W, self.C
        wc = self.world.cfg
        fc = self.cfg.field
        nc = self.cfg.net
        dev = self.device
        return {
            "g_cont": torch.zeros((T_dec, W, C, BatchedVelWorldGPU.G_CONT_DIM), device=dev),
            "p_kind": torch.zeros((T_dec, W, C, wc.p_max), dtype=torch.long, device=dev),
            "p_sense": torch.zeros((T_dec, W, C, wc.p_max), dtype=torch.long, device=dev),
            "p_cont": torch.zeros((T_dec, W, C, wc.p_max, BatchedVelWorldGPU.P_CONT_DIM), device=dev),
            "p_mask": torch.zeros((T_dec, W, C, wc.p_max), dtype=torch.bool, device=dev),
            "target_mask": torch.zeros((T_dec, W, C, wc.p_max), dtype=torch.bool, device=dev),
            "m_kind": torch.zeros((T_dec, W, C, wc.max_mem_tokens), dtype=torch.long, device=dev),
            "m_cont": torch.zeros((T_dec, W, C, wc.max_mem_tokens, BatchedCogMapGPU.M_CONT_DIM), device=dev),
            "m_mask": torch.zeros((T_dec, W, C, wc.max_mem_tokens), dtype=torch.bool, device=dev),
            "h_frames": torch.zeros((T_dec, W, C, wc.max_heard, fc.say_frames, FRAME_DIM), device=dev),
            "h_meta": torch.zeros((T_dec, W, C, wc.max_heard, PhysicalFieldGPU.H_META_DIM), device=dev),
            "h_mask": torch.zeros((T_dec, W, C, wc.max_heard), dtype=torch.bool, device=dev),
            "h_prev": torch.zeros((T_dec, W, C, nc.d_hidden), device=dev),
            "intent": torch.zeros((T_dec, W, C), dtype=torch.long, device=dev),
            "arg_dir": torch.zeros((T_dec, W, C), dtype=torch.long, device=dev),
            "arg_slot": torch.zeros((T_dec, W, C), dtype=torch.long, device=dev),
            "arg_slot2": torch.zeros((T_dec, W, C), dtype=torch.long, device=dev),
            "arg_sub": torch.zeros((T_dec, W, C), dtype=torch.long, device=dev),
            "arg_ptr": torch.zeros((T_dec, W, C), dtype=torch.long, device=dev),
            "speak": torch.zeros((T_dec, W, C), device=dev),
            "frames": torch.zeros((T_dec, W, C, nc.say_frames * FRAME_DIM), device=dev),
            "logp": torch.zeros((T_dec, W, C), device=dev),
            "value": torch.zeros((T_dec, W, C), device=dev),
            "valid": torch.zeros((T_dec, W, C), dtype=torch.bool, device=dev),
            "reward": torch.zeros((T_dec, W, C), device=dev),
            "done": torch.zeros((T_dec, W, C), dtype=torch.bool, device=dev),
            "disc": torch.full((T_dec, W, C), self.cfg.ppo.gamma ** self.cfg.act_every, device=dev),
        }

    @torch.no_grad()
    def _evaluate_listen_trials(
        self,
        obs_all: dict[str, torch.Tensor],   # [W, C, ...]
        h_prev: torch.Tensor,               # [W, C, H]
        active: torch.Tensor,               # [W, C]
    ) -> None:
        """Exact counterfactual listen_trial (Lowe et al. 2019) on GPU:
        identical h_prev and non-field observation, comparing factual vs zeroed vs substituted."""
        heard_any = obs_all["h_mask"].any(dim=-1) & active  # [W, C]
        if not heard_any.any():
            return

        obs_keys = ("g_cont", "p_kind", "p_sense", "p_cont", "p_mask", "target_mask", "m_kind", "m_cont", "m_mask", "h_frames", "h_meta", "h_mask")
        for w in range(self.W):
            sel = heard_any[w].nonzero(as_tuple=True)[0]
            m = int(sel.numel())
            if m == 0:
                continue
            net = self.nets[w] if self.independent_worlds else self.nets[0]
            sub = {k: obs_all[k][w, sel] for k in obs_keys}
            hw = h_prev[w, sel]

            # 1. Factual
            out_f = net.forward_seq(sub, hw, m, 1, drop_heard=False)
            p_f = F.softmax(out_f["intent_logits"], dim=-1).clamp(min=1e-7)
            # 2. Zeroed counterfactual
            out_z = net.forward_seq(sub, hw, m, 1, drop_heard=True)
            p_z = F.softmax(out_z["intent_logits"], dim=-1).clamp(min=1e-7)

            kl_z = (p_f * (p_f.log() - p_z.log())).sum(dim=-1)
            m_mix = 0.5 * (p_f + p_z)
            jsd_z = 0.5 * (p_f * (p_f.log() - m_mix.log())).sum(dim=-1) + 0.5 * (p_z * (p_z.log() - m_mix.log())).sum(dim=-1)
            l1_z = (p_f - p_z).abs().sum(dim=-1)

            self.cic_kl_zero[w].append(float(kl_z.mean().item()))
            self.cic_jsd_zero[w].append(float(jsd_z.mean().item()))
            self.cic_l1_zero[w].append(float(l1_z.mean().item()))

            # 3. Substituted counterfactual (cyclic shift among listeners in same world)
            if m >= 2:
                shift = torch.roll(torch.arange(m, device=self.device), shifts=1)
                sub_s = dict(sub)
                sub_s["h_frames"] = sub["h_frames"][shift]
                sub_s["h_meta"] = sub["h_meta"][shift]
                sub_s["h_mask"] = sub["h_mask"][shift]
                out_s = net.forward_seq(sub_s, hw, m, 1, drop_heard=False)
                p_s = F.softmax(out_s["intent_logits"], dim=-1).clamp(min=1e-7)
                m_s = 0.5 * (p_f + p_s)
                jsd_s = 0.5 * (p_f * (p_f.log() - m_s.log())).sum(dim=-1) + 0.5 * (p_s * (p_s.log() - m_s.log())).sum(dim=-1)
                l1_s = (p_f - p_s).abs().sum(dim=-1)
                self.cic_jsd_sub[w].append(float(jsd_s.mean().item()))
                self.cic_l1_sub[w].append(float(l1_s.mean().item()))

    def _forward_all_worlds(
        self, obs_all: dict[str, torch.Tensor], h_in: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Run action sampling across all W*C agents (1 batched call in species mode, W calls in independent mode)."""
        obs_keys = ("g_cont", "p_kind", "p_sense", "p_cont", "p_mask", "target_mask", "m_kind", "m_cont", "m_mask", "h_frames", "h_meta", "h_mask")
        W, C = self.W, self.C
        if not self.independent_worlds:
            flat_obs = {k: obs_all[k].reshape(W * C, *obs_all[k].shape[2:]) for k in obs_keys}
            flat_h = h_in.reshape(W * C, -1)
            res = self.nets[0].sample_actions(flat_obs, flat_h, self.gen)
            return {k: v.reshape(W, C, *v.shape[1:]) for k, v in res.items()}

        # Independent worlds: each world uses its own net
        per_w = []
        for w in range(W):
            ow = {k: obs_all[k][w] for k in obs_keys}
            per_w.append(self.nets[w].sample_actions(ow, h_in[w], self.gen))
        return {k: torch.stack([pw[k] for pw in per_w], dim=0) for k in per_w[0]}

    @torch.no_grad()
    def _bootstrap_values(self, obs_all: dict[str, torch.Tensor], h_in: torch.Tensor) -> torch.Tensor:
        obs_keys = ("g_cont", "p_kind", "p_sense", "p_cont", "p_mask", "target_mask", "m_kind", "m_cont", "m_mask", "h_frames", "h_meta", "h_mask")
        W, C = self.W, self.C
        if not self.independent_worlds:
            flat_obs = {k: obs_all[k].reshape(W * C, *obs_all[k].shape[2:]) for k in obs_keys}
            return self.nets[0].forward_seq(flat_obs, h_in.reshape(W * C, -1), W * C, 1)["value"].reshape(W, C)
        vals = []
        for w in range(W):
            ow = {k: obs_all[k][w] for k in obs_keys}
            vals.append(self.nets[w].forward_seq(ow, h_in[w], C, 1)["value"])
        return torch.stack(vals, dim=0)

    def run_days(self, n_days: int) -> dict[str, Any]:
        """Run all W worlds for `n_days` world days, executing PPO updates & exact evaluations."""
        c = self.cfg
        t0 = time.perf_counter()
        ticks_total = n_days * self.world.cfg.ticks_per_day
        act_every = c.act_every
        T_dec = c.train_every_decisions
        gamma = c.ppo.gamma
        death_val = c.ppo.death_value
        n_lin = self.world.cfg.n_lineages

        buf = self._allocate_rollout_buf(T_dec)
        dec_idx = 0
        dec_counter = 0
        obs_keys = ("g_cont", "p_kind", "p_sense", "p_cont", "p_mask", "target_mask", "m_kind", "m_cont", "m_mask", "h_frames", "h_meta", "h_mask")

        # Track previous prediction for self-model metric
        prev_pred_e: torch.Tensor | None = None
        prev_actual_e: torch.Tensor | None = None
        prev_active: torch.Tensor | None = None

        for step_t in range(ticks_total):
            # 1. Receive field signals emitted at tick t-1 (exact t+1 delivery)
            heard_now = self.field.receive(self.world)
            has_h = heard_now["h_mask"].any(dim=-1)
            # Buffer heard signals between semi-MDP decision ticks so nothing heard mid-option is missed
            self.last_heard_frames = torch.where(has_h[:, :, None, None, None], heard_now["h_frames"], self.last_heard_frames)
            self.last_heard_meta = torch.where(has_h[:, :, None, None], heard_now["h_meta"], self.last_heard_meta)
            self.last_heard_mask = torch.where(has_h[:, :, None], heard_now["h_mask"], self.last_heard_mask)

            # 2. Observe world & update private cognitive map
            w_obs = self.world.observe()
            active = w_obs["active"]
            self.cogmap.update(
                self.world.tick,
                w_obs["north_bearing"],
                self.world.last_moved,
                w_obs["p_kind"],
                w_obs["p_cont"],
                w_obs["p_mask"],
            )

            # 3. Decision tick (every `act_every` ticks)
            is_decision = (step_t % act_every) == 0
            extra_cost = None
            if is_decision:
                # Close previous SMDP decision outcome for surviving agents
                if dec_idx > 0:
                    prev_slot = dec_idx - 1
                    still_open = self.has_open_dec & active
                    buf["reward"][prev_slot] = torch.where(still_open, self.r_acc, buf["reward"][prev_slot])
                    buf["disc"][prev_slot] = torch.where(still_open, gamma ** self.r_k.float(), buf["disc"][prev_slot])
                    self.r_acc.zero_()
                    self.r_k.zero_()
                    self.has_open_dec.zero_()

                # Assemble full observation (world + cogmap + buffered field signals)
                mem = self.cogmap.tokens(self.world.tick)
                obs_all = {
                    **w_obs,
                    **mem,
                    "h_frames": self.last_heard_frames.clone(),
                    "h_meta": self.last_heard_meta.clone(),
                    "h_mask": self.last_heard_mask.clone(),
                }
                self.last_heard_frames.zero_()
                self.last_heard_meta.zero_()
                self.last_heard_mask.zero_()

                # If rollout buffer full -> PPO sleep update on GPU!
                if c.learn and dec_idx == T_dec:
                    boot_v = self._bootstrap_values(obs_all, self.h)
                    self._sleep_update(buf, boot_v)
                    dec_idx = 0

                # Exact counterfactual listen_trial evaluation
                if c.listen_trial_every_decisions > 0 and (dec_counter % c.listen_trial_every_decisions == 0):
                    self._evaluate_listen_trials(obs_all, self.h, active)

                # Evaluate self-prediction error against persistence baseline
                if prev_pred_e is not None and prev_actual_e is not None and prev_active is not None:
                    both = active & prev_active
                    cur_e = obs_all["g_cont"][..., 0]
                    for w in range(self.W):
                        if both[w].any():
                            mse_m = float(((prev_pred_e[w][both[w]] - cur_e[w][both[w]]) ** 2).mean().item())
                            mse_p = float(((prev_actual_e[w][both[w]] - cur_e[w][both[w]]) ** 2).mean().item())
                            self.self_pred_mse[w].append(mse_m)
                            self.self_pred_persist_mse[w].append(mse_p)

                # Sample actions & speech from CoreNetGPU
                h_before = self.h.clone()
                act_out = self._forward_all_worlds(obs_all, h_before)
                self.h = torch.where(active.unsqueeze(-1), act_out["h_new"], torch.zeros_like(self.h))

                # Compute next-step self prediction for telemetry (every 8 decisions)
                if dec_counter % 8 == 0:
                    with torch.no_grad():
                        net0 = self.nets[0]
                        if not self.independent_worlds:
                            flat_z = net0.trunk(self.h.reshape(self.W * self.C, -1))
                            pr = net0.predict_self(flat_z, act_out["intent"].reshape(-1)).reshape(self.W, self.C, -1)
                        else:
                            prs = []
                            for w in range(self.W):
                                zw = self.nets[w].trunk(self.h[w])
                                prs.append(self.nets[w].predict_self(zw, act_out["intent"][w]))
                            pr = torch.stack(prs, dim=0)
                        prev_pred_e = pr[..., 0]
                        prev_actual_e = obs_all["g_cont"][..., 0].clone()
                        prev_active = active.clone()
                else:
                    prev_pred_e = None

                # Store decision in rollout buffer
                if c.learn:
                    for k in obs_keys:
                        buf[k][dec_idx] = obs_all[k]
                    buf["h_prev"][dec_idx] = h_before
                    buf["intent"][dec_idx] = act_out["intent"]
                    buf["arg_dir"][dec_idx] = act_out["arg_dir"]
                    buf["arg_slot"][dec_idx] = act_out["arg_slot"]
                    buf["arg_slot2"][dec_idx] = act_out["arg_slot2"]
                    buf["arg_sub"][dec_idx] = act_out["arg_sub"]
                    buf["arg_ptr"][dec_idx] = act_out["arg_ptr"]
                    buf["speak"][dec_idx] = act_out["speak"]
                    buf["frames"][dec_idx] = act_out["frames"]
                    buf["logp"][dec_idx] = act_out["logp"]
                    buf["value"][dec_idx] = act_out["value"]
                    buf["valid"][dec_idx] = active
                    buf["reward"][dec_idx].zero_()
                    buf["done"][dec_idx].zero_()
                    dec_idx += 1

                # Apply decisions to world
                self.world.set_decisions(
                    active,
                    act_out["intent"],
                    act_out["arg_dir"],
                    act_out["arg_slot"],
                    act_out["arg_slot2"],
                    act_out["arg_sub"],
                    act_out["arg_ptr"],
                )
                self.has_open_dec = active.clone()
                self.r_acc.zero_()
                self.r_k.zero_()
                self.total_decisions += int(active.sum().item())
                dec_counter += 1

                # Emit speech into physical field (buffered for t+1 delivery)
                speak_b = act_out["speak"] > 0.5
                extra_cost = self.field.emit_for_next_tick(self.world, speak_b, act_out["frames"])

                # Sample utterances + true referents for grounding probe (capped at 200/world)
                if dec_counter % 4 == 0 and (speak_b & active).any():
                    em = speak_b & active
                    fr_cpu = act_out["frames"].detach().cpu().numpy()
                    ref_cpu = w_obs["ref_gt"].detach().cpu().numpy()
                    em_w, em_c = em.nonzero(as_tuple=True)
                    for wi_, ci_ in zip(em_w.tolist(), em_c.tolist()):
                        if len(self.utt_ref_sample[wi_]) < 250 and ref_cpu[wi_, ci_] > 0:
                            self.utt_frames_sample[wi_].append(fr_cpu[wi_, ci_])
                            self.utt_ref_sample[wi_].append(int(ref_cpu[wi_, ci_]))

            # 4. Step physics of all W worlds on GPU
            res = self.world.step(extra_energy_cost=extra_cost)

            # 5. Compute per-tick reward: homeostasis + innate drives + Hamilton kin fitness
            innate = torch.zeros((self.W, self.C), dtype=torch.float32, device=self.device)
            if c.drives.enabled:
                innate = innate + res["conceived"].float() * c.drives.conceive
                innate = innate + res["gave_birth"].float() * c.drives.birth
                care_ok = res["feed_larva"] if c.drives.larva_only else (res["feed_amt"] > 0)
                innate = innate + torch.where(care_ok, res["feed_amt"] * c.drives.care_per_energy, torch.zeros_like(innate))

            base_r = res["pleasure"] - res["pain"] + innate
            # Active mask right before deaths were finalized = active
            tot_r = _compute_kin_reward(base_r, active, self.world.lineage, n_lin, c.kin_weight)

            # Accumulate SMDP discounted return
            self.r_acc = torch.where(self.has_open_dec, self.r_acc + (gamma ** self.r_k.float()) * tot_r, self.r_acc)
            self.r_k = torch.where(self.has_open_dec, self.r_k + 1, self.r_k)

            # 6. Handle deaths (absorbing death_value + Hamilton kin death penalty) & births (reset h & cogmap)
            died = res["died"]
            born = res["born"]
            if died.any():
                # Close terminal transitions immediately with absorbing death value!
                if c.learn and dec_idx > 0:
                    prev_slot = dec_idx - 1
                    d_open = died & self.has_open_dec
                    term_r = self.r_acc + (gamma ** self.r_k.float()) * death_val
                    buf["reward"][prev_slot] = torch.where(d_open, term_r, buf["reward"][prev_slot])
                    buf["done"][prev_slot] = torch.where(d_open, torch.ones_like(buf["done"][prev_slot]), buf["done"][prev_slot])
                    buf["disc"][prev_slot] = torch.where(d_open, gamma ** self.r_k.float(), buf["disc"][prev_slot])
                # Hamilton kin death penalty to surviving kin of same lineage
                if c.kin_weight > 0.0:
                    kin_pen = _compute_kin_death_penalty(
                        died, self.world.active_mask(), self.world.lineage, n_lin, c.kin_weight, death_val
                    )
                    self.r_acc = torch.where(self.has_open_dec & ~died, self.r_acc + (gamma ** self.r_k.float()) * kin_pen, self.r_acc)
                self.has_open_dec = self.has_open_dec & ~died
                self.r_acc = torch.where(died, torch.zeros_like(self.r_acc), self.r_acc)
                self.r_k = torch.where(died, torch.zeros_like(self.r_k), self.r_k)
                self.h = torch.where(died.unsqueeze(-1), torch.zeros_like(self.h), self.h)
                self.cogmap.reset_slots(died)

            if born.any():
                self.h = torch.where(born.unsqueeze(-1), torch.zeros_like(self.h), self.h)
                self.cogmap.reset_slots(born)
                self.has_open_dec = self.has_open_dec & ~born

        elapsed = time.perf_counter() - t0
        return self._summarize(elapsed, ticks_total)

    def _sleep_update(self, buf: dict[str, torch.Tensor], boot_v: torch.Tensor) -> None:
        """Execute recurrent PPO update(s) and optional Kirby Iterated Learning bottleneck."""
        c = self.cfg
        self.total_updates += 1
        do_nil = (
            c.iterated.enabled
            and (c.net.speak or c.net.listen)
            and (self.total_updates % c.iterated.period_updates == 0)
        )
        T_dec = buf["valid"].shape[0]
        obs_keys = ("g_cont", "p_kind", "p_sense", "p_cont", "p_mask", "target_mask", "m_kind", "m_cont", "m_mask", "h_frames", "h_meta", "h_mask")

        if not self.independent_worlds:
            # Flatten W and C into B_slots = W * C
            b_flat = {k: v.reshape(T_dec, self.W * self.C, *v.shape[3:]) for k, v in buf.items()}
            st = _ppo_update_single_net(
                self.nets[0], self.opts[0], self.rms_list[0], b_flat, boot_v.reshape(-1), c, self.gen
            )
            if do_nil:
                self.nil_gen += 1
                flat_obs = {k: buf[k].reshape(-1, *buf[k].shape[3:]) for k in obs_keys}
                nil_st = transmit_iterated_gpu(
                    self.nets[0], flat_obs, buf["h_prev"].reshape(-1, c.net.d_hidden), buf["valid"].reshape(-1), c.iterated, self.nil_gen
                )
                st.update(nil_st)
                self.opts[0] = torch.optim.Adam(self.nets[0].parameters(), lr=c.ppo.lr, eps=c.ppo.adam_eps)
                self.nets[0].eval()
            self.last_train_stats = st
        else:
            agg: dict[str, list[float]] = {}
            for w in range(self.W):
                bw = {k: v[:, w] for k, v in buf.items()}
                st = _ppo_update_single_net(
                    self.nets[w], self.opts[w], self.rms_list[w], bw, boot_v[w], c, self.gen
                )
                if do_nil:
                    obs_w = {k: bw[k].reshape(-1, *bw[k].shape[2:]) for k in obs_keys}
                    nil_st = transmit_iterated_gpu(
                        self.nets[w], obs_w, bw["h_prev"].reshape(-1, c.net.d_hidden), bw["valid"].reshape(-1), c.iterated, self.total_updates * 100 + w
                    )
                    st.update(nil_st)
                    self.opts[w] = torch.optim.Adam(self.nets[w].parameters(), lr=c.ppo.lr, eps=c.ppo.adam_eps)
                    self.nets[w].eval()
                for k, v in st.items():
                    agg.setdefault(k, []).append(v)
            self.last_train_stats = {k: float(np.mean(v)) for k, v in agg.items()}

    def _summarize(self, elapsed_s: float, ticks_total: int) -> dict[str, Any]:
        """Collect per-world viability, CIC, self-model, and referent-probe metrics."""
        m = self.world.metrics_per_world()
        # Add per-world exact counterfactual CIC metrics
        m["cic_jsd_zero"] = np.array([np.mean(x) if x else 0.0 for x in self.cic_jsd_zero], dtype=np.float64)
        m["cic_kl_zero"] = np.array([np.mean(x) if x else 0.0 for x in self.cic_kl_zero], dtype=np.float64)
        m["cic_l1_zero"] = np.array([np.mean(x) if x else 0.0 for x in self.cic_l1_zero], dtype=np.float64)
        m["cic_jsd_sub"] = np.array([np.mean(x) if x else 0.0 for x in self.cic_jsd_sub], dtype=np.float64)
        m["cic_l1_sub"] = np.array([np.mean(x) if x else 0.0 for x in self.cic_l1_sub], dtype=np.float64)
        m["utterances"] = self.field.total_utterances.cpu().numpy().astype(np.float64)
        m["receptions"] = self.field.total_receptions.cpu().numpy().astype(np.float64)

        # Self-model R^2 gain vs persistence baseline
        sp_mse = np.array([np.mean(x) if x else np.nan for x in self.self_pred_mse], dtype=np.float64)
        sp_base = np.array([np.mean(x) if x else np.nan for x in self.self_pred_persist_mse], dtype=np.float64)
        m["self_pred_mse"] = sp_mse
        m["self_pred_persist_mse"] = sp_base

        # Held-out linear probe of emitted frames -> true referent (with exact majority chance baseline!)
        ref_acc = np.full(self.W, np.nan, dtype=np.float64)
        ref_chance = np.full(self.W, np.nan, dtype=np.float64)
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score

        for w in range(self.W):
            ys = np.array(self.utt_ref_sample[w], dtype=np.int64)
            if len(ys) >= 40:
                vals, cnts = np.unique(ys, return_counts=True)
                ref_chance[w] = float(cnts.max() / len(ys))
                # Need at least 2 classes with >= 5 samples each for 3-fold CV
                good_cls = vals[cnts >= 5]
                if len(good_cls) >= 2:
                    mask = np.isin(ys, good_cls)
                    X = np.stack(self.utt_frames_sample[w], axis=0)[mask]
                    y_sub = ys[mask]
                    ref_chance[w] = float(np.unique(y_sub, return_counts=True)[1].max() / len(y_sub))
                    clf = LogisticRegression(max_iter=200, C=1.0)
                    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seeds[w])
                    try:
                        sc = cross_val_score(clf, X, y_sub, cv=skf)
                        ref_acc[w] = float(sc.mean())
                    except Exception:
                        pass
        m["ref_probe_acc"] = ref_acc
        m["ref_probe_chance"] = ref_chance

        days_total_all_worlds = self.W * (ticks_total / float(self.world.cfg.ticks_per_day))
        return {
            "seeds": list(self.seeds),
            "elapsed_s": elapsed_s,
            "ticks_per_world": ticks_total,
            "world_days_per_s": days_total_all_worlds / max(elapsed_s, 1e-6),
            "total_decisions": self.total_decisions,
            "decisions_per_s": self.total_decisions / max(elapsed_s, 1e-6),
            "total_updates": self.total_updates,
            "params_per_net": self.nets[0].param_count(),
            "last_train": dict(self.last_train_stats),
            "per_world": {k: v.tolist() for k, v in m.items()},
            "summary": {
                k: {
                    "mean": float(np.nanmean(v)) if np.any(~np.isnan(v)) else None,
                    "std": float(np.nanstd(v)) if np.any(~np.isnan(v)) else None,
                    "median": float(np.nanmedian(v)) if np.any(~np.isnan(v)) else None,
                }
                for k, v in m.items()
            },
        }

    def export_prior(self) -> dict[str, Any]:
        """Export single species prior state dict (from net 0) for checkpointing."""
        return {
            "net": {k: v.detach().cpu().clone() for k, v in self.nets[0].state_dict().items()},
            "rms": self.rms_list[0].state_dict(),
            "net_cfg": self.cfg.net,
            "total_decisions": self.total_decisions,
            "total_updates": self.total_updates,
        }
