"""Strict scientific & numerical verification suite for vel-gpu-core."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from velgpu.config import (
    ADULT,
    INTENT_IDX,
    LARVA,
    PPOConfigGPU,
    RunConfigGPU,
    WorldConfigGPU,
    FieldConfigGPU,
    IteratedConfigGPU,
)
from velgpu.field_gpu import PhysicalFieldGPU
from velgpu.ppo_gpu import GPUSimRunner, _compute_kin_death_penalty, _compute_kin_reward
from velgpu.world_gpu import BatchedVelWorldGPU


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_cuda_available():
    assert torch.cuda.is_available(), "Expected RTX 4060 CUDA device"


def test_absorbing_death_value():
    p = PPOConfigGPU(gamma=0.99, death_pain=1.0)
    assert abs(p.death_value - (-100.0)) < 1e-4


def test_hamilton_kin_reward_and_death_exact():
    # 1 world, 4 agents: slots 0,1 in lineage 0; slots 2,3 in lineage 1
    base_r = torch.tensor([[1.0, 3.0, -2.0, 6.0]])
    active = torch.tensor([[True, True, True, True]])
    lineage = torch.tensor([[0, 0, 1, 1]])
    tot = _compute_kin_reward(base_r, active, lineage, n_lineages=2, kin_weight=0.5)
    # Slot 0: 1.0 + 0.5 * 3.0 = 2.5; Slot 1: 3.0 + 0.5 * 1.0 = 3.5
    # Slot 2: -2.0 + 0.5 * 6.0 = 1.0; Slot 3: 6.0 + 0.5 * (-2.0) = 5.0
    expected = torch.tensor([[2.5, 3.5, 1.0, 5.0]])
    assert torch.allclose(tot, expected, atol=1e-6)

    # Now slot 0 dies; slot 1 is sole surviving kin in lineage 0; lineage 1 unaffected
    died = torch.tensor([[True, False, False, False]])
    alive_now = torch.tensor([[False, True, True, True]])
    pen = _compute_kin_death_penalty(died, alive_now, lineage, n_lineages=2, kin_weight=0.5, death_value=-100.0)
    assert abs(float(pen[0, 1]) - (-50.0)) < 1e-5
    assert abs(float(pen[0, 2])) < 1e-6
    assert abs(float(pen[0, 3])) < 1e-6


def test_larva_only_feed_blocks_adult_exploit():
    wcfg = WorldConfigGPU(n_worlds=1, grid_size=64, max_agents=8, n_init=4, herb_init=10, pred_init=0)
    w = BatchedVelWorldGPU([101], wcfg, device=DEVICE)
    # Place slot 0 (adult) and slot 1 (adult) and slot 2 (larva) at same cell
    w.alive.zero_()
    w.alive[0, :3] = True
    w.y[0, :3] = 30
    w.x[0, :3] = 30
    w.energy[0, :3] = 0.8
    t_adult = (wcfg.egg_days + wcfg.larva_days + 5) * wcfg.ticks_per_day
    t_larva = (wcfg.egg_days + 5) * wcfg.ticks_per_day
    w.age[0, 0] = t_adult
    w.age[0, 1] = t_adult
    w.age[0, 2] = t_larva

    # Adult 0 feeds Adult 1 -> feed_amt > 0, but feed_larva MUST be False!
    w.cur_intent[0, 0] = INTENT_IDX["intent/feed"]
    w.cur_target_slot[0, 0] = 1
    res = w.step()
    assert float(res["feed_amt"][0, 0]) > 0.0
    assert not bool(res["feed_larva"][0, 0])

    # Adult 0 feeds Larva 2 -> feed_amt > 0 AND feed_larva MUST be True!
    w.cur_intent[0, 0] = INTENT_IDX["intent/feed"]
    w.cur_target_slot[0, 0] = 2
    res2 = w.step()
    assert float(res2["feed_amt"][0, 0]) > 0.0
    assert bool(res2["feed_larva"][0, 0])


def test_mutual_consent_mating_12_tick_window():
    wcfg = WorldConfigGPU(n_worlds=1, grid_size=64, max_agents=8, n_init=2, herb_init=5, pred_init=0)
    w = BatchedVelWorldGPU([202], wcfg, device=DEVICE)
    w.alive.zero_()
    w.alive[0, :2] = True
    w.y[0, :2] = 32
    w.x[0, :2] = 32
    w.sex[0, 0] = 0  # female
    w.sex[0, 1] = 1  # male
    w.energy[0, :2] = 0.85
    t_adult = (wcfg.egg_days + wcfg.larva_days + 5) * wcfg.ticks_per_day
    w.age[0, :2] = t_adult

    # Tick 0: only female proposes -> no conception yet
    w.cur_intent[0, 0] = INTENT_IDX["intent/mate"]
    w.cur_target_slot[0, 0] = 1
    w.cur_intent[0, 1] = INTENT_IDX["intent/rest"]
    r1 = w.step()
    assert not bool(r1["conceived"][0, 0])

    # Tick 1 (within 12-tick window): male responds -> conception happens for both!
    w.cur_intent[0, 0] = INTENT_IDX["intent/rest"]
    w.cur_intent[0, 1] = INTENT_IDX["intent/mate"]
    w.cur_target_slot[0, 1] = 0
    r2 = w.step()
    assert bool(r2["conceived"][0, 0]) and bool(r2["conceived"][0, 1])
    assert int(w.pregnant_until[0, 0]) > w.tick


def test_field_t_plus_1_delivery_and_silent_control():
    wcfg = WorldConfigGPU(n_worlds=1, grid_size=64, max_agents=4, n_init=2, herb_init=0, pred_init=0)
    w = BatchedVelWorldGPU([303], wcfg, device=DEVICE)
    w.alive.zero_()
    w.alive[0, :2] = True
    w.y[0, 0], w.x[0, 0] = 20, 20
    w.y[0, 1], w.x[0, 1] = 20, 21  # distance 1 cell (close-range!)

    # Normal field: emit at tick t -> delivered at tick t+1
    f_norm = PhysicalFieldGPU(FieldConfigGPU(channel_control="none"), 1, 4, 4, w.device, seed=1)
    speak = torch.tensor([[True, False, False, False]], device=w.device)
    frames = torch.ones((1, 4, 2 * 32), device=w.device)
    cost = f_norm.emit_for_next_tick(w, speak, frames)
    assert float(cost[0, 0]) > 0.0
    rx = f_norm.receive(w)
    assert bool(rx["h_mask"][0, 1, 0]), "Close-range signal MUST be delivered at t+1"
    assert not bool(rx["h_mask"][0, 0, 0]), "Speaker should not hear itself"

    # Silent control: zero cost, zero delivery
    f_sil = PhysicalFieldGPU(FieldConfigGPU(channel_control="silent"), 1, 4, 4, w.device, seed=1)
    cost_s = f_sil.emit_for_next_tick(w, speak, frames)
    assert float(cost_s.sum()) == 0.0
    rx_s = f_sil.receive(w)
    assert not bool(rx_s["h_mask"].any())


def test_determinism_and_independent_worlds_and_eccles_nil():
    def make_cfg(control: str = "none", eccles: bool = False, nil: bool = False) -> RunConfigGPU:
        cfg = RunConfigGPU(
            world=WorldConfigGPU(n_worlds=2, grid_size=64, max_agents=32, n_init=12, herb_init=40, pred_init=4),
            field=FieldConfigGPU(channel_control=control),
            train_every_decisions=16,
            listen_trial_every_decisions=4,
            device=DEVICE,
        )
        cfg.ppo.seq_len = 8
        cfg.ppo.epochs = 2
        if eccles:
            cfg.ppo.signal_coef = 0.05
            cfg.ppo.listen_coef = 0.05
        if nil:
            cfg.iterated = IteratedConfigGPU(enabled=True, period_updates=1, n_samples=64, steps=10, batch=32)
        return cfg

    # Determinism check (same seeds -> identical agent_days)
    r1 = GPUSimRunner([11, 12], make_cfg(), independent_worlds=False).run_days(2)
    r2 = GPUSimRunner([11, 12], make_cfg(), independent_worlds=False).run_days(2)
    assert np.allclose(r1["per_world"]["agent_days"], r2["per_world"]["agent_days"], atol=1e-6)

    # Silent control -> zero utterances and zero CIC
    rs = GPUSimRunner([11, 12], make_cfg(control="silent"), independent_worlds=False).run_days(2)
    assert sum(rs["per_world"]["utterances"]) == 0.0
    assert sum(rs["per_world"]["cic_l1_zero"]) == 0.0

    # Independent worlds + Eccles + Kirby Iterated Learning smoke test
    runner_ind = GPUSimRunner([11, 12], make_cfg(eccles=True, nil=True), independent_worlds=True)
    res_ind = runner_ind.run_days(3)
    assert res_ind["total_updates"] >= 2
    # Verify weights of world 0 and world 1 are genuinely independent
    p0 = next(runner_ind.nets[0].parameters()).detach()
    p1 = next(runner_ind.nets[1].parameters()).detach()
    assert not torch.allclose(p0, p1), "Independent worlds MUST have distinct trained weights"
