import numpy as np
import pytest

from velmind.scheduler import BudgetController, Candidate, SchedulerConfig, ThinkCost, ThinkScheduler


def test_refractory_and_timer():
    s = ThinkScheduler(SchedulerConfig(k_min=4, k_max=16, jitter=0.0, salience_threshold=0.5))
    # salienza alta ma dentro il periodo refrattario: no
    assert s.select(10, {1: Candidate(0.9, last_think=8)}) == []
    # salienza alta, fuori dal refrattario: sì
    assert s.select(12, {1: Candidate(0.9, last_think=8)}) == [1]
    # salienza bassa: solo quando scade il timer k_max
    assert s.select(20, {1: Candidate(0.1, last_think=8)}) == []
    assert s.select(24, {1: Candidate(0.1, last_think=8)}) == [1]
    # in volo: mai
    assert s.select(100, {1: Candidate(0.9, last_think=0, busy=True)}) == []


def test_jitter_desynchronises_timers_deterministically():
    cfg = SchedulerConfig(k_min=1, k_max=32, jitter=0.5)
    s = ThinkScheduler(cfg, seed=7)
    ks = [s.k_max_of(i) for i in range(2000)]
    assert min(ks) >= 16 - 1e-9 and max(ks) <= 48 + 1e-9
    assert np.std(ks) > 5.0  # spalmati, non tutti uguali
    assert ks == [ThinkScheduler(cfg, seed=7).k_max_of(i) for i in range(2000)]
    # senza jitter-sync: i primi tick dopo t=0 non scattano tutti insieme
    first = [i for i in range(2000) if s.k_max_of(i) <= 20]
    assert 0 < len(first) < 500


def test_budget_picks_highest_priority_and_is_deterministic():
    s = ThinkScheduler(SchedulerConfig(k_min=1, k_max=100, jitter=0.0, salience_threshold=0.0))
    cands = {i: Candidate(importance=i / 10, last_think=0) for i in range(10)}
    assert s.select(50, cands, budget=3) == [9, 8, 7]
    assert s.select(50, cands, budget=0) == []
    cands2 = {i: Candidate(0.5, 0) for i in (5, 3, 9)}
    assert s.select(50, cands2) == [3, 5, 9]  # parità: per id
    s2 = ThinkScheduler(SchedulerConfig(k_min=1, k_max=100, jitter=0.0, salience_threshold=0.0, max_calls_per_tick=2))
    assert len(s2.select(50, cands)) == 2


def test_stage_scales_timer():
    s = ThinkScheduler(SchedulerConfig(k_min=1, k_max=10, jitter=0.0, salience_threshold=2.0))
    assert s.k_max_of(1, "larva") == pytest.approx(20.0)
    assert s.select(11, {1: Candidate(0.0, 0, stage="larva")}) == []
    assert s.select(11, {1: Candidate(0.0, 0, stage="adult")}) == [1]


def test_think_cost_is_tokens_not_seconds():
    c = ThinkCost(energy_per_new_prompt_token=1e-3, energy_per_completion_token=1e-2, tokens_per_tick=10, min_delay_ticks=1)
    assert c.energy(100, 90, 5) == pytest.approx(10 * 1e-3 + 5 * 1e-2)  # la cache non si paga
    assert c.energy(100, 100, 0) == 0.0
    assert c.delay_ticks(1) == 1 and c.delay_ticks(10) == 1 and c.delay_ticks(11) == 2 and c.delay_ticks(35) == 4


def test_budget_controller_aimd_converges_below_latency_target():
    # latenza lineare nel numero di chiamate: 2 ms/chiamata, target 100 ms → equilibrio ≈ 50
    bc = BudgetController(target_s=0.1, start=8, hi=1000, decrease=0.7, increase=4)
    caps = []
    for _ in range(400):
        lat = 0.002 * bc.cap
        bc.update(lat, calls_made=bc.cap)
        caps.append(bc.cap)
    tail = caps[-100:]
    assert max(tail) <= 56 and min(tail) >= 30
    assert all(0.002 * c <= 0.1 * 1.15 for c in tail)
    with pytest.raises(ValueError):
        BudgetController(0.0)
    # senza saturazione non cresce
    b2 = BudgetController(0.1, start=10)
    b2.update(0.01, calls_made=3)
    assert b2.cap == 10
