"""Test delle metriche sociali (coop., dol., welfare.) con log sintetici PIANTATI e NULL."""
from __future__ import annotations

import numpy as np
import pytest

import emergence.metrics  # noqa: F401  (registra le famiglie)
from emergence.metrics import METRICS, run_family, run_metrics
from emergence.metrics.base import DEGENERATE, OK, SKIPPED
from emergence.runlog import RunReader, RunWriter

N_SEEDS_FP = 20
FP_MAX = 3  # p<0.05 al piu' 3/20 = 15% sul null


# ----------------------------------------------------------------------------------------
# costruzione di log sintetici
# ----------------------------------------------------------------------------------------
def write_run(path, events):
    """events: lista di dict con type, t, gen + campi dell'evento. Emessi in ordine di t."""
    evs = sorted(events, key=lambda e: e["t"])
    with RunWriter(path, {"seed": 0}) as w:
        for e in evs:
            e = dict(e)
            w.emit(e.pop("type"), **e)
    return RunReader(path)


def ev(type_, t, gen, **kw):
    return dict(type=type_, t=int(t), gen=int(gen), **kw)


def fp_count(values, alpha=0.05):
    return sum(1 for v in values if v is not None and v.p is not None and v.p < alpha)


def get(res, name):
    mv = [m for m in res if m.name == name]
    assert mv, f"{name} assente in {[m.name for m in res]}"
    return mv[0]


_COUNTER = [0]


def fam(tmp_path, family, events, seed=0, **params):
    _COUNTER[0] += 1
    run = write_run(tmp_path / f"{family}_{_COUNTER[0]}", events)
    return run_family(run, family, params, seed=seed, fail_fast=True)


def check_serialisable(res):
    for mv in res:
        mv.to_dict()
        assert mv.status in (OK, DEGENERATE)


# ---------------------------------------------------------------- outcomes
def outcomes_events(rng, rates, n_gens=3, gen_len=300, cadence=10, noise=0.0, pain=0.0,
                    late_only=False):
    """Un agente per tasso; birth a t=0; state ogni `cadence`; reward = tasso*cadence + rumore."""
    evs = []
    for a, r in enumerate(rates):
        evs.append(ev("birth", 0, 0, agent=a, parents=[]))
        for t in range(cadence, n_gens * gen_len + 1, cadence):
            g = min((t - 1) // gen_len, n_gens - 1)
            rew = r * cadence + (rng.normal(0, noise) if noise else 0.0)
            if late_only and (t - 1) % gen_len < 2 * gen_len // 3:
                rew = 0.0
            evs.append(ev("state", t, g, agent=a, energy=1.0, integrity=1.0, pain=pain, pleasure=0.0,
                          reward=float(rew)))
    return evs


def test_outcomes_known_values_and_equal_society(tmp_path):
    rng = np.random.default_rng(0)
    res = fam(tmp_path, "coop.outcomes", outcomes_events(rng, [0.1] * 10), n_null=50)
    check_serialisable(res)
    assert get(res, "coop.efficiency").value == pytest.approx(0.1)
    assert get(res, "coop.efficiency").series.keys() == {0, 1, 2}
    eq = get(res, "coop.equality")
    assert eq.value == pytest.approx(1.0)
    su = get(res, "coop.sustainability")
    assert 0.45 < su.value < 0.65  # reward costanti -> ~0.5 (+ discretizzazione)
    assert get(res, "coop.peace").status == DEGENERATE  # nessuna interaction


def test_outcomes_unequal_vs_equal_with_null(tmp_path):
    rng = np.random.default_rng(1)
    unequal = [0.2] * 5 + [0.01] * 5
    res_u = fam(tmp_path, "coop.outcomes", outcomes_events(rng, unequal, noise=0.05), n_null=100)
    res_e = fam(tmp_path, "coop.outcomes", outcomes_events(rng, [0.1] * 10, noise=0.05), n_null=100)
    eu, ee = get(res_u, "coop.equality"), get(res_e, "coop.equality")
    assert eu.value < ee.value - 0.15
    assert eu.p <= 0.02 and eu.value < eu.null_mean
    assert ee.p > 0.02 or abs(ee.z) < 3
    # l'efficienza da sola non distingue: stessa media, uguaglianza diversa
    assert get(res_u, "coop.efficiency").value == pytest.approx(0.105, abs=0.01)
    assert get(res_e, "coop.efficiency").value == pytest.approx(0.1, abs=0.01)
    assert eu.meta["equality_rate"] < 0.8


def test_outcomes_equality_false_positives(tmp_path):
    ps = []
    for s in range(N_SEEDS_FP):
        rng = np.random.default_rng(100 + s)
        res = fam(tmp_path, "coop.outcomes", outcomes_events(rng, [0.1] * 10, noise=0.08, n_gens=2),
                  seed=s, n_null=60)
        ps.append(get(res, "coop.equality"))
    assert fp_count(ps) <= FP_MAX


def test_outcomes_sustainability_late_loading_and_peace_series(tmp_path):
    rng = np.random.default_rng(2)
    evs = outcomes_events(rng, [0.1] * 10, late_only=True)
    # ostilita' crescente per generazione
    t_i = 0
    for g, n_h in enumerate([2, 10, 40]):
        for k in range(n_h):
            t_i += 1
            evs.append(ev("interaction", g * 300 + 1 + (k % 280), g, kind="attack", src=k % 10, dst=(k + 1) % 10))
    evs.append(ev("interaction", 5, 0, kind="gift", src=0, dst=1))
    res = fam(tmp_path, "coop.outcomes", evs, n_null=100)
    su = get(res, "coop.sustainability")
    assert su.value > 0.7
    peace = get(res, "coop.peace")
    assert peace.status == OK
    s = peace.series
    assert s[0] > s[1] > s[2]
    assert s[2] == pytest.approx(0.0)
    assert peace.meta["n_hostile"] == 52


def test_outcomes_peace_single_window_needs_ref_and_degenerate_cases(tmp_path):
    rng = np.random.default_rng(3)
    evs = outcomes_events(rng, [0.1] * 4, n_gens=1)
    evs += [ev("interaction", 20 + k, 0, kind="theft", src=0, dst=1) for k in range(5)]
    res = fam(tmp_path, "coop.outcomes", evs, n_null=20)
    assert get(res, "coop.peace").status == DEGENERATE
    res2 = fam(tmp_path, "coop.outcomes", evs, n_null=20, peace_ref=0.01)
    p = get(res2, "coop.peace")
    assert p.status == OK and 0.0 <= p.value <= 1.0
    # un solo state per agente e nessuna nascita: nessun intervallo
    one = [ev("state", 5, 0, agent=a, energy=1, integrity=1, pain=0, pleasure=0, reward=1.0) for a in range(3)]
    res3 = fam(tmp_path, "coop.outcomes", one)
    assert all(m.status == DEGENERATE for m in res3)
    # reward nullo ovunque: equality degenerate, efficienza 0
    res4 = fam(tmp_path, "coop.outcomes", outcomes_events(rng, [0.0] * 5, n_gens=1), n_null=10)
    assert get(res4, "coop.efficiency").value == 0.0
    assert get(res4, "coop.equality").status == DEGENERATE


def test_outcomes_determinism_and_skip(tmp_path):
    evs = outcomes_events(np.random.default_rng(4), [0.1] * 6, noise=0.1, n_gens=2)
    run = write_run(tmp_path / "d", evs)
    a = run_family(run, "coop.outcomes", {"n_null": 50}, seed=7)
    b = run_family(run, "coop.outcomes", {"n_null": 50}, seed=7)
    assert [m.to_dict() for m in a] == [m.to_dict() for m in b]
    c = run_family(run, "coop.outcomes", {"n_null": 50}, seed=8)
    assert get(a, "coop.equality").null_mean != get(c, "coop.equality").null_mean
    # nessun evento state -> famiglia saltata
    nostate = write_run(tmp_path / "ns", [ev("census", 0, 0, n_alive=3)])
    r = run_family(nostate, "coop.outcomes")
    assert r[0].status == SKIPPED


# ---------------------------------------------------------------- tasks
def task_events(rng, p_joint, p_solo, pay_joint, pay_solo, n=300, n_gens=3):
    evs = []
    for i in range(n):
        g = i * n_gens // n
        joint = rng.random() < 0.5
        k = 2 + int(rng.integers(0, 2)) if joint else 1
        parts = list(rng.choice(20, size=k, replace=False))
        suc = bool(rng.random() < (p_joint if joint else p_solo))
        pay = 0.0
        if suc:
            per = pay_joint if joint else pay_solo
            pay = float(rng.normal(per, 0.3)) * k  # payoff TOTALE
        evs.append(ev("task", i * 10, g, id=i, kind="joint" if joint else "solo",
                      participants=[int(x) for x in parts], success=suc, payoff=pay))
    return evs


def test_tasks_planted_joint_advantage(tmp_path):
    rng = np.random.default_rng(5)
    res = fam(tmp_path, "coop.tasks", task_events(rng, 0.85, 0.5, 2.0, 1.0), n_null=300, n_boot=400)
    check_serialisable(res)
    js, ss = get(res, "coop.joint_success"), get(res, "coop.solo_success")
    assert js.value > 0.75 > 0.6 > ss.value > 0.35
    assert js.p < 0.01 and ss.p < 0.01
    g = get(res, "coop.joint_payoff_gain")
    assert g.value == pytest.approx(1.0, abs=0.2)
    assert g.p < 0.01 and g.meta["ci_lo"] > 0.5 and g.meta["ci_hi"] < 1.5
    assert set(g.series) == {0, 1, 2}
    jr = get(res, "coop.joint_rate")
    # circa meta dei 300 compiti sono joint su ~3000 tick
    assert 40 < jr.value < 60 and jr.n > 100


def test_tasks_no_advantage_has_no_gain_and_fp(tmp_path):
    ps_gain, ps_js = [], []
    for s in range(N_SEEDS_FP):
        rng = np.random.default_rng(200 + s)
        res = fam(tmp_path, "coop.tasks", task_events(rng, 0.6, 0.6, 1.0, 1.0), seed=s, n_null=200, n_boot=100)
        ps_gain.append(get(res, "coop.joint_payoff_gain"))
        ps_js.append(get(res, "coop.joint_success"))
    assert fp_count(ps_gain) <= FP_MAX
    assert fp_count(ps_js) <= FP_MAX
    assert abs(np.mean([m.value for m in ps_gain])) < 0.15


def test_tasks_degenerate_and_solo_scope(tmp_path):
    only_solo = [ev("task", i, 0, id=i, kind="solo", participants=[0], success=True, payoff=1.0) for i in range(10)]
    res = fam(tmp_path, "coop.tasks", only_solo)
    assert get(res, "coop.joint_success").status == DEGENERATE
    assert get(res, "coop.joint_payoff_gain").status == DEGENERATE
    assert get(res, "coop.joint_rate").status == DEGENERATE
    # solo falliti pesano a zero se solo_scope='all': il guadagno cresce
    rng = np.random.default_rng(6)
    evs = task_events(rng, 0.9, 0.5, 1.0, 1.0)
    r1 = fam(tmp_path, "coop.tasks", evs, n_null=50, n_boot=50)
    r2 = fam(tmp_path, "coop.tasks", evs, n_null=50, n_boot=50, solo_scope="all")
    assert get(r2, "coop.joint_payoff_gain").value > get(r1, "coop.joint_payoff_gain").value + 0.2
    assert get(r1, "coop.joint_payoff_gain").meta["gain_vs_all_solo"] == pytest.approx(
        get(r2, "coop.joint_payoff_gain").value)


# ---------------------------------------------------------------- network
def network_events(rng, mode, n_agents=20, n_windows=8, W=100, per_window=60, p_intra=0.9,
                   p_return=0.0, kinds=("gift", "trade", "care")):
    """mode='planted': due comunita' stabili (agenti < n/2 e >= n/2); 'random': coppie uniformi
    (stesso numero di eventi per finestra). p_return: prob. che a ogni evento della finestra
    precedente corrisponda il flusso inverso nella successiva (reciprocita' piantata)."""
    half = n_agents // 2
    evs = []
    prev: list[tuple[int, int]] = []
    for w in range(n_windows):
        cur: list[tuple[int, int]] = []
        for k in range(per_window):
            if mode == "planted":
                c = int(rng.integers(0, 2))
                lo, hi = (0, half) if c == 0 else (half, n_agents)
                if rng.random() < p_intra:
                    a, b = rng.choice(np.arange(lo, hi), size=2, replace=False)
                else:
                    a, b = rng.choice(n_agents, size=2, replace=False)
            else:
                a, b = rng.choice(n_agents, size=2, replace=False)
            cur.append((int(a), int(b)))
        for (a, b) in prev:
            if rng.random() < p_return:
                cur.append((b, a))
        for (a, b) in cur:
            t = w * W + int(rng.integers(0, W))
            evs.append(ev("interaction", t, w // 4, kind=str(rng.choice(kinds)), src=a, dst=b))
        prev = cur[:per_window]
    return evs


def test_network_planted_communities_vs_random_edges(tmp_path):
    rng = np.random.default_rng(10)
    pl = fam(tmp_path, "coop.network", network_events(rng, "planted"), window=100, n_null=60)
    ra = fam(tmp_path, "coop.network", network_events(rng, "random"), window=100, n_null=60)
    check_serialisable(pl)
    q, qr = get(pl, "coop.modularity"), get(ra, "coop.modularity")
    assert q.status == OK and q.z > 4 and q.p < 0.05
    assert q.value > qr.value + 0.1
    assert q.meta["q_excess"] > 0.1
    assert qr.p > 0.02 or qr.z < 3
    # il Q del grafo casuale con 20 nodi e' comunque alto: e' il motivo del null
    assert qr.value > 0.15 and qr.null_mean > 0.15
    ep, epr = get(pl, "coop.edge_persistence"), get(ra, "coop.edge_persistence")
    assert ep.z > 4 and ep.value > ep.null_mean + 0.05
    assert abs(epr.z) < 3.5
    cp, cpr = get(pl, "coop.community_persistence"), get(ra, "coop.community_persistence")
    assert cp.value > 0.5 and cp.z > 4 and cp.value > cpr.value + 0.2
    assert cpr.value < 0.5
    assert set(q.series) == {0, 1}


def test_network_reciprocity_planted_vs_none(tmp_path):
    rng = np.random.default_rng(11)
    rec = fam(tmp_path, "coop.network", network_events(rng, "random", p_return=0.7, per_window=40), window=100, n_null=100)
    non = fam(tmp_path, "coop.network", network_events(rng, "random", per_window=40), window=100, n_null=100)
    r, r0 = get(rec, "coop.reciprocity"), get(non, "coop.reciprocity")
    assert r.value > 0.2 and r.z > 5 and r.p < 0.02
    assert r0.value < 0.1
    assert abs(r0.value - r0.null_mean) < 0.1


def test_network_false_positive_rate_on_random_edges(tmp_path):
    vals = {k: [] for k in ("coop.modularity", "coop.edge_persistence", "coop.community_persistence", "coop.reciprocity")}
    for s in range(N_SEEDS_FP):
        rng = np.random.default_rng(300 + s)
        res = fam(tmp_path, "coop.network", network_events(rng, "random", n_agents=18, n_windows=6, per_window=40),
                  seed=s, window=100, n_null=40)
        for k in vals:
            vals[k].append(get(res, k))
    for k, v in vals.items():
        assert all(m.status == OK for m in v), (k, [m.note for m in v if m.status != OK][:2])
        assert fp_count(v) <= FP_MAX, (k, [round(m.p, 3) for m in v])


def test_network_hostile_rate_and_degenerate(tmp_path):
    evs = []
    # 4 agenti, state ogni 10 tick fino a t=200 in 2 gen: 4*20 agente-tick*10
    for a in range(4):
        evs.append(ev("birth", 0, 0, agent=a, parents=[]))
        for t in range(10, 201, 10):
            evs.append(ev("state", t, 0 if t <= 100 else 1, agent=a, energy=1, integrity=1, pain=0, pleasure=0, reward=0))
    for k in range(8):
        evs.append(ev("interaction", 10 + k, 0, kind="attack", src=0, dst=1))
    for k in range(2):
        evs.append(ev("interaction", 150 + k, 1, kind="gift", src=0, dst=1))
    res = fam(tmp_path, "coop.network", evs, window=50, n_null=10)
    hr = get(res, "coop.hostile_rate")
    assert hr.value == pytest.approx(8 / (4 * 200))
    assert hr.series[0] == pytest.approx(8 / (4 * 100)) and hr.series[1] == pytest.approx(0.0)
    assert hr.meta["exposure"] == "state_intervals"
    for nm in ("coop.modularity", "coop.edge_persistence", "coop.community_persistence", "coop.reciprocity"):
        assert get(res, nm).status == DEGENERATE
    # senza state ne' birth: approssimazione dichiarata
    only = [ev("interaction", t, 0, kind="theft", src=t % 3, dst=(t + 1) % 3) for t in range(30)]
    r2 = fam(tmp_path, "coop.network", only, n_null=5)
    assert get(r2, "coop.hostile_rate").meta["exposure"] == "active_agents_x_span"


def test_network_determinism(tmp_path):
    evs = network_events(np.random.default_rng(12), "planted", n_windows=5)
    run = write_run(tmp_path / "det", evs)
    a = run_family(run, "coop.network", {"window": 100, "n_null": 20}, seed=3)
    b = run_family(run, "coop.network", {"window": 100, "n_null": 20}, seed=3)
    assert [m.to_dict() for m in a] == [m.to_dict() for m in b]


# ---------------------------------------------------------------- sanction
def sanction_events(rng, p_target_defector, n_agents=20, T=4000, H=100, n_sanction=250, n_defect=160,
                    kind_defect="defect"):
    """defect a tick casuali (src casuali); sanzioni a tick casuali: con prob. p_target_defector
    il bersaglio e' un defector recente (se esiste), altrimenti un agente a caso."""
    evs = []
    dt = np.sort(rng.integers(0, T, size=n_defect))
    dsrc = rng.integers(0, n_agents, size=n_defect)
    for t, a in zip(dt, dsrc):
        b = int(rng.integers(0, n_agents))
        b = b if b != a else (b + 1) % n_agents
        evs.append(ev("interaction", t, 0, kind=kind_defect, src=int(a), dst=b))
    for t in np.sort(rng.integers(0, T, size=n_sanction)):
        s = int(rng.integers(0, n_agents))
        recent = sorted({int(a) for tt, a in zip(dt, dsrc) if t - H <= tt < t and a != s})
        if recent and rng.random() < p_target_defector:
            d = int(rng.choice(recent))
        else:
            d = int(rng.choice([x for x in range(n_agents) if x != s]))
        evs.append(ev("interaction", t, 0, kind=str(rng.choice(["sanction", "attack", "exclude"])), src=s, dst=d))
    for a in range(n_agents):  # presenza: stato a inizio e fine, cosi' tutti sono "vivi" per tutto il run
        evs.append(ev("state", 0, 0, agent=a, energy=1, integrity=1, pain=0, pleasure=0, reward=0))
        evs.append(ev("state", T, 0, agent=a, energy=1, integrity=1, pain=0, pleasure=0, reward=0))
    return evs


def test_sanction_planted_vs_random(tmp_path):
    rng = np.random.default_rng(20)
    pl = fam(tmp_path, "coop.sanction", sanction_events(rng, 0.8), H=100, n_null=200)
    ra = fam(tmp_path, "coop.sanction", sanction_events(rng, 0.0), H=100, n_null=200)
    check_serialisable(pl)
    a, b = get(pl, "coop.sanction_given_defect"), get(ra, "coop.sanction_given_defect")
    assert a.status == OK and a.value > 0.03 and a.z > 4 and a.p < 0.01
    assert a.meta["p_def"] > a.meta["p_oth"] and a.meta["ratio"] > 2
    assert a.meta["hit_share"] > a.meta["expected_hit_share_uniform"] + 0.2
    assert abs(b.value) < 0.02 and b.p > 0.01
    assert 0.0 <= a.meta["retaliation_share"] <= 1.0
    assert 0.0 <= a.meta["null_fixed_fraction"] < 0.3


def test_sanction_false_positive_rate(tmp_path):
    vals = []
    for s in range(N_SEEDS_FP):
        rng = np.random.default_rng(400 + s)
        res = fam(tmp_path, "coop.sanction", sanction_events(rng, 0.0, n_sanction=150, n_defect=100),
                  seed=s, H=100, n_null=100)
        vals.append(get(res, "coop.sanction_given_defect"))
    assert all(m.status == OK for m in vals)
    assert fp_count(vals) <= FP_MAX


def test_sanction_retaliation_and_degenerate(tmp_path):
    # ritorsione pura: ogni defector e' punito dalla vittima
    evs = []
    for k in range(40):
        t = 50 * k
        a, v = k % 8, (k + 3) % 8
        evs.append(ev("interaction", t, 0, kind="defect", src=a, dst=v))
        evs.append(ev("interaction", t + 5, 0, kind="sanction", src=v, dst=a))
    res = fam(tmp_path, "coop.sanction", evs, H=100, n_null=50)
    mv = get(res, "coop.sanction_given_defect")
    assert mv.status == OK and mv.meta["retaliation_share"] == pytest.approx(1.0)
    assert mv.value > 0
    # nessun defect -> degenerate; troppo poche sanzioni -> degenerate
    nodef = [ev("interaction", t, 0, kind="sanction", src=0, dst=1) for t in range(30)]
    assert get(fam(tmp_path, "coop.sanction", nodef), "coop.sanction_given_defect").status == DEGENERATE
    few = [ev("interaction", 1, 0, kind="defect", src=0, dst=1), ev("interaction", 3, 0, kind="sanction", src=1, dst=0)]
    assert get(fam(tmp_path, "coop.sanction", few), "coop.sanction_given_defect").status == DEGENERATE


# ---------------------------------------------------------------- dol
def action_events(rng, mode, n_agents=12, n_tasks=4, n_gens=3, seg_per_agent=30, p_spec=0.85, tasks=None):
    """mode='planted': ogni agente ha un compito preferito (p_spec); 'iid': compiti iid con le
    stesse frequenze globali. Durate iid 1..9 (indipendenti dal compito)."""
    tasks = tasks or ["forage", "craft", "build", "explore"][:n_tasks]
    evs = []
    t = 0
    for g in range(n_gens):
        for a in range(n_agents):
            for k in range(seg_per_agent):
                if mode == "planted":
                    fav = tasks[a % len(tasks)]
                    task = fav if rng.random() < p_spec else str(rng.choice(tasks))
                else:
                    task = str(rng.choice(tasks))
                t += 1
                evs.append(ev("action", t, g, agent=a, task=task, dur=int(rng.integers(1, 10))))
    return evs


def test_dol_specialised_vs_iid(tmp_path):
    rng = np.random.default_rng(30)
    pl = fam(tmp_path, "dol.index", action_events(rng, "planted"), n_null=100)
    io = fam(tmp_path, "dol.index", action_events(rng, "iid"), n_null=100)
    check_serialisable(pl)
    g, gi = get(pl, "dol.gorelick"), get(io, "dol.gorelick")
    assert g.value > 0.5 and gi.value < 0.15  # il bias di campione finito solleva il valore iid sopra 0
    assert gi.null_mean > 0.02 and abs(gi.value - gi.null_mean) < 0.05
    ex, exi = get(pl, "dol.gorelick_excess"), get(io, "dol.gorelick_excess")
    assert ex.value > 0.4 and ex.z > 5 and ex.p < 0.02 and ex.null_mean == 0.0
    assert abs(exi.value) < 0.04 and exi.p > 0.01
    assert ex.value == pytest.approx(g.value - g.null_mean)
    assert set(g.series) == {0, 1, 2}
    # ruoli: 4 ruoli equiprobabili, iid -> dominante casuale (entropia vicina ma sotto al massimo)
    re = get(pl, "dol.role_entropy")
    assert re.value == pytest.approx(2.0, abs=0.05)
    assert get(pl, "dol.n_roles_effective").value == pytest.approx(4.0, rel=0.05)
    assert g.meta["switch_rate"] is not None and 0 < g.meta["switch_rate"] < 1


def test_dol_role_entropy_detects_a_dominant_common_task(tmp_path):
    # tutti gli agenti dominati dallo stesso compito (frequenze globali sbilanciate): entropia dei ruoli ~0
    rng = np.random.default_rng(31)
    evs = []
    t = 0
    for a in range(12):
        for k in range(40):
            t += 1
            task = "forage" if rng.random() < 0.7 else str(rng.choice(["craft", "build"]))
            evs.append(ev("action", t, 0, agent=a, task=task, dur=int(rng.integers(1, 5))))
    res = fam(tmp_path, "dol.index", evs, n_null=100)
    assert get(res, "dol.role_entropy").value < 0.3
    assert get(res, "dol.n_roles_effective").value < 1.3
    assert abs(get(res, "dol.gorelick_excess").value) < 0.05


def test_dol_false_positive_rate_and_exclude(tmp_path):
    vals_ex, vals_en = [], []
    for s in range(N_SEEDS_FP):
        rng = np.random.default_rng(500 + s)
        res = fam(tmp_path, "dol.index", action_events(rng, "iid", n_gens=2, seg_per_agent=25), seed=s, n_null=80)
        vals_ex.append(get(res, "dol.gorelick_excess"))
        vals_en.append(get(res, "dol.role_entropy"))
    assert all(m.status == OK for m in vals_ex)
    assert fp_count(vals_ex) <= FP_MAX
    assert fp_count(vals_en) <= FP_MAX
    # exclude_tasks toglie una classe; con una sola classe rimasta e' degenerate
    rng = np.random.default_rng(32)
    evs = action_events(rng, "planted", n_tasks=2)
    res = fam(tmp_path, "dol.index", evs, n_null=20, exclude_tasks=["craft"])
    assert all(m.status == DEGENERATE for m in res)


def test_dol_degenerate_few_agents(tmp_path):
    rng = np.random.default_rng(33)
    res = fam(tmp_path, "dol.index", action_events(rng, "planted", n_agents=3), n_null=10)
    assert len(res) == 4 and all(m.status == DEGENERATE for m in res)


def complementarity_events(rng, mode, n_agents=16, n_ex=200):
    """Ruoli = compito dominante (agenti pari: forage; dispari: craft). planted: scambi solo tra ruoli
    diversi; 'random': coppie uniformi."""
    evs = []
    t = 0
    for a in range(n_agents):
        for k in range(10):
            t += 1
            main = "forage" if a % 2 == 0 else "craft"
            task = main if rng.random() < 0.9 else "explore"
            evs.append(ev("action", t, 0, agent=a, task=task, dur=3))
    for k in range(n_ex):
        if mode == "planted":
            s = int(rng.integers(0, n_agents))
            d = int(rng.choice([x for x in range(n_agents) if x % 2 != s % 2]))
        else:
            s, d = (int(x) for x in rng.choice(n_agents, size=2, replace=False))
        evs.append(ev("interaction", 100 + k, 0, kind=str(rng.choice(["gift", "trade"])), src=s, dst=d))
    return evs


def test_dol_complementarity(tmp_path):
    rng = np.random.default_rng(34)
    pl = get(fam(tmp_path, "dol.complementarity", complementarity_events(rng, "planted"), n_null=200), "dol.complementarity")
    ra = get(fam(tmp_path, "dol.complementarity", complementarity_events(rng, "random"), n_null=200), "dol.complementarity")
    assert pl.value > 0.95 and pl.z > 5 and pl.p < 0.01
    assert pl.meta["excess"] > 0.3
    assert abs(ra.value - ra.null_mean) < 0.1 and ra.p > 0.01
    vals = []
    for s in range(N_SEEDS_FP):
        r = np.random.default_rng(600 + s)
        vals.append(get(fam(tmp_path, "dol.complementarity", complementarity_events(r, "random"), seed=s, n_null=100),
                        "dol.complementarity"))
    assert fp_count(vals) <= FP_MAX
    # senza azioni la famiglia e' saltata (requires action)
    only_i = [ev("interaction", t, 0, kind="gift", src=0, dst=1) for t in range(20)]
    run = write_run(tmp_path / "noact", only_i)
    assert run_family(run, "dol.complementarity")[0].status == SKIPPED


# ---------------------------------------------------------------- welfare.pain
def pain_events(pains_by_agent, cadence=10, n_gens=2, gen_len=100):
    evs = []
    for a, pf in enumerate(pains_by_agent):
        evs.append(ev("birth", 0, 0, agent=a, parents=[]))
        for t in range(cadence, n_gens * gen_len + 1, cadence):
            g = min((t - 1) // gen_len, n_gens - 1)
            evs.append(ev("state", t, g, agent=a, energy=1, integrity=1, pain=float(pf(t)), pleasure=0, reward=0))
    return evs


def test_pain_descriptive_values(tmp_path):
    # agente 0: dolore 1.0 per t<=100, poi 0; agente 1: sempre 0.2
    evs = pain_events([lambda t: 1.0 if t <= 100 else 0.0, lambda t: 0.2])
    res = fam(tmp_path, "welfare.pain", evs, pain_threshold=0.5)
    check_serialisable(res)
    assert get(res, "welfare.pain_mean").value == pytest.approx((100 * 1.0 + 100 * 0.2 + 100 * 0.2) / 400)
    pm = get(res, "welfare.pain_mean")
    assert pm.series[0] == pytest.approx((1.0 + 0.2) / 2) and pm.series[1] == pytest.approx(0.1)
    assert get(res, "welfare.pain_max").value == 1.0
    cum = get(res, "welfare.pain_cum_per_agent")
    assert cum.value == pytest.approx((100.0 + 40.0) / 2)
    assert cum.meta["median"] == pytest.approx(70.0)
    assert get(res, "welfare.pain_cum_per_agent_p95").value == pytest.approx(np.percentile([100.0, 40.0], 95))
    above = get(res, "welfare.pain_time_above")
    assert above.value == pytest.approx(100 / 400) and above.series[0] == pytest.approx(0.5)
    assert above.meta["threshold"] == 0.5
    # soglia piu' bassa
    res2 = fam(tmp_path, "welfare.pain", evs, pain_threshold=0.1)
    assert get(res2, "welfare.pain_time_above").value == pytest.approx(300 / 400)


def test_pain_without_intervals_falls_back(tmp_path):
    one = [ev("state", 5, 0, agent=a, energy=1, integrity=1, pain=0.3 * a, pleasure=0, reward=0) for a in range(3)]
    res = fam(tmp_path, "welfare.pain", one)
    pm = get(res, "welfare.pain_mean")
    assert pm.meta["weighting"] == "observations" and pm.value == pytest.approx(0.3)
    assert get(res, "welfare.pain_max").value == pytest.approx(0.6)
    assert get(res, "welfare.pain_cum_per_agent").status == DEGENERATE
    assert get(res, "welfare.pain_time_above").status == DEGENERATE


# ---------------------------------------------------------------- welfare.avoidance
def harm_events(rng, decaying, n_agents=30, sources=("fire", "salt", "predator"), n_expo=5, T=2000):
    """Per ogni (agente, source) n_expo esposizioni; intensita' = 1 * 0.6**k (decay) o costante
    (+ rumore log-normale). La prima e' first_exposure=True."""
    evs = []
    for a in range(n_agents):
        for sname in sources:
            ts = np.sort(rng.integers(10, T, size=n_expo))
            for k, t in enumerate(ts):
                base = 0.6 ** k if decaying else 1.0
                evs.append(ev("harm", int(t), 0, agent=a, source=sname, intensity=float(base * np.exp(rng.normal(0, 0.25))),
                              dur=3, first_exposure=bool(k == 0)))
    return evs


def test_avoidance_decaying_vs_constant(tmp_path):
    rng = np.random.default_rng(40)
    dec = fam(tmp_path, "welfare.avoidance", harm_events(rng, True), n_null=300)
    con = fam(tmp_path, "welfare.avoidance", harm_events(rng, False), n_null=300)
    check_serialisable(dec)
    d, c = get(dec, "welfare.avoidance_learning"), get(con, "welfare.avoidance_learning")
    assert d.value > 0.4 and d.z > 5 and d.p < 0.01
    assert d.meta["wilcoxon_p"] < 1e-6
    assert abs(c.value) < 0.15 and c.p > 0.01
    assert d.meta["n_pairs"] == 90
    assert d.series is not None and 0 in d.series
    assert get(dec, "welfare.avoidance_learning_rate").status in (OK, DEGENERATE)


def test_avoidance_false_positive_rate(tmp_path):
    vals = []
    for s in range(N_SEEDS_FP):
        rng = np.random.default_rng(700 + s)
        res = fam(tmp_path, "welfare.avoidance", harm_events(rng, False, n_agents=15), seed=s, n_null=200)
        vals.append(get(res, "welfare.avoidance_learning"))
    assert all(m.status == OK for m in vals)
    assert fp_count(vals) <= FP_MAX


def test_avoidance_rate_variant_and_degenerate(tmp_path):
    rng = np.random.default_rng(41)
    # tasso che crolla: molte ri-esposizioni nella prima meta' (tempo 1000), poche nella seconda
    evs = []
    for a in range(30):
        evs.append(ev("harm", 0, 0, agent=a, source="fire", intensity=1.0, dur=1, first_exposure=True))
        for t in rng.integers(1, 1000, size=6):
            evs.append(ev("harm", int(t), 0, agent=a, source="fire", intensity=1.0, dur=1, first_exposure=False))
        for t in rng.integers(1000, 2000, size=1):
            evs.append(ev("harm", int(t), 0, agent=a, source="fire", intensity=1.0, dur=1, first_exposure=False))
    evs.append(ev("census", 2000, 0, n_alive=30))
    res = fam(tmp_path, "welfare.avoidance", evs, n_null=300)
    r = get(res, "welfare.avoidance_learning_rate")
    assert r.status == OK and r.value > 0.6 and r.p < 0.01 and r.meta["wilcoxon_p"] < 0.01
    # intensita' costanti -> riduzione dell'intensita' ~0
    assert abs(get(res, "welfare.avoidance_learning").value) < 1e-9
    # prima esposizione non marcata: coppie escluse -> degenerate
    unflagged = [ev("harm", t, 0, agent=0, source="fire", intensity=1.0, dur=1, first_exposure=False) for t in (1, 5, 9)]
    res2 = fam(tmp_path, "welfare.avoidance", unflagged)
    assert all(m.status == DEGENERATE for m in res2)
    res3 = fam(tmp_path, "welfare.avoidance", unflagged, require_flagged_first=False)
    assert get(res3, "welfare.avoidance_learning").status == OK


# ---------------------------------------------------------------- welfare.care
def care_events(rng, p_injured, n_agents=20, T=3000, n_care=300, block=500):
    """integrity di ciascun agente cambia ogni 100 tick (uniforme [0,1]); i feriti sono il 20% piu'
    basso. Le cure vanno a un ferito con prob. p_injured (se ce n'e' uno), altrimenti a caso."""
    evs = []
    integ = {}
    for t in range(0, T + 1, 100):
        for a in range(n_agents):
            v = float(rng.random())
            integ[(a, t)] = v
            evs.append(ev("state", t, 0, agent=a, energy=1, integrity=v, pain=0, pleasure=0, reward=0))
    thr = np.quantile(list(integ.values()), 0.2)
    for t in np.sort(rng.integers(1, T, size=n_care)):
        t0 = (int(t) // 100) * 100
        s = int(rng.integers(0, n_agents))
        inj = [a for a in range(n_agents) if integ[(a, t0)] <= thr and a != s]
        if inj and rng.random() < p_injured:
            d = int(rng.choice(inj))
        else:
            d = int(rng.choice([x for x in range(n_agents) if x != s]))
        evs.append(ev("interaction", int(t), 0, kind="care", src=s, dst=d))
    return evs


def test_care_of_injured_planted_vs_random(tmp_path):
    rng = np.random.default_rng(50)
    pl = get(fam(tmp_path, "welfare.care", care_events(rng, 0.7), n_null=200), "welfare.care_of_injured")
    ra = get(fam(tmp_path, "welfare.care", care_events(rng, 0.0), n_null=200), "welfare.care_of_injured")
    assert pl.status == OK and pl.value > 2.5 and pl.z > 4 and pl.p < 0.01
    assert pl.meta["hit_share"] > 0.5
    assert 0.5 < ra.value < 1.8 and ra.p > 0.01
    assert pl.meta["n_events"] > 200 and 0.0 <= pl.meta["injury_threshold"] <= 1.0


def test_care_false_positive_rate_and_degenerate(tmp_path):
    vals = []
    for s in range(N_SEEDS_FP):
        rng = np.random.default_rng(800 + s)
        res = fam(tmp_path, "welfare.care", care_events(rng, 0.0, n_care=200), seed=s, n_null=100)
        vals.append(get(res, "welfare.care_of_injured"))
    assert all(m.status == OK for m in vals)
    assert fp_count(vals) <= FP_MAX
    # nessuna cura -> degenerate
    evs = [ev("state", t, 0, agent=a, energy=1, integrity=0.5, pain=0, pleasure=0, reward=0) for a in range(3) for t in (0, 10)]
    evs += [ev("interaction", 5, 0, kind="gift", src=0, dst=1)]
    assert get(fam(tmp_path, "welfare.care", evs), "welfare.care_of_injured").status == DEGENERATE
    # cura solo verso agenti senza state: nessun evento con stato noto
    evs2 = [ev("state", t, 0, agent=a, energy=1, integrity=0.5, pain=0, pleasure=0, reward=0) for a in range(3) for t in (0, 10)]
    evs2 += [ev("interaction", 5 + k, 0, kind="care", src=0, dst=99) for k in range(15)]
    assert get(fam(tmp_path, "welfare.care", evs2), "welfare.care_of_injured").status == DEGENERATE


# ---------------------------------------------------------------- welfare.pain_task_switch
def switch_events(rng, coupled, n_agents=12, n_windows=30, W=100):
    """Per (agente, finestra): dolore uniforme; 4 segmenti; se coupled e dolore>0.5 cambia compito
    con prob. 0.9 altrimenti 0.15; se non coupled la prob. e' 0.5 indipendente dal dolore."""
    evs = []
    tasks = ["forage", "craft", "build"]
    for a in range(n_agents):
        cur = tasks[a % 3]
        for w in range(n_windows):
            pain = float(rng.random())
            evs.append(ev("state", w * W + 50, w // 15, agent=a, energy=1, integrity=1, pain=pain, pleasure=0, reward=0))
            p_sw = (0.9 if pain > 0.5 else 0.15) if coupled else 0.5
            switch_here = rng.random() < p_sw
            for k in range(4):
                if k == 2 and switch_here:
                    cur = str(rng.choice([x for x in tasks if x != cur]))
                evs.append(ev("action", w * W + 10 + 20 * k, w // 15, agent=a, task=cur, dur=10))
    return evs


def test_pain_task_switch_planted_vs_null(tmp_path):
    rng = np.random.default_rng(60)
    pl = get(fam(tmp_path, "welfare.pain_task_switch", switch_events(rng, True), window=100, n_null=300), "welfare.pain_task_switch")
    nu = get(fam(tmp_path, "welfare.pain_task_switch", switch_events(rng, False), window=100, n_null=300), "welfare.pain_task_switch")
    assert pl.status == OK and pl.value > 0.4 and pl.z > 5 and pl.p < 0.01
    assert abs(nu.value) < 0.2 and nu.p > 0.005
    assert pl.meta["warning"].startswith("proxy debole")
    assert set(pl.series) == {0, 1}


def test_pain_task_switch_false_positives_and_degenerate(tmp_path):
    vals = []
    for s in range(N_SEEDS_FP):
        rng = np.random.default_rng(900 + s)
        res = fam(tmp_path, "welfare.pain_task_switch", switch_events(rng, False, n_agents=8, n_windows=20),
                  seed=s, window=100, n_null=100)
        vals.append(get(res, "welfare.pain_task_switch"))
    assert all(m.status == OK for m in vals)
    assert fp_count(vals) <= FP_MAX
    # dolore costante -> degenerate
    evs = [ev("state", w * 100 + 50, 0, agent=a, energy=1, integrity=1, pain=0.2, pleasure=0, reward=0)
           for a in range(5) for w in range(10)]
    evs += [ev("action", w * 100 + 10 + 20 * k, 0, agent=a, task="forage" if k % 2 else "craft", dur=5)
            for a in range(5) for w in range(10) for k in range(3)]
    assert get(fam(tmp_path, "welfare.pain_task_switch", evs), "welfare.pain_task_switch").status == DEGENERATE


def test_all_families_registered_and_names_unique(tmp_path):
    fams = {"coop.outcomes", "coop.tasks", "coop.network", "coop.sanction", "dol.index", "dol.complementarity",
            "welfare.pain", "welfare.avoidance", "welfare.care", "welfare.pain_task_switch"}
    assert fams <= set(METRICS)
    rng = np.random.default_rng(70)
    evs = (outcomes_events(rng, [0.1] * 6, noise=0.05, n_gens=2) + action_events(rng, "planted", n_agents=6, n_gens=2)
           + task_events(rng, 0.8, 0.5, 2.0, 1.0, n=60, n_gens=2))
    run = write_run(tmp_path / "all", evs)
    res = run_metrics(run, sorted(fams), seed=1)
    for name, mv in res.items():
        assert mv.status in (OK, DEGENERATE, SKIPPED), (name, mv.status, mv.note)
        mv.to_dict()
    assert res["dol.gorelick"].status == OK and res["coop.efficiency"].status == OK
    assert "welfare.avoidance" in res or any(m.status == SKIPPED for m in res.values())


def test_double_edge_swap_preserves_degrees_and_simple_graph():
    import networkx as nx

    from emergence.metrics.social import _double_edge_swap
    rng = np.random.default_rng(80)
    G = nx.gnp_random_graph(25, 0.25, seed=3)
    edges = list(G.edges())
    new = _double_edge_swap(edges, rng, 200, 4000)
    H = nx.Graph(new)
    assert all(H.degree(v) == G.degree(v) for v in G.nodes())
    assert len(new) == len(edges) == len({frozenset(e) for e in new})
    assert all(a != b for a, b in new)
    assert {frozenset(e) for e in new} != {frozenset(e) for e in edges}
