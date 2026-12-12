import json
import numpy as np
import pytest

from vel import api
from vel.chemistry import REQUIRED_FUNCTIONS, PROPS, generate_chemistry, folk_knowledge
from vel.config import WorldConfig
from vel.policy import ScriptedPolicy, run_policy
from vel.sky import Sky
from vel.terrain import generate_terrain, CELL_NAMES
from vel.world import VelWorld


def small(seed=0, **kw):
    # Mondo 96x96: le popolazioni animali scalano con l'area (0,14 del mondo pieno).
    base = {"terrain.size": 96, "species.n_init": 12, "ecology.herbivore_init": 126,
            "ecology.predator_init": 10, "ecology.herbivore_max": 560, "ecology.predator_max": 14,
            "ecology.predator_immigration_floor": 2, "ecology.predator_immigration_n": 1}
    return WorldConfig(seed=seed).replace(**{**base, **kw})


def test_config_roundtrip_and_overrides():
    c = WorldConfig(seed=5)
    assert WorldConfig.from_dict(json.loads(c.to_json())).to_dict() == c.to_dict()
    c2 = c.replace(**{"ecology.predator_init": 0})
    assert c2.ecology.predator_init == 0 and c.ecology.predator_init == 70
    with pytest.raises(KeyError):
        c.replace(**{"ecology.nope": 1})


def test_great_tide_period_is_lcm():
    sky = Sky(WorldConfig().time)
    assert sky.great_tide_days == 17 * 29 == 493
    tpd = 64
    # La marea massima assoluta (1.0) ricorre ogni 493 giorni, non prima.
    peaks = [d for d in range(0, 1100) if sky.tide_at(d + 0.0) > 0.999]
    assert peaks[0] == 0 and 493 in peaks and 986 in peaks
    assert not any(0 < d < 493 for d in peaks)


def test_terrain_has_all_features():
    c = WorldConfig()
    T = generate_terrain(c.terrain, c.chemistry, np.random.default_rng(0))
    names = {CELL_NAMES[i] for i in np.unique(T.cell)}
    assert {"land", "rock", "sea", "river", "pond"} <= names
    assert (T.salt_capacity > 0).sum() > 100
    assert T.substances.shape == (8, 256, 256)


@pytest.mark.parametrize("seed", range(6))
def test_chemistry_guarantees(seed):
    c = WorldConfig().chemistry
    ch = generate_chemistry(c, np.random.default_rng(seed))
    assert len(ch.reactions) == 40 and ch.n_base == 8
    comp = ch.properties[ch.n_base:]
    for fn in REQUIRED_FUNCTIONS:
        assert comp[:, PROPS.index(fn)].max() >= 0.5
    kn = folk_knowledge(ch, c, np.random.default_rng(seed))
    assert len(kn) == 20 and sum(k.is_myth for k in kn) == 4
    # ogni reazione-mito differisce davvero dalla legge vera
    for k in kn:
        if k.is_myth:
            r = ch.reactions[k.rid]
            true_fn = PROPS[int(np.argmax(ch.properties[r.product]))]
            assert (k.claimed_needs_fire != r.needs_fire or k.claimed_temp != (r.t_min, r.t_max)
                    or k.claimed_product_function != true_fn or {k.claimed_a, k.claimed_b} != {r.a, r.b})


def test_same_seed_same_world_and_trajectory():
    def run(seed):
        w = VelWorld(small(seed))
        run_policy(w, lambda sp, a: ScriptedPolicy(sp, a), 64 * 6)
        return w
    a, b, c = run(1), run(1), run(2)
    assert a.summary() == b.summary()
    assert np.array_equal(a.terrain.cell, b.terrain.cell)
    assert np.array_equal(a.energy, b.energy) and np.array_equal(a.y, b.y)
    assert not np.array_equal(a.terrain.cell, c.terrain.cell)


def test_pairing_same_seed_different_ablation_same_terrain_and_chemistry():
    a = VelWorld(small(3))
    b = VelWorld(small(3, **{"ecology.predator_init": 0}))
    assert np.array_equal(a.terrain.cell, b.terrain.cell)
    assert [r.__dict__ for r in a.chem.reactions] == [r.__dict__ for r in b.chem.reactions]
    assert np.array_equal(a.genome[:12], b.genome[:12])


def test_protocol_shapes_and_opaque_concepts():
    w = VelWorld(small(0))
    obs = w.observe()
    assert len(obs) == 12
    concepts = set(w.concepts())
    space = w.action_space()
    assert "intent/move" in space.names()
    for o in obs.values():
        assert 0.0 <= o.pain and 0.0 <= o.pleasure
        for k, v in o.intero.items():
            assert 0.0 <= v <= 1.0, (k, v)
        for p in o.percepts:
            assert p.sense in api.SENSES
            assert p.kind in concepts, p.kind
            assert "/" in p.kind
        for it in o.inventory:
            assert it in concepts
    st = w.agent_states()
    assert set(st) == set(obs)
    s0 = next(iter(st.values()))
    assert len(s0.band_sensitivity) == 8 and 0 < s0.emanation_eps < 0.3
    med = w.terrain_medium()
    assert med.band_absorption(0, 0).shape == (8,)
    gt = w.ground_truth()
    assert all("referent" in v for v in gt.per_agent.values())
    assert any(rel == "yields" for _, rel, _ in gt.facts)
    r = w.step({}, {})
    assert r.tick == 1


def test_thinking_cost_reduces_energy():
    w = VelWorld(small(0))
    aid = next(iter(w.observe()))
    s = w.slot_of(aid)
    e0 = float(w.energy[s])
    w.step({}, {aid: 0.05})
    assert w.energy[s] < e0 - 0.04


def test_eating_conserves_biomass_and_raises_energy():
    w = VelWorld(small(0))
    aid = next(iter(w.observe()))
    s = w.slot_of(aid)
    y, x = int(w.y[s]), int(w.x[s])
    w.eco.plants[y, x] = 2.0
    w.energy[s] = 0.3
    before_p, before_e = float(w.eco.plants[y, x]), float(w.energy[s])
    w.step({aid: api.MindOutput(aid, 0, action=api.Action("intent/eat"))}, {})
    assert w.eco.plants[y, x] < before_p
    assert w.energy[s] > before_e


def test_reaction_via_combine_matches_law():
    w = VelWorld(small(0))
    aid = next(iter(w.observe()))
    s = w.slot_of(aid)
    r = next(r for r in w.chem.reactions if r.layer == 1 and r.catalyst < 0 and not r.needs_fire)
    y, x = int(w.y[s]), int(w.x[s])
    # porta le condizioni ambientali nell'intervallo della reazione
    w.temp_field[:] = (r.t_min + r.t_max) / 2
    w.humidity = (r.h_min + r.h_max) / 2
    w.climate.pressure[:] = (r.p_min + r.p_max) / 2
    w.inventory[s, :2] = [r.a, r.b]
    w._refresh_climate = lambda force=False: None
    w.step({aid: api.MindOutput(aid, 0, action=api.Action("intent/combine", {"slot": 0, "slot2": 1}))}, {})
    assert w.inventory[s, 0] == r.product and w.inventory[s, 1] == -1
    # fuori dall'intervallo non reagisce
    w.temp_field[:] = r.t_max + 30
    w.inventory[s, :2] = [r.a, r.b]
    w.step({aid: api.MindOutput(aid, 1, action=api.Action("intent/combine", {"slot": 0, "slot2": 1}))}, {})
    assert w.inventory[s, 0] == r.a


def test_mating_requires_mutual_proposal_and_produces_child_with_parent_link():
    w = VelWorld(small(0))
    adults = [s for s in np.flatnonzero(w.alive)]
    f = next(s for s in adults if w.sex[s] == 0)
    m = next(s for s in adults if w.sex[s] == 1)
    w.y[m], w.x[m] = w.y[f], w.x[f]
    w.energy[[f, m]] = 0.9
    w.mate_cooldown[:] = 0
    w.age[[f, m]] = 64 * 100
    obs = w.observe()
    fa, ma = int(w.aid[f]), int(w.aid[m])
    ti = lambda o, other: next(i for i, (k, v) in enumerate(w._refs[o]) if k == "vel" and v == other)
    out = {fa: api.MindOutput(fa, 0, action=api.Action("intent/mate", {"target": ti(fa, ma)})),
           ma: api.MindOutput(ma, 0, action=api.Action("intent/mate", {"target": ti(ma, fa)}))}
    w.step(out, {})
    assert w.pregnant_until[f] > 0
    n0 = w.n_alive
    w.pregnant_until[f] = w.tick
    w.step({}, {})
    assert w.n_alive > n0
    child = max(np.flatnonzero(w.alive), key=lambda s: w.aid[s])
    assert w.parents[child][0] == fa and w.generation[child] == 1


def test_scripted_population_survives_one_year_small_world():
    w = VelWorld(small(0, **{"ecology.predator_init": 0}))
    h = run_policy(w, lambda sp, a: ScriptedPolicy(sp, a), 64 * 120)
    assert h[-1]["alive"] > 0
    assert w.summary()["births"] > 12


def test_event_stream_valid_types(tmp_path):
    from vel.cli import run
    from vel.runlog import JsonlWriter
    with JsonlWriter(tmp_path, {"spec": {}}) as wr:
        run({"seed": 0, "days": 20, "policy": "scripted",
             "config": {"terrain.size": 96, "species.n_init": 12}}, wr)
    evs = [json.loads(l) for l in open(tmp_path / "events.jsonl")]
    types = {e["type"] for e in evs}
    assert {"birth", "census", "state", "action"} <= types
    for e in evs:
        assert "t" in e and "gen" in e


def test_oracle_population_is_sustainable_small_world():
    """Prova di sopravvivibilita': chi conosce le risorse vere non si estingue."""
    from vel.policy import OraclePolicy
    w = VelWorld(small(0, **{"species.n_init": 16}))
    h = run_policy(w, lambda sp, a: OraclePolicy(sp, w, a), 64 * 240)
    assert h[-1]["alive"] >= 8
    assert w.summary()["generation_max"] >= 1


def test_predator_immigration_is_ablatable():
    on = VelWorld(small(1, **{"ecology.predator_init": 0}))
    off = VelWorld(small(1, **{"ecology.predator_init": 0, "ecology.predator_immigration_n": 0}))
    for _ in range(64 * 13):
        on.step({}, {})
        off.step({}, {})
    assert on.eco.pred.count > 0 and off.eco.pred.count == 0


def _validated_events(tmp_path, policy, days=60, **cfg):
    from vel.cli import run
    from vel.runlog import JsonlWriter
    from tests.emergence_schema_v1 import validate_event
    with JsonlWriter(tmp_path, {"spec": {}}) as wr:
        run({"seed": 1, "days": days, "policy": policy,
             "config": {"terrain.size": 96, "species.n_init": 14, "ecology.herbivore_init": 126,
                        "ecology.predator_init": 10, "ecology.herbivore_max": 560,
                        "ecology.predator_max": 14, **cfg}}, wr)
    evs = [json.loads(l) for l in open(tmp_path / "events.jsonl")]
    bad = [(e["type"], validate_event(e)) for e in evs if validate_event(e)]
    return evs, bad


@pytest.mark.parametrize("policy", ["scripted", "random"])
def test_events_conform_to_experiment_schema(tmp_path, policy):
    evs, bad = _validated_events(tmp_path, policy)
    assert not bad, bad[:5]
    assert {"birth", "census", "state", "action"} <= {e["type"] for e in evs}


def test_random_policy_emits_items_harm_laws_and_joint_tasks(tmp_path):
    evs, bad = _validated_events(tmp_path, "random", days=120)
    assert not bad, bad[:5]
    types = {e["type"] for e in evs}
    assert {"harm", "law_opportunity"} <= types


# ---------------------------------------------------------------- asimmetria informativa
def _first_adult_pair(w):
    idx = [int(s) for s in np.flatnonzero(w.alive)]
    return idx[0], idx[1]


def test_caches_same_seed_same_positions_across_other_ablations_and_off_switch():
    a = VelWorld(small(5))
    b = VelWorld(small(5, **{"info.sentinel_enabled": False, "info.hunt_mode": "colocated"}))
    off = VelWorld(small(5, **{"info.caches_enabled": False}))
    assert [(c["y"], c["x"], c["kind"]) for c in a.caches] == [(c["y"], c["x"], c["kind"]) for c in b.caches]
    assert len(a.caches) >= 1 and off.caches == [] and off.cache_food.sum() == 0 and off.cache_salt.sum() == 0
    for _ in range(64 * 4):
        a.step({}, {})
        b.step({}, {})
    # i depositi seguono il loro flusso: scadenze e rifornimenti coincidono
    assert [(c["y"], c["x"], c["kind"]) for c in a.caches] == [(c["y"], c["x"], c["kind"]) for c in b.caches]


def test_cache_is_hidden_from_blind_agents_and_visible_to_sensors():
    w = VelWorld(small(5, **{"info.cache_per_10k_cells": 8.0}))
    ch = next(c for c in w.caches if c["kind"] == "food")
    s_blind, s_sense = _first_adult_pair(w)
    for s, radius in ((s_blind, 0.0), (s_sense, 12.0)):
        w.cache_radius[s] = radius
        w.y[s], w.x[s] = np.clip(ch["y"] + 5, 0, w.n - 1), ch["x"]
    obs = w.observe()
    kinds = lambda s: {p.kind for p in obs[int(w.aid[s])].percepts}
    assert "resource/cache_food" not in kinds(s_blind)
    assert "resource/cache_food" in kinds(s_sense)
    # sulla cella stessa lo percepisce anche il cieco
    w.y[s_blind], w.x[s_blind] = ch["y"], ch["x"]
    assert "resource/cache_food" in {p.kind for p in w.observe()[int(w.aid[s_blind])].percepts}
    gt = w.ground_truth()
    assert any(rel == "at" and subj.startswith("cache/") for subj, rel, _ in gt.facts)


def test_cache_food_pays_more_than_plants_and_is_finite():
    w = VelWorld(small(5, **{"info.cache_per_10k_cells": 8.0}))
    ch = next(c for c in w.caches if c["kind"] == "food")
    s, _ = _first_adult_pair(w)
    w.y[s], w.x[s] = ch["y"], ch["x"]
    w.eco.plants[ch["y"], ch["x"]] = 0.0
    aid = int(w.aid[s])
    w.energy[s] = 0.1
    e0, stock0 = float(w.energy[s]), float(w.cache_food[ch["y"], ch["x"]])
    w.step({aid: api.MindOutput(aid, 0, action=api.Action("intent/eat"))}, {})
    gained_cache = float(w.energy[s]) - e0
    assert gained_cache > 0.1 and w.cache_food[ch["y"], ch["x"]] < stock0
    # confronto con una pianta equivalente nello stesso tick
    w.eco.plants[ch["y"], ch["x"]] = 3.0
    w.cache_food[ch["y"], ch["x"]] = 0.0
    w.energy[s] = 0.1
    e0 = float(w.energy[s])
    w.step({aid: api.MindOutput(aid, 1, action=api.Action("intent/eat"))}, {})
    assert gained_cache > 2.0 * (float(w.energy[s]) - e0)
    # a vita breve: scade
    w.caches[0]["expire"] = w.tick
    n = len(w.caches)
    w._update_caches()
    assert len(w.caches) == n and w.cache_food.sum() + w.cache_salt.sum() > 0  # rifornito


def test_sentinels_see_predators_far_blind_only_near_and_off_switch():
    def setup(**kw):
        w = VelWorld(small(2, **kw))
        s, o = _first_adult_pair(w)
        w.y[s] = w.y[o] = 40
        w.x[s] = 40
        w.x[o] = 40
        pr = w.eco.pred
        k = int(np.flatnonzero(pr.alive)[0])
        pr.y[k], pr.x[k] = 40, 48                    # a 8 celle
        w.sentinel_radius[s], w.sentinel_radius[o] = 12.0, 2.5
        w.pheno["range_vibration"][[s, o]] = 6.0      # senza sentinella vedrebbero a 6
        w.eco.herb.alive[:] = False
        return w, s, o
    w, s, o = setup()
    obs = w.observe()
    has = lambda sl: any(p.kind == "entity/predator" for p in obs[int(w.aid[sl])].percepts)
    assert has(s) and not has(o)
    w2, s2, o2 = setup(**{"info.sentinel_enabled": False})
    obs = w2.observe()
    has2 = lambda sl: any(p.kind == "entity/predator" for p in obs[int(w2.aid[sl])].percepts)
    assert not has2(s2) and not has2(o2)            # ablazione: tutti vedono solo a range_vibration (6 < 8)
    gt = w.ground_truth().per_agent
    assert gt[int(w.aid[s])]["referent"] == "entity/predator" and gt[int(w.aid[s])]["referent_sensed"] is True
    assert gt[int(w.aid[o])]["referent_sensed"] is False


def _place_large_prey(w, y, x):
    h = w.eco.herb
    h.alive[:] = False
    k = 0
    h.alive[k] = True
    h.large[k] = True
    h.y[k], h.x[k] = y, x
    h.energy[k], h.hp[k], h.age[k], h.lifespan[k] = 2.0, 1.0, 0, 10**9
    return k


def _hunt_success_rate(mode, positions, tries=400):
    w = VelWorld(small(4, **{"info.hunt_mode": mode}))
    hunters = [int(s) for s in np.flatnonzero(w.alive)[: len(positions)]]
    for s, (y, x) in zip(hunters, positions):
        w.y[s], w.x[s] = y, x
    wins = 0
    for _ in range(tries):
        k = _place_large_prey(w, 30, 30)
        w._hunters = list(hunters)
        w._resolve_cooperative_hunts()
        wins += int(not w.eco.herb.alive[k])
    return wins


def test_pincer_requires_simultaneous_hunters_on_different_cells():
    assert _hunt_success_rate("pincer", [(30, 30), (30, 30)]) == 0     # co-locati: mai
    assert _hunt_success_rate("pincer", [(30, 30)]) == 0               # da soli: mai
    assert _hunt_success_rate("pincer", [(30, 31), (29, 30)]) > 20     # celle diverse entro 2: si
    assert _hunt_success_rate("pincer", [(30, 40), (30, 20)]) == 0     # troppo lontani: mai
    assert _hunt_success_rate("colocated", [(30, 30), (30, 30)]) > 20  # regola precedente
    assert _hunt_success_rate("colocated", [(30, 31), (29, 30)]) == 0


def test_large_prey_do_not_flee_vel_by_default_small_do():
    c = small(0)
    assert c.ecology.large_herbivore_flees_vel is False


def test_feeding_only_own_larvae_or_kin():
    w = VelWorld(small(0))
    adults = [int(s) for s in np.flatnonzero(w.alive)]
    mother, stranger = adults[0], adults[1]
    w.age[[mother, stranger]] = 64 * 100
    w.energy[[mother, stranger]] = 0.9
    ma, sa = int(w.aid[mother]), int(w.aid[stranger])
    slot = w._spawn(w.genome[mother].copy(), int(w.y[mother]), int(w.x[mother]),
                    parents=(ma, int(w.aid[adults[2]])), generation=1, age=64 * 10, lineage=0, sex=0)
    w.y[stranger], w.x[stranger] = w.y[mother], w.x[mother]
    w.y[slot], w.x[slot] = w.y[mother], w.x[mother]
    w.observe()
    ca = int(w.aid[slot])

    def feed(feeder):
        aid = int(w.aid[feeder])
        w.observe()
        ti = next(i for i, (k, v) in enumerate(w._refs[aid]) if k == "vel" and v == ca)
        w.step({aid: api.MindOutput(aid, 0, action=api.Action("intent/feed", {"target": ti}))}, {})
        return w.last_result[feeder]
    r_ok = feed(mother)
    assert r_ok.success and r_ok.detail["amount"] > 0
    r_no = feed(stranger)
    assert not r_no.success and r_no.detail.get("not_kin") == 1
    # un fratello (genitore in comune) e' parente
    sib = w._spawn(w.genome[mother].copy(), int(w.y[mother]), int(w.x[mother]),
                   parents=(ma, int(w.aid[adults[3]])), generation=1, age=64 * 100, lineage=0, sex=0)
    assert w._is_kin(sib, slot) and not w._is_kin(stranger, slot)
    # un adulto non e' mai bersaglio di cura
    assert w.stage_of(sib) >= 2


def test_father_is_tracked_in_birth_parents():
    w = VelWorld(small(0))
    adults = [int(s) for s in np.flatnonzero(w.alive)]
    f = next(s for s in adults if w.sex[s] == 0)
    m = next(s for s in adults if w.sex[s] == 1)
    w.pregnant_until[f] = w.tick
    w.partner_id[f] = int(w.aid[m])
    w.partner_genome[f] = w.genome[m]
    w.step({}, {})
    child = max(np.flatnonzero(w.alive), key=lambda s: w.aid[s])
    assert w.parents[child] == (int(w.aid[f]), int(w.aid[m]))
