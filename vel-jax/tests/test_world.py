"""Test di equivalenza puntuale con vel-world (le parti deterministiche) e di
coerenza del tick JAX. Il confronto dinamico completo è in veljax.difftest."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vel.config import WorldConfig
from vel.world import STAGES, VelWorld

from veljax import statics as S
from veljax import info as INFO
from veljax.climate import sky, temperature_field
from veljax.percept import CHEM_KINDS, perceive
from veljax.rollout import make_runner
from veljax.spatial import box_grid, rank_within_groups
from veljax.world import Actions, make_step

CFG = WorldConfig(seed=3).replace(**{"terrain.size": 96, "species.max_population": 128,
                                     "ecology.herbivore_init": 200, "ecology.herbivore_max": 1000,
                                     "ecology.predator_init": 16, "ecology.predator_max": 40})


@pytest.fixture(scope="module")
def built():
    w = VelWorld(CFG)
    st, s = S.from_velworld(VelWorld(CFG), 30)
    return w, st, s


def test_initial_state_matches(built):
    w, st, s = built
    np.testing.assert_array_equal(np.asarray(s.vel.alive), w.alive)
    np.testing.assert_array_equal(np.asarray(s.vel.y), w.y)
    np.testing.assert_allclose(np.asarray(s.vel.genome), w.genome, atol=1e-6)
    np.testing.assert_allclose(np.asarray(s.plants), w.eco.plants, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(s.herb.alive), w.eco.herb.alive)


def test_sky_and_temperature_match(built):
    w, st, s = built
    for tick in (0, 16, 777, 64 * 45 + 13, 64 * 200):
        ref = w.sky.state(tick)
        sk = sky(CFG, st, tick)
        assert abs(float(sk.sun_elevation) - ref.sun_elevation) < 1e-4
        assert abs(float(sk.light) - ref.light) < 1e-4
        assert int(sk.season) == ref.season
        hum = w.climate.humidity(ref, tick / CFG.time.ticks_per_year)
        assert abs(float(sk.humidity) - hum) < 1e-4
    ref = w.sky.state(0)
    np.testing.assert_allclose(np.asarray(temperature_field(CFG, st, sky(CFG, st, 0))),
                               w.climate.temperature_field(ref), atol=1e-3)


def test_box_grid_matches_numpy():
    from vel.spatial import box_sum, integral
    rng = np.random.default_rng(0)
    g = rng.random((20, 20))
    G = np.asarray(box_grid(jnp.asarray(g), 3, 2))
    S_ = integral(g)
    for yy in range(-2, 22):
        for xx in range(-2, 22):
            ref = box_sum(S_, np.array([yy]), np.array([xx]), 3)[0]
            assert abs(G[yy + 2, xx + 2] - ref) < 1e-4


def test_rank_within_groups():
    group = jnp.array([5, 5, 2, 5, 2, 7])
    prio = jnp.array([3, 0, 4, 1, 2, 5])
    active = jnp.array([True, True, True, True, True, False])
    r = np.asarray(rank_within_groups(group, prio, active, 10))
    assert r[1] == 0 and r[3] == 1 and r[0] == 2
    assert r[4] == 0 and r[2] == 1


def test_sequential_eating_is_exact(built):
    """Tre Vel nella stessa cella con 0.10 di carne: il primo prende 0.06; restano 0.04,
    non più > 0.05, quindi gli altri due mangiano piante (0.06 ciascuno) — come
    l'esecuzione sequenziale di VelWorld._do_eat in qualunque ordine."""
    w, st, s = built
    v = s.vel
    idx = np.flatnonzero(np.asarray(v.alive))[:3]
    yy, xx = int(v.y[idx[0]]), int(v.x[idx[0]])
    v = v.replace(y=v.y.at[idx].set(yy), x=v.x.at[idx].set(xx), energy=v.energy.at[idx].set(0.3))
    s2 = s.replace(vel=v, meat=s.meat.at[yy, xx].set(0.10), plants=s.plants.at[yy, xx].set(1.0))
    N = v.alive.shape[0]
    act = Actions.none(N).replace(decide=jnp.zeros(N, bool).at[idx].set(True),
                                  intent=jnp.full(N, 1, jnp.int32).at[idx].set(2))
    out = jax.jit(make_step(CFG))(st, s2, act, jax.random.PRNGKey(1), jnp.int32(1))
    taken_meat = 0.10 - float(out.state.meat[yy, xx])
    assert abs(taken_meat - 0.06) < 1e-5
    took_plant = 1.0 - float(out.state.plants[yy, xx])
    assert took_plant >= 0.12 - 1e-5  # più l'eventuale morso degli erbivori


def test_runner_is_finite_and_population_lives():
    st, s = S.build_batch(CFG, [3, 4], 8)
    run = make_runner(CFG)
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    s, keys, summ = run(st, s, keys, 0, 6)
    assert np.all(np.asarray(summ.alive)[-1] > 0)
    assert np.isfinite(np.asarray(s.vel.energy)).all()
    assert np.asarray(summ.births)[-1].min() >= 24


def _running_world(cfg, ticks):
    from vel.policy import ScriptedPolicy, run_policy
    w = VelWorld(cfg)
    run_policy(w, lambda sp, aid: ScriptedPolicy(sp, seed=aid), ticks)
    return w


@pytest.fixture(scope="module")
def running():
    """Mondo numpy dopo 12 giorni di politica scritta: larve, parenti, depositi consumati."""
    w = _running_world(CFG, 64 * 12)
    st, s = S.from_velworld(w, 8, any_tick=True)
    return w, st, s


def test_percepts_match_velworld_exactly(running):
    """La percezione JAX coincide con VelWorld._observe_one su un'istantanea a metà corsa:
    lista chimica (depositi inclusi), Vel percepiti con l'attributo kin, predatore più
    vicino (raggio di sentinella), contenuto della cella."""
    w, st, s = running
    p = jax.tree.map(np.asarray, jax.jit(lambda a, b: perceive(CFG, a, b))(st, s))
    obs = w.observe()
    slot_of = {int(w.aid[i]): i for i in np.flatnonzero(w.alive)}
    n_cache = n_kin = n_pred = 0
    for aid, o in obs.items():
        i = slot_of[aid]
        ref_chem = sorted((q.kind, round(q.distance, 4), round(q.magnitude, 4)) for q in o.percepts if q.sense == "chem")
        k = p.chem_kind[i]
        got_chem = sorted((CHEM_KINDS[k[j]], round(float(p.chem_dist[i, j]), 4), round(float(p.chem_mag[i, j]), 4))
                          for j in range(10) if k[j] >= 0)
        assert got_chem == ref_chem, (aid, got_chem, ref_chem)
        n_cache += sum(1 for c in ref_chem if c[0].startswith("resource/cache"))
        ref_vel = sorted((round(q.distance, 4), q.attrs["kin"], q.attrs["stage"]) for q in o.percepts
                         if q.kind == "entity/vel")
        vv = p.vel_valid[i]
        st_names = tuple(f"stage/{x}" for x in STAGES)
        got_vel = sorted((round(float(p.vel_dist[i, j]), 4), bool(p.vel_kin[i, j]), st_names[p.vel_stage[i, j]])
                         for j in range(10) if vv[j])
        assert got_vel == ref_vel, (aid, got_vel, ref_vel)
        n_kin += sum(1 for v_ in ref_vel if v_[1])
        preds = [q.distance for q in o.percepts if q.kind == "entity/predator" and q.distance and q.distance > 0]
        assert bool(p.pred_valid[i]) == bool(preds), aid
        if preds:
            assert abs(float(p.pred_dist[i]) - min(preds)) < 1e-4
            n_pred += 1
        assert abs(float(p.cell_cache_food[i]) - o.cell["cache_food"]) < 1e-6
        assert abs(float(p.cell_cache_salt[i]) - o.cell["cache_salt"]) < 1e-6
        assert abs(float(p.cache_radius[i]) - float(w.cache_radius[i])) < 1e-4
        assert abs(float(p.sentinel_radius[i]) - float(w.sentinel_radius[i])) < 1e-4
    # il test deve aver esercitato le parti nuove
    assert n_kin > 0 and n_pred > 0, (n_cache, n_kin, n_pred)


def test_cache_table_matches_velworld_refill():
    """Depositi: stesso numero attivo, scadenza e rifornimento giornaliero; chiave dedicata
    (le posizioni non dipendono dalle azioni)."""
    st, s = S.build(CFG, 12)
    K = INFO.n_caches(CFG)
    assert K >= 1 and int(s.cache_live.sum()) == K
    w = VelWorld(CFG)
    assert sorted(zip(np.asarray(s.cache_y).tolist(), np.asarray(s.cache_x).tolist())) == sorted(
        (c["y"], c["x"]) for c in w.caches)
    stb, sb = jax.tree.map(lambda a: a[None], (st, s))
    run = make_runner(CFG)
    outs = []
    for seed in (2, 9):
        sb2, _, _ = run(stb, sb, jax.random.split(jax.random.PRNGKey(seed), 1), 0, 8)
        outs.append(jax.tree.map(lambda a: np.asarray(a[0]), sb2))
    a, b = outs
    assert int(a.cache_count) > K                       # ci sono stati rifornimenti
    assert int(a.cache_live.sum()) == K
    np.testing.assert_array_equal(a.cache_y, b.cache_y)  # stesse posizioni con dinamiche diverse
    np.testing.assert_array_equal(a.cache_x, b.cache_x)
    live = a.cache_live
    assert (a.cache_expire[live] > 64 * 8 - 1).all()
    grid = np.where(a.cache_kind == 1, a.cache_salt[a.cache_y, a.cache_x], a.cache_food[a.cache_y, a.cache_x])
    assert (grid[live] <= a.cache_stock0[live] * 2 + 1e-5).all()


def _place(s, idx, yy, xx, **kw):
    v = s.vel
    v = v.replace(y=v.y.at[idx].set(yy), x=v.x.at[idx].set(xx), **{k: getattr(v, k).at[idx].set(val)
                                                                   for k, val in kw.items()})
    return s.replace(vel=v)


def test_eat_takes_cache_first(built):
    w, st, s = built
    v = s.vel
    i = int(np.flatnonzero(np.asarray(v.alive))[0])
    yy, xx = int(v.y[i]), int(v.x[i])
    s2 = _place(s, jnp.array([i]), yy, xx, energy=jnp.array([0.3]))
    s2 = s2.replace(cache_food=s2.cache_food.at[yy, xx].set(1.0), meat=s2.meat.at[yy, xx].set(1.0))
    N = v.alive.shape[0]
    act = Actions.none(N).replace(decide=jnp.zeros(N, bool).at[i].set(True), intent=jnp.full(N, 1, jnp.int32).at[i].set(2))
    out = jax.jit(make_step(CFG))(st, s2, act, jax.random.PRNGKey(1), jnp.int32(1))
    assert abs(float(out.state.cache_food[yy, xx]) - 0.85) < 1e-5
    assert abs(float(out.state.meat[yy, xx]) - float(s2.meat[yy, xx])) < 0.2  # carne non mangiata dal Vel
    assert float(out.agents.ate_cache[i]) > 0


def _hunt_setup(st, s, cells):
    """Un grande erbivoro isolato e cacciatori adulti nelle celle date (offset dalla preda)."""
    v, h = s.vel, s.herb
    walk = np.asarray(st.land_walkable)
    n = walk.shape[0]
    ys, xs = np.nonzero(walk[4:-4, 4:-4])
    cand = [(y + 4, x + 4) for y, x in zip(ys, xs) if all(walk[y + 4 + dy, x + 4 + dx] for dy, dx in cells)]
    py, px = cand[len(cand) // 2]
    j = 0
    h = h.replace(alive=h.alive.at[:].set(False).at[j].set(True), large=h.large.at[j].set(True),
                  y=h.y.at[j].set(py), x=h.x.at[j].set(px), energy=h.energy.at[j].set(5.0))
    adults = np.flatnonzero(np.asarray(v.alive))[:len(cells)]
    s = s.replace(herb=h, pred=s.pred.replace(alive=jnp.zeros_like(s.pred.alive)))
    s = _place(s, jnp.asarray(adults), jnp.asarray([py + c[0] for c in cells]), jnp.asarray([px + c[1] for c in cells]),
               age=jnp.full(len(cells), 64 * 400), energy=jnp.full(len(cells), 1.5),
               genome=s.vel.genome[adults].at[:, :].set(0.9))
    return s, adults, (py, px)


@pytest.mark.parametrize("cells,expect", [(((1, 0), (-1, 1)), True), (((0, 1), (0, 1)), False), (((1, 0),), False)])
def test_pincer_hunt_needs_two_distinct_cells(built, cells, expect):
    from veljax.world import HUNT
    w, st, s = built
    s, adults, (py, px) = _hunt_setup(st, s, cells)
    N = s.vel.alive.shape[0]
    act = Actions.none(N).replace(decide=jnp.zeros(N, bool).at[adults].set(True),
                                  intent=jnp.full(N, 1, jnp.int32).at[adults].set(HUNT))
    step = jax.jit(make_step(CFG))
    wins = 0
    for k in range(30):
        out = step(st, s, act, jax.random.PRNGKey(k), jnp.int32(1))
        wins += int(not bool(out.state.herb.alive[0]))
    assert (wins > 0) == expect, wins


def test_feed_only_kin_larvae(running):
    from veljax.world import FEED, LARVA, stages
    w, st, s = running
    stg = np.asarray(stages(CFG, s.vel))
    v = s.vel
    alive = np.asarray(v.alive)
    larvae = np.flatnonzero(alive & (stg == LARVA))
    assert len(larvae) > 0
    o = int(larvae[0])
    adults = np.flatnonzero(alive & (stg >= 2))
    kin = np.asarray(INFO.is_kin(v, jnp.asarray(adults), jnp.full(len(adults), o)))
    assert kin.any() and (~kin).any()
    a_kin, a_non = int(adults[kin][0]), int(adults[~kin][0])
    oy, ox = int(v.y[o]), int(v.x[o])
    res = {}
    for a in (a_kin, a_non):
        s2 = _place(s, jnp.array([a]), oy, ox, energy=jnp.array([1.5]))
        p = perceive(CFG, st, s2)
        assert o in np.asarray(p.vel_slot[a])            # la larva è percepita (bersaglio = slot)
        slot = o
        N = v.alive.shape[0]
        act = Actions.none(N).replace(decide=jnp.zeros(N, bool).at[a].set(True),
                                      intent=jnp.full(N, 1, jnp.int32).at[a].set(FEED),
                                      target=jnp.full(N, -1, jnp.int32).at[a].set(slot))
        out = jax.jit(make_step(CFG))(st, s2, act, jax.random.PRNGKey(0), jnp.int32(w.tick + 1))
        res[a] = float(out.agents.care[a])
    assert res[a_kin] > 0 and res[a_non] == 0, res
