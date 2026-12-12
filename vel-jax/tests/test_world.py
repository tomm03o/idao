"""Test di equivalenza puntuale con vel-world (le parti deterministiche) e di
coerenza del tick JAX. Il confronto dinamico completo è in veljax.difftest."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vel.config import WorldConfig
from vel.world import VelWorld

from veljax import statics as S
from veljax.asym import AsymConfig, apply_to_statics
from veljax.climate import sky, temperature_field
from veljax.percept import perceive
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


def test_asym_blooms_spawn_and_are_perceived():
    ac = AsymConfig.asymmetric(blooms_per_day=4.0)
    st, s = S.build(CFG, 8)
    st, s = apply_to_statics(ac, st, s)
    stb, sb = jax.tree.map(lambda a: a[None], (st, s))
    run = make_runner(CFG, asym=ac)
    sb, _, summ = run(stb, sb, jax.random.split(jax.random.PRNGKey(2), 1), 0, 3)
    s1 = jax.tree.map(lambda a: a[0], sb)
    assert float(s1.bloom.sum()) > 0
    p = perceive(CFG, st, s1, ac)
    assert p.chem_kind.shape[1] == 10
