from helpers import ev, small_world
from veldash.aggregate import Binner, RunAggregator


def test_population_lineages_and_causes():
    a = RunAggregator(world_size=64, ticks_per_day=64)
    a.feed(small_world())
    s = a.snapshot()
    assert s["population"]["births"] == 6 and s["population"]["founders"] == 6
    assert s["population"]["deaths"] == 1 and s["deaths"] == {"starvation": 1}
    assert s["population"]["alive"] == 5
    by = {l["id"]: l for l in s["lineages"]}
    assert by[0]["births"] == 3 and by[0]["deaths"] == 1 and by[0]["alive"] == 2
    assert s["interactions"] == {"gift": 1, "attack": 1}
    assert s["now"]["pain"]["n"] == 5
    assert s["map"]["alive"] and s["map"]["death_marks"][0][2] == "starvation"


def test_binner_coarsening_conserves_sum_and_count():
    b = Binner(width=1, max_bins=50)
    total = 0
    for t in range(0, 5000, 3):
        b.add("x", t, 2.0)
        total += 2.0
    snap = b.snapshot()
    assert snap["len"] <= 50 + 1 and snap["w"] > 1
    sr = snap["series"]["x"]
    assert abs(sum(sr["sum"]) - total) < 1e-6
    assert sum(sr["n"]) == len(range(0, 5000, 3))


def test_malformed_events_do_not_stop_aggregation():
    a = RunAggregator()
    a.feed([ev("state", 1, 0, agent="x", energy="boom"), {"type": "death", "t": -3, "gen": 0}, ev("birth", 2, 0, agent=1, parents=[]),
            {"type": "census", "t": 5, "gen": 0, "n_alive": float("nan")}, ev("harm", 3, 0, agent=1, source="cold", intensity="?", dur=2, first_exposure=True)])
    s = a.snapshot()
    assert s["population"]["births"] == 1
    assert s["bad_events"] >= 1


def test_listen_trial_pairs_against_factual():
    a = RunAggregator()
    base = dict(context=1, listener=2, utterance=3)
    a.feed([ev("listen_trial", 1, 0, condition="factual", p_action=[1.0, 0.0], **base),
            ev("listen_trial", 1, 0, condition="shuffled", p_action=[0.0, 1.0], **base),
            ev("listen_trial", 1, 0, condition="zeroed", p_action=[1.0, 0.0], **base)])
    s = a.snapshot()["listen"]
    assert s["shuffled"]["tv"] == 1.0 and s["zeroed"]["tv"] == 0.0


def test_laws_chance_level_and_selfpred():
    a = RunAggregator()
    a.feed([ev("law_opportunity", t, 0, law="L", agent=1, exploited=t % 2 == 0, p_chance=0.1) for t in range(1, 21)] +
           [ev("self_prediction", 1, 0, agent=1, target="energy", horizon=4, predicted=0.5, actual=0.6, baseline=0.0)])
    s = a.snapshot()
    assert s["laws"]["L"]["exploited_rate"] == 0.5 and abs(s["laws"]["L"]["chance_rate"] - 0.1) < 1e-9
    assert abs(s["self_prediction"]["energy"]["err"] - 0.1) < 1e-9 and abs(s["self_prediction"]["energy"]["base_err"] - 0.6) < 1e-9
