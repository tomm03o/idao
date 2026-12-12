import pytest

from test_learning_common import rec
from velmind.learning.grounding import CONTRADICTED, GROUNDED, UNVERIFIABLE, GroundingFilter
from velmind.schema import GroundTruth


def gt(tick, *facts):
    return GroundTruth(tick=tick, facts=list(facts))


def make_filter(**kw):
    f = GroundingFilter(**kw)
    f.add(gt(0, ("food/1", "at", "cell/3"), ("water", "at", "cell/9")))
    f.add(gt(1, ("food/1", "at", "cell/4"), ("water", "at", "cell/9")))
    f.add(gt(2, ("food/1", "at", "cell/5"), ("water", "at", "cell/9")))
    return f


def test_verdicts_with_closed_and_open_relations_and_tolerance():
    f = make_filter(closed_relations={"at"})
    assert f.verify_claim(("food/1", "at", "cell/3"), 0) == GROUNDED
    assert f.verify_claim(("food/1", "at", "cell/3"), 1) == CONTRADICTED  # chiusa, e il cibo si è mosso
    f2 = make_filter(closed_relations={"at"}, time_tolerance=1)
    assert f2.verify_claim(("food/1", "at", "cell/3"), 1) == GROUNDED  # tolleranza temporale
    f3 = make_filter()  # nessuna relazione chiusa -> non verificabile
    assert f3.verify_claim(("food/1", "at", "cell/77"), 1) == UNVERIFIABLE
    # nessuna verità registrata: mai "contraddetta"
    assert make_filter(closed_relations={"at"}).verify_claim(("x", "at", "y"), 500) == UNVERIFIABLE


def test_filter_drops_decisions_at_tainted_ticks_and_keeps_traceable_ones():
    f = make_filter(closed_relations={"at"})
    r = rec(
        t0=0,
        t1=2,
        lines=["l0", "l1", "l2"],
        decisions=[(0, "d_true"), (1, "d_lie"), (2, "d_plain")],
        claims=[("food/1", "at", "cell/3"), ("food/1", "at", "cell/99")],
        claim_ticks=[0, 1],
    )
    g = f.filter_record(r)
    assert g.verdicts == [GROUNDED, CONTRADICTED]
    assert [d for _, d in g.record.decisions] == ["d_true", "d_plain"]  # la bugia cade, l'azione senza claim resta
    assert g.dropped_decisions == 1 and g.dropped_lines == 0
    assert g.grounded_fraction == 0.5
    assert g.record.claims == [("food/1", "at", "cell/3")]
    assert g.stats.n_contradicted == 1 and g.stats.n_grounded == 1


def test_strict_requires_evidence_and_threshold_and_line_dropping():
    f = make_filter(closed_relations={"at"}, keep_unclaimed_decisions=False, drop_lines_on_taint=True, min_grounded_fraction=0.6)
    r = rec(
        t0=0,
        t1=2,
        lines=["l0", "l1", "l2"],
        decisions=[(0, "d0"), (1, "d1"), (2, "d2")],
        claims=[("water", "at", "cell/9"), ("food/1", "at", "cell/0")],
        claim_ticks=[0, 1],
    )
    g = f.filter_record(r)
    assert [d for _, d in g.record.decisions] == ["d0"]
    assert g.record.lines == ["l0", "l2"]  # riga del tick contaminato rimossa
    assert not g.kept  # 0.5 < 0.6
    assert f.filter_records([r]) == []


def test_claims_without_ticks_use_whole_window_and_taint_everything_if_false():
    f = make_filter(closed_relations={"at"})
    ok = rec(t0=0, t1=2, decisions=[(1, "a")], claims=[("food/1", "at", "cell/5")])  # vera al tick 2
    assert f.filter_record(ok).verdicts == [GROUNDED]
    bad = rec(t0=0, t1=2, decisions=[(1, "a")], claims=[("food/1", "at", "cell/42")])
    gb = f.filter_record(bad)
    assert gb.verdicts == [CONTRADICTED] and gb.record.decisions == []


def test_world_records_pass_untouched_and_stats_precision_recall():
    f = make_filter(closed_relations={"at"})
    w = rec(source="world", lines=["x"], t0=0, t1=2)
    g = f.filter_record(w)
    assert g.record == w and g.kept and f.stats.n_claims == 0
    r1 = rec(t0=0, t1=2, decisions=[(0, "a")], claims=[("water", "at", "cell/9"), ("food/1", "at", "cell/3")], claim_ticks=[0, 0])
    r2 = rec(t0=0, t1=2, decisions=[(1, "a")], claims=[("food/1", "at", "cell/0")], claim_ticks=[1])
    f.filter_record(r1)
    f.filter_record(r2)
    s = f.stats
    assert (s.n_claims, s.n_grounded, s.n_contradicted) == (3, 2, 1)
    assert s.precision == pytest.approx(2 / 3) and s.hard_precision == pytest.approx(2 / 3)
    # fatti veri distinti nelle finestre: water@9, food@3, food@4, food@5 = 4 per ciascun record valutato
    assert s.n_facts_window == 8 and s.n_facts_covered == 2 + 0
    assert s.recall == pytest.approx(2 / 8)


def test_history_pruning_and_idempotent_add():
    f = GroundingFilter(max_history=2)
    for t in range(5):
        f.add(gt(t, ("a", "b", str(t))))
    f.add(gt(4, ("a", "b", "4")))
    assert sorted(f._facts) == [3, 4]
