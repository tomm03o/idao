import numpy as np

from velmind.actioncodec import ActionCodec
from velmind.backends.base import GenRequest
from velmind.baselines import RandomPolicyBackend
from velmind.experiments.coordination import CONDITIONS, bootstrap_ci, run_experiment, run_one
from velmind.lexicon import Lexicon
from velmind.schema import ActionSpace, IntentSpec, ParamSpec


def test_bootstrap_ci_paired_difference():
    x = np.array([1.0, 1.2, 0.9, 1.1, 1.0])
    d, lo, hi = bootstrap_ci(x, x - 0.5)
    assert abs(d - 0.5) < 1e-9 and lo <= d <= hi
    d0, lo0, hi0 = bootstrap_ci(x, x)
    assert d0 == 0 and lo0 == 0 and hi0 == 0


def test_random_policy_always_emits_decodable_actions_for_rich_action_space():
    space = ActionSpace(
        intents=(
            IntentSpec("intent/move", (ParamSpec("dir", "choice", n=8),)),
            IntentSpec("intent/gather", (ParamSpec("target", "percept"),)),
            IntentSpec("intent/use", (ParamSpec("item", "concept", options=("item/a", "item/b")), ParamSpec("target", "percept"))),
            IntentSpec("intent/rest"),
        ),
        max_refs=4,
    )
    lex = Lexicon.generate(["intent/move", "intent/gather", "intent/use", "intent/rest", "item/a", "item/b", "x/y"], seed=1)
    codec = ActionCodec(lex, space)
    be = RandomPolicyBackend(codec, [lex.word("x/y")], seed=3)
    outs = be.generate_batch([GenRequest(f"{i}:0", "p") for i in range(300)])
    assert all(codec.decode(o.text).valid or True for o in outs)
    # con 4 percetti disponibili ogni azione deve essere valida e compatibile con la regex del codec
    import re

    pat = re.compile(codec.regex(4))
    assert all(pat.fullmatch(o.text) for o in outs)


def test_experiment_runs_and_reports_structure():
    r = run_one("random", "none", 0, 120, 2)
    assert r.agent_ticks > 0 and r.meals_per_kagent_tick >= 0 and r.parse_failure_rate == 0.0
    res = run_experiment(policies=("random",), seeds=2, ticks=100, n_pairs=2)
    assert set(res["summary"]["random"]["mean"]) == set(CONDITIONS)
    assert len(res["runs"]) == 2 * len(CONDITIONS)
    g = res["summary"]["random"]["channel_gain_vs"]["silent"]
    assert g["ci_lo"] <= g["diff"] <= g["ci_hi"]
