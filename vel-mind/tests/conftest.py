import pytest

from velmind.lexicon import Lexicon
from velmind.schema import ActionSpace, IntentSpec, ParamSpec

CONCEPTS = (
    [f"terrain/{n}" for n in ("water", "rock", "cave", "soil", "mud")]
    + [f"substance/s{i}" for i in range(8)]
    + [f"entity/{n}" for n in ("vel", "predator", "herbivore", "plant")]
    + ["object/stone", "object/fruit", "object/stick"]
    + [f"intero/{n}" for n in ("energy", "salt", "integrity", "temp")]
    + ["intent/move", "intent/eat", "intent/take", "intent/rest", "intent/drop"]
    + ["sky/sun", "sky/moon1", "sky/moon2", "cell/depth", "attr/entity_id"]
)


def make_space(max_refs: int = 8) -> ActionSpace:
    return ActionSpace(
        intents=(
            IntentSpec("intent/move", (ParamSpec("dir", "choice", n=8),)),
            IntentSpec("intent/eat", (ParamSpec("target", "percept"),)),
            IntentSpec("intent/take", (ParamSpec("target", "percept"), ParamSpec("item", "concept", options=("object/stone", "object/fruit")))),
            IntentSpec("intent/rest"),
            IntentSpec("intent/drop", (ParamSpec("item", "concept", options=("object/stone", "object/stick")),)),
        ),
        max_refs=max_refs,
    )


@pytest.fixture
def lexicon():
    return Lexicon.generate(CONCEPTS, seed=11)


@pytest.fixture
def space():
    return make_space()
