"""Test dei giochi referenziali: contenuto, frase-obiettivo, modalità multi-turno."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from velmind.heads.referential import BOS, N_SPECIAL, ReferentialGame, ToyLanguage, FieldSpec  # noqa: E402

pytestmark = pytest.mark.torch


def test_game_content_ranges_and_vocab():
    g = ReferentialGame(K=4, n_properties=3, grid=3, n_values=3, seed=1)
    assert g.n_fields == 1 + 3 + 2 == 6
    assert g.cards.tolist() == [4, 3, 3, 3, 3, 3]
    assert g.vocab_size == N_SPECIAL + 4 + 9 + 6
    gb = g.sample(500, np.random.default_rng(0))
    assert gb.content.shape == (500, 6) and gb.words.shape == (500, 6) and gb.obs_next.shape == (500,)
    for f in range(6):
        assert gb.content[:, f].min() >= 0 and gb.content[:, f].max() < g.cards[f]
        assert len(torch.unique(gb.content[:, f])) == g.cards[f]  # tutti i valori compaiono
    np.testing.assert_allclose(g.chance(), [0.25, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3])


def test_sentence_is_consistent_with_content():
    g = ReferentialGame(K=4, n_properties=3, grid=3, n_values=3, seed=2, n_syn=3)
    gb = g.sample(300, np.random.default_rng(1))
    lang = g.language
    assert lang.vocab == int(sum(g.cards)) * 3 and int(gb.words.max()) < lang.vocab
    order = lang.slot_field()
    assert sorted(order.tolist()) == list(range(6))  # la sintassi è una permutazione
    for b in range(300):
        for j in range(6):
            f, v = lang.decode_value(int(gb.words[b, j]))
            assert f == order[j]  # slot j descrive il campo order[j]
            assert v == int(gb.content[b, f])  # la parola codifica il valore vero
    # i sinonimi variano: la frase porta più informazione superficiale del contenuto
    same = (gb.content[:, None] == gb.content[None, :20]).all(-1)  # [300,20]
    ii, jj = torch.nonzero(same, as_tuple=True)
    pairs = [(a, b) for a, b in zip(ii.tolist(), jj.tolist()) if a != b]
    assert pairs
    assert any(not torch.equal(gb.words[a], gb.words[b]) for a, b in pairs)
    # la sintassi dipende dal seed (non da tutti i seed: ne basta uno diverso tra pochi)
    assert any(not np.array_equal(ToyLanguage(g.fields, n_syn=3, seed=sd).order, order) for sd in range(10, 20))
    assert np.array_equal(ToyLanguage(g.fields, 3, seed=2).order, order)


def test_obs_next_is_world_map_and_context_tokens():
    g = ReferentialGame(K=4, n_properties=3, grid=3, n_values=3, seed=3, n_cell_types=4)
    gb = g.sample(200, np.random.default_rng(2))
    px = gb.content[:, 4].numpy()
    py = gb.content[:, 5].numpy()
    assert (gb.obs_next.numpy() == g.cell_type[px, py]).all()
    ctx = g.context_tokens(gb.content, g.known_idx("A"))
    assert ctx.shape == (200, 1 + 6)
    assert (ctx[:, 0] == BOS).all()
    for k, f in enumerate(g.known_idx("A")):
        assert (ctx[:, 1 + k] == N_SPECIAL + g.field_base[f] + gb.content[:, f]).all()
    assert ctx.max() < g.vocab_size
    # contesti distinti per contenuti distinti (nessuna collisione tra campi)
    assert len({tuple(r) for r in ctx.tolist()}) == len({tuple(r) for r in gb.content.tolist()})


def test_sampling_is_deterministic_per_seed():
    a = ReferentialGame(seed=5).sample(32)
    b = ReferentialGame(seed=5).sample(32)
    assert torch.equal(a.content, b.content) and torch.equal(a.words, b.words)
    c = ReferentialGame(seed=6).sample(32)
    assert not torch.equal(a.content, c.content)


def test_oneway_roles():
    g = ReferentialGame(mode="oneway")
    assert g.known_idx("A") == tuple(range(6)) and g.known_idx("B") == ()
    assert g.reconstruct_idx("B") == tuple(range(6)) and g.reconstruct_idx("A") == ()
    assert g.roles_reading() == ("B",)
    assert g.predicts_obs("B") and not g.predicts_obs("A")
    g.check_turns(1)
    for bad in (0, 2, 9):
        with pytest.raises(ValueError):
            g.check_turns(bad)


def test_exchange_roles_and_turns():
    g = ReferentialGame(mode="exchange")
    names = [f.name for f in g.fields]
    pos = (names.index("px"), names.index("py"))
    assert g.known_idx("B") == pos
    assert set(g.known_idx("A")) | set(g.known_idx("B")) == set(range(6))
    assert not set(g.known_idx("A")) & set(g.known_idx("B"))
    assert g.reconstruct_idx("A") == pos and g.reconstruct_idx("B") == g.known_idx("A")
    assert g.roles_reading() == ("A", "B")
    assert g.predicts_obs("A") and not g.predicts_obs("B")  # chi non conosce la posizione predice l'osservazione
    assert [g.turn_speaker(k) for k in range(6)] == ["A", "B", "A", "B", "A", "B"]
    for n in (2, 3, 8):
        g.check_turns(n)
    for bad in (1, 9):
        with pytest.raises(ValueError):
            g.check_turns(bad)
    # B vede solo la posizione nel suo contesto; A tutto il resto
    gb = g.sample(10, np.random.default_rng(0))
    assert g.context_tokens(gb.content, g.known_idx("B")).shape == (10, 3)
    assert g.context_tokens(gb.content, g.known_idx("A")).shape == (10, 5)
    with pytest.raises(ValueError):
        ReferentialGame(mode="boh")


def test_field_spec_lookup_in_sample_with_other_geometry():
    g = ReferentialGame(K=5, n_properties=2, grid=4, n_values=2, seed=0)
    assert [f.name for f in g.fields] == ["obj", "prop0", "prop1", "px", "py"]
    gb = g.sample(50, np.random.default_rng(0))
    assert gb.content[:, 3].max() < 4 and gb.content[:, 0].max() < 5
    assert (gb.obs_next.numpy() == g.cell_type[gb.content[:, 3].numpy(), gb.content[:, 4].numpy()]).all()
    assert FieldSpec("x", 2) == FieldSpec("x", 2)
