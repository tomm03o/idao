"""Test di velmind.heads.hooks: iniezione di soft token, cattura degli strati, padding."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from velmind.heads import hooks  # noqa: E402

from _heads_util import make_model, make_tokenizer  # noqa: E402

pytestmark = pytest.mark.torch


@pytest.fixture(scope="module")
def model():
    return make_model(vocab=300, hidden=32, layers=4, seed=1)


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer(300)


def _ids(B=3, S=7, seed=0, vocab=300):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(4, vocab, (B, S), generator=g)


def test_injection_changes_forward(model):
    ids = _ids()
    pos = torch.tensor([2, 3])
    with torch.no_grad():
        base = hooks.run_mind(model, ids, capture=(2, -1), want_logits=True)
        soft = torch.randn(3, 2, 32, generator=torch.Generator().manual_seed(5))
        inj = hooks.run_mind(model, ids, soft=soft, soft_positions=pos, capture=(2, -1), want_logits=True)
    assert not torch.allclose(base.logits, inj.logits, atol=1e-5)
    assert not torch.allclose(base.layers[-1], inj.layers[-1], atol=1e-5)
    # causalità: le posizioni PRIMA del primo soft token non cambiano ai vari strati
    assert torch.allclose(base.layers[2][:, :2], inj.layers[2][:, :2], atol=1e-6)
    # ... mentre da lì in poi cambiano
    assert not torch.allclose(base.layers[2][:, 2:], inj.layers[2][:, 2:], atol=1e-5)


def test_injection_equals_manual_inputs_embeds(model):
    ids = _ids(B=2, S=6, seed=3)
    soft = torch.randn(2, 2, 32, generator=torch.Generator().manual_seed(9))
    pos = torch.tensor([[1, 4], [0, 5]])
    emb = model.get_input_embeddings()(ids).detach().clone()
    for b in range(2):
        for j in range(2):
            emb[b, pos[b, j]] = soft[b, j]
    with torch.no_grad():
        ref = model(inputs_embeds=emb, output_hidden_states=True).hidden_states
        got = hooks.run_mind(model, ids, soft=soft, soft_positions=pos, capture=(0, 2, -1))
    assert torch.allclose(got.layers[0], ref[0], atol=1e-6)
    assert torch.allclose(got.layers[2], ref[2], atol=1e-5)
    assert torch.allclose(got.layers[-1], ref[-1], atol=1e-5)
    # posizioni [n] condivise = posizioni [B,n] replicate
    p1 = torch.tensor([1, 4])
    with torch.no_grad():
        a = hooks.run_mind(model, ids, soft=soft, soft_positions=p1, capture=(2,)).layers[2]
        b = hooks.run_mind(model, ids, soft=soft, soft_positions=p1.unsqueeze(0).expand(2, -1), capture=(2,)).layers[2]
    assert torch.equal(a, b)


@pytest.mark.parametrize("layer", [0, 1, 2, 3, 4, -1, -3])
def test_captured_layer_equals_output_hidden_states(model, layer):
    ids = _ids(B=2, S=8, seed=4)
    with torch.no_grad():
        ref = model(input_ids=ids, output_hidden_states=True).hidden_states
        got = hooks.run_mind(model, ids, capture=(layer,)).layers[layer]
    n = len(ref)
    assert n == model.config.num_hidden_layers + 1
    assert torch.allclose(got, ref[layer if layer >= 0 else n + layer], atol=1e-6)


def test_capture_out_of_range_raises(model):
    ids = _ids()
    with pytest.raises(IndexError):
        hooks.run_mind(model, ids, capture=(99,))
    with pytest.raises(IndexError):
        hooks.run_mind(model, ids, capture=(-99,))


def test_soft_requires_positions_and_validates(model):
    ids = _ids(B=2, S=5)
    soft = torch.zeros(2, 1, 32)
    with pytest.raises(ValueError):
        hooks.run_mind(model, ids, soft=soft)
    with pytest.raises(ValueError):
        hooks.inject_soft_tokens(model.get_input_embeddings()(ids), soft, torch.tensor([7]))  # fuori range
    with pytest.raises(ValueError):
        hooks.inject_soft_tokens(model.get_input_embeddings()(ids), torch.zeros(3, 1, 32), torch.tensor([0]))


def test_gradient_reaches_soft_tokens_and_inject_not_inplace(model):
    ids = _ids(B=2, S=6, seed=8)
    emb = model.get_input_embeddings()(ids)
    emb_before = emb.detach().clone()
    soft = torch.randn(2, 2, 32, requires_grad=True)
    out = hooks.inject_soft_tokens(emb, soft, torch.tensor([1, 3]))
    assert torch.equal(emb.detach(), emb_before)  # non in-place
    assert torch.allclose(out[:, 1], soft[:, 0]) and torch.allclose(out[:, 3], soft[:, 1])
    assert torch.equal(out[:, 0].detach(), emb_before[:, 0])
    for p in model.parameters():
        p.requires_grad_(False)
    st = hooks.run_mind(model, ids, soft=soft, soft_positions=torch.tensor([1, 3]), capture=(-1,))
    st.layers[-1][:, -1].pow(2).sum().backward()
    assert soft.grad is not None and soft.grad.abs().sum() > 0


def test_padding_mask_right_padding(model, tok):
    """Con padding a destra e attention_mask, gli stati delle posizioni valide coincidono con la sequenza non paddata."""
    texts = ["ko ta ki mu", "ko ta ki mu 0123 intent move rest"]
    enc_pad = tok(texts, return_tensors="pt", padding=True, padding_side="right")
    mask = enc_pad["attention_mask"]
    assert mask[0].sum() < mask.shape[1]  # il primo è davvero paddato
    n0 = int(mask[0].sum())
    ids0 = enc_pad["input_ids"][0:1, :n0]
    with torch.no_grad():
        padded = hooks.run_mind(model, enc_pad["input_ids"], mask, capture=(2, -1))
        alone = hooks.run_mind(model, ids0, torch.ones_like(ids0), capture=(2, -1))
    for l in (2, -1):
        assert torch.allclose(padded.layers[l][0, :n0], alone.layers[l][0], atol=1e-5)
    # padding a sinistra: RoPE è relativo, quindi con la maschera i token validi
    # vedono esattamente la sequenza non paddata
    enc_l = tok(texts, return_tensors="pt", padding=True, padding_side="left")
    ml = enc_l["attention_mask"]
    n1 = int(ml[0].sum())
    ids_a = enc_l["input_ids"][0:1, -n1:]
    with torch.no_grad():
        left = hooks.run_mind(model, enc_l["input_ids"], ml, capture=(-1,)).layers[-1]
        solo = hooks.run_mind(model, ids_a, torch.ones_like(ids_a), capture=(-1,)).layers[-1]
    assert torch.allclose(left[0, -n1:], solo[0], atol=1e-4)
    # ... e senza maschera il risultato sarebbe diverso (la maschera conta davvero)
    with torch.no_grad():
        nomask = hooks.run_mind(model, enc_l["input_ids"], None, capture=(-1,)).layers[-1]
    assert not torch.allclose(nomask[0, -n1:], solo[0], atol=1e-3)


def test_padding_invisible_to_valid_positions_with_soft(model, tok):
    """Il contenuto delle posizioni di padding non influenza gli stati valide (maschera 0)."""
    ids = _ids(B=2, S=8, seed=11)
    mask = torch.ones_like(ids)
    mask[0, 5:] = 0
    ids2 = ids.clone()
    ids2[0, 5:] = (ids2[0, 5:] + 17) % 300  # altri token nelle posizioni di padding
    soft = torch.randn(2, 1, 32, generator=torch.Generator().manual_seed(2))
    pos = torch.tensor([2])
    with torch.no_grad():
        a = hooks.run_mind(model, ids, mask, soft=soft, soft_positions=pos, capture=(-1,)).layers[-1]
        b = hooks.run_mind(model, ids2, mask, soft=soft, soft_positions=pos, capture=(-1,)).layers[-1]
    assert torch.allclose(a[0, :5], b[0, :5], atol=1e-6)
    assert torch.allclose(a[1], b[1], atol=1e-6)


def test_last_valid_position_and_gather():
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]])
    lp = hooks.last_valid_position(mask)
    assert lp.tolist() == [2, 4, 0]
    h = torch.arange(3 * 5 * 2, dtype=torch.float32).view(3, 5, 2)
    g = hooks.gather_positions(h, lp)
    assert torch.equal(g[0], h[0, 2]) and torch.equal(g[1], h[1, 4]) and torch.equal(g[2], h[2, 0])
    g2 = hooks.gather_positions(h, torch.tensor([[0, 1], [2, 3], [4, 0]]))
    assert g2.shape == (3, 2, 2) and torch.equal(g2[1, 1], h[1, 3])


def test_embedding_rms(model):
    w = model.get_input_embeddings().weight
    assert hooks.embedding_rms(model) == pytest.approx(float(w.pow(2).mean().sqrt()), rel=1e-6)
