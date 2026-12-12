import numpy as np
import pytest
import torch

from test_learning_common import SlowTok, make_tokenizer, rec, tiny_llama
from velmind.learning.lora_merge import load_adapter
from velmind.learning.sleep import (
    KIND_NONE,
    KIND_OBS,
    KIND_POLICY,
    ExampleConfig,
    LoraSpec,
    SleepTrainer,
    awr_weights,
    build_examples,
    collate,
    compute_advantages,
    continuation_logprob,
    decision_returns,
    discounted_returns,
)

WORDS = ["o0", "o1", "o2", "x", "y", "go", "left", "right", "stay", ">", "ctx", "up", "down", "a", "b", "c", "d", "e", "f"]


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer(WORDS)


def ids_of(tok, words):
    v = tok.get_vocab()
    return [v[w] for w in words]


def test_discounted_returns_and_decision_returns():
    np.testing.assert_allclose(discounted_returns([1, 0, 2], 0.5), [1 + 0 + 0.5, 1.0, 2.0])
    r = rec(t0=10, t1=12, decisions=[(10, "a"), (12, "b"), (99, "c")], rewards=[1, 0, 2])
    assert decision_returns(r, 0.5) == [1.5, 2.0, 0.0]
    assert decision_returns(r, 0.5, offset=1) == [1.0, 0.0, 0.0]  # il ritorno parte da t+1


def test_advantages_loo_exact_values_and_groups():
    A = compute_advantages([3, 1, -1, -3], [0, 0, 0, 0], "loo", clip=10)
    # LOO: A_i = G_i * n/(n-1) = 4/3 G_i; poi normalizzazione a std 1
    raw = np.array([4, 4 / 3, -4 / 3, -4]) 
    np.testing.assert_allclose(A, raw / raw.std())
    assert abs(A.std() - 1) < 1e-12
    # gruppi separati: la baseline è per lignaggio
    A2 = compute_advantages([10, 12, 0, 2], [0, 0, 1, 1], "loo", clip=10)
    assert A2[0] < 0 < A2[1] and A2[2] < 0 < A2[3]
    A3 = compute_advantages([10, 12, 0, 2], [0, 0, 0, 0], "mean", clip=10)
    assert A3[0] > 0 > A3[3]  # con gruppo unico conta il livello assoluto
    assert np.all(np.abs(compute_advantages([5, -50, 5], [0, 0, 0], "none", clip=1.0)) <= 1.0)
    assert np.all(compute_advantages([2, 2, 2], [0, 0, 0]) == 0)  # nessuna varianza: nessun segnale
    assert compute_advantages([], []).size == 0
    assert compute_advantages([4.0], [0])[0] == 0  # una sola decisione


def test_awr_weights_clip_and_monotone():
    a = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    w = awr_weights(a, beta=1.0, w_min=0.2, w_max=5.0)
    np.testing.assert_allclose(w, [0.2, np.exp(-1), 1.0, np.exp(1), 5.0])
    assert np.all(np.diff(w) > 0)


def test_loss_mask_token_by_token_fast_tokenizer(tok):
    r = rec(t0=0, t1=2, lines=["o0 x", "o1 y"], decisions=[(0, "go left"), (1, "stay")], rewards=[1, 0, 0])
    cfg = ExampleConfig(seq_len=64, decision_prefix="> ", pack=False, weighting="uniform", pad_id=tok.pad_token_id)
    (ex,) = build_examples([r], tok, cfg)
    NL = "NL"
    exp_words = ["o0", "x", NL, ">", "go", "left", NL, "o1", "y", NL, ">", "stay", NL]
    exp_kind = [1, 1, 1, 0, 2, 2, 2, 1, 1, 1, 0, 2, 2]
    n = len(exp_words)
    assert ex.length == n
    assert ex.input_ids[:n].tolist() == ids_of(tok, exp_words)
    assert ex.kind[:n].tolist() == exp_kind
    assert ex.weight[:n].tolist() == [1.0 if k else 0.0 for k in exp_kind]  # uniform: peso 1 sulla policy
    assert (ex.input_ids[n:] == tok.pad_token_id).all() and (ex.kind[n:] == KIND_NONE).all() and (ex.weight[n:] == 0).all()
    assert ex.n_policy() == 5 and ex.n_obs() == 5  # il primo token non ha predecessore: non è bersaglio
    # il ritorno della decisione a tick 0 (γ=.95) è 1, quella a tick 1 è 0: con AWR i pesi differiscono
    cfg2 = ExampleConfig(seq_len=64, decision_prefix="> ", pack=False, weighting="awr", beta=1.0, baseline="none", pad_id=0)
    (ex2,) = build_examples([r], tok, cfg2)
    w_first = set(ex2.weight[[4, 5, 6]].tolist())
    w_second = set(ex2.weight[[11, 12]].tolist())
    assert len(w_first) == 1 and len(w_second) == 1 and w_first.pop() > w_second.pop()


def test_slow_tokenizer_fallback_matches_fast(tok):
    r = rec(t0=0, t1=2, lines=["o0 x", "o1 y"], decisions=[(0, "go left"), (1, "stay")], rewards=[1, 0, 0])
    cfg = ExampleConfig(seq_len=64, decision_prefix="> ", pack=False, weighting="uniform")
    (f,) = build_examples([r], tok, cfg)
    (s,) = build_examples([r], SlowTok(tok), cfg)
    assert f.input_ids.tolist() == s.input_ids.tolist() and f.kind.tolist() == s.kind.tolist()


def test_same_tick_decision_after_observation_and_world_records_have_only_obs(tok):
    w = rec(source="world", lines=["o0 x", "o1"], t0=0, t1=1)
    (ex,) = build_examples([w], tok, ExampleConfig(seq_len=32, pack=False))
    assert set(ex.kind[: ex.length].tolist()) == {KIND_OBS} and ex.n_policy() == 0
    # decisioni allo stesso tick: ordine di inserimento
    r = rec(t0=0, t1=0, lines=["o0"], decisions=[(0, "left"), (0, "right")], rewards=[1.0])
    (e,) = build_examples([r], tok, ExampleConfig(seq_len=32, pack=False, weighting="uniform"))
    assert e.input_ids[: e.length].tolist() == ids_of(tok, ["o0", "NL", "left", "NL", "right", "NL"])


def test_packing_chunking_eos_and_padding(tok):
    cfg = ExampleConfig(seq_len=10, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id, weighting="uniform", pack=True)
    short = [rec(agent=i, lines=["o0 x"], decisions=[(0, "go")], rewards=[0.0], t0=0, t1=0) for i in range(5)]  # 3+2=5 token
    exs = build_examples(short, tok, cfg)
    # 5 token + eos = 6 per record: ne entra uno per sequenza (6+6>10)
    assert len(exs) == 5 and all(e.length == 6 for e in exs)
    assert all(e.input_ids[5] == tok.eos_token_id and e.kind[5] == KIND_NONE for e in exs)
    cfg_small = ExampleConfig(seq_len=12, eos_id=tok.eos_token_id, pad_id=0, weighting="uniform")
    exs2 = build_examples(short[:2], tok, cfg_small)
    assert len(exs2) == 1 and exs2[0].length == 12  # due record (6+6) in una sola sequenza
    long = rec(lines=[" ".join(["a"] * 8)] * 3, t0=0, t1=2, decisions=[(2, "b b b b")], rewards=[0, 0, 1])
    exs3 = build_examples([long], tok, ExampleConfig(seq_len=10, pack=True, weighting="uniform"))
    assert all(e.input_ids.shape == (10,) for e in exs3) and len(exs3) >= 3
    total_real = sum(e.length for e in exs3)
    assert total_real == 3 * 9 + 5  # 3 righe da 8+NL, decisione 4+NL: nessun token perso nello spezzare
    assert sum(e.n_policy() for e in exs3) >= 4  # (≥ perché il primo token di un blocco non è bersaglio)
    ids, att, kind, wt = collate(exs3)
    assert ids.shape == att.shape == kind.shape == wt.shape and att.sum().item() == total_real
    assert build_examples([], tok) == []


def good_bad_records(n=24, lineage=0, good="left", bad="right", seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        is_good = i % 2 == 0
        out.append(
            rec(
                agent=i,
                lineage=lineage,
                lines=["ctx"],
                decisions=[(0, good if is_good else bad)],
                rewards=[1.0 if is_good else -1.0],
                t0=0,
                t1=0,
            )
        )
    return out


def margin(model, tok, good="left", bad="right", adapter=None):
    p = "ctx\n> "
    return continuation_logprob(model, tok, p, good + "\n", adapter) - continuation_logprob(model, tok, p, bad + "\n", adapter)


def new_trainer(tok, seed=0, lr=3e-3, **kw):
    model = tiny_llama(len(tok), seed=0, layers=2, hidden=48)
    return SleepTrainer(model, LoraSpec(r=8, alpha=16, target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj")), lr=lr, seed=seed, **kw)


def test_training_raises_good_over_bad_and_awr_is_the_cause(tok):
    cfg = ExampleConfig(seq_len=16, decision_prefix="> ", pad_id=tok.pad_token_id, pack=False, beta=1.0)
    ex = build_examples(good_bad_records(), tok, cfg)
    tr = new_trainer(tok)
    tr.ensure_adapter("l0")
    m0 = margin(tr.model, tok, adapter="l0")
    hist = tr.train(ex, steps=80, batch_size=8)
    m1 = margin(tr.model, tok, adapter="l0")
    assert m1 > m0 + 2.0, (m0, m1)
    assert hist[-1].loss_policy < hist[0].loss_policy
    assert all(h.grad_norm >= 0 and np.isfinite(h.loss) for h in hist)
    assert hist[0].mean_weight > 0 and hist[0].entropy > 0 and hist[0].n_policy_tokens > 0
    # controllo: con pesi uniformi (stessa frequenza di buone e cattive) il margine non cresce così
    ex_u = build_examples(good_bad_records(), tok, ExampleConfig(seq_len=16, decision_prefix="> ", pad_id=0, pack=False, weighting="uniform"))
    tr2 = new_trainer(tok)
    tr2.ensure_adapter("l0")
    tr2.train(ex_u, steps=80, batch_size=8)
    assert abs(margin(tr2.model, tok, adapter="l0")) < 1.0 < m1 - m0


def test_lineage_adapters_are_independent_and_base_unchanged(tok):
    cfg = ExampleConfig(seq_len=16, decision_prefix="> ", pad_id=0, pack=False)
    tr = new_trainer(tok)
    tr.ensure_adapter("l0")
    base_margin = margin(tr.model, tok, adapter=None)  # adapter disattivato = modello base
    tr.train(build_examples(good_bad_records(lineage=0, good="left", bad="right"), tok, cfg), steps=70, batch_size=8)
    tr.ensure_adapter("l1")
    assert margin(tr.model, tok, adapter="l1") == pytest.approx(base_margin, abs=1e-5)  # l1 appena creato = base (B=0)
    tr.train(build_examples(good_bad_records(lineage=1, good="right", bad="left"), tok, cfg), steps=70, batch_size=8)
    assert margin(tr.model, tok, adapter="l0") > base_margin + 2.0
    assert margin(tr.model, tok, adapter="l1") < base_margin - 1.5  # preferenza opposta (misurato: ~-1.97)
    # solo l'adapter attivo riceve gradienti
    names = {n for n, p in tr.model.named_parameters() if p.requires_grad}
    assert names and all(".l1." in n for n in names)
    assert margin(tr.model, tok, adapter=None) == pytest.approx(base_margin, abs=1e-5)  # il modello base non è stato toccato


def test_adapter_roundtrip_to_disk_and_into_fresh_model(tok, tmp_path):
    cfg = ExampleConfig(seq_len=16, decision_prefix="> ", pad_id=0, pack=False)
    tr = new_trainer(tok)
    tr.ensure_adapter("l0")
    tr.train(build_examples(good_bad_records(), tok, cfg), steps=30, batch_size=8)
    saved = tr.save_adapter("l0", tmp_path / "ad")
    assert (tmp_path / "ad" / "adapter_model.safetensors").exists() and (tmp_path / "ad" / "adapter_config.json").exists()
    on_disk = load_adapter(tmp_path / "ad")
    for k, v in saved.tensors.items():
        np.testing.assert_array_equal(v, on_disk.tensors[k])
    assert all(k.endswith(("lora_A.weight", "lora_B.weight")) and "l0" not in k for k in on_disk.tensors)  # chiavi PEFT standard
    fresh = SleepTrainer(tiny_llama(len(tok), seed=0, layers=2, hidden=48), LoraSpec(), lr=1e-3)
    fresh.load_adapter("loaded", tmp_path / "ad")
    ids = torch.randint(4, len(tok), (2, 7), generator=torch.Generator().manual_seed(0))
    tr.model.eval()
    fresh.model.eval()
    with torch.no_grad():
        tr.model.set_adapter("l0")
        a = tr.model(input_ids=ids).logits
        b = fresh.model(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-5)
    assert margin(fresh.model, tok, adapter="loaded") == pytest.approx(margin(tr.model, tok, adapter="l0"), abs=1e-4)
    # peft ufficiale legge la cartella (compatibilità vLLM/peft)
    from peft import PeftModel

    pm = PeftModel.from_pretrained(tiny_llama(len(tok), seed=0, layers=2, hidden=48), str(tmp_path / "ad"))
    pm.eval()
    with torch.no_grad():
        c = pm(input_ids=ids).logits
    assert torch.allclose(a, c, atol=1e-5)


def test_training_is_reproducible_with_seed(tok):
    cfg = ExampleConfig(seq_len=16, decision_prefix="> ", pad_id=0, pack=False)
    ex = build_examples(good_bad_records(), tok, cfg)
    outs = []
    for _ in range(2):
        tr = new_trainer(tok, seed=11)
        tr.ensure_adapter("l0")
        tr.train(ex, steps=12, batch_size=6, micro_batch_size=3)
        from velmind.learning.lora_merge import adapter_from_peft_model

        outs.append(adapter_from_peft_model(tr.model, "l0"))
    for k in outs[0].tensors:
        np.testing.assert_array_equal(outs[0].tensors[k], outs[1].tensors[k])


def test_microbatching_gives_same_gradient_step_as_full_batch(tok):
    cfg = ExampleConfig(seq_len=16, decision_prefix="> ", pad_id=0, pack=False)
    ex = build_examples(good_bad_records(n=8), tok, cfg)
    res = []
    for mb in (None, 2):
        tr = new_trainer(tok, seed=3)
        tr.ensure_adapter("l0")
        tr.train(ex, steps=1, batch_size=8, micro_batch_size=mb)
        from velmind.learning.lora_merge import adapter_from_peft_model

        res.append(adapter_from_peft_model(tr.model, "l0"))
    for k in res[0].tensors:
        np.testing.assert_allclose(res[0].tensors[k], res[1].tensors[k], atol=1e-6)


def test_errors(tok):
    tr = new_trainer(tok)
    with pytest.raises(RuntimeError):
        tr.train(build_examples(good_bad_records(2), tok, ExampleConfig(seq_len=16, pack=False)), 1, 1)
    tr.ensure_adapter("l0")
    with pytest.raises(ValueError):
        tr.train([], 1, 1)
    with pytest.raises(KeyError):
        tr.set_adapter("nope")
    with pytest.raises(ValueError):
        ExampleConfig(baseline="boh")
