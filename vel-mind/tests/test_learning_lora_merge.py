import json

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model

from test_learning_common import make_tokenizer, tiny_llama
from velmind.learning.lora_merge import (
    Adapter,
    AdapterMismatch,
    adapter_from_peft_model,
    attach_adapter,
    load_adapter,
    recombine,
    recombine_pair,
    save_adapter,
    validate_compatible,
)

CFG = {"r": 4, "lora_alpha": 8, "use_rslora": False, "use_dora": False, "target_modules": ["q"], "peft_type": "LORA"}


def synth(seed, r=4, mods=(("m0", 24, 20), ("m1", 16, 24)), alpha=8, rslora=False):
    rng = np.random.default_rng(seed)
    t = {}
    for name, out, inn in mods:
        t[f"{name}.lora_A.weight"] = rng.standard_normal((r, inn)).astype(np.float32)
        t[f"{name}.lora_B.weight"] = rng.standard_normal((out, r)).astype(np.float32)
    return Adapter(t, {**CFG, "r": r, "lora_alpha": alpha, "use_rslora": rslora})


def rel(x, y):
    return np.linalg.norm(x - y) / np.linalg.norm(y)


def test_alpha_one_recovers_parent_delta_exactly():
    a, b = synth(0), synth(1)
    child, rep = recombine_pair(a, b, alpha=1.0)
    for m in a.modules():
        assert rel(child.delta(m), a.delta(m)) < 1e-5
    assert rep.max_truncation_err < 1e-6  # ranno <= r: nessuna troncatura


def test_alpha_zero_recovers_other_parent_and_convex_combination_full_rank():
    a, b = synth(0), synth(1)
    c0, _ = recombine_pair(a, b, alpha=0.0)
    for m in a.modules():
        assert rel(c0.delta(m), b.delta(m)) < 1e-5
    # rango pieno (ra+rb): la combinazione convessa è esatta
    child, rep = recombine_pair(a, b, alpha=0.3, rank=8)
    for m in a.modules():
        target = 0.3 * a.delta(m) + 0.7 * b.delta(m)
        assert rel(child.delta(m), target) < 1e-5, m
    assert rep.max_truncation_err < 1e-6


def test_truncation_error_matches_eckart_young_optimum():
    a, b = synth(2), synth(3)
    child, rep = recombine_pair(a, b, alpha=0.5, rank=4)  # rango 8 -> 4: si perde qualcosa
    errs = []
    for m, mr in zip(a.modules(), rep.modules):
        target = 0.5 * a.delta(m) + 0.5 * b.delta(m)
        s = np.linalg.svd(target, compute_uv=False)
        optimum = np.sqrt(np.sum(s[4:] ** 2) / np.sum(s**2))
        achieved = rel(child.delta(m), target)
        assert achieved == pytest.approx(optimum, rel=1e-4, abs=1e-6)  # SVD troncata = ottimo di Frobenius
        assert mr.truncation_rel_err == pytest.approx(optimum, rel=1e-4, abs=1e-6)  # e il report lo dichiara giusto
        assert mr.energy_kept == pytest.approx(1 - optimum**2, abs=1e-6)
        errs.append(achieved)
    assert max(errs) > 1e-3  # la troncatura qui è reale, non nulla


def test_scale_preserved_and_rslora_and_different_ranks():
    a, b = synth(0, r=4, alpha=8), synth(1, r=2, alpha=8)  # rango e scala diversi
    with pytest.raises(AdapterMismatch):
        validate_compatible(a, b, strict=True)
    validate_compatible(a, b, strict=False)
    child, _ = recombine_pair(a, b, alpha=0.5, rank=6)
    assert child.config["r"] == 6
    for m in a.modules():
        assert child.scale(m) == pytest.approx(a.scale(m))  # alpha/r del figlio = quello del primo genitore
        assert rel(child.delta(m), 0.5 * a.delta(m) + 0.5 * b.delta(m)) < 1e-5
    ar = synth(0, r=4, alpha=8, rslora=True)
    cr, _ = recombine_pair(ar, synth(1, r=4, alpha=8, rslora=True), alpha=1.0, rank=8)
    for m in ar.modules():
        assert cr.scale(m) == pytest.approx(ar.scale(m)) and rel(cr.delta(m), ar.delta(m)) < 1e-5


def test_mutation_zero_is_identity_and_deterministic_and_nonzero_differs():
    a, b = synth(0), synth(1)
    base, _ = recombine_pair(a, b, 0.5, rank=4)
    z, _ = recombine_pair(a, b, 0.5, rank=4, mutation_sigma=0.0)
    for k in base.tensors:
        np.testing.assert_array_equal(base.tensors[k], z.tensors[k])
    m1, _ = recombine_pair(a, b, 0.5, rank=4, mutation_sigma=0.05, rng=np.random.default_rng(7))
    m2, _ = recombine_pair(a, b, 0.5, rank=4, mutation_sigma=0.05, rng=np.random.default_rng(7))
    m3, _ = recombine_pair(a, b, 0.5, rank=4, mutation_sigma=0.05, rng=np.random.default_rng(8))
    for k in base.tensors:
        np.testing.assert_array_equal(m1.tensors[k], m2.tensors[k])
    d = np.mean([rel(m1.delta(m), base.delta(m)) for m in a.modules()])
    assert 0.01 < d < 0.5  # la mutazione perturba ma non distrugge (σ relativo 5% sui fattori)
    assert any(not np.array_equal(m1.tensors[k], m3.tensors[k]) for k in m1.tensors)
    # mutazione nello spazio ΔW: stesse proprietà
    d1, _ = recombine_pair(a, b, 0.5, rank=8, mutation_sigma=0.1, mutation_space="delta", rng=np.random.default_rng(1))
    exact, _ = recombine_pair(a, b, 0.5, rank=8)
    assert all(0.0 < rel(d1.delta(m), exact.delta(m)) < 0.5 for m in a.modules())
    with pytest.raises(ValueError):
        recombine_pair(a, b, 0.5, mutation_sigma=0.1)  # serve rng


def test_numerical_stability_low_rank_zero_and_rank_larger_than_merged():
    a = synth(0, r=1)
    b = synth(1, r=1)
    c, rep = recombine_pair(a, b, 0.5, rank=1)
    assert all(np.isfinite(v).all() for v in c.tensors.values())
    assert 0 < rep.max_truncation_err < 1
    # genitore azzerato (B=0, come LoRA appena inizializzato): nessun NaN, figlio = altro genitore scalato
    z = synth(5)
    for k in z.tensors:
        if k.endswith("lora_B.weight"):
            z.tensors[k][:] = 0
    c2, _ = recombine_pair(a_ := synth(0), z, 0.5, rank=4)
    for m in a_.modules():
        assert np.isfinite(c2.tensors[m + ".lora_A.weight"]).all()
        assert rel(c2.delta(m), 0.5 * a_.delta(m)) < 1e-5
    # rango richiesto maggiore del rango numerico: padding a zero, ΔW invariata
    c3, rep3 = recombine_pair(a, b, 0.5, rank=6)
    for m in a.modules():
        assert c3.tensors[m + ".lora_A.weight"].shape[0] == 6
        assert rel(c3.delta(m), 0.5 * a.delta(m) + 0.5 * b.delta(m)) < 1e-5
    # tutto zero
    zz = synth(6)
    for k in zz.tensors:
        zz.tensors[k][:] = 0
    c4, r4 = recombine_pair(zz, zz, 0.5, rank=4)
    assert all(np.isfinite(v).all() for v in c4.tensors.values()) and r4.max_truncation_err == 0.0


def test_three_parents_and_weight_validation():
    ps = [synth(i) for i in range(3)]
    child, _ = recombine(ps, [0.2, 0.3, 0.5], rank=12)
    for m in ps[0].modules():
        target = 0.2 * ps[0].delta(m) + 0.3 * ps[1].delta(m) + 0.5 * ps[2].delta(m)
        assert rel(child.delta(m), target) < 1e-5
    with pytest.raises(ValueError):
        recombine(ps, [0.5, 0.5, 0.5])
    recombine(ps, [1.0, 1.0, -1.0], rank=12, allow_unnormalized=True)


def test_validator_errors():
    a = synth(0)
    with pytest.raises(AdapterMismatch, match="moduli"):
        validate_compatible(a, synth(0, mods=(("m0", 24, 20),)))
    with pytest.raises(AdapterMismatch, match="forma"):
        validate_compatible(a, synth(0, mods=(("m0", 24, 21), ("m1", 16, 24))))
    with pytest.raises(AdapterMismatch, match="scala"):
        validate_compatible(a, synth(0, alpha=16))
    with pytest.raises(AdapterMismatch, match="DoRA"):
        Adapter(a.tensors, {**CFG, "use_dora": True})
    with pytest.raises(AdapterMismatch):
        Adapter({"x.lora_embedding_A": np.zeros((1, 1), np.float32)}, CFG)
    with pytest.raises(AdapterMismatch):
        Adapter({"x.lora_A.weight": np.zeros((2, 3), np.float32)}, CFG)


# --- modello tiny reale --------------------------------------------------------------
def randomized_peft(model, name, targets, seed, r=4, alpha=8):
    pm = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0), adapter_name=name)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_" in n:
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
    return pm


def parents_on_tiny(targets):
    tok = make_tokenizer([f"w{i}" for i in range(40)])
    V = len(tok)
    base = tiny_llama(V)
    pm_a = randomized_peft(tiny_llama(V), "pa", targets, 1)
    pm_b = randomized_peft(tiny_llama(V), "pb", targets, 2)
    return V, base, adapter_from_peft_model(pm_a, "pa"), adapter_from_peft_model(pm_b, "pb")


def logits_with(adapter, V, ids):
    m = tiny_llama(V)
    pm = attach_adapter(m, adapter, "child")
    pm.eval()
    with torch.no_grad():
        return pm(input_ids=ids).logits.double()


def test_save_load_roundtrip_and_peft_compat(tmp_path):
    V, base, a, b = parents_on_tiny(["q_proj", "v_proj"])
    save_adapter(a, tmp_path / "a")
    a2 = load_adapter(tmp_path / "a")
    assert set(a2.tensors) == set(a.tensors) and a2.config["r"] == 4
    for k in a.tensors:
        np.testing.assert_array_equal(a.tensors[k], a2.tensors[k])
    # il formato è quello PEFT: PeftModel.from_pretrained lo legge e dà gli stessi logit
    from peft import PeftModel

    ids = torch.randint(4, V, (2, 9), generator=torch.Generator().manual_seed(0))
    ref = logits_with(a, V, ids)
    pm = PeftModel.from_pretrained(tiny_llama(V), str(tmp_path / "a"), adapter_name="loaded")
    pm.eval()
    with torch.no_grad():
        got = pm(input_ids=ids).logits.double()
    assert torch.allclose(ref, got, atol=1e-6)


def test_child_logits_exactly_between_parents_when_linear():
    # unico modulo bersaglio = lm_head: i logit sono lineari in ΔW → il figlio è la combinazione convessa esatta
    V, base, a, b = parents_on_tiny(["lm_head"])
    ids = torch.randint(4, V, (2, 9), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        l0 = base(input_ids=ids).logits.double()
    la, lb = logits_with(a, V, ids), logits_with(b, V, ids)
    alpha = 0.3
    child, rep = recombine_pair(a, b, alpha=alpha, rank=8)
    lc = logits_with(child, V, ids)
    expect = l0 + alpha * (la - l0) + (1 - alpha) * (lb - l0)
    assert (lc - expect).abs().max() < 1e-4
    assert rep.max_truncation_err < 1e-6
    # alpha=1/0 → logit del genitore
    assert (logits_with(recombine_pair(a, b, 1.0, rank=4)[0], V, ids) - la).abs().max() < 1e-4
    assert (logits_with(recombine_pair(a, b, 0.0, rank=4)[0], V, ids) - lb).abs().max() < 1e-4


def test_child_logits_intermediate_in_multilayer_model():
    # reti non lineari: verificabile come "betweenness" rispetto alla distanza fra i genitori
    V, base, a, b = parents_on_tiny(["q_proj", "v_proj", "o_proj", "down_proj"])
    ids = torch.randint(4, V, (3, 12), generator=torch.Generator().manual_seed(2))
    la, lb = logits_with(a, V, ids), logits_with(b, V, ids)
    d_ab = (la - lb).norm()
    assert d_ab > 1e-3
    for alpha in (0.25, 0.5, 0.75):
        child, _ = recombine_pair(a, b, alpha=alpha, rank=8)
        lc = logits_with(child, V, ids)
        da, db = (lc - la).norm(), (lc - lb).norm()
        assert da < d_ab and db < d_ab, (alpha, float(da), float(db), float(d_ab))
        # più alpha è alto, più il figlio è vicino al genitore A
    d_a = [float((logits_with(recombine_pair(a, b, al, rank=8)[0], V, ids) - la).norm()) for al in (0.1, 0.5, 0.9)]
    assert d_a[0] > d_a[1] > d_a[2]
