"""Invariants of the CellGemma lab. Fast: no full-model forward pass (one real decoder layer at most).

Run:  /home/user/venv/bin/python -m pytest -q tests/
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cg.paths import MODEL_DIR, RESULTS  # noqa: E402

needs_model = pytest.mark.skipif(not (MODEL_DIR / "model.safetensors.index.json").exists(), reason="weights not present")
needs_cache = pytest.mark.skipif(not any((RESULTS / "readouts_k562").glob("*.npz")), reason="no cached read-outs")


# ------------------------------------------------------------------ weights
@needs_model
def test_mmap_reader_matches_safetensors():
    from safetensors import safe_open

    from cg.st_mmap import MappedCheckpoint

    ck = MappedCheckpoint(MODEL_DIR)
    name = "model.layers.3.self_attn.q_norm.weight"
    with safe_open(str(MODEL_DIR / ck.where[name]), framework="pt") as f:
        ref = f.get_tensor(name)
    assert torch.equal(ck.get(name), ref)


@needs_model
def test_gene_vocabulary_is_contiguous_and_single_token():
    from cg.vocab import gene_tokens, tokenizer

    g = gene_tokens()
    ids = sorted(g.values())
    assert len(g) > 19000 and ids[-1] - ids[0] + 1 == len(ids)
    tok = tokenizer()
    for sym in ("MYC", "TP53", "GAPDH"):
        assert tok.convert_ids_to_tokens(tok(" " + sym, add_special_tokens=False).input_ids)[-1] == sym


# ------------------------------------------------------------------ output grammar & decoder
def test_parse_signed_genes_keeps_order_and_dedups():
    from cg.runtime import parse_signed_genes

    out = parse_signed_genes("+A -B +C -A junk +", valid={"A", "B", "C"})
    assert out == [("A", 1), ("B", -1), ("C", 1)]


@needs_model
def test_decoder_sign_benchmark_reports_known_flaw():
    from bench.suite import b_decoder_sign

    r = b_decoder_sign()
    assert 0.0 < r["mean"] < 1.0 and r["worst"] in r["per_decoder"]


# ------------------------------------------------------------------ read-out reconstruction
@needs_model
@needs_cache
def test_gene_head_reconstruction_from_cached_state():
    from rl.state_cache import load_state_cache

    sc = load_state_cache("k562")
    z = np.load(RESULTS / "readouts_k562" / f"{sc.perts[0]}.npz")
    lp = torch.log_softmax(sc.logits(sc.h_up[:1]), -1)[0].numpy()
    ref = z["lp_up"].astype(np.float32)
    assert np.corrcoef(lp, ref)[0, 1] > 0.9999
    assert set(np.argsort(-lp)[:10]) == set(np.argsort(-ref)[:10])


@needs_model
@needs_cache
def test_adapter_starts_exactly_at_cellgemma():
    from rl.adapter import ResidualAdapter
    from rl.state_cache import load_state_cache

    sc = load_state_cache("k562")
    ad = ResidualAdapter(rank=8, use_kg=True)
    h = sc.h_up[:4]
    assert torch.allclose(ad(h, sc.kg_ctx[:4], "up"), h)


def test_plackett_luce_logprob_matches_bruteforce():
    from rl.train_continuous import pl_logprob

    torch.manual_seed(0)
    logp = torch.log_softmax(torch.randn(6), -1)
    idx = torch.tensor([[2, 0, 5]])
    p = logp.exp().tolist()
    rem, lp = 1.0, 0.0
    for i in idx[0].tolist():
        lp += np.log(p[i] / rem)
        rem -= p[i]
    assert abs(float(pl_logprob(logp, idx)[0]) - lp) < 1e-5


# ------------------------------------------------------------------ benchmarks
@needs_model
@needs_cache
def test_shuffled_control_is_at_chance_and_model_is_above():
    from bench.suite import BenchData, CachedReadoutSystem, ShuffledSystem, run_system

    base = CachedReadoutSystem("k562")
    data = BenchData("k562", perts=base.perts()[:60])
    real = run_system(base, data, only=["B2_direction_top50", "B4_self_knockdown"])
    ctrl = run_system(ShuffledSystem(base, data.perts), data, only=["B2_direction_top50", "B4_self_knockdown"])
    assert real["B2_direction_top50"]["balanced"] > ctrl["B2_direction_top50"]["balanced"] + 0.05
    assert real["B4_self_knockdown"]["median_rank_pct"] < ctrl["B4_self_knockdown"]["median_rank_pct"]


# ------------------------------------------------------------------ growth
@needs_model
def test_moe_upcycling_preserves_one_real_layer():
    """Layer 30 of CellGemma alone, before vs after attaching 7 zero-gated experts, on random states."""
    from transformers import AutoConfig
    from transformers.models.gemma4 import modeling_gemma4 as M

    from cg.st_mmap import MappedCheckpoint
    from growth.moe_upcycle import upcycle_in_place

    cfg = AutoConfig.from_pretrained(str(MODEL_DIR))
    cfg._attn_implementation = "sdpa"
    ck = MappedCheckpoint(MODEL_DIR)
    i = 30
    with torch.device("meta"):
        layer = M.Gemma4TextDecoderLayer(cfg, i)
    sd = {k.replace(f"model.layers.{i}.", ""): ck.get(k).float() for k in ck.keys() if k.startswith(f"model.layers.{i}.")}
    sd = {k: v for k, v in sd.items() if k in dict(layer.state_dict())}
    layer.load_state_dict(sd, strict=False, assign=True)

    class _Wrap(torch.nn.Module):
        def __init__(self, l):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Identity()] * i + [l])
            self.config = cfg

    w = _Wrap(layer)
    x = torch.randn(1, 6, cfg.hidden_size)
    mlp_in = layer.pre_feedforward_layernorm(x)
    before = layer.post_feedforward_layernorm(layer.mlp(mlp_in))
    upcycle_in_place(w, [i], num_experts=7, top_k=2, share_views=True)
    l2 = w.model.layers[i]
    flat = x.reshape(-1, x.shape[-1])
    _, wts, idx = l2.router(flat)
    e = l2.post_feedforward_layernorm_2(l2.experts(l2.pre_feedforward_layernorm_2(flat), idx, wts)).reshape(x.shape)
    after = l2.post_feedforward_layernorm(l2.post_feedforward_layernorm_1(l2.mlp(mlp_in)) + e)
    assert torch.allclose(before, after, rtol=1e-3, atol=1e-3)
    assert float(e.abs().max()) == 0.0


# ------------------------------------------------------------------ registry & tools
def test_run_registry_writes_config_metrics_summary(tmp_path, monkeypatch):
    import harness.registry as reg

    monkeypatch.setattr(reg, "RUNS", tmp_path)
    with reg.Run("unit", config={"a": 1}) as r:
        r.log(step=1, x=0.5)
        r.summary(y=2)
    d = next(tmp_path.glob("*_unit"))
    assert json.loads((d / "config.json").read_text())["config"] == {"a": 1}
    assert json.loads((d / "summary.json").read_text())["status"] == "ok"
    assert (tmp_path / "index.jsonl").exists()


@needs_model
def test_toolbox_hides_ground_truth_of_question():
    from harness.tools import ToolBox

    tb = ToolBox(hidden={"MYC"})
    assert "error" in tb.call("measured_response", {"gene": "MYC"})
    assert "error" in tb.call("score_prediction", {"gene": "MYC", "up": ["HBZ"]})
    assert "neighbors" in tb.call("kg_neighbors", {"gene": "MYC"})


# ------------------------------------------------------------------ phase 2: data and leakage guards
def test_hgnc_harmonisation_maps_previous_symbols():
    from cg.genes import to_approved

    assert to_approved("HIST2H2BE") == "H2BC21"
    assert to_approved("SEPT7") == "SEPTIN7"
    assert to_approved("MYC") == "MYC"


@pytest.mark.skipif(not (Path("/home/user/data/clean/K562Essential.npz")).exists(), reason="cleaned data missing")
def test_evidence_pool_never_contains_heldout_measurements():
    from cg import datasets as DS
    from cg.splits import gene_split
    from srl.attn_graph import EvidencePool

    t = DS.load("K562Essential")
    train = {g for g in t.perts if gene_split(g) == "train"}
    pool = EvidencePool(t, train)
    leaked = [g for g, src, _, _ in pool.entries if gene_split(g) != "train" and src != "cellgemma"]
    assert not leaked, leaked[:5]
