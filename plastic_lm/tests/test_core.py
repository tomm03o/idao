import copy

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from plastic_lm.memory import MemoryConfig, NeuralMemory
from plastic_lm.model import PlasticConfig, PlasticLM

torch.manual_seed(0)


def tiny_model(chunk=4, randomize_memory=True):
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    base = LlamaForCausalLM(cfg).eval()

    class Tok:
        pad_token_id = 0
        eos_token_id = 1
        pad_token = "<pad>"
        eos_token = "<eos>"
        unk_token_id = None

        def convert_tokens_to_ids(self, t):
            return None

    pcfg = PlasticConfig(base_model="tiny", memory_layers=(1, 2),
                         memory=MemoryConfig(n_heads=2, head_dim=8, expansion=2, chunk_size=chunk),
                         lora_r=4, lora_alpha=8)
    m = PlasticLM(pcfg, base=base, tokenizer=Tok()).eval()
    if randomize_memory:
        with torch.no_grad():
            for mem in m.memories.values():
                mem.o_proj.weight.normal_(std=0.5)
                mem.gain.fill_(1.0)
                mem.out_gate.weight.normal_(std=0.1)
                mem.conv_w.normal_(std=0.5)
                mem.gates.weight.normal_(std=0.3)
    return m


def test_zero_init_is_identity():
    m = tiny_model(randomize_memory=False)
    x = torch.randint(2, 128, (2, 13))
    with torch.no_grad():
        ref = m.base(input_ids=x).logits
    with torch.no_grad():
        lg, st, _ = m(x)
    assert torch.allclose(lg, ref, atol=1e-6)
    # but memory has been written
    for s in st.values():
        assert float(s.tokens_written.min()) == 12  # 3 full chunks of 4, 1 pending
        assert s.pending == 1


def test_streaming_equals_full_sequence():
    m = tiny_model()
    x = torch.randint(2, 128, (2, 23))
    with torch.no_grad():
        full, st_full, _ = m(x)
        st = m.init_memory(2)
        cache = DynamicCache(config=m.base.config)
        pieces = []
        cuts = [0, 5, 6, 13, 14, 15, 23]
        for a, b in zip(cuts[:-1], cuts[1:]):
            pos = torch.arange(a, b).unsqueeze(0).expand(2, -1)
            lg, st, _ = m(x[:, a:b], mem_state=st, cache=cache, use_cache=True, position_ids=pos)
            pieces.append(lg)
        streamed = torch.cat(pieces, 1)
    assert torch.allclose(full, streamed, atol=1e-4), (full - streamed).abs().max()
    for k in st:
        assert torch.allclose(st[k].W1, st_full[k].W1, atol=1e-5)
        assert torch.allclose(st[k].S2, st_full[k].S2, atol=1e-5)
        assert st[k].pending == st_full[k].pending


def test_causality():
    m = tiny_model()
    x = torch.randint(2, 128, (1, 20))
    y = x.clone()
    y[0, 12:] = torch.randint(2, 128, (8,))
    with torch.no_grad():
        a, _, _ = m(x)
        b, _, _ = m(y)
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-5)
    assert not torch.allclose(a[:, 12:], b[:, 12:])


def test_memory_persists_across_calls_and_changes_output():
    m = tiny_model()
    facts = torch.randint(2, 128, (1, 32))
    query = torch.randint(2, 128, (1, 8))
    with torch.no_grad():
        _, st, _ = m(facts)
        a, _, _ = m(query, mem_state=st)
        b, _, _ = m(query)  # fresh memory
    assert not torch.allclose(a, b)


def test_write_mask_blocks_writes():
    m = tiny_model()
    x = torch.randint(2, 128, (1, 16))
    with torch.no_grad():
        st0 = m.init_memory(1)
        _, st, _ = m(x, mem_state=st0, write_mask=torch.zeros_like(x))
    for k in st:
        assert torch.equal(st[k].W1, st0[k].W1)
        assert float(st[k].tokens_written) == 0


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_analytic_inner_gradient_matches_autograd(kind):
    torch.manual_seed(1)
    mem = NeuralMemory(32, MemoryConfig(n_heads=2, head_dim=8, expansion=2, chunk_size=6, grad_clip=0.0,
                                        nlms=False, kind=kind))
    st = mem.init_state(3)
    if kind == "mlp":  # non-zero read-out so that W1 receives gradient
        st.W2 = torch.randn_like(st.W2)
    else:
        st.W1 = torch.randn_like(st.W1)
    B, H, C, dh = 3, 2, 6, 8
    k = torch.nn.functional.normalize(torch.randn(B, H, C, dh), dim=-1)
    v = torch.randn(B, H, C, dh)
    lr = torch.rand(B, H, C)
    W1 = st.W1.clone().requires_grad_(True)
    W2 = st.W2.clone().requires_grad_(True)
    pred = mem._mem_fn(k, W1, W2)
    loss = (0.5 * ((pred - v) ** 2).sum(-1) * lr).sum()
    g1, g2 = torch.autograd.grad(loss, (W1, W2), allow_unused=True)
    g2 = torch.zeros_like(W2) if g2 is None else g2
    mom = torch.zeros(B, H, C)
    decay = torch.zeros(B, H, C)
    valid = torch.ones(B, C)
    new = mem._write(st, k, v, lr, mom, decay, valid)
    assert torch.allclose(new.W1, st.W1 - g1, atol=1e-5)
    assert torch.allclose(new.W2, st.W2 - g2, atol=1e-5)


def test_linear_delta_rule_stores_and_recalls():
    torch.manual_seed(0)
    mem = NeuralMemory(32, MemoryConfig(n_heads=1, head_dim=16, chunk_size=1, kind="linear", grad_clip=0.0,
                                        nlms=True, nlms_eps=0.0))
    st = mem.init_state(1)
    keys = torch.nn.functional.normalize(torch.randn(1, 1, 5, 16), dim=-1)
    vals = torch.nn.functional.normalize(torch.randn(1, 1, 5, 16), dim=-1)
    for i in range(5):  # sequential writes with lr=1: exact one-shot storage of the last key
        st = mem._write(st, keys[:, :, i:i + 1], vals[:, :, i:i + 1], torch.ones(1, 1, 1),
                        torch.zeros(1, 1, 1), torch.zeros(1, 1, 1), torch.ones(1, 1))
    r = mem._read(keys, st)
    assert torch.allclose(r[0, 0, -1], vals[0, 0, -1], atol=1e-5)
    cos = torch.nn.functional.cosine_similarity(r, vals, dim=-1)
    assert float(cos.min()) > 0.5


def test_outer_gradient_flows_through_writes():
    m = tiny_model()
    facts = torch.randint(2, 128, (2, 16))
    query = torch.randint(2, 128, (2, 6))
    _, st, _ = m(facts)
    lg, _, _ = m(query, mem_state=st)
    lg.float().pow(2).mean().backward()
    mem = m.memories["1"]
    # qkv projection receives gradient from both the read (query) and the writes (facts)
    assert mem.qk.weight.grad is not None and mem.qk.weight.grad.abs().sum() > 0 and mem.v_proj.weight.grad.abs().sum() > 0
    if mem.W1_init.requires_grad:
        assert mem.W1_init.grad is not None and mem.W1_init.grad.abs().sum() > 0
    assert mem.gates.weight.grad.abs().sum() > 0


def test_lora_disabled_matches_base_and_merge_is_exact():
    m = tiny_model(randomize_memory=False)
    with torch.no_grad():
        for l in m.lora_modules:
            l.lora_B.normal_(std=0.1)
    x = torch.randint(2, 128, (1, 10))
    with torch.no_grad():
        ref = m.base(input_ids=x).logits.clone()
        with m.adapters_off():
            off = m.base(input_ids=x).logits
        on = m.base(input_ids=x).logits.clone()
        m.consolidate()
        merged = m.base(input_ids=x).logits
    assert torch.allclose(on, ref)
    assert not torch.allclose(on, off)
    assert torch.allclose(on, merged, atol=1e-4)
    assert len(m.consolidated) == 1


def test_generate_matches_greedy_full_forward():
    m = tiny_model()
    prompt = torch.randint(2, 128, (1, 9))
    with torch.no_grad():
        gen, st = m.generate(prompt, max_new_tokens=11, temperature=0, repetition_penalty=1.0,
                             eos_token_ids=[1])
        ids = prompt.clone()
        for _ in range(len(gen[0])):
            lg, _, _ = m(ids)
            nxt = lg[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
    assert ids[0, 9:].tolist() == gen[0]


def test_left_padded_batch_matches_single():
    m = tiny_model()
    a = torch.randint(2, 128, (1, 12))
    b = torch.randint(2, 128, (1, 7))
    pad = torch.zeros(1, 5, dtype=torch.long)
    batch = torch.cat([a, torch.cat([pad, b], 1)], 0)
    attn = torch.ones_like(batch)
    attn[1, :5] = 0
    with torch.no_grad():
        lb, stb, _ = m(batch, attention_mask=attn)
        la, sta, _ = m(a)
    assert torch.allclose(lb[0], la[0], atol=1e-4)
    # second element: memory writes of padding are masked, so written-token count is 7 - pending
    assert float(stb["1"].tokens_written[1]) <= 7


def test_write_only_gives_same_state():
    m = tiny_model()
    x = torch.randint(2, 128, (2, 19))
    with torch.no_grad():
        _, a, _ = m(x)
        lg, b, _ = m(x, write_only=True)
    assert lg is None
    for k in a:
        assert torch.allclose(a[k].W1, b[k].W1) and torch.allclose(a[k].S2, b[k].S2)


def test_empty_memory_reads_zero():
    m = tiny_model()
    x = torch.randint(2, 128, (1, 3))  # shorter than a chunk: nothing gets written
    with torch.no_grad():
        ref = m.base(input_ids=x).logits
        with m.memory_off():
            pass
        lg, st, _ = m(x)
    assert st["1"].tokens_written.item() == 0
    assert torch.allclose(lg, ref, atol=1e-5)


def test_original_context_recovers_pretrained_weights():
    m = tiny_model(randomize_memory=False)
    x = torch.randint(2, 128, (1, 10))
    with torch.no_grad():
        ref = m.base(input_ids=x).logits.clone()
        for l in m.lora_modules:
            l.lora_B.normal_(std=0.1)
        m.consolidate()
        with m.original():
            orig = m.base(input_ids=x).logits.clone()
        after = m.base(input_ids=x).logits
    assert torch.allclose(orig, ref, atol=1e-4)
    assert not torch.allclose(after, ref, atol=1e-3)
