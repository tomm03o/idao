"""Test del backend locale su un modello tiny random-init (nessun download)."""
import random
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("regex")

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from velmind.backends import Constraint, GenRequest  # noqa: E402
from velmind.backends.hf_local import HFLocalBackend  # noqa: E402

pytestmark = pytest.mark.torch

CORPUS = [
    "ko ta ki mu 0123456789 intent move rest speak the quick brown fox",
    "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ .,;:!?-_/\n\t",
] * 20


def make_tokenizer(vocab=400):
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|pad|>", "<|eos|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(CORPUS, tr)
    return PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|eos|>", pad_token="<|pad|>")


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


def make_model(tok, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
        tie_word_embeddings=False,
    )
    m = Qwen2ForCausalLM(cfg)
    # embedding scala 1 e lm_head scala 0.2: distribuzioni di uscita non quasi uniformi e sensibili agli input
    m.get_input_embeddings().weight.data.normal_(0, 1.0)
    m.lm_head.weight.data.normal_(0, 0.2)
    return m.eval()


@pytest.fixture(scope="module")
def be(tok):
    return HFLocalBackend(make_model(tok), tok, device="cpu", max_batch=8)


def req(i, prompt="ko ta ki mu ", **kw):
    kw.setdefault("max_tokens", 12)
    kw.setdefault("temperature", 0.9)
    return GenRequest(request_id=f"q{i}", prompt=prompt, **kw)


def test_capabilities_and_shapes(be):
    c = be.capabilities
    assert c.soft_tokens and c.hidden_capture and c.guided_regex and c.guided_choice and c.lora and not c.prefix_cache
    assert be.hidden_size == 32 and be.num_layers == 3 and c.context_window == 512


def test_determinism_with_seed_and_difference_across_seeds(be):
    a = be.generate_batch([req(0, seed=1), req(1, seed=2)])
    b = be.generate_batch([req(0, seed=1), req(1, seed=2)])
    assert [x.text for x in a] == [x.text for x in b]
    assert a[0].text != a[1].text
    assert all(x.ok for x in a) and a[0].completion_tokens > 0 and a[0].prompt_tokens == len(be.encode("ko ta ki mu "))


def test_greedy_matches_manual_argmax_loop(be):
    """La KV cache + padding a sinistra devono dare gli stessi token di un forward completo senza cache."""
    prompt = "ko ta ki mu 12 "
    r = be.generate_batch([req(0, prompt, temperature=0.0, max_tokens=6, stop=())])[0]
    ids = be.encode(prompt)
    out = []
    with torch.inference_mode():
        for _ in range(6):
            lg = be.model(input_ids=torch.tensor([ids + out])).logits[0, -1]
            t = int(lg.argmax())
            if t == be.eos_id:
                break
            out.append(t)
    assert r.text == be.decode(out)


def test_batch_with_different_lengths_equals_single_greedy(be):
    ps = ["ko ", "ko ta ki mu ko ta ki mu ko ta", "intent move rest speak "]
    batch = be.generate_batch([req(i, p, temperature=0.0, max_tokens=8) for i, p in enumerate(ps)])
    for i, p in enumerate(ps):
        single = be.generate_batch([req(i, p, temperature=0.0, max_tokens=8)])[0]
        assert single.text == batch[i].text, (p, single.text, batch[i].text)


def test_stop_strings_and_length(be):
    r = be.generate_batch([req(0, temperature=0.0, max_tokens=20)])[0]
    assert r.finish_reason in ("length", "stop")
    if len(r.text) > 3:
        cut = r.text[2:4]
        r2 = be.generate_batch([req(0, temperature=0.0, max_tokens=20, stop=(cut,))])[0]
        assert cut not in r2.text and r2.finish_reason == "stop" and r.text.startswith(r2.text)


def test_regex_mask_always_valid(be):
    pats = [r"ko (ta|ki) [0-9]{1,3}", r"[a-c]{3,6}", r"intent/(move|rest|speak)"]
    reqs = []
    for i in range(12):
        reqs.append(req(i, "ko ", temperature=1.0, max_tokens=24, seed=i, constraint=Constraint("regex", pattern=pats[i % 3])))
    res = be.generate_batch(reqs)
    for r, q in zip(res, reqs):
        assert r.ok, r.error
        assert re.fullmatch(q.constraint.pattern, r.text), (q.constraint.pattern, r.text, r.finish_reason)
        assert r.finish_reason == "stop"


def test_regex_mask_matches_bruteforce(be):
    """La DFS sul trie deve coincidere con il controllo token per token."""
    import regex

    pat = r"[a-c]{2,5}x?"
    rx = regex.compile(pat, regex.DOTALL)
    ts = be._token_strings()
    for prefix in ["", "a", "ab", "abcab", "abcabc"]:
        m = be._regex_mask(pat, rx, prefix)
        brute = np.zeros(be.vocab_size, dtype=bool)
        for i, piece in enumerate(ts.pieces):
            if piece is not None and rx.fullmatch(prefix + piece, partial=True):
                brute[i] = True
        assert (m == brute).all(), prefix


def test_choice_scoring_exact(be):
    prompt = "ko ta ki mu "
    choices = ("intent/move", "intent/rest", "ko")
    r = be.generate_batch([req(0, prompt, temperature=0.0, constraint=Constraint("choice", choices=choices), logprobs=2)])[0]
    assert r.ok and r.text in choices
    ids = be.encode(prompt)
    best, best_s = None, -1e9
    with torch.inference_mode():
        for c in choices:
            full = be.encode(prompt + c)
            cid = full[len(ids) :]
            lg = torch.log_softmax(be.model(input_ids=torch.tensor([full])).logits[0].float(), -1)
            s = sum(float(lg[len(ids) - 1 + t, tid]) for t, tid in enumerate(cid))
            if s > best_s:
                best, best_s = c, s
    assert r.text == best
    assert len(r.token_logprobs) == r.completion_tokens
    # campionamento: con T alta compaiono più candidate
    same_len = ("ko", "ta", "ki", "mu")
    seen = {be.generate_batch([req(0, prompt, temperature=8.0, seed=s, constraint=Constraint("choice", choices=same_len))])[0].text for s in range(40)}
    assert len(seen) >= 2 and seen <= set(same_len)


def test_soft_tokens_change_output_and_validate(be):
    prompt = "ko ta ki mu ko ta"
    n = len(be.encode(prompt))
    base = dict(temperature=1.5, max_tokens=8)
    cap = dict(capture_layer=3, capture_positions=(-1,))
    rng = np.random.default_rng(0)
    vec = (rng.standard_normal((2, be.hidden_size)) * 3).astype(np.float32)
    # l'ultimo token domina il residuo del modello random: per un effetto sul testo includiamolo
    pos = (1, n - 1)
    # il modello random tiny ha uscita greedy quasi degenere: confrontiamo lo stato nascosto e i campioni
    plain = be.generate_batch([req(0, prompt, seed=5, **base, **cap)])[0]
    soft = be.generate_batch([req(0, prompt, seed=5, soft_tokens=vec, soft_positions=pos, **base, **cap)])[0]
    assert soft.ok and not np.allclose(soft.hidden.astype(np.float32), plain.hidden.astype(np.float32), atol=1e-3)
    plain_texts = [be.generate_batch([req(0, prompt, seed=s, **base)])[0].text for s in range(10)]
    soft_texts = [be.generate_batch([req(0, prompt, seed=s, soft_tokens=vec, soft_positions=pos, **base)])[0].text for s in range(10)]
    assert plain_texts != soft_texts
    again = be.generate_batch([req(0, prompt, seed=5, soft_tokens=vec, soft_positions=pos, **base)])[0]
    assert again.text == soft.text
    # iniettare esattamente gli embedding veri nelle stesse posizioni è un no-op
    ids = be.encode(prompt)
    with torch.inference_mode():
        emb = be.model.get_input_embeddings()(torch.tensor(ids))[list(pos)].numpy()
    same = be.generate_batch([req(0, prompt, seed=5, soft_tokens=emb, soft_positions=pos, **base, **cap)])[0]
    assert same.text == plain.text
    np.testing.assert_allclose(same.hidden.astype(np.float32), plain.hidden.astype(np.float32), atol=2e-3)
    # posizioni negative ed errori di validazione
    neg = be.generate_batch([req(0, prompt, soft_tokens=vec[:1], soft_positions=(-1,), **base)])[0]
    assert neg.ok
    for bad in [dict(soft_tokens=vec, soft_positions=(1,)), dict(soft_tokens=vec[:, :5], soft_positions=(1, 2)), dict(soft_tokens=vec[:1], soft_positions=(999,)), dict(soft_tokens=vec, soft_positions=(2, 2))]:
        r = be.generate_batch([req(0, prompt, **bad, **base)])[0]
        assert not r.ok and r.error
    # un errore non contamina le altre richieste del batch
    mix = be.generate_batch([req(0, prompt, seed=5, soft_tokens=vec, soft_positions=(1,), **base), req(1, prompt, seed=5, **base)])
    assert not mix[0].ok and mix[1].text == plain.text


def test_soft_tokens_with_choice(be):
    prompt = "ko ta ki mu "
    n = len(be.encode(prompt))
    vec = (np.random.default_rng(1).standard_normal((1, be.hidden_size)) * 5).astype(np.float32)
    ch = Constraint("choice", choices=("ko", "ta", "ki", "mu"))
    a = be.generate_batch([req(0, prompt, temperature=5.0, seed=3, constraint=ch)])[0]
    sc = [be.generate_batch([req(0, prompt, temperature=5.0, seed=s, constraint=ch, soft_tokens=vec, soft_positions=(n - 1,))])[0].text for s in range(12)]
    pl = [be.generate_batch([req(0, prompt, temperature=5.0, seed=s, constraint=ch)])[0].text for s in range(12)]
    assert a.ok and sc != pl


def test_hidden_capture_matches_forward(be):
    prompt = "ko ta ki mu ko ta ki"
    ids = be.encode(prompt)
    with torch.inference_mode():
        hs = be.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
    assert len(hs) == be.num_layers + 1
    for layer in (0, 2, 3):
        r = be.generate_batch([req(0, prompt, capture_layer=layer, capture_positions=(0, 3, -1), max_tokens=2)])[0]
        assert r.hidden.dtype == np.float16 and r.hidden.shape == (3, be.hidden_size)
        want = hs[layer][0, [0, 3, len(ids) - 1]].to(torch.float16).numpy()
        np.testing.assert_allclose(r.hidden.astype(np.float32), want.astype(np.float32), atol=2e-3, rtol=1e-3)
    # con padding a sinistra (batch con prompt più lungo) il risultato non cambia
    long = req(1, "intent move rest speak " * 6, max_tokens=2)
    r = be.generate_batch([long, req(0, prompt, capture_layer=2, capture_positions=(-1,), max_tokens=2)])[1]
    np.testing.assert_allclose(r.hidden[0].astype(np.float32), hs[2][0, -1].to(torch.float16).numpy().astype(np.float32), atol=5e-3, rtol=2e-3)
    # catture anche con choice
    c = be.generate_batch([req(0, prompt, capture_layer=2, capture_positions=(-1,), constraint=Constraint("choice", choices=("ko", "ta")))])[0]
    np.testing.assert_allclose(c.hidden[0].astype(np.float32), hs[2][0, -1].to(torch.float16).numpy().astype(np.float32), atol=5e-3, rtol=2e-3)
    bad = be.generate_batch([req(0, prompt, capture_layer=99)])[0]
    assert not bad.ok


def test_lora_adapters_give_different_outputs(tok):
    from peft import LoraConfig, get_peft_model

    base = make_model(tok, seed=3)
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"], init_lora_weights=True)
    pm = get_peft_model(base, cfg, adapter_name="lin-a")
    pm.add_adapter("lin-b", cfg)
    for name, seed in (("lin-a", 1), ("lin-b", 2)):
        g = torch.Generator().manual_seed(seed)
        for n, p in pm.named_parameters():
            if f".{name}." in n and "lora_B" in n:
                p.data = torch.randn(p.shape, generator=g) * 0.8
    b = HFLocalBackend(pm.eval(), tok, device="cpu", max_batch=8)
    assert set(b.adapters()) == {"lin-a", "lin-b"}
    kw = dict(temperature=0.0, max_tokens=10)
    ra, rb, r0 = b.generate_batch([req(0, lora="lin-a", **kw), req(1, lora="lin-b", **kw), req(2, **kw)])
    assert ra.ok and rb.ok and r0.ok
    assert len({ra.text, rb.text, r0.text}) == 3
    # adapter disattivato == modello base originale
    plain = HFLocalBackend(make_model(tok, seed=3), tok, device="cpu").generate_batch([req(2, **kw)])[0]
    assert plain.text == r0.text
    bad = b.generate_batch([req(3, lora="ghost", **kw), req(4, lora="lin-a", **kw)])
    assert not bad[0].ok and bad[1].text == ra.text


def test_context_overflow_and_empty(be):
    r = be.generate_batch([req(0, "ko " * 600, max_tokens=4)])[0]
    assert not r.ok and "finestra" in r.error
    assert be.generate_batch([]) == []
    assert not be.generate_batch([req(0, "")])[0].ok


def test_meter(be):
    n = be.meter.requests
    be.generate_batch([req(0), req(1)])
    assert be.meter.requests == n + 2 and be.meter.completion_tokens > 0
