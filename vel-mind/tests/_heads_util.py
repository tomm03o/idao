"""Utilità condivise dai test delle teste di campo (modello tiny random-init, tokenizer locale)."""
from __future__ import annotations

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

CORPUS = [
    "ko ta ki mu 0123456789 intent move rest speak the quick brown fox",
    "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ .,;:!?-_/\n\t",
] * 20


def make_tokenizer(vocab: int = 300) -> PreTrainedTokenizerFast:
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|pad|>", "<|eos|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(CORPUS, tr)
    return PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|eos|>", pad_token="<|pad|>")


def make_model(vocab: int = 64, hidden: int = 32, layers: int = 4, seed: int = 0, emb_scale: float = 1.0, init_range: float = 0.02) -> Qwen2ForCausalLM:
    """CausalLM tiny random-init costruito da config in memoria.

    ``init_range`` è la std di inizializzazione dei pesi dei blocchi: con il valore HF di 0.02 il
    residuo è dominato dall'embedding del token e lo stato dell'ultimo token quasi non dipende dal
    contesto (non è una mente)."""
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        initializer_range=init_range,
    )
    m = Qwen2ForCausalLM(cfg)
    m.get_input_embeddings().weight.data.normal_(0, emb_scale)
    return m.eval()
