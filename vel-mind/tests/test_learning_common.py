"""Helper condivisi dai test del modulo learning (nessun test qui)."""
from __future__ import annotations

import numpy as np
import torch
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from velmind.learning.corpus import EpisodeRecord

torch.set_num_threads(1)  # modelli minuscoli: più thread rallentano di ~40x per overhead

SPECIAL = ["<pad>", "<unk>", "<eos>", "NL"]


def make_tokenizer(words):
    """Tokenizer WordLevel veloce; il newline è normalizzato nel token ``NL``."""
    vocab = {w: i for i, w in enumerate(SPECIAL + sorted(set(words) - set(SPECIAL)))}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.normalizer = normalizers.Replace(Regex("\n"), " NL ")
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")


class SlowTok:
    """Tokenizer minimale senza offset (percorso di ripiego), stesso vocabolario."""

    is_fast = False

    def __init__(self, fast):
        self.vocab = fast.get_vocab()

    def encode(self, text, add_special_tokens=False):
        return [self.vocab.get(w, self.vocab["<unk>"]) for w in text.replace("\n", " NL ").split()]


def tiny_llama(vocab_size, seed=0, layers=2, hidden=32):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        initializer_range=0.15,  # lm_head non banale: con 0.02 i logit sono quasi costanti e LoRA non può muoverli
    )
    m = LlamaForCausalLM(cfg)
    m.eval()
    return m


def rec(agent=1, lineage=0, gen=0, t0=0, t1=3, lines=(), decisions=(), rewards=(), claims=(), source="agent", **kw):
    return EpisodeRecord(
        agent_id=agent,
        lineage=lineage,
        generation=gen,
        tick_start=t0,
        tick_end=t1,
        lines=list(lines),
        decisions=list(decisions),
        rewards=list(rewards),
        claims=list(claims),
        source=source,
        **kw,
    )
