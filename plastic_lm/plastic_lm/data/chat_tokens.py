"""Chat tokenisation with per-token masks (write / loss / kl) and padded batching."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class EncodedSession:
    ids: list[int]
    write: list[int]  # 1 = token is written to the fast memory
    loss: list[int]  # 1 = token is a supervised target (assistant answer)
    kl: list[int]  # 1 = token is supervised towards the reference model


def _render(tok, messages, add_generation_prompt):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def _ids(tok, text):
    return tok(text, add_special_tokens=False).input_ids


def encode_session(tok, messages: list[dict], stop_ids: list[int], supervise: str = "none",
                   kl_turns: set[int] | None = None, mask_system: bool = True) -> EncodedSession:
    """Encode a conversation.

    supervise: "none" | "assistant" - which assistant turns get loss=1. ``kl_turns``
    are indices of assistant messages supervised towards the reference model
    instead of hard labels. Assistant targets include the end-of-turn token so
    the model learns to stop.
    """
    full_text = _render(tok, messages, add_generation_prompt=False)
    ids = _ids(tok, full_text)
    write = [1] * len(ids)
    loss = [0] * len(ids)
    kl = [0] * len(ids)
    if mask_system and messages and messages[0]["role"] == "system":
        sys_ids = _ids(tok, _render(tok, messages[:1], add_generation_prompt=False))
        if ids[: len(sys_ids)] == sys_ids:
            for i in range(len(sys_ids)):
                write[i] = 0
    kl_turns = kl_turns or set()
    stop = set(stop_ids)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        if supervise != "assistant" and i not in kl_turns:
            continue
        prefix = _ids(tok, _render(tok, messages[:i], add_generation_prompt=True))
        upto = _ids(tok, _render(tok, messages[: i + 1], add_generation_prompt=False))
        if ids[: len(upto)] != upto or upto[: len(prefix)] != prefix:
            raise ValueError("chat template is not prefix-consistent; cannot locate assistant span")
        end = len(upto)
        # cut trailing tokens after the stop token (e.g. the newline after <|im_end|>)
        for j in range(len(prefix), len(upto)):
            if upto[j] in stop:
                end = j + 1
                break
        target = kl if i in kl_turns else loss
        for j in range(len(prefix), end):
            target[j] = 1
    return EncodedSession(ids, write, loss, kl)


def pad_sessions(sessions: list[EncodedSession], pad_id: int) -> dict[str, torch.Tensor]:
    T = max(len(s.ids) for s in sessions)
    B = len(sessions)
    out = {
        "input_ids": torch.full((B, T), pad_id, dtype=torch.long),
        "attention_mask": torch.zeros(B, T, dtype=torch.long),
        "write_mask": torch.zeros(B, T, dtype=torch.long),
        "loss_mask": torch.zeros(B, T, dtype=torch.long),
        "kl_mask": torch.zeros(B, T, dtype=torch.long),
    }
    for b, s in enumerate(sessions):
        n = len(s.ids)
        out["input_ids"][b, :n] = torch.tensor(s.ids)
        out["attention_mask"][b, :n] = 1
        out["write_mask"][b, :n] = torch.tensor(s.write)
        out["loss_mask"][b, :n] = torch.tensor(s.loss)
        out["kl_mask"][b, :n] = torch.tensor(s.kl)
    return out
