"""Batching, losses and evaluation for memory episodes (shared by training and eval)."""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .data.chat_tokens import encode_session, pad_sessions
from .data.facts import Episode, make_episode
from .model import PlasticLM


@dataclass
class EpisodeBatch:
    episodes: list[Episode]
    writes: list[dict]  # one padded batch per write session
    query: dict


def insert_general_turn(rng: random.Random, ep: Episode, bank: list[dict]) -> int | None:
    """Insert one general Q/A (answered by the reference model) into the query session."""
    cands = [b for b in bank if b["lang"] == ep.lang] or bank
    if not cands:
        return None
    g = rng.choice(cands)
    n_turns = (len(ep.query) - 1) // 2
    pos = rng.randint(0, n_turns)
    idx = 1 + 2 * pos
    ep.query[idx:idx] = [{"role": "user", "content": g["prompt"]}, {"role": "assistant", "content": g["answer"]}]
    return idx + 1


def build_batch(model: PlasticLM, episodes: list[Episode], kl_turns: list[set[int]] | None = None) -> EpisodeBatch:
    tok = model.tokenizer
    stop = model.stop_token_ids()
    n_sess = len(episodes[0].write_sessions)
    assert all(len(e.write_sessions) == n_sess for e in episodes)
    writes = []
    for s in range(n_sess):
        writes.append(pad_sessions([encode_session(tok, e.write_sessions[s], stop) for e in episodes],
                                   tok.pad_token_id))
    kl_turns = kl_turns or [set() for _ in episodes]
    query = pad_sessions([encode_session(tok, e.query, stop, supervise="assistant", kl_turns=k)
                          for e, k in zip(episodes, kl_turns)], tok.pad_token_id)
    return EpisodeBatch(episodes, writes, query)


def sample_batch(model: PlasticLM, rng: random.Random, batch_size: int, split: str, bank: list[dict] | None,
                 p_general: float = 0.5, sessions_choices=(1, 1, 2, 2, 3), **episode_kw) -> EpisodeBatch:
    n_sess = rng.choice(sessions_choices)
    eps, kls = [], []
    for _ in range(batch_size):
        e = make_episode(rng, split, n_sessions=n_sess, **episode_kw)
        k = set()
        if bank and rng.random() < p_general:
            idx = insert_general_turn(rng, e, bank)
            if idx is not None:
                k.add(idx)
        eps.append(e)
        kls.append(k)
    return build_batch(model, eps, kls)


def write_experience(model: PlasticLM, batch: EpisodeBatch, state=None):
    """Commit all write sessions to memory, one fresh KV context per session."""
    B = len(batch.episodes)
    state = state if state is not None else model.init_memory(B)
    for w in batch.writes:
        _, state, _ = model(w["input_ids"], attention_mask=w["attention_mask"], mem_state=state,
                            write_mask=w["write_mask"], write_only=True)
    return state


def _selected_logits(model: PlasticLM, hidden: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    return model.base.lm_head(hidden[sel])


def query_losses(model: PlasticLM, batch: EpisodeBatch, state, kl_other_weight: float = 0.2,
                 compute_reference: bool = True, max_other_positions: int = 96) -> dict:
    """Teacher-forced losses on the query session.

    Returns dict with ``ce`` (answers), ``kl_general``, ``kl_other`` and token accuracy.
    """
    q = batch.query
    ids, attn = q["input_ids"], q["attention_mask"]
    _, _, hidden = model(ids, attention_mask=attn, mem_state=state, write_mask=q["write_mask"],
                         logits_to_keep=1, return_hidden=True)
    tgt = ids[:, 1:]
    hid = hidden[:, :-1]
    loss_sel = q["loss_mask"][:, 1:].bool()
    kl_sel = q["kl_mask"][:, 1:].bool()
    other_sel = attn[:, 1:].bool() & ~loss_sel & ~kl_sel
    if max_other_positions and int(other_sel.sum()) > max_other_positions:
        # a random subset is an unbiased estimate of the mean KL at a fraction of the memory
        idx = other_sel.nonzero()
        keep = idx[torch.randperm(idx.shape[0])[:max_other_positions]]
        other_sel = torch.zeros_like(other_sel)
        other_sel[keep[:, 0], keep[:, 1]] = True
    out = {}
    if loss_sel.any():
        lg = model.base.lm_head(hid[loss_sel]).float()
        t = tgt[loss_sel]
        out["ce"] = F.cross_entropy(lg, t)
        out["acc"] = (lg.argmax(-1) == t).float().mean().detach()
        out["n_ans_tokens"] = int(loss_sel.sum())
    else:
        out["ce"] = hid.sum() * 0.0
        out["acc"] = torch.tensor(float("nan"))
    if compute_reference and (kl_sel.any() or (kl_other_weight > 0 and other_sel.any())):
        with torch.no_grad(), model.reference():
            _, _, ref_hidden = model(ids, attention_mask=attn, logits_to_keep=1, return_hidden=True)
        ref_hid = ref_hidden[:, :-1]
        for name, sel in (("kl_general", kl_sel), ("kl_other", other_sel)):
            if not sel.any() or (name == "kl_other" and kl_other_weight <= 0):
                out[name] = hid.sum() * 0.0
                continue
            lp = F.log_softmax(model.base.lm_head(hid[sel]).float(), -1)
            with torch.no_grad():
                lr = F.log_softmax(model.base.lm_head(ref_hid[sel]).float(), -1)
            out[name] = (lr.exp() * (lr - lp)).sum(-1).mean()
    else:
        out["kl_general"] = hid.sum() * 0.0
        out["kl_other"] = hid.sum() * 0.0
    return out


# ------------------------------------------------------------------ eval
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]+", " ", s)


NEGATIONS = ("non me l", "non lo so", "non mi hai", "haven t", "don t know", "never told", "not told",
             "didn t tell", "non ho", "non so")


def judge(answer: str, value: str | None) -> bool:
    a = _norm(answer)
    if value is None:
        return any(n in a for n in NEGATIONS)
    v = _norm(value).strip()
    for article in ("la ", "il ", "lo ", "le ", "gli ", "i ", "l ", "the "):
        if v.startswith(article):
            v = v[len(article):]
            break
    return f" {v} " in f" {a} "


@torch.no_grad()
def generative_eval(model: PlasticLM, episodes: list[Episode], use_memory: bool = True,
                    in_context: bool = False, max_new_tokens: int = 24) -> dict:
    """Greedy answers to each question of each episode in a fresh session.

    use_memory=False: the write sessions are not experienced (the model starts
    with an empty memory) - lower bound. in_context=True: the write sessions are
    pasted into the query context instead (classic context window) - reference.
    """
    tok = model.tokenizer
    stop = model.stop_token_ids()
    hits = {"all": [], "first": [], "third": [], "update": [], "unknown": []}
    samples = []
    for ep in episodes:
        batch = build_batch(model, [ep])
        state = write_experience(model, batch) if use_memory else model.init_memory(1)
        prior = []
        if in_context:
            for sess in ep.write_sessions:
                prior += [m for m in sess[1:]]
        system = ep.query[0]
        qa_i = 0
        for i in range(1, len(ep.query), 2):
            user, gold = ep.query[i], ep.query[i + 1]
            # general bank turns are not in qas
            match = [qa for qa in ep.qas if user["content"].endswith(qa.question)]
            msgs = [system] + prior + ep.query[1:i] + [user]
            ids, wm = model.encode_chat(msgs)
            gen, _ = model.generate(ids, mem_state=state, write_mask=wm, max_new_tokens=max_new_tokens,
                                    temperature=0.0, repetition_penalty=1.0, eos_token_ids=stop)
            text = tok.decode(gen[0], skip_special_tokens=True)
            if not match:
                continue
            qa = match[0]
            ok = judge(text, qa.value)
            hits["all"].append(ok)
            hits[qa.kind].append(ok)
            if len(samples) < 12:
                samples.append({"q": user["content"], "gold": gold["content"], "pred": text, "ok": ok})
            qa_i += 1
    res = {k: (sum(v) / len(v) if v else float("nan"), len(v)) for k, v in hits.items()}
    res["samples"] = samples
    return res


def fixed_eval_episodes(n: int, seed: int = 1234, split: str = "eval", **kw) -> list[Episode]:
    rng = random.Random(seed)
    return [make_episode(rng, split, **kw) for _ in range(n)]
