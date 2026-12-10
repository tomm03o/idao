"""Evaluate inference-time learning of a (meta-trained) PlasticLM on held-out episodes.

Reports greedy-answer accuracy (the remembered value must appear in the answer)
on episodes built only from held-out names/cities/nonce words/numbers:

* no_memory  - the experience was never seen (lower bound, prior knowledge only)
* memory     - experience seen in previous conversations, only fast weights carry it
* in_context - experience pasted in the prompt (classic context window, upper reference)

plus robustness curves: more facts per episode, and recall after N unrelated
conversations written in between (interference / forgetting).
"""

import argparse
import json
import random

import torch

from plastic_lm.data.facts import CHITCHAT, SYSTEM_PROMPTS, make_episode
from plastic_lm.episodes import build_batch, generative_eval, judge, write_experience
from plastic_lm.model import PlasticLM


def interference_eval(model: PlasticLM, n_episodes: int, n_between: int, seed: int = 99) -> float:
    """Facts, then ``n_between`` unrelated conversations (other people's facts / chit-chat), then questions."""
    rng = random.Random(seed)
    hits = []
    tok = model.tokenizer
    for _ in range(n_episodes):
        ep = make_episode(rng, "eval", n_sessions=1, p_third=0.0, p_unknown=0.0, lang="it")
        batch = build_batch(model, [ep])
        state = write_experience(model, batch)
        for j in range(n_between):
            # unrelated conversation: third-person facts and chit-chat
            filler = make_episode(rng, "eval", n_sessions=1, n_facts=(0, 0), p_third=1.0, lang="it")
            fb = build_batch(model, [filler])
            state = write_experience(model, fb, state)
        sys_msg = {"role": "system", "content": SYSTEM_PROMPTS["it"][0]}
        for qa in ep.qas:
            ids, wm = model.encode_chat([sys_msg, {"role": "user", "content": qa.question}])
            gen, _ = model.generate(ids, mem_state=state, write_mask=wm, max_new_tokens=24, temperature=0.0,
                                    repetition_penalty=1.0)
            hits.append(judge(tok.decode(gen[0], skip_special_tokens=True), qa.value))
    return sum(hits) / max(1, len(hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/meta")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = PlasticLM.load(args.ckpt).eval()
    rng = random.Random(4321)
    eps = [make_episode(rng, "eval", n_sessions=rng.choice([1, 2, 3])) for _ in range(args.episodes)]
    report = {}
    for name, kw in (("memory", dict(use_memory=True)), ("no_memory", dict(use_memory=False)),
                     ("in_context", dict(use_memory=False, in_context=True))):
        r = generative_eval(model, eps, **kw)
        report[name] = {k: v for k, v in r.items() if k != "samples"}
        report[name + "_samples"] = r["samples"][:8]
        print(name, json.dumps(report[name]), flush=True)
    if not args.quick:
        rng = random.Random(777)
        report["more_facts"] = {}
        for nf in (3, 6, 9):
            eps2 = [make_episode(rng, "eval", n_sessions=2, n_facts=(nf, nf), n_questions=(3, 3), p_unknown=0.0)
                    for _ in range(max(8, args.episodes // 3))]
            r = generative_eval(model, eps2, use_memory=True)
            report["more_facts"][nf] = r["all"]
            print("facts", nf, r["all"], flush=True)
        report["interference"] = {}
        for nb in (0, 2, 5, 10):
            acc = interference_eval(model, max(8, args.episodes // 4), nb)
            report["interference"][nb] = acc
            print("unrelated conversations in between", nb, acc, flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
