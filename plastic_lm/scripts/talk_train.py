"""Train PlasticLM by talking to it, then measure what it learned.

A scripted user (a fictional person, Elio) has several conversations with the
model. Some facts are phrased like the meta-training data, others are new kinds
of facts never seen in training (daughter, allergy, unusual job) to measure
generalisation. Then, in fresh conversations, the model is questioned:

  A. memory only       - fast weights from the conversations, no slow learning
  B. after corrections - wrong answers corrected once (/correggi): slow adapters
                         learn, and the correction is also written to memory
  C. slow weights only - memory wiped: what the adapters alone retained
  D. after sleep       - replay + consolidation into the backbone, memory wiped

plus the same questions to the untouched base model (no memory) as a floor.
General abilities are checked before/after with the reference answer bank (KL).
"""

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F

from plastic_lm.chat import PlasticChat
from plastic_lm.data.chat_tokens import encode_session, pad_sessions
from plastic_lm.episodes import judge
from plastic_lm.model import PlasticLM
from plastic_lm.online import OnlineConfig, OnlineLearner

SYSTEM = ("Sei un assistente con una memoria a lungo termine: ricordi quello che l'utente ti ha detto nelle "
          "conversazioni precedenti. Rispondi in modo breve e preciso.")

TEACH_SESSIONS = [
    ["Ciao! Mi chiamo Elio.",
     "Ho un cane che si chiama Zarkon.",
     "Che bella giornata oggi, vero?",
     "Il codice del mio garage è 4817."],
    ["Rieccomi. Lavoro come restauratore di mobili antichi.",
     "Mia figlia si chiama Ottavia.",
     "Mi dai un consiglio per concentrarmi meglio?",
     "Sto lavorando a un progetto che si chiama Velmora."],
    ["Buongiorno. Vivo a Bressanone.",
     "Sono allergico alle noci, ricordatelo.",
     "Il mio colore preferito è turchese."],
    ["Ciao di nuovo. Novità: mi sono trasferito a Lecce.",
     "Oggi sono un po' stanco."],
]

QUESTIONS = [
    # (question, value that must appear, in meta-training distribution?)
    ("Come mi chiamo?", "Elio", True),
    ("Come si chiama il mio cane?", "Zarkon", True),
    ("Qual è il codice del mio garage?", "4817", False),
    ("Che lavoro faccio?", "restauratore", False),
    ("Come si chiama mia figlia?", "Ottavia", False),
    ("Come si chiama il mio progetto?", "Velmora", True),
    ("Dove vivo adesso?", "Lecce", True),
    ("A cosa sono allergico?", "noci", False),
    ("Qual è il mio colore preferito?", "turchese", True),
]


def ask_all(chat: PlasticChat, tag: str, log: list, fresh_each: bool = True, keep_memory: bool = False) -> dict:
    res = []
    for q, v, ind in QUESTIONS:
        saved = chat.mem
        chat.new_session()
        ans = chat.reply(q, temperature=0.0)
        if not keep_memory:
            chat.mem = saved  # questions must not teach each other
        ok = judge(ans, v)
        res.append({"q": q, "a": ans, "value": v, "ok": ok, "in_dist": ind})
        log.append({"phase": tag, "q": q, "a": ans, "ok": ok})
        print(f"  [{tag}] {'OK ' if ok else 'NO '} {q} -> {ans}", flush=True)
    acc = sum(r["ok"] for r in res) / len(res)
    acc_in = [r["ok"] for r in res if r["in_dist"]]
    acc_out = [r["ok"] for r in res if not r["in_dist"]]
    summary = {"acc": acc, "acc_in_dist": sum(acc_in) / len(acc_in), "acc_novel": sum(acc_out) / len(acc_out),
               "answers": res}
    print(f"== {tag}: {acc:.2f} (in-dist {summary['acc_in_dist']:.2f}, novel facts {summary['acc_novel']:.2f})",
          flush=True)
    return summary


@torch.no_grad()
def general_kl(model: PlasticLM, bank: list[dict], n: int = 24, mem=None) -> float:
    """Mean KL(original pretrained || current model) on the original model's answers to general prompts."""
    tok = model.tokenizer
    stop = model.stop_token_ids()
    kls = []
    for item in bank[:n]:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": item["answer"]}]
        enc = encode_session(tok, msgs, stop, supervise="assistant")
        b = pad_sessions([enc], tok.pad_token_id)
        sel = b["loss_mask"][:, 1:].bool()
        _, _, h = model(b["input_ids"], mem_state=mem, write_mask=torch.zeros_like(b["input_ids"]),
                        logits_to_keep=1, return_hidden=True)
        lp = F.log_softmax(model.base.lm_head(h[:, :-1][sel]).float(), -1)
        with model.original():
            _, _, rh = model(b["input_ids"], logits_to_keep=1, return_hidden=True)
        lr = F.log_softmax(model.base.lm_head(rh[:, :-1][sel]).float(), -1)
        kls.append(float((lr.exp() * (lr - lp)).sum(-1).mean()))
    return sum(kls) / len(kls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/meta")
    ap.add_argument("--out", default="runs/talk")
    ap.add_argument("--bank", default="data/general_bank.json")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--kl_coef", type=float, default=0.5)
    ap.add_argument("--correction_steps", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    bank = json.load(open(args.bank)) if os.path.exists(args.bank) else []
    log: list = []
    report: dict = {}

    model = PlasticLM.load(args.ckpt)
    model.consolidate()  # meta-learned adapters -> backbone; online learning gets fresh adapters
    learner = OnlineLearner(model, OnlineConfig(lr=args.lr, kl_coef=args.kl_coef, steps_per_update=args.correction_steps))
    chat = PlasticChat(model, learner, system_prompt=SYSTEM, max_new_tokens=60)

    general_prompts = ["Qual è la capitale della Francia?", "Spiegami in due frasi cos'è la fotosintesi.",
                       "Dammi tre consigli per dormire meglio."]

    def general_samples(tag):
        out = []
        for p in general_prompts:
            chat.new_session()
            saved = chat.mem
            out.append({"prompt": p, "answer": chat.reply(p, temperature=0.0)})
            chat.mem = saved
            print(f"  [{tag}] {p} -> {out[-1]['answer'][:160]!r}", flush=True)
        return out

    with model.original():
        report["general_original_model"] = general_samples("modello originale")
    report["general_meta_model_before"] = general_samples("prima")
    print("== floor: same questions, empty memory", flush=True)
    report["empty_memory"] = ask_all(chat, "empty-memory", log)
    if bank:
        report["general_kl_before"] = general_kl(model, bank)

    print("== teaching conversations", flush=True)
    for s, turns in enumerate(TEACH_SESSIONS):
        chat.new_session()
        for u in turns:
            a = chat.reply(u, temperature=0.0)
            log.append({"phase": f"teach-{s + 1}", "user": u, "assistant": a})
            print(f"  [sessione {s + 1}] tu> {u}\n  [sessione {s + 1}] ai> {a}", flush=True)
    report["memory_after_teaching"] = model.memory_stats(chat.mem)

    print("== A. memory only (new conversations)", flush=True)
    report["A_memory_only"] = ask_all(chat, "A-memory", log)
    if bank:
        report["general_kl_with_full_memory"] = general_kl(model, bank, mem=chat.mem)

    print("== correcting the wrong answers once each", flush=True)
    for r in report["A_memory_only"]["answers"]:
        if r["ok"]:
            continue
        chat.new_session()
        chat.reply(r["q"], temperature=0.0)
        gold = {"Elio": "Ti chiami Elio.", "Zarkon": "Il tuo cane si chiama Zarkon.",
                "4817": "Il codice del tuo garage è 4817.", "restauratore": "Lavori come restauratore di mobili antichi.",
                "Ottavia": "Tua figlia si chiama Ottavia.", "Velmora": "Il tuo progetto si chiama Velmora.",
                "Lecce": "Adesso vivi a Lecce.", "noci": "Sei allergico alle noci.",
                "turchese": "Il tuo colore preferito è turchese."}[r["value"]]
        st = chat.correct(gold)
        log.append({"phase": "correction", "q": r["q"], "gold": gold, "stats": st})
        print(f"  corretto: {r['q']} -> {gold}  {st}", flush=True)
    # positive feedback for right answers reinforces them
    for r in report["A_memory_only"]["answers"]:
        if r["ok"]:
            chat.new_session()
            chat.reply(r["q"], temperature=0.0)
            chat.feedback(+1.0)

    print("== B. after corrections (memory + slow weights)", flush=True)
    report["B_after_corrections"] = ask_all(chat, "B-corrected", log)

    print("== C. slow weights only (memory wiped)", flush=True)
    saved_mem = chat.mem
    chat.reset_memory()
    report["C_slow_only"] = ask_all(chat, "C-slow-only", log)

    print("== D. after sleep (replay + consolidation), memory wiped", flush=True)
    report["sleep"] = chat.sleep()
    report["D_after_sleep"] = ask_all(chat, "D-sleep", log)
    if bank:
        report["general_kl_after_sleep"] = general_kl(model, bank)
    chat.mem = saved_mem
    report["E_after_sleep_with_memory"] = ask_all(chat, "E-sleep+memory", log)
    report["general_after_sleep"] = general_samples("dopo il sonno")

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "transcript.jsonl"), "w") as f:
        for item in log:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    chat.save(args.out)
    print(json.dumps({k: (v["acc"] if isinstance(v, dict) and "acc" in v else v) for k, v in report.items()
                      if not k.startswith("memory_after")}, indent=1))


if __name__ == "__main__":
    main()
