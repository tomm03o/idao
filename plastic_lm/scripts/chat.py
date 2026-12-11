"""Talk to PlasticLM. It learns while you talk.

    python scripts/chat.py --ckpt runs/meta --state runs/me

Commands (Italian / English):
  /bene  /good          reward the last answer (+1)            -> slow weights
  /male  /bad           punish the last answer (-1)            -> slow weights
  /correggi TEXT        the right answer was TEXT              -> slow weights + memory
  /nuova /new           new conversation (context cleared, memory kept)
  /dormi /sleep         consolidate: replay + merge adapters into the backbone
  /ricorda TEXT         write TEXT into memory without answering
  /dimentica /forget    wipe the fast memory
  /stato /stats         memory and learning statistics
  /salva /save          save everything to --state
  /esci  /quit          save and exit
"""

import argparse
import json
import os

import torch

from plastic_lm.chat import DEFAULT_SYSTEM, PlasticChat
from plastic_lm.model import PlasticConfig, PlasticLM
from plastic_lm.online import OnlineConfig, OnlineLearner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/meta", help="meta-trained PlasticLM directory (or a saved chat state)")
    ap.add_argument("--state", default="runs/chat_state", help="where the living model is saved")
    ap.add_argument("--base", default=None, help="start from a plain base model instead of --ckpt")
    ap.add_argument("--no_slow", action="store_true", help="disable slow-weight learning")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if os.path.exists(os.path.join(args.state, "plastic_config.json")):
        model = PlasticLM.load(args.state)
        print(f"[stato caricato da {args.state}]")
    elif args.base:
        model = PlasticLM(PlasticConfig(base_model=args.base))
    else:
        model = PlasticLM.load(args.ckpt)
    learner = None if args.no_slow else OnlineLearner(model, OnlineConfig(lr=args.lr))
    if learner is not None:
        learner.load(args.state)
    chat = PlasticChat(model, learner, system_prompt=args.system, temperature=args.temperature)
    chat.load_memory(args.state)
    print("PlasticLM pronto. /aiuto per i comandi.")
    while True:
        try:
            line = input("\ntu> ").strip()
        except (EOFError, KeyboardInterrupt):
            line = "/esci"
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            cmd = cmd.lower()
            if cmd in ("/esci", "/quit", "/exit"):
                chat.save(args.state)
                print(f"[salvato in {args.state}]")
                break
            elif cmd in ("/aiuto", "/help"):
                print(__doc__)
            elif cmd in ("/bene", "/good"):
                print("[apprendimento]", json.dumps(chat.feedback(+1.0)))
            elif cmd in ("/male", "/bad"):
                print("[apprendimento]", json.dumps(chat.feedback(-1.0)))
            elif cmd in ("/correggi", "/fix"):
                if not arg:
                    print("uso: /correggi risposta giusta")
                else:
                    print("[apprendimento]", json.dumps(chat.correct(arg)))
            elif cmd in ("/nuova", "/new"):
                chat.new_session()
                print("[nuova conversazione: il contesto è vuoto, la memoria no]")
            elif cmd in ("/dormi", "/sleep"):
                print("[consolidamento]", json.dumps(chat.sleep()))
            elif cmd in ("/ricorda", "/remember"):
                chat.experience(arg)
                print("[scritto in memoria]")
            elif cmd in ("/dimentica", "/forget"):
                chat.reset_memory()
                print("[memoria veloce azzerata]")
            elif cmd in ("/stato", "/stats"):
                print(json.dumps(chat.stats(), indent=1))
            elif cmd in ("/salva", "/save"):
                chat.save(args.state)
                print(f"[salvato in {args.state}]")
            else:
                print("comando sconosciuto, /aiuto")
            continue
        print("\nai>", chat.reply(line))


if __name__ == "__main__":
    main()
