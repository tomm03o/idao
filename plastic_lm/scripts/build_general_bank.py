"""Build a bank of general prompts answered by the *reference* model.

During meta-training these answers are teacher-forced and the plastic model is
pulled towards the reference distribution on them (KL), so that learning to use
the memory does not erode general abilities. No external dataset is needed.
"""

import argparse
import json
import random

import torch

from plastic_lm.model import PlasticConfig, PlasticLM

TOPICS_IT = ["la fotosintesi", "la gravità", "l'inflazione", "il Rinascimento", "i buchi neri", "la democrazia",
             "il ciclo dell'acqua", "l'intelligenza artificiale", "il DNA", "la Rivoluzione francese",
             "l'energia solare", "i vulcani", "la memoria umana", "il sistema immunitario", "la blockchain",
             "il riscaldamento globale", "la teoria dell'evoluzione", "il teorema di Pitagora", "l'Impero romano",
             "il jazz", "la meccanica quantistica", "le api", "il caffè", "Internet", "la Luna"]
TOPICS_EN = ["photosynthesis", "gravity", "inflation", "the Renaissance", "black holes", "democracy",
             "the water cycle", "machine learning", "DNA", "volcanoes", "the immune system", "climate change",
             "evolution", "the Roman Empire", "jazz", "quantum mechanics", "bees", "coffee", "the internet"]
TEMPLATES_IT = ["Spiegami in due frasi cos'è {t}.", "Dimmi una curiosità su {t}.", "Perché è importante {t}?",
                "Scrivi una breve poesia su {t}.", "Riassumi in poche parole {t}."]
TEMPLATES_EN = ["Explain {t} in two sentences.", "Tell me a fun fact about {t}.", "Why does {t} matter?",
                "Write a short poem about {t}.", "Summarize {t} in a few words."]
MISC_IT = ["Quanto fa 17 per 6?", "Traduci in inglese: 'domani vado al mare con gli amici'.",
           "Dammi tre consigli per dormire meglio.", "Qual è la capitale del Canada?",
           "Scrivi una email breve per rimandare una riunione.", "Come si prepara un caffè con la moka?",
           "Elenca quattro pianeti del sistema solare.", "Che differenza c'è tra virus e batteri?",
           "Correggi questa frase: 'io sono andato al cinema ieri sera con le mie amico'.",
           "Suggeriscimi un nome per un gatto nero.", "Come posso imparare a programmare in Python?",
           "Qual è il contrario di 'generoso'?", "Scrivi un haiku sull'autunno.",
           "Calcola il 15% di 240.", "Cos'è una funzione in matematica?", "Ciao, come stai?",
           "Raccontami una barzelletta.", "Che cosa significa 'carpe diem'?"]
MISC_EN = ["What is 23 times 4?", "Translate to Italian: 'the weather is lovely today'.",
           "Give me three tips to stay productive.", "What is the capital of Australia?",
           "Write a short email to reschedule a meeting.", "List four programming languages.",
           "What's the difference between weather and climate?", "Suggest a name for a small bakery.",
           "How do I boil an egg?", "Hello! How are you today?", "Tell me a joke.",
           "What does 'serendipity' mean?"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="data/general_bank.json")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    rng = random.Random(args.seed)
    prompts = []
    for t in TOPICS_IT:
        prompts.append(("it", rng.choice(TEMPLATES_IT).format(t=t)))
    for t in TOPICS_EN:
        prompts.append(("en", rng.choice(TEMPLATES_EN).format(t=t)))
    prompts += [("it", p) for p in MISC_IT] + [("en", p) for p in MISC_EN]
    model = PlasticLM(PlasticConfig(base_model=args.base)).eval()
    from plastic_lm.data.facts import SYSTEM_PROMPTS
    bank = []
    for i, (lang, p) in enumerate(prompts):
        sys_prompt = SYSTEM_PROMPTS[lang][i % len(SYSTEM_PROMPTS[lang])]
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": p}]
        ids, _ = model.encode_chat(msgs)
        with model.reference():
            gen, _ = model.generate(ids, max_new_tokens=args.max_new_tokens, temperature=0.0,
                                    repetition_penalty=1.05)
        ans = model.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        bank.append({"lang": lang, "prompt": p, "answer": ans})
        print(i, p, "->", ans[:80].replace("\n", " "), flush=True)
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(bank, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
