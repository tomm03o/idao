"""Procedural episodes for meta-training the fast memory.

An episode is a little life: in one or more *write sessions* (separate
conversations, no shared KV context) a user tells the assistant things about
themselves, about other people and changes some of them over time. Then, in a
*fresh* query session, the assistant is asked about them. The only path from
the write sessions to the query session is the fast-weight memory, so the
query loss can only go down if the model learns to write useful keys/values
while reading and to retrieve them later.

Values are split into disjoint train/eval pools (and partly generated as
pseudo-words / random numbers that cannot be in the pretrained prior), so the
evaluation measures memory, not knowledge.
"""

from __future__ import annotations

import random
import zlib
from dataclasses import dataclass, field

# --------------------------------------------------------------------- pools
NAMES = [
    "Marco", "Giulia", "Luca", "Sara", "Matteo", "Chiara", "Andrea", "Francesca", "Davide", "Elena",
    "Simone", "Martina", "Federico", "Alessia", "Riccardo", "Valentina", "Lorenzo", "Silvia", "Stefano",
    "Paola", "Giorgio", "Anna", "Fabio", "Laura", "Emanuele", "Ilaria", "Nicola", "Beatrice", "Pietro",
    "Camilla", "Tommaso", "Aurora", "Gabriele", "Noemi", "Filippo", "Greta", "Daniele", "Irene", "Edoardo",
    "Marta", "Samuele", "Elisa", "Jacopo", "Giada", "Michele", "Arianna", "Alberto", "Veronica", "Claudio",
    "Monica", "Oliver", "Emma", "James", "Sophia", "Lucas", "Mia", "Noah", "Chloe", "Ethan", "Hannah",
    "Leo", "Nora", "Hugo", "Ines", "Felix", "Clara", "Oscar", "Lena", "Adam", "Zoe", "Ivan", "Olga",
    "Ahmed", "Yara", "Kenji", "Aiko", "Diego", "Lucia", "Mateo", "Carmen", "Pavel", "Katia", "Ravi", "Priya",
]
CITIES = [
    "Roma", "Milano", "Napoli", "Torino", "Palermo", "Genova", "Bologna", "Firenze", "Bari", "Catania",
    "Venezia", "Verona", "Messina", "Padova", "Trieste", "Brescia", "Parma", "Taranto", "Prato", "Modena",
    "Reggio Calabria", "Perugia", "Livorno", "Ravenna", "Cagliari", "Foggia", "Rimini", "Salerno", "Ferrara",
    "Sassari", "Latina", "Monza", "Siracusa", "Pescara", "Bergamo", "Trento", "Vicenza", "Bolzano", "Novara",
    "Piacenza", "Ancona", "Udine", "Arezzo", "Lecce", "Como", "Pisa", "Lucca", "Matera", "Aosta", "Potenza",
    "Parigi", "Londra", "Berlino", "Madrid", "Lisbona", "Vienna", "Praga", "Amsterdam", "Bruxelles", "Zurigo",
    "Oslo", "Dublino", "Atene", "Varsavia", "Budapest", "Tokyo", "Boston", "Chicago", "Toronto", "Sydney",
]
COLORS = ["blu", "verde", "rosso", "giallo", "viola", "arancione", "nero", "bianco", "grigio", "rosa",
          "azzurro", "marrone", "turchese", "bordeaux", "beige", "ocra", "magenta", "lilla", "indaco", "corallo"]
COLORS_EN = ["blue", "green", "red", "yellow", "purple", "orange", "black", "white", "grey", "pink",
             "light blue", "brown", "turquoise", "burgundy", "beige", "ochre", "magenta", "lilac", "indigo", "coral"]
JOBS = ["medico", "ingegnere", "insegnante", "avvocato", "cuoco", "infermiere", "architetto", "elettricista",
        "giornalista", "farmacista", "programmatore", "veterinario", "pilota", "fotografo", "musicista",
        "idraulico", "commercialista", "biologo", "falegname", "panettiere", "fisioterapista", "geometra",
        "traduttore", "barista", "meccanico", "psicologo", "agronomo", "chimico", "dentista", "grafico"]
JOBS_EN = ["doctor", "engineer", "teacher", "lawyer", "chef", "nurse", "architect", "electrician", "journalist",
           "pharmacist", "programmer", "veterinarian", "pilot", "photographer", "musician", "plumber",
           "accountant", "biologist", "carpenter", "baker", "physiotherapist", "surveyor", "translator",
           "bartender", "mechanic", "psychologist", "agronomist", "chemist", "dentist", "designer"]
FOODS = ["la carbonara", "la pizza margherita", "il risotto ai funghi", "le lasagne", "il sushi", "la parmigiana",
         "gli arancini", "il tiramisù", "la cacio e pepe", "il pesto alla genovese", "la polenta", "gli gnocchi",
         "la paella", "il ramen", "i tacos", "la moussaka", "il cous cous", "la cotoletta", "la burrata",
         "i tortellini", "la amatriciana", "il kebab", "la ribollita", "il brodetto", "la focaccia"]
FOODS_EN = ["carbonara", "margherita pizza", "mushroom risotto", "lasagna", "sushi", "eggplant parmigiana",
            "arancini", "tiramisu", "cacio e pepe", "pesto pasta", "polenta", "gnocchi", "paella", "ramen",
            "tacos", "moussaka", "couscous", "schnitzel", "burrata", "tortellini", "amatriciana", "kebab",
            "ribollita", "fish stew", "focaccia"]
SPORTS = ["il calcio", "il tennis", "la pallavolo", "il nuoto", "la corsa", "il ciclismo", "l'arrampicata",
          "il basket", "lo sci", "il rugby", "la scherma", "il judo", "il surf", "il golf", "la vela", "il padel"]
SPORTS_EN = ["football", "tennis", "volleyball", "swimming", "running", "cycling", "climbing", "basketball",
             "skiing", "rugby", "fencing", "judo", "surfing", "golf", "sailing", "padel"]
INSTRUMENTS = ["la chitarra", "il pianoforte", "il violino", "la batteria", "il sassofono", "il flauto",
               "il basso", "la tromba", "il violoncello", "l'arpa", "la fisarmonica", "il clarinetto"]
INSTRUMENTS_EN = ["the guitar", "the piano", "the violin", "the drums", "the saxophone", "the flute", "the bass",
                  "the trumpet", "the cello", "the harp", "the accordion", "the clarinet"]
MONTHS = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre",
          "ottobre", "novembre", "dicembre"]
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
             "October", "November", "December"]
CARS = ["Fiat", "Ferrari", "Alfa Romeo", "Lancia", "Volkswagen", "Toyota", "Renault", "Peugeot", "Tesla",
        "Volvo", "Skoda", "Hyundai", "Kia", "Mazda", "Audi", "BMW", "Dacia", "Seat", "Citroen", "Opel"]
SYLLABLES = ["ka", "lo", "mi", "ra", "ten", "vor", "zu", "bel", "dri", "fa", "gon", "hel", "ix", "jor", "ku",
             "lan", "mor", "nex", "ol", "pra", "quin", "ros", "sil", "tor", "ul", "vex", "wa", "yel", "zan",
             "bri", "cal", "dun", "eth", "fio", "gra", "nu", "pel", "sto", "tri", "var"]


def _split(items: list[str], split: str) -> list[str]:
    """Deterministic disjoint split: ~25% of every pool is held out for eval."""
    keep = []
    for it in items:
        h = zlib.crc32(it.encode()) % 4
        if (split == "eval") == (h == 0):
            keep.append(it)
    return keep or items


def pseudo_word(rng: random.Random, split: str, n_syl: tuple[int, int] = (2, 3)) -> str:
    """A pronounceable nonce word. Train words have an even crc, eval words an odd crc."""
    while True:
        w = "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(*n_syl))).capitalize()
        if (zlib.crc32(w.encode()) % 2 == 1) == (split == "eval"):
            return w


def pick_parallel(rng: random.Random, it: list[str], en: list[str], split: str, lang: str) -> str:
    idx = [i for i, x in enumerate(it) if (zlib.crc32(x.encode()) % 4 == 0) == (split == "eval")] or list(range(len(it)))
    i = rng.choice(idx)
    return it[i] if lang == "it" else en[i]


# ------------------------------------------------------------------- slots
@dataclass
class Slot:
    key: str
    value: callable  # (rng, split, lang) -> str
    it: dict
    en: dict
    updatable: bool = False


def _code(rng, split, lang):
    return str(rng.randint(1000, 9999))


SLOTS: list[Slot] = [
    Slot("name", lambda r, s, l: r.choice(_split(NAMES, s)),
         it=dict(st=["Mi chiamo {v}.", "Il mio nome è {v}.", "Piacere, sono {v}.", "Io sono {v}, comunque."],
                 q=["Come mi chiamo?", "Qual è il mio nome?", "Ti ricordi il mio nome?"],
                 a=["Ti chiami {v}.", "Il tuo nome è {v}."]),
         en=dict(st=["My name is {v}.", "I'm {v}.", "Nice to meet you, I am {v}."],
                 q=["What is my name?", "Do you remember my name?", "What's my name?"],
                 a=["Your name is {v}.", "You are {v}."])),
    Slot("city", lambda r, s, l: r.choice(_split(CITIES, s)),
         it=dict(st=["Vivo a {v}.", "Abito a {v}.", "Sono di {v} e vivo lì."],
                 q=["Dove vivo?", "In che città abito?", "Ti ricordi dove abito?"],
                 a=["Vivi a {v}.", "Abiti a {v}."],
                 up=["Mi sono appena trasferito a {v}.", "Ho cambiato casa: adesso vivo a {v}."]),
         en=dict(st=["I live in {v}.", "I'm based in {v}.", "My home is in {v}."],
                 q=["Where do I live?", "Which city do I live in?"],
                 a=["You live in {v}."],
                 up=["I just moved to {v}.", "I moved house, now I live in {v}."]),
         updatable=True),
    Slot("age", lambda r, s, l: str(r.randint(18, 89)),
         it=dict(st=["Ho {v} anni.", "Ho compiuto {v} anni da poco."],
                 q=["Quanti anni ho?", "Qual è la mia età?"],
                 a=["Hai {v} anni."]),
         en=dict(st=["I am {v} years old.", "I just turned {v}."],
                 q=["How old am I?", "What is my age?"],
                 a=["You are {v} years old."])),
    Slot("color", lambda r, s, l: pick_parallel(r, COLORS, COLORS_EN, s, l),
         it=dict(st=["Il mio colore preferito è {v}.", "Adoro il colore {v}, è il mio preferito."],
                 q=["Qual è il mio colore preferito?", "Che colore preferisco?"],
                 a=["Il tuo colore preferito è {v}."],
                 up=["Ho cambiato idea, ora il mio colore preferito è {v}."]),
         en=dict(st=["My favorite color is {v}.", "I love {v}, it's my favorite color."],
                 q=["What is my favorite color?", "Which color do I like the most?"],
                 a=["Your favorite color is {v}."],
                 up=["I changed my mind, now my favorite color is {v}."]),
         updatable=True),
    Slot("job", lambda r, s, l: pick_parallel(r, JOBS, JOBS_EN, s, l),
         it=dict(st=["Lavoro come {v}.", "Di mestiere faccio il {v}.", "Sono {v} di professione."],
                 q=["Che lavoro faccio?", "Qual è il mio mestiere?"],
                 a=["Lavori come {v}.", "Fai il {v}."],
                 up=["Ho cambiato lavoro, adesso faccio il {v}."]),
         en=dict(st=["I work as a {v}.", "I'm a {v} by profession."],
                 q=["What do I do for work?", "What is my job?"],
                 a=["You work as a {v}."],
                 up=["I changed jobs, now I work as a {v}."]),
         updatable=True),
    Slot("food", lambda r, s, l: pick_parallel(r, FOODS, FOODS_EN, s, l),
         it=dict(st=["Il mio piatto preferito è {v}.", "Potrei mangiare {v} tutti i giorni."],
                 q=["Qual è il mio piatto preferito?", "Cosa mi piace mangiare di più?"],
                 a=["Il tuo piatto preferito è {v}."]),
         en=dict(st=["My favorite dish is {v}.", "I could eat {v} every day."],
                 q=["What is my favorite dish?", "What food do I like the most?"],
                 a=["Your favorite dish is {v}."])),
    Slot("dog", lambda r, s, l: pseudo_word(r, s),
         it=dict(st=["Ho un cane che si chiama {v}.", "Il mio cane si chiama {v}."],
                 q=["Come si chiama il mio cane?", "Qual è il nome del mio cane?"],
                 a=["Il tuo cane si chiama {v}."]),
         en=dict(st=["I have a dog called {v}.", "My dog's name is {v}."],
                 q=["What is my dog's name?", "What's my dog called?"],
                 a=["Your dog is called {v}."])),
    Slot("cat", lambda r, s, l: pseudo_word(r, s),
         it=dict(st=["La mia gatta si chiama {v}.", "Ho una gatta di nome {v}."],
                 q=["Come si chiama la mia gatta?"],
                 a=["La tua gatta si chiama {v}."]),
         en=dict(st=["My cat is named {v}.", "I have a cat called {v}."],
                 q=["What is my cat's name?"],
                 a=["Your cat is named {v}."])),
    Slot("sister", lambda r, s, l: r.choice(_split(NAMES, s)),
         it=dict(st=["Mia sorella si chiama {v}.", "Ho una sorella, {v}."],
                 q=["Come si chiama mia sorella?"],
                 a=["Tua sorella si chiama {v}."]),
         en=dict(st=["My sister's name is {v}.", "I have a sister, {v}."],
                 q=["What is my sister's name?"],
                 a=["Your sister is {v}."])),
    Slot("code", _code,
         it=dict(st=["Il codice della mia cassaforte è {v}.", "Segnati questo: il PIN della cassaforte è {v}."],
                 q=["Qual è il codice della mia cassaforte?", "Mi ricordi il PIN della cassaforte?"],
                 a=["Il codice della tua cassaforte è {v}."],
                 up=["Ho cambiato il codice della cassaforte, ora è {v}."]),
         en=dict(st=["The code of my safe is {v}.", "Note this: my safe PIN is {v}."],
                 q=["What is the code of my safe?", "Can you remind me my safe PIN?"],
                 a=["The code of your safe is {v}."],
                 up=["I changed my safe code, now it is {v}."]),
         updatable=True),
    Slot("project", lambda r, s, l: pseudo_word(r, s, (2, 4)),
         it=dict(st=["Sto lavorando a un progetto che si chiama {v}.", "Il mio progetto attuale si chiama {v}."],
                 q=["Come si chiama il mio progetto?", "A che progetto sto lavorando?"],
                 a=["Il tuo progetto si chiama {v}."],
                 up=["Ho rinominato il progetto, adesso si chiama {v}."]),
         en=dict(st=["I'm working on a project called {v}.", "My current project is named {v}."],
                 q=["What is my project called?", "Which project am I working on?"],
                 a=["Your project is called {v}."],
                 up=["I renamed my project, now it's called {v}."]),
         updatable=True),
    Slot("sport", lambda r, s, l: pick_parallel(r, SPORTS, SPORTS_EN, s, l),
         it=dict(st=["Pratico {v} tre volte a settimana.", "Il mio sport è {v}."],
                 q=["Che sport pratico?", "Qual è il mio sport?"],
                 a=["Pratichi {v}."]),
         en=dict(st=["I practice {v} three times a week.", "My sport is {v}."],
                 q=["Which sport do I practice?", "What is my sport?"],
                 a=["You practice {v}."])),
    Slot("instrument", lambda r, s, l: pick_parallel(r, INSTRUMENTS, INSTRUMENTS_EN, s, l),
         it=dict(st=["Suono {v} da quando ero piccolo.", "Lo strumento che suono è {v}."],
                 q=["Che strumento suono?"],
                 a=["Suoni {v}."]),
         en=dict(st=["I have played {v} since I was a kid.", "The instrument I play is {v}."],
                 q=["Which instrument do I play?"],
                 a=["You play {v}."])),
    Slot("birthday", lambda r, s, l: pick_parallel(r, MONTHS, MONTHS_EN, s, l),
         it=dict(st=["Il mio compleanno è a {v}.", "Sono nato a {v}."],
                 q=["In che mese è il mio compleanno?", "Quando compio gli anni?"],
                 a=["Il tuo compleanno è a {v}."]),
         en=dict(st=["My birthday is in {v}.", "I was born in {v}."],
                 q=["In which month is my birthday?", "When is my birthday?"],
                 a=["Your birthday is in {v}."])),
    Slot("car", lambda r, s, l: r.choice(_split(CARS, s)),
         it=dict(st=["Guido una {v}.", "La mia macchina è una {v}."],
                 q=["Che macchina guido?", "Di che marca è la mia auto?"],
                 a=["Guidi una {v}."]),
         en=dict(st=["I drive a {v}.", "My car is a {v}."],
                 q=["What car do I drive?", "What brand is my car?"],
                 a=["You drive a {v}."])),
]
SLOT_BY_KEY = {s.key: s for s in SLOTS}
NUMERIC_SLOTS = {"age", "code"}

# third-person facts: (statement, question, answer) with {p} person and {v} value
THIRD = [
    ("city",
     dict(st="{p} vive a {v}.", q="Dove vive {p}?", a="{p} vive a {v}."),
     dict(st="{p} lives in {v}.", q="Where does {p} live?", a="{p} lives in {v}.")),
    ("job",
     dict(st="{p} lavora come {v}.", q="Che lavoro fa {p}?", a="{p} lavora come {v}."),
     dict(st="{p} works as a {v}.", q="What does {p} do for work?", a="{p} works as a {v}.")),
    ("dog",
     dict(st="Il cane di {p} si chiama {v}.", q="Come si chiama il cane di {p}?", a="Il cane di {p} si chiama {v}."),
     dict(st="{p}'s dog is called {v}.", q="What is {p}'s dog called?", a="{p}'s dog is called {v}.")),
    ("code",
     dict(st="Il numero di telefono interno di {p} è {v}.", q="Qual è il numero interno di {p}?",
          a="Il numero interno di {p} è {v}."),
     dict(st="{p}'s office extension is {v}.", q="What is {p}'s office extension?",
          a="{p}'s office extension is {v}.")),
    ("project",
     dict(st="{p} sta scrivendo un libro intitolato {v}.", q="Come si intitola il libro di {p}?",
          a="Il libro di {p} si intitola {v}."),
     dict(st="{p} is writing a book titled {v}.", q="What is the title of {p}'s book?",
          a="{p}'s book is titled {v}.")),
]

SYSTEM_PROMPTS = {
    "it": ["Sei un assistente con una memoria a lungo termine: ricordi quello che l'utente ti ha detto nelle "
           "conversazioni precedenti.",
           "Sei un assistente utile. Hai una memoria persistente tra le conversazioni.",
           "Sei un assistente personale. Ricordi le informazioni che l'utente ti ha dato in passato."],
    "en": ["You are an assistant with long-term memory: you remember what the user told you in previous "
           "conversations.",
           "You are a helpful assistant. You have a persistent memory across conversations.",
           "You are a personal assistant. You remember the information the user gave you in the past."],
}
ACKS = {
    "it": ["Perfetto, me lo ricorderò.", "Ok, l'ho memorizzato.", "Grazie, me lo segno.", "Capito!",
           "Va bene, lo terrò a mente.", "Ricevuto."],
    "en": ["Got it, I'll remember that.", "Okay, noted.", "Thanks, I'll keep that in mind.", "Understood!",
           "Sure, I've memorized it."],
}
CHITCHAT = {
    "it": [("Che bella giornata oggi.", "Sì, sembra proprio una bella giornata!"),
           ("Sono un po' stanco stasera.", "Mi dispiace, magari un po' di riposo ti farà bene."),
           ("Hai qualche consiglio per concentrarmi?", "Prova a lavorare a blocchi di 25 minuti con brevi pause."),
           ("Ieri ho visto un bel film.", "Che bello! Ti è piaciuto il finale?"),
           ("Sto pensando di imparare a cucinare meglio.", "Ottima idea, inizia da ricette semplici."),
           ("Oggi in ufficio è stato caotico.", "Capita, spero che domani vada meglio."),
           ("Mi piace leggere prima di dormire.", "È un'ottima abitudine per rilassarsi.")],
    "en": [("What a nice day today.", "Yes, it looks like a beautiful day!"),
           ("I'm a bit tired tonight.", "Sorry to hear that, some rest might help."),
           ("Any tips to focus better?", "Try working in 25-minute blocks with short breaks."),
           ("I watched a great movie yesterday.", "Nice! Did you like the ending?"),
           ("I'm thinking of learning to cook.", "Great idea, start with simple recipes.")],
}
UNKNOWN_ANSWER = {"it": ["Non me l'hai ancora detto.", "Non lo so, non me l'hai mai detto."],
                  "en": ["You haven't told me that yet.", "I don't know, you never told me."]}
OPENERS = {"it": ["Ciao!", "Ehi, ciao.", "Buongiorno.", "Rieccomi.", ""],
           "en": ["Hi!", "Hey.", "Good morning.", "I'm back.", ""]}


@dataclass
class QA:
    question: str
    answer: str
    value: str | None  # string that must appear in a correct answer (None for "unknown")
    kind: str  # "first", "third", "update", "unknown"


@dataclass
class Episode:
    lang: str
    write_sessions: list[list[dict]]  # each a list of chat messages (system first)
    query: list[dict]  # query session messages, answers included
    qas: list[QA] = field(default_factory=list)


def _fill(t: str, **kw) -> str:
    return t.format(**kw)


def make_episode(rng: random.Random, split: str = "train", n_sessions: int | None = None,
                 n_facts: tuple[int, int] = (2, 5), n_questions: tuple[int, int] = (1, 3),
                 p_third: float = 0.3, p_update: float = 0.25, p_unknown: float = 0.15,
                 p_chitchat: float = 0.4, lang: str | None = None, p_open: float = 0.0) -> Episode:
    """``p_open``: probability that a fact's value (or a person's name) is replaced by a fresh nonce
    word. Closed value pools can be memorised by the slow weights, which then only need the memory
    to pick among known candidates; open values force the memory to really copy what it read."""
    lang = lang or ("it" if rng.random() < 0.7 else "en")

    def value_for(slot: Slot) -> str:
        if p_open > 0 and slot.key not in NUMERIC_SLOTS and rng.random() < p_open:
            return pseudo_word(rng, split, (2, 4))
        return slot.value(rng, split, lang)

    def person() -> str:
        if p_open > 0 and rng.random() < p_open:
            return pseudo_word(rng, split, (2, 3))
        return rng.choice(_split(NAMES, split))

    n_sessions = n_sessions or rng.choice([1, 1, 2])
    system = {"role": "system", "content": rng.choice(SYSTEM_PROMPTS[lang])}

    nf = rng.randint(*n_facts)
    slots = rng.sample(SLOTS, k=min(nf, len(SLOTS)))
    facts = []  # (slot, value)
    for s in slots:
        facts.append((s, value_for(s)))
    third = []
    if rng.random() < p_third:
        people = []
        while len(people) < 2:
            p_ = person()
            if p_ not in people:
                people.append(p_)
        for p in people[: rng.randint(1, 2)]:
            key, it, en = rng.choice(THIRD)
            tpl = it if lang == "it" else en
            v = value_for(SLOT_BY_KEY[key])
            third.append((tpl, p, v))

    # distribute statements over sessions
    statements = [("first", s, v) for s, v in facts] + [("third", t, (p, v)) for t, p, v in third]
    rng.shuffle(statements)
    sessions_items = [[] for _ in range(n_sessions)]
    for i, item in enumerate(statements):
        sessions_items[i % n_sessions if n_sessions > 1 and rng.random() < 0.7 else rng.randrange(n_sessions)].append(item)

    # optional update of an updatable first-person fact in the last session (needs >=2 sessions to be meaningful)
    updates = {}
    if n_sessions >= 2 and rng.random() < p_update:
        cands = [(s, v) for s, v in facts if s.updatable]
        # only update facts that were stated before the last session
        before = {id(it[1]) for sess in sessions_items[:-1] for it in sess if it[0] == "first"}
        cands = [(s, v) for s, v in cands if id(s) in before]
        if cands:
            s, old = rng.choice(cands)
            new = value_for(s)
            tries = 0
            while new == old and tries < 10:
                new = value_for(s)
                tries += 1
            if new != old:
                updates[s.key] = new
                sessions_items[-1].append(("update", s, new))

    write_sessions = []
    for items in sessions_items:
        msgs = [system]
        opener = rng.choice(OPENERS[lang])
        pending_user = opener
        chat_pool = list(CHITCHAT[lang])
        rng.shuffle(chat_pool)
        for item in items:
            if rng.random() < p_chitchat and chat_pool and msgs[-1]["role"] != "user":
                u, a = chat_pool.pop()
                msgs.append({"role": "user", "content": (pending_user + " " + u).strip()})
                msgs.append({"role": "assistant", "content": a})
                pending_user = ""
            kind = item[0]
            if kind == "first":
                s, v = item[1], item[2]
                text = _fill(rng.choice((s.it if lang == "it" else s.en)["st"]), v=v)
            elif kind == "third":
                tpl, (p, v) = item[1], item[2]
                text = _fill(tpl["st"], p=p, v=v)
            else:
                s, v = item[1], item[2]
                text = _fill(rng.choice((s.it if lang == "it" else s.en)["up"]), v=v)
            # sometimes pack two statements in one user turn
            if len(msgs) > 1 and msgs[-1]["role"] == "user":
                msgs[-1]["content"] += " " + text
                continue
            msgs.append({"role": "user", "content": (pending_user + " " + text).strip()})
            pending_user = ""
            if rng.random() < 0.25:
                continue  # next statement is appended to the same user turn
            msgs.append({"role": "assistant", "content": rng.choice(ACKS[lang])})
        if msgs[-1]["role"] == "user":
            msgs.append({"role": "assistant", "content": rng.choice(ACKS[lang])})
        if len(msgs) == 1:  # empty session: pure chit-chat
            u, a = rng.choice(CHITCHAT[lang])
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        write_sessions.append(msgs)

    # questions
    pool: list[QA] = []
    for s, v in facts:
        d = s.it if lang == "it" else s.en
        val = updates.get(s.key, v)
        kind = "update" if s.key in updates else "first"
        pool.append(QA(rng.choice(d["q"]), _fill(rng.choice(d["a"]), v=val), val, kind))
    for tpl, p, v in third:
        pool.append(QA(_fill(tpl["q"], p=p), _fill(tpl["a"], p=p, v=v), v, "third"))
    rng.shuffle(pool)
    # updated facts are the most informative questions: always ask them
    pool.sort(key=lambda qa: qa.kind != "update")
    nq = min(rng.randint(*n_questions), len(pool))
    qas = pool[:nq]
    if rng.random() < p_unknown:
        told = {s.key for s, _ in facts}
        unknown = [s for s in SLOTS if s.key not in told]
        if unknown:
            s = rng.choice(unknown)
            d = s.it if lang == "it" else s.en
            qas.append(QA(rng.choice(d["q"]), rng.choice(UNKNOWN_ANSWER[lang]), None, "unknown"))
    rng.shuffle(qas)
    query = [{"role": "system", "content": rng.choice(SYSTEM_PROMPTS[lang])}]
    opener = rng.choice(OPENERS[lang])
    for i, qa in enumerate(qas):
        q = (opener + " " + qa.question).strip() if i == 0 else qa.question
        query.append({"role": "user", "content": q})
        query.append({"role": "assistant", "content": qa.answer})
    return Episode(lang=lang, write_sessions=write_sessions, query=query, qas=qas)
