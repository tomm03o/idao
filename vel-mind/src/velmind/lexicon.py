"""Lessico della lingua inventata dei Vel.

Il mondo parla con id di concetto opachi (``"terrain/water"``); il ``Lexicon``
assegna a ciascuno una parola pronunciabile e senza legami con lingue umane.
Proprietà garantite:

* **biiezione**: una parola ↔ un concetto (verificata a ogni inserimento);
* **prefix-free**: nessuna parola è prefisso di un'altra, quindi il testo si
  segmenta in modo non ambiguo anche senza spazi e una parola non è mai un
  "sottoinsieme banale" di un'altra;
* **nessuna parola umana**: le parole non coincidono con (né contengono, se
  lunghe ≥ 4) parole comuni italiane/inglesi della lista ``COMMON_WORDS``;
* **stabilità**: la parola di un concetto dipende da ``(seed, concetto)`` e,
  solo in caso di collisione, dal numero di tentativi; aggiungere concetti non
  cambia mai quelli esistenti (necessario tra generazioni: il pretraining
  continuato dei modelli successivi vede lo stesso lessico);
* **struttura morfologica**: i concetti di uno stesso namespace (``terrain/``)
  condividono un affisso sillabico (prefisso o suffisso), così la lingua ha
  regolarità che un modello può generalizzare.

I numeri sono parole composte da cifre in base ``number_base`` (default 8,
come le 8 bande del campo): ``number_word(13) == "<d1> <d5>"``.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .schema import SENSES

# --------------------------------------------------------------------------
# Concetti meta usati dal formato del prompt e dal codec. Sono parte del
# lessico a prescindere dal mondo: i nomi di struttura del prompt sono parole
# inventate, non etichette italiane/inglesi.
# --------------------------------------------------------------------------
META_CONCEPTS: tuple[str, ...] = (
    "meta/say",
    "meta/think",
    "meta/end",
    "meta/self",
    "meta/other",
    "meta/pain",
    "meta/pleasure",
    "meta/near",
    "meta/far",
    "meta/left",
    "meta/right",
    "meta/ahead",
    "meta/behind",
    "meta/level_low",
    "meta/level_ok",
    "meta/level_high",
    "meta/fail",
    "meta/success",
    "meta/heard",
    "meta/via_air",
    "meta/via_touch",
    "meta/via_trace",
    "meta/sky",
    "meta/inventory",
    "meta/cell",
    "meta/result",
    "meta/memory",
    "meta/times",
    "meta/ago",
    "meta/fact",
    "meta/leads",
    "meta/identity",
    "meta/lineage",
    "meta/age",
    "meta/band",
    "meta/source",
    "meta/did",
    "meta/sep",
    "stage/larva",
    "stage/adult",
    "stage/elder",
) + tuple(f"sense/{s}" for s in SENSES)

COMMON_WORDS = frozenset(
    """
a an as at be by do go he if in is it me my no of on or so to up us we
bad bed big bit box but buy can cat cup cut dad day did dig dog dry ear eat end eye far fat few fit fix fly for fun get god got gun had has her him hip his hit hot how
its jar job joy key kid law leg let lie lip lot low mad man map may met mix mom mud net new nor not now oil old one our out own pan pat pay pen pet pie pig pin pit pop pot put ran rat raw red rib rid
rip rub run sad sat saw say sea see set sew she shy sir sit six ski sky son sun tap tax tea ten the tie tin tip toe ton top toy try two use van vet war was wax way web who why win yes yet you zip
bake bank bark base bear beat bell belt bend best bike bill bird bite blow blue boat body bold bone book boom born boss both bowl bulk burn bush busy cage cake call calm came camp card care cart case cash cast cave cell chat chip city clay clip club coal coat code cold come cook cool cope copy cord core corn cost crew crop dark data date dawn dead deal dear deep deer desk dial diet dirt dish disk dive dock does dome done door dose down draw drop drug drum dual duck dust duty each earn ease east easy edge else even ever evil exit face fact fail fair fall fame farm fast fate fear feed feel feet fell felt file fill film find fine fire firm fish five flag flat flew flow foam fold folk food foot form fort four free from fuel full fund gain game gate gave gear gene gift girl give glad goal goat gold golf gone good grab gray grew grid grin grow gulf hair half hall hand hang hard harm hate have head hear heat held hell help here hero hide high hill hint hire hold hole holy home hope horn host hour huge hung hunt hurt idea inch into iron item jack jail join joke jump jury just keen keep kept kick kill kind king kiss knee knew know lack lady laid lake lamp land lane last late lawn lead leaf lean left lend less life lift like line link lion list live load loan lock logo long look lord lose loss lost love luck made mail main make male mall many mark mask mass mate meal mean meat meet melt menu mere mild mile milk mind mine miss mode mood moon more most move much must name navy near neck need nest news next nice nine none nose note noun odds okay once only onto open oral over pace pack page paid pain pair palm park part pass past path peak pick pile pine pink pipe plan play plot plug plus poem poet pole poll pond pool poor port post pour pray pull pure push race rain rank rare rate read real rear rely rent rest rice rich ride ring rise risk road rock role roll roof room root rope rose ruin rule rush safe sage said sail sake sale salt same sand sang save seal seat seed seek seem seen self sell send sent ship shoe shop shot show shut sick side sign silk sing sink site size skin slip slow snap snow soft soil sold sole some song soon sort soul soup spin spot star stay stem step stop such suit sure swim tail take tale talk tall tank tape task team tear tell tend tent term test text than that them then they thin this thus tide tile till time tiny tire told toll tomb tone took tool tops tour town trap tree trip true tube tune turn twin type ugly unit upon urge used user vary vast very view vine visa void vote wage wait wake walk wall want warm warn wash wave weak wear week well went were west what when whom wide wife wild will wind wine wing wire wise wish with wolf wood word wore work worm yard yarn year zero zone
ala albero amare amico anno aria asse atto bacio bagno ballo banca barca basso bella bene bere bianco bocca bosco braccio buco bue cane capo carne casa cena cera cielo cima cena cuore dare dato dea dito dono donna dopo dove dura erba esame faro fame fare fatto fede fila fine fiore fiume foglia fondo forte fuoco gamba gatto gente giro gola gran gusto idea isola lago lama lana legge lento letto lieve lima lino lite lume luna lupo made male mano mare mela mente mese mela miele mondo morto muro nave nero neve nodo nome nota notte nove nube nulla occhi olio onda orco ora orto osso ovest padre paese palla pane pasta pelo pena pera piano piede pino pioggia pizza polo pomo ponte porta posto pozzo prato presa prima pugno punto quale quasi rana re rete riso rosa rosso ruota sabbia sale salto sano sasso sera sete sole sono sopra sotto spada sposa stato stella strada sugo sulla suono tavola tela tempo terra testa tetto tigre topo toro tosto tutti tutto uomo uovo vado vaso vela vena vento verde vero vetro via vita viva volo voce zona zero zucca
ama ami amo ape arco asso bar bel bis boa bue ceca cima cosa dei del dio dire era eri esso fa fra gli già gru ha hai hanno ho idro il in la le li lo ma mi mio nei nel no non noi ora per piu poi pur qui sa se sei si sia sono su sua sul tra tre tu tua una uno vai va vi voi
mama papa nana nono pipi popo tata toto lulu kaka
""".split()
)


# --------------------------------------------------------------------------
# Fonotattica
# --------------------------------------------------------------------------
@dataclass
class Phonotactics:
    """Inventario e regole sillabiche della lingua.

    Default: 13 consonanti e 5 vocali senza c/q/w/x/y/j/f (le lettere più
    "marcate" delle ortografie umane) e coda sillabica limitata a sonanti e
    sibilante per parole facili da pronunciare e da tokenizzare.
    """

    consonants: tuple[str, ...] = ("p", "t", "k", "b", "d", "g", "m", "n", "s", "z", "l", "r", "v", "h")
    vowels: tuple[str, ...] = ("a", "e", "i", "o", "u")
    codas: tuple[str, ...] = ("n", "s", "l", "r", "m", "k")
    cv_weight: float = 0.65  # probabilità sillaba CV; il resto CVC
    min_syllables: int = 2
    max_syllables: int = 3
    affix_mode: str = "prefix"  # "prefix" | "suffix" | "none"
    affix_exempt: tuple[str, ...] = ("meta", "num", "stage", "sense", "")  # namespace senza affisso
    short_namespaces: tuple[str, ...] = ("meta", "num", "stage", "sense")  # parole di 1-2 sillabe
    stem_syllables: tuple[int, int] = (1, 2)  # sillabe della radice quando c'è l'affisso

    def __post_init__(self) -> None:
        if self.affix_mode not in ("prefix", "suffix", "none"):
            raise ValueError(self.affix_mode)
        if not self.consonants or not self.vowels:
            raise ValueError("inventario vuoto")
        if set(self.consonants) & set(self.vowels):
            raise ValueError("consonanti e vocali devono essere disgiunte")
        if self.min_syllables < 1 or self.max_syllables < self.min_syllables:
            raise ValueError("lunghezze sillabiche non valide")
        if len(set(self.consonants)) != len(self.consonants) or len(set(self.vowels)) != len(self.vowels):
            raise ValueError("duplicati nell'inventario")

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "Phonotactics":
        kw = {}
        for k, v in d.items():
            kw[k] = tuple(v) if isinstance(v, list) else v
        return cls(**kw)


def _rng(seed: int, *parts: object) -> random.Random:
    h = hashlib.sha256("|".join([str(seed), *map(str, parts)]).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _namespace(concept: str) -> str:
    return concept.split("/", 1)[0] if "/" in concept else ""


_BANNED_LONG = tuple(sorted(w for w in COMMON_WORDS if len(w) >= 4))


def humanlike(word: str) -> bool:
    """Vero se la parola è (o contiene, se lunga ≥ 4) una parola comune umana."""
    if word in COMMON_WORDS:
        return True
    return any(b in word for b in _BANNED_LONG)


class Lexicon:
    """Mappa biiettiva concetto ↔ parola con numeri in base ``number_base``."""

    def __init__(
        self,
        seed: int = 0,
        phonotactics: Phonotactics | None = None,
        number_base: int = 8,
    ):
        if number_base < 2:
            raise ValueError("number_base >= 2")
        self.seed = int(seed)
        self.phon = phonotactics or Phonotactics()
        self.number_base = int(number_base)
        self._c2w: dict[str, str] = {}
        self._w2c: dict[str, str] = {}
        self._prefixes: dict[str, int] = {}  # prefissi propri di parole esistenti -> conteggio
        self._affixes: dict[str, str] = {}
        self._digit_words: list[str] = []
        self.added_log: list[str] = []  # concetti aggiunti dopo la generazione iniziale (auto_add)
        self.add(tuple(f"num/d{i}" for i in range(self.number_base)))
        self._digit_words = [self._c2w[f"num/d{i}"] for i in range(self.number_base)]
        self.add(META_CONCEPTS)
        self.added_log.clear()

    # ------------------------------------------------------------------ build
    @classmethod
    def generate(
        cls,
        concepts: Iterable[str],
        seed: int = 0,
        phonotactics: Phonotactics | None = None,
        number_base: int = 8,
    ) -> "Lexicon":
        lex = cls(seed=seed, phonotactics=phonotactics, number_base=number_base)
        lex.add(sorted(set(concepts)))
        lex.added_log.clear()
        return lex

    def add(self, concepts: Iterable[str]) -> list[str]:
        """Aggiunge concetti nuovi (gli esistenti restano invariati)."""
        new: list[str] = []
        for c in concepts:
            if not isinstance(c, str) or not c:
                raise ValueError(f"id di concetto non valido: {c!r}")
            if c in self._c2w:
                continue
            w = self._make_word(c)
            self._insert(c, w)
            new.append(c)
            self.added_log.append(c)
        return new

    def ensure(self, concept: str) -> str:
        """Parola del concetto, aggiungendolo se manca."""
        w = self._c2w.get(concept)
        if w is None:
            self.add([concept])
            w = self._c2w[concept]
        return w

    # ---------------------------------------------------------------- queries
    def word(self, concept: str) -> str:
        try:
            return self._c2w[concept]
        except KeyError:
            raise KeyError(f"concetto sconosciuto: {concept!r}") from None

    def concept(self, word: str) -> str | None:
        return self._w2c.get(word)

    def words(self) -> frozenset[str]:
        return frozenset(self._w2c)

    def concepts(self) -> list[str]:
        return list(self._c2w)

    def __contains__(self, concept: str) -> bool:
        return concept in self._c2w

    def __len__(self) -> int:
        return len(self._c2w)

    # ---------------------------------------------------------------- numbers
    def digit_words(self) -> list[str]:
        return list(self._digit_words)

    def number_word(self, n: int, width: int | None = None) -> str:
        """Numero come cifre-parola separate da spazio (cifra più significativa prima)."""
        if n < 0:
            raise ValueError("solo numeri non negativi")
        digits: list[int] = []
        m = int(n)
        while True:
            digits.append(m % self.number_base)
            m //= self.number_base
            if m == 0:
                break
        if width is not None:
            if len(digits) > width:
                raise ValueError(f"{n} non entra in {width} cifre")
            digits.extend([0] * (width - len(digits)))
        return " ".join(self._digit_words[d] for d in reversed(digits))

    def number_width(self, max_value: int) -> int:
        """Numero di cifre necessarie per rappresentare 0..max_value."""
        w, m = 1, int(max_value)
        while m >= self.number_base:
            m //= self.number_base
            w += 1
        return w

    def parse_number(self, words: str | Sequence[str]) -> int | None:
        toks = words.split() if isinstance(words, str) else list(words)
        if not toks:
            return None
        v = 0
        for t in toks:
            try:
                d = self._digit_words.index(t)
            except ValueError:
                return None
            v = v * self.number_base + d
        return v

    # ------------------------------------------------------------- generation
    def _syllable(self, rng: random.Random) -> str:
        p = self.phon
        s = rng.choice(p.consonants) + rng.choice(p.vowels)
        if rng.random() > p.cv_weight:
            s += rng.choice(p.codas)
        return s

    def _affix_for(self, ns: str) -> str:
        a = self._affixes.get(ns)
        if a is not None:
            return a
        used = set(self._affixes.values())
        for attempt in range(10_000):
            rng = _rng(self.seed, "affix", ns, attempt)
            cand = rng.choice(self.phon.consonants) + rng.choice(self.phon.vowels)
            if cand in used:
                continue
            if self.phon.affix_mode == "prefix" and (cand in self._w2c or any(cand[:i] in self._w2c for i in range(1, len(cand)))):
                continue  # una parola esistente sarebbe prefisso di tutte le parole del namespace
            self._affixes[ns] = cand
            return cand
        raise RuntimeError("affissi esauriti")  # pragma: no cover

    def _make_word(self, concept: str) -> str:
        p = self.phon
        ns = _namespace(concept)
        use_affix = p.affix_mode != "none" and ns not in p.affix_exempt
        affix = self._affix_for(ns) if use_affix else ""
        if ns in p.short_namespaces:
            lo, hi = 1, 1 if ns == "num" else 2
        elif use_affix:
            lo, hi = p.stem_syllables
        else:
            lo, hi = p.min_syllables, p.max_syllables
        for attempt in range(100_000):
            rng = _rng(self.seed, "word", concept, attempt)
            n = rng.randint(lo, hi)
            sylls: list[str] = []
            for _ in range(n):
                s = self._syllable(rng)
                if sylls and s == sylls[-1]:
                    s = self._syllable(rng)
                sylls.append(s)
            stem = "".join(sylls)
            w = affix + stem if p.affix_mode == "prefix" else stem + affix
            if self._acceptable(w):
                return w
        raise RuntimeError(f"impossibile generare una parola per {concept!r}")  # pragma: no cover

    def _acceptable(self, w: str) -> bool:
        if len(w) < 2 or w in self._w2c or humanlike(w):
            return False
        if w in self._prefixes:  # w è prefisso proprio di una parola esistente
            return False
        return not any(w[:i] in self._w2c for i in range(1, len(w)))  # una parola esistente è prefisso di w

    def _insert(self, concept: str, word: str) -> None:
        if concept in self._c2w or word in self._w2c:
            raise ValueError("violazione della biiezione")
        self._c2w[concept] = word
        self._w2c[word] = concept
        for i in range(1, len(word)):
            pre = word[:i]
            self._prefixes[pre] = self._prefixes.get(pre, 0) + 1

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "version": 1,
            "seed": self.seed,
            "number_base": self.number_base,
            "phonotactics": self.phon.to_dict(),
            "affixes": dict(self._affixes),
            "concepts": dict(self._c2w),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Lexicon":
        lex = cls.__new__(cls)
        lex.seed = int(d["seed"])
        lex.phon = Phonotactics.from_dict(d["phonotactics"])
        lex.number_base = int(d["number_base"])
        lex._c2w, lex._w2c, lex._prefixes = {}, {}, {}
        lex._affixes = dict(d["affixes"])
        lex.added_log = []
        for c, w in d["concepts"].items():
            lex._insert(c, w)
        lex._digit_words = [lex._c2w[f"num/d{i}"] for i in range(lex.number_base)]
        lex.verify()
        return lex

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=True, indent=1, sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Lexicon":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def verify(self) -> None:
        """Controlla biiezione, prefix-freeness e assenza di parole umane."""
        if len(self._c2w) != len(self._w2c):
            raise ValueError("biiezione violata")
        ws = sorted(self._w2c)
        for a, b in zip(ws, ws[1:]):
            if b.startswith(a):
                raise ValueError(f"{a!r} è prefisso di {b!r}")
        for w in ws:
            if not re.fullmatch(r"[a-z]+", w):
                raise ValueError(f"parola non ASCII minuscola: {w!r}")
            if w in COMMON_WORDS:
                raise ValueError(f"parola umana: {w!r}")
