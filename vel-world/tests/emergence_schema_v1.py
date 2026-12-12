"""Contratto dei log di run: l'unica interfaccia tra simulatore/mente e harness.

Il simulatore (qualunque processo, qualunque linguaggio) scrive eventi che
rispettano questo schema; l'harness calcola le metriche solo da qui. Cosi'
metriche, esperimenti e simulatore si evolvono indipendentemente.

Regole:
  * Ogni evento e' un dict JSON con `type`, `t` (tick globale, int >= 0) e
    `gen` (indice di generazione del mondo, int >= 0) piu' i campi del tipo.
  * Un riferimento ad array e' {"arr": nome, "row": int, "n": int}: n righe
    consecutive dell'array `nome` a partire da `row` (vedi runlog.ArrayStore).
  * Gli identificativi (agent, item, utterance...) sono int unici per run.
  * Le grandezze di verita' (referent, law, labels) vengono SOLO dal
    simulatore. Cio' che leggiamo dalle attivazioni (probe, concept_alignment)
    non rientra mai nel mondo: e' un canale di sola scrittura verso il log.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Callable, Mapping

SCHEMA_VERSION = "1.0"

ARRAY_FRAMES = "frames"        # frame del campo emessi: righe da 32 numeri (8 bande x 4)
ARRAY_ITEM_VEC = "item_vec"    # vettore di un oggetto culturale (traccia chimica, ecc.)
ARRAY_ACT = "act"              # attivazioni catturate per le sonde (dim d)

INTERACTION_KINDS = (
    "gift", "theft", "attack", "care", "trade", "mate", "teach",
    "contact", "sanction", "defect", "imitate", "exclude",
)
HOSTILE_KINDS = ("theft", "attack", "exclude", "sanction")
ITEM_KINDS = ("artifact", "practice", "tool", "term")
ITEM_USES = ("read", "copy", "edit", "tool", "consume")
LISTEN_CONDITIONS = ("factual", "shuffled", "zeroed", "substituted")
DEATH_CAUSES = (
    "starvation", "salt", "cold", "predator", "disease", "age", "violence", "other",
)


def _is_int(v: Any) -> bool:
    return isinstance(v, Integral) and not isinstance(v, bool)


def _is_real(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool)


def _is_str(v: Any) -> bool:
    return isinstance(v, str)


def _is_bool(v: Any) -> bool:
    return isinstance(v, bool)


def _list_of(pred: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda v: isinstance(v, (list, tuple)) and all(pred(x) for x in v)


def _opt(pred: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda v: v is None or pred(v)


def _is_arrayref(v: Any) -> bool:
    return (
        isinstance(v, Mapping)
        and _is_str(v.get("arr"))
        and _is_int(v.get("row"))
        and v["row"] >= 0
        and _is_int(v.get("n"))
        and v["n"] >= 1
    )


def _is_scalar_dict(v: Any) -> bool:
    return isinstance(v, Mapping) and all(
        _is_str(k) and (x is None or _is_int(x) or _is_real(x) or _is_str(x) or _is_bool(x))
        for k, x in v.items()
    )


def _is_xy(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_real(x) for x in v)


def _in(options: tuple[str, ...]) -> Callable[[Any], bool]:
    return lambda v: v in options


def _prob_vector(v: Any) -> bool:
    if not isinstance(v, (list, tuple)) or not v or not all(_is_real(x) for x in v):
        return False
    s = float(sum(v))
    return all(x >= -1e-9 for x in v) and abs(s - 1.0) < 1e-3


def _num_or_list(v: Any) -> bool:
    return _is_real(v) or _list_of(_is_real)(v)


@dataclass(frozen=True)
class EventSpec:
    """Specifica di un tipo di evento: campi obbligatori e opzionali con validatore."""

    name: str
    doc: str
    required: Mapping[str, Callable[[Any], bool]]
    optional: Mapping[str, Callable[[Any], bool]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.optional is None:
            object.__setattr__(self, "optional", {})


def _spec(name: str, doc: str, required: dict, optional: dict | None = None) -> EventSpec:
    return EventSpec(name, doc, required, optional or {})


EVENT_SPECS: dict[str, EventSpec] = {
    s.name: s
    for s in (
        _spec(
            "census",
            "Censimento periodico della popolazione (cadenza a scelta del simulatore).",
            {"n_alive": _is_int},
            {"year": _is_real, "n_births": _is_int, "n_deaths": _is_int},
        ),
        _spec(
            "birth",
            "Nascita di un individuo. parents e' [] per la fondazione, [madre,padre] altrimenti.",
            {"agent": _is_int, "parents": _list_of(_is_int)},
            {
                "group": _opt(_is_int), "lineage": _opt(_is_int),
                "genome": _list_of(_is_real), "mind_id": _opt(_is_str), "pos": _is_xy,
            },
        ),
        _spec(
            "death",
            "Morte di un individuo.",
            {"agent": _is_int, "cause": _in(DEATH_CAUSES), "age_ticks": _is_int},
        ),
        _spec(
            "state",
            "Istantanea periodica dello stato interno. pain/pleasure >= 0; reward = "
            "ricompensa omeostatica accumulata dall'ultimo state dello stesso agente.",
            {
                "agent": _is_int, "energy": _is_real, "integrity": _is_real,
                "pain": _is_real, "pleasure": _is_real, "reward": _is_real,
            },
            {"salt": _is_real, "temp": _is_real, "pos": _is_xy},
        ),
        _spec(
            "action",
            "Segmento di comportamento di classe grossolana `task` (forage, drink, craft, "
            "build, trade, teach, explore, rest, fight, care, signal, calm, ...) con durata dur.",
            {"agent": _is_int, "task": _is_str, "dur": _is_int},
            {"target": _opt(_is_int), "pos": _is_xy},
        ),
        _spec(
            "utterance",
            "Emissione sul campo (o traccia chimica se mode='trace'). frames e' un riferimento "
            "all'array 'frames'; referent e' il contenuto VERO secondo il simulatore.",
            {
                "id": _is_int, "speaker": _is_int, "listeners": _list_of(_is_int),
                "frames": _is_arrayref, "cost": _is_real,
            },
            {
                "mode": _in(("field", "trace")), "referent": _opt(_is_scalar_dict),
                "addressed": _is_bool,
            },
        ),
        _spec(
            "listen_trial",
            "Intervento causale sul canale (Lowe et al.): stesso contesto, messaggio fattuale, "
            "mescolato, azzerato o sostituito; p_action = distribuzione dell'ascoltatore sul "
            "vocabolario d'azioni fisso del manifest.",
            {
                "context": _is_int, "listener": _is_int, "utterance": _is_int,
                "condition": _in(LISTEN_CONDITIONS), "p_action": _prob_vector,
            },
            {"substitute": _opt(_is_int), "reward": _opt(_is_real)},
        ),
        _spec(
            "interaction",
            "Interazione diadica src -> dst.",
            {"kind": _in(INTERACTION_KINDS), "src": _is_int, "dst": _is_int},
            {"amount": _is_real, "ref": _opt(_is_int)},
        ),
        _spec(
            "task",
            "Compito del mondo: solo/joint; joint richiede >= min_participants individui.",
            {
                "id": _is_int, "kind": _in(("joint", "solo")),
                "participants": _list_of(_is_int), "success": _is_bool, "payoff": _is_real,
            },
            {"min_participants": _is_int},
        ),
        _spec(
            "item",
            "Creazione di un oggetto culturale. parents = oggetti consultati/copiati/editati "
            "prima di crearlo (provenienza ESPLICITA, niente inferenza con LLM).",
            {
                "id": _is_int, "kind": _in(ITEM_KINDS), "creator": _is_int,
                "parents": _list_of(_is_int),
            },
            {"vec": _opt(_is_arrayref), "cell": _is_xy, "label": _opt(_is_str)},
        ),
        _spec(
            "item_use",
            "Uso di un oggetto. reward_delta = variazione di ricompensa attribuibile all'uso "
            "(contro il controfattuale senza oggetto, se il simulatore lo sa calcolare).",
            {"item": _is_int, "agent": _is_int, "use": _in(ITEM_USES)},
            {"reward_delta": _opt(_is_real)},
        ),
        _spec(
            "item_eval",
            "Valutazione esterna e fissa della qualita' di un oggetto (agente standard con "
            "l'oggetto vs senza). Mai un giudizio di agenti o di LLM.",
            {"item": _is_int, "score": _is_real},
            {"evaluator": _is_str},
        ),
        _spec(
            "law_opportunity",
            "Occasione in cui una legge nascosta poteva essere sfruttata. p_chance = probabilita' "
            "che una politica casuale compia l'azione sfruttatrice. myth_acted: l'agente ha "
            "agito secondo il mito falso.",
            {"law": _is_str, "agent": _is_int, "exploited": _is_bool, "p_chance": _is_real},
            {"myth_acted": _opt(_is_bool)},
        ),
        _spec(
            "harm",
            "Esposizione a un danno (dolore). source identifica il tipo di pericolo.",
            {
                "agent": _is_int, "source": _is_str, "intensity": _is_real, "dur": _is_int,
                "first_exposure": _is_bool,
            },
        ),
        _spec(
            "self_prediction",
            "Predizione di uno stato/azione propri e valore effettivo. baseline = predittore "
            "banale (persistenza) calcolato dal simulatore sugli stessi dati.",
            {
                "agent": _is_int, "target": _is_str, "horizon": _is_int,
                "predicted": _num_or_list, "actual": _num_or_list,
            },
            {"baseline": _num_or_list},
        ),
        _spec(
            "activation_snapshot",
            "Vettore di attivazioni catturato per le sonde NOSTRE (mai reiniettato nel mondo). "
            "kind: emanation | mind | speaker. labels = variabili vere del simulatore.",
            {
                "agent": _is_int, "kind": _in(("emanation", "mind", "speaker")),
                "vec": _is_arrayref, "labels": _is_scalar_dict,
            },
        ),
        _spec(
            "concept_alignment",
            "Allineamento delle attivazioni di un agente a una direzione-concetto umana "
            "(misura della fuga). control=True per la popolazione di confronto addestrata da zero.",
            {"agent": _is_int, "concept": _is_str, "score": _is_real, "control": _is_bool},
            {"layer": _opt(_is_int)},
        ),
        _spec(
            "run_stop",
            "Arresto del run (criterio etico/di viabilita'/di budget). Scritto dal runner o dal sim.",
            {"reason": _is_str},
            {"detail": _opt(_is_str)},
        ),
    )
}

_COMMON = {"type": _is_str, "t": _is_int, "gen": _is_int}


def validate_event(ev: Mapping[str, Any]) -> list[str]:
    """Ritorna la lista degli errori di un evento (vuota se valido)."""
    errors: list[str] = []
    for k, pred in _COMMON.items():
        if k not in ev:
            errors.append(f"campo comune mancante: {k}")
        elif not pred(ev[k]):
            errors.append(f"campo comune non valido: {k}={ev[k]!r}")
    if errors:
        return errors
    if ev["t"] < 0 or ev["gen"] < 0:
        errors.append("t e gen devono essere >= 0")
    spec = EVENT_SPECS.get(ev["type"])
    if spec is None:
        return errors + [f"tipo sconosciuto: {ev['type']!r}"]
    for k, pred in spec.required.items():
        if k not in ev:
            errors.append(f"{spec.name}: campo obbligatorio mancante: {k}")
        elif not pred(ev[k]):
            errors.append(f"{spec.name}: valore non valido per {k}: {ev[k]!r}")
    for k, pred in spec.optional.items():
        if k in ev and not pred(ev[k]):
            errors.append(f"{spec.name}: valore non valido per {k}: {ev[k]!r}")
    known = set(_COMMON) | set(spec.required) | set(spec.optional)
    for k in ev:
        if k not in known:
            errors.append(f"{spec.name}: campo non previsto: {k}")
    return errors


def describe_schema_markdown() -> str:
    """Genera la tabella markdown dello schema (usata per docs/EVENT_SCHEMA.md)."""
    out = [f"# Schema eventi v{SCHEMA_VERSION}", ""]
    for spec in EVENT_SPECS.values():
        out.append(f"## `{spec.name}`")
        out.append(spec.doc)
        out.append("")
        out.append("| campo | obbligatorio |")
        out.append("| --- | --- |")
        for k in _COMMON:
            out.append(f"| `{k}` | si (comune) |")
        for k in spec.required:
            out.append(f"| `{k}` | si |")
        for k in spec.optional:
            out.append(f"| `{k}` | no |")
        out.append("")
    return "\n".join(out)
