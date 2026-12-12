"""Specchio locale del contratto mondo-mente (velmind.schema).

Copia fedele dei tipi del thread "mente" (stessi nomi e campi) cosi' il
simulatore non dipende dal pacchetto velmind. Aggiunge `TerrainMedium` concreto.
Quando il contratto cambia, rigenerare con scripts/sync_schema.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

# --------------------------------------------------------------------------
# Costanti del campo (doc: 8 bande x 4 componenti, T <= 8 frame)
# --------------------------------------------------------------------------
N_BANDS = 8
N_COMP = 4
FRAME_DIM = N_BANDS * N_COMP  # 32
MAX_FRAMES = 8

SENSES = (
    "field",
    "chem",
    "vib",
    "touch",
    "light",
    "temp",
    "orient",
    "proprio",
    "intero",
)

Scalar = float | int | str | bool


# --------------------------------------------------------------------------
# Percezione
# --------------------------------------------------------------------------
@dataclass
class Percept:
    """Uno stimolo percepito tramite un senso, già nel riferimento del corpo.

    ``kind`` è un id di concetto opaco. ``bearing`` è in radianti relativo
    all'orientamento del corpo (0 = avanti, antiorario positivo); ``None`` per
    stimoli non direzionali. ``distance`` è in celle. ``attrs`` porta valori
    numerici o id di concetto (mai testo libero umano).
    """

    sense: str
    kind: str
    magnitude: float = 1.0
    bearing: float | None = None
    distance: float | None = None
    attrs: dict[str, Scalar] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sense not in SENSES:
            raise ValueError(f"senso sconosciuto: {self.sense!r}")


@dataclass
class HeardSignal:
    """Segnale di campo ricevuto da un ascoltatore (dopo propagazione).

    ``frames`` ha forma ``[T, N_BANDS, N_COMP]``. ``source_hint`` è il bearing
    stimato della sorgente dominante (rad, relativo al corpo) o ``None`` se il
    segnale è troppo debole/diffuso; ``via`` è ``"air"`` (campo a distanza),
    ``"touch"`` (contatto, rumore basso) o ``"trace"`` (traccia chimica).
    """

    frames: np.ndarray
    power: float
    source_hint: float | None = None
    via: str = "air"

    def __post_init__(self) -> None:
        self.frames = np.asarray(self.frames, dtype=np.float32)
        if self.frames.ndim != 3 or self.frames.shape[1:] != (N_BANDS, N_COMP):
            raise ValueError(f"frames deve essere [T,{N_BANDS},{N_COMP}], ricevuto {self.frames.shape}")


@dataclass
class ActionResult:
    """Esito dell'ultima azione eseguita dal controllore motorio."""

    intent: str
    success: bool
    detail: dict[str, Scalar] = field(default_factory=dict)


@dataclass
class Observation:
    """Ciò che un individuo percepisce in un tick. Prodotta dal mondo.

    ``intero`` contiene variabili normalizzate in [0,1] con 0.5 ≈ equilibrio
    (energia, sale, integrità, temperatura interna, età, stato riproduttivo,
    ...). ``pain``/``pleasure`` sono i segnali omeostatici già calcolati dal
    mondo con i pesi del genoma: sono sia input sensoriale sia ricompensa RL.
    ``sky`` porta fasi come valori in [0,1) (sole, luna1, luna2).
    ``heard`` lo riempie velmind (canale di campo), non il mondo.
    """

    agent_id: int
    tick: int
    intero: dict[str, float] = field(default_factory=dict)
    pain: float = 0.0
    pleasure: float = 0.0
    percepts: list[Percept] = field(default_factory=list)
    sky: dict[str, float] = field(default_factory=dict)
    inventory: list[str] = field(default_factory=list)
    cell: dict[str, Scalar] = field(default_factory=dict)
    last_result: ActionResult | None = None
    heard: list[HeardSignal] = field(default_factory=list)
    emanations: list[np.ndarray] = field(default_factory=list)  # z_j ricevute, solo modalità latente

    def concepts(self) -> set[str]:
        """Tutti gli id di concetto presenti (per memoria/relevance)."""
        out: set[str] = {p.kind for p in self.percepts}
        for p in self.percepts:
            for v in p.attrs.values():
                if isinstance(v, str) and "/" in v:
                    out.add(v)
        out.update(self.inventory)
        for v in self.cell.values():
            if isinstance(v, str) and "/" in v:
                out.add(v)
        return out


# --------------------------------------------------------------------------
# Azioni
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamSpec:
    """Parametro di un intento.

    kind:
      * ``"choice"``  – ``n`` valori discreti indicizzati 0..n-1 (es. 8 direzioni)
      * ``"percept"`` – indice (0..max_refs-1) di un percetto elencato nel prompt
      * ``"concept"`` – id di concetto da ``options`` (es. oggetto da raccogliere)
    """

    name: str
    kind: str
    n: int = 0
    options: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("choice", "percept", "concept"):
            raise ValueError(self.kind)
        if self.kind == "choice" and self.n <= 0:
            raise ValueError("choice richiede n>0")
        if self.kind == "concept" and not self.options:
            raise ValueError("concept richiede options")


@dataclass(frozen=True)
class IntentSpec:
    """Un intento di alto livello eseguito dal controllore motorio veloce."""

    name: str  # id opaco, es. "intent/move"
    params: tuple[ParamSpec, ...] = ()
    energy_cost: float = 0.0


@dataclass(frozen=True)
class ActionSpace:
    intents: tuple[IntentSpec, ...]
    max_refs: int = 8  # massimo numero di percetti indirizzabili per riferimento

    def intent(self, name: str) -> IntentSpec:
        for i in self.intents:
            if i.name == name:
                return i
        raise KeyError(name)

    def names(self) -> list[str]:
        return [i.name for i in self.intents]


@dataclass
class Action:
    """Scelta della mente: intento + argomenti. ``args`` per nome parametro."""

    intent: str
    args: dict[str, Scalar] = field(default_factory=dict)


@dataclass
class Utterance:
    """Emissione di campo. ``frames`` [T,8,4] (o None se solo token).

    ``tokens`` è la forma testuale (parole della lingua inventata) quando la
    mente lavora in modalità testo; il ``UtteranceCodec`` la mappa su frame.
    ``beta`` in [0,1]: 0 = omnidirezionale, 1 = fascio stretto verso ``theta``
    (rad, riferimento del corpo). Il costo energetico lo calcola il canale.
    """

    agent_id: int
    tick: int
    frames: np.ndarray | None = None
    tokens: list[str] | None = None
    beta: float = 0.0
    theta: float = 0.0
    target: int | None = None  # id destinatario voluto (solo per metriche, non per il canale)

    def __post_init__(self) -> None:
        if self.frames is not None:
            self.frames = np.asarray(self.frames, dtype=np.float32)
            if self.frames.ndim != 3 or self.frames.shape[1:] != (N_BANDS, N_COMP):
                raise ValueError(f"frames deve essere [T,{N_BANDS},{N_COMP}]")
            if self.frames.shape[0] > MAX_FRAMES:
                raise ValueError(f"max {MAX_FRAMES} frame")


@dataclass
class TraceWrite:
    """Scrittura di una traccia chimica sulla cella corrente (cultura persistente)."""

    agent_id: int
    tick: int
    frame: np.ndarray  # [8,4]
    strength: float = 1.0


@dataclass
class MindOutput:
    """Tutto ciò che la mente restituisce al mondo per un individuo."""

    agent_id: int
    tick: int
    action: Action | None = None
    utterance: Utterance | None = None
    trace: TraceWrite | None = None


# --------------------------------------------------------------------------
# Stato fisico per il canale e il genoma (verità del mondo, non entra nei prompt)
# --------------------------------------------------------------------------
@dataclass
class AgentState:
    """Stato fisico/genetico di un individuo, letto da canale e scheduler."""

    agent_id: int
    x: float
    y: float
    heading: float = 0.0  # rad nel riferimento del mondo
    alive: bool = True
    lineage: int = 0
    stage: str = "adult"  # "larva" | "adult" | "elder"
    band_sensitivity: tuple[float, ...] = (1.0,) * N_BANDS  # s_j[b]
    tx_gain: float = 1.0  # scala potenza di emissione
    noise_sigma: float = 0.05  # sigma_j del rumore d'ascolto
    emanation_eps: float = 0.0  # epsilon_i (emanazione involontaria)
    traits: dict[str, float] = field(default_factory=dict)  # tratti del genoma citabili nel prompt (id opaco -> valore)

    def pos(self) -> tuple[float, float]:
        return (self.x, self.y)


@runtime_checkable
class TerrainMedium(Protocol):
    """Accesso al mezzo fisico per l'attenuazione per banda lungo un raggio."""

    def band_absorption(self, x: float, y: float) -> np.ndarray:
        """Coefficiente di assorbimento per banda ([8], >=0) nella cella (x,y)."""
        ...


@dataclass
class GroundTruth:
    """Verità del simulatore per metriche/grounding. Mai nei prompt.

    ``facts`` è un elenco di fatti strutturati ``(soggetto, relazione, oggetto)``
    con id opachi; ``variables`` sono variabili di stato scalari/categoriche
    per informazione mutua e sonde lineari.
    """

    tick: int
    facts: list[tuple[str, str, str]] = field(default_factory=list)
    variables: dict[str, Scalar] = field(default_factory=dict)
    per_agent: dict[int, dict[str, Scalar]] = field(default_factory=dict)


@dataclass
class StepResult:
    """Risultato di un tick del mondo."""

    tick: int
    births: list[int] = field(default_factory=list)
    deaths: list[int] = field(default_factory=list)
    done: bool = False
    info: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class World(Protocol):
    """Interfaccia che il simulatore espone a velmind.

    Il ciclo per tick è: ``observe`` → mente → ``step``. ``step`` riceve le
    uscite delle menti che *hanno una decisione pronta*; gli altri individui
    proseguono con l'ultimo intento (compito del controllore motorio).
    """

    tick: int

    def action_space(self) -> ActionSpace: ...

    def concepts(self) -> Sequence[str]:
        """Tutti gli id di concetto che possono apparire (per generare il lessico)."""
        ...

    def agent_states(self) -> Mapping[int, AgentState]: ...

    def observe(self) -> Mapping[int, Observation]: ...

    def terrain(self) -> TerrainMedium | None: ...

    def step(
        self,
        outputs: Mapping[int, MindOutput],
        thinking_cost: Mapping[int, float],
    ) -> StepResult:
        """Avanza di un tick. ``thinking_cost``: energia metabolica da sottrarre
        a ciascun individuo per pensiero/parola in questo tick."""
        ...

    def ground_truth(self) -> GroundTruth: ...


def to_jsonable(obj: Any) -> Any:
    """Conversione ricorsiva in struttura JSON (ndarray → liste)."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_jsonable(v) for k, v in asdict_shallow(obj).items()}
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def asdict_shallow(obj: Any) -> dict[str, Any]:
    return {f: getattr(obj, f) for f in obj.__dataclass_fields__}  # type: ignore[attr-defined]


__all__ = [n for n in dir() if not n.startswith("_")]


class TerrainMedium:
    """Implementa `band_absorption(x, y) -> [8]` dal tipo di cella: acqua smorza le
    bande alte, la roccia ne blocca alcune (vedi FieldConfig)."""

    def __init__(self, terrain, fcfg):
        self._t = terrain
        self._water = np.asarray(fcfg.water_attenuation, dtype=np.float32)
        self._rock = np.asarray(fcfg.rock_attenuation, dtype=np.float32)
        self._zero = np.zeros(N_BANDS, dtype=np.float32)

    def band_absorption(self, x: float, y: float) -> np.ndarray:
        yi = int(np.clip(round(y), 0, self._t.size - 1))
        xi = int(np.clip(round(x), 0, self._t.size - 1))
        if self._t.water_mask[yi, xi]:
            return self._water
        if self._t.rock_mask[yi, xi]:
            return self._rock
        return self._zero
