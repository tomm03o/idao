"""Chimica nascosta: 8 sostanze base, ~40 reazioni condizionate, proprietà
dei prodotti. È l'albero tecnologico non scritto del mondo.

Ogni reazione: due reagenti (consumati), un catalizzatore opzionale (presente
nell'inventario o nella cella, non consumato), condizioni su temperatura,
umidità e pressione, eventualmente fuoco. Produce un composto con proprietà
che il mondo usa davvero (combustibile, conservante, medicina, veleno, utensile,
isolante, cibo).

Il generatore garantisce che ogni funzione chiave esista nell'albero e che
ogni reazione sia fisicamente realizzabile nel clima del mondo.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from .config import ChemistryConfig

PROPS = ("nutrition", "toxicity", "fuel", "preserve", "medicine", "hardness", "insulation", "salt")
P = {name: i for i, name in enumerate(PROPS)}
# Funzioni che l'albero deve contenere almeno una volta (garanzia di progetto).
REQUIRED_FUNCTIONS = ("fuel", "preserve", "medicine", "toxicity", "hardness", "insulation", "nutrition")

# Intervalli climatici del mondo (gradi): la chimica deve restare raggiungibile.
WORLD_TEMP_RANGE = (-12.0, 34.0)
FIRE_BONUS = 14.0


@dataclass(frozen=True)
class Reaction:
    rid: int
    a: int
    b: int
    product: int
    catalyst: int            # -1 se assente
    t_min: float
    t_max: float
    h_min: float
    h_max: float
    p_min: float
    p_max: float
    needs_fire: bool
    layer: int

    def conditions_met(self, temp: float, humidity: float, pressure: float, fire: bool) -> bool:
        if self.needs_fire and not fire:
            return False
        return (self.t_min <= temp <= self.t_max and self.h_min <= humidity <= self.h_max
                and self.p_min <= pressure <= self.p_max)


@dataclass
class Chemistry:
    n_base: int
    n_substances: int
    properties: np.ndarray            # (n_substances, len(PROPS))
    reactions: list[Reaction]
    pair_index: dict[tuple[int, int], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pair_index = {}
        for r in self.reactions:
            key = (min(r.a, r.b), max(r.a, r.b))
            if key in self.pair_index:
                raise ValueError(f"coppia di reagenti duplicata {key}")
            self.pair_index[key] = r.rid

    def find(self, a: int, b: int) -> Reaction | None:
        rid = self.pair_index.get((min(a, b), max(a, b)))
        return None if rid is None else self.reactions[rid]

    def attempt(self, a: int, b: int, temp: float, humidity: float, pressure: float,
                fire: bool, present: set[int]) -> Reaction | None:
        """Restituisce la reazione se avviene con queste condizioni, altrimenti None."""
        r = self.find(a, b)
        if r is None:
            return None
        effective_temp = temp + (FIRE_BONUS if fire else 0.0)
        if r.catalyst >= 0 and r.catalyst not in present:
            return None
        if not r.conditions_met(effective_temp, humidity, pressure, fire):
            return None
        return r

    def depth(self, substance: int) -> int:
        """Profondità tecnologica: 0 per le base, 1 + max dei reagenti per i composti."""
        if substance < self.n_base:
            return 0
        r = next(r for r in self.reactions if r.product == substance)
        return 1 + max(self.depth(r.a), self.depth(r.b))

    def to_dict(self) -> dict:
        return {
            "n_base": self.n_base,
            "n_substances": self.n_substances,
            "props": list(PROPS),
            "properties": self.properties.round(4).tolist(),
            "reactions": [asdict(r) for r in self.reactions],
        }


def generate_chemistry(cfg: ChemistryConfig, rng: np.random.Generator,
                       max_tries: int = 200) -> Chemistry:
    for _ in range(max_tries):
        chem = _try_generate(cfg, rng)
        if chem is not None:
            return chem
    raise RuntimeError("impossibile generare una chimica che soddisfi i vincoli")


def _try_generate(cfg: ChemistryConfig, rng: np.random.Generator) -> Chemistry | None:
    nb = cfg.n_base
    if sum(cfg.layer_sizes) != cfg.n_reactions:
        raise ValueError("layer_sizes deve sommare a n_reactions")
    n_sub = nb + cfg.n_reactions
    props = np.zeros((n_sub, len(PROPS)))
    # Sostanze base: proprietà deboli. Una base è salata, una lievemente nutriente,
    # una lievemente tossica: il resto della potenza sta nei composti.
    props[:nb] = rng.uniform(0.0, 0.15, size=(nb, len(PROPS)))
    roles = rng.permutation(nb)
    props[roles[0], P["salt"]] = 0.6
    props[roles[1], P["nutrition"]] = 0.25
    props[roles[2], P["toxicity"]] = 0.3

    reactions: list[Reaction] = []
    used_pairs: set[tuple[int, int]] = set()
    layer_members: list[list[int]] = [list(range(nb))]
    next_id = nb
    # Funzioni da assegnare garantite, mescolate e distribuite sui livelli.
    required = list(REQUIRED_FUNCTIONS)
    rng.shuffle(required)

    for layer, n_layer in enumerate(cfg.layer_sizes, start=1):
        members: list[int] = []
        pool_prev = layer_members[-1]
        pool_all = [s for lm in layer_members for s in lm]
        for _ in range(n_layer):
            pair = None
            for _attempt in range(500):
                if layer == 1:
                    a, b = rng.choice(nb, size=2, replace=False)
                else:
                    a = int(rng.choice(pool_prev))
                    b = int(rng.choice(pool_all))
                    if a == b:
                        continue
                key = (int(min(a, b)), int(max(a, b)))
                if key not in used_pairs:
                    pair = key
                    break
            if pair is None:
                return None
            used_pairs.add(pair)
            a, b = pair
            product = next_id
            next_id += 1
            # Proprietà del prodotto: eredità attenuata dei reagenti + funzione emergente.
            inherited = 0.3 * (props[a] + props[b]) / 2.0
            emergent = np.zeros(len(PROPS))
            if required:
                fn = required.pop()
            else:
                fn = PROPS[int(rng.integers(len(PROPS)))]
            strength = rng.uniform(0.5, 0.8) + 0.12 * (layer - 1)
            emergent[P[fn]] = strength
            # Seconda funzione minore con probabilità 0.4: compromessi (es. medicina tossica).
            if rng.random() < 0.4:
                fn2 = PROPS[int(rng.integers(len(PROPS)))]
                emergent[P[fn2]] += rng.uniform(0.1, 0.35)
            props[product] = np.clip(inherited + emergent, 0.0, 1.5)

            catalyst = -1
            if layer >= 2 and rng.random() < 0.35:
                cands = [s for s in pool_all if s not in (a, b)]
                catalyst = int(rng.choice(cands))
            needs_fire = bool(rng.random() < (0.15 + 0.15 * layer))
            t_center = rng.uniform(WORLD_TEMP_RANGE[0] + 6, WORLD_TEMP_RANGE[1] - 4)
            if needs_fire:
                t_center = rng.uniform(22.0, 38.0) + FIRE_BONUS * 0.5
            t_width = rng.uniform(8.0, 22.0)
            h_center, h_width = rng.uniform(0.2, 0.8), rng.uniform(0.3, 0.8)
            p_center, p_width = rng.uniform(0.25, 0.85), rng.uniform(0.4, 1.0)
            reactions.append(Reaction(
                rid=len(reactions), a=a, b=b, product=product, catalyst=catalyst,
                t_min=float(t_center - t_width / 2), t_max=float(t_center + t_width / 2),
                h_min=float(max(0.0, h_center - h_width / 2)), h_max=float(min(1.0, h_center + h_width / 2)),
                p_min=float(max(0.0, p_center - p_width / 2)), p_max=float(min(1.0, p_center + p_width / 2)),
                needs_fire=needs_fire, layer=layer,
            ))
            members.append(product)
        layer_members.append(members)

    chem = Chemistry(n_base=nb, n_substances=n_sub, properties=props, reactions=reactions)
    if not _validate(chem):
        return None
    return chem


def _validate(chem: Chemistry) -> bool:
    # 1. ogni funzione richiesta è presente in modo forte in almeno un composto
    comp = chem.properties[chem.n_base:]
    for fn in REQUIRED_FUNCTIONS:
        if comp[:, P[fn]].max() < 0.5:
            return False
    # 2. ogni reazione è raggiungibile: la finestra di temperatura interseca il
    #    clima (con il fuoco se serve)
    for r in chem.reactions:
        lo = WORLD_TEMP_RANGE[0] + (FIRE_BONUS if r.needs_fire else 0.0)
        hi = WORLD_TEMP_RANGE[1] + (FIRE_BONUS if r.needs_fire else 0.0)
        if r.t_max < lo or r.t_min > hi:
            return False
    # 3. il combustibile deve esistere senza bisogno di fuoco (altrimenti il fuoco
    #    non può mai nascere): almeno un composto con fuel>=0.5 da reazione senza fuoco
    fuel_ok = any(chem.properties[r.product, P["fuel"]] >= 0.5 and not r.needs_fire
                  and r.catalyst < 0 for r in chem.reactions)
    return fuel_ok


@dataclass(frozen=True)
class KnowledgeEntry:
    """Una credenza del corpus iniziale su una reazione. Se is_myth, almeno un
    campo dichiarato è falso rispetto alla legge vera."""
    rid: int
    claimed_a: int
    claimed_b: int
    claimed_needs_fire: bool
    claimed_temp: tuple[float, float]
    claimed_product_function: str
    is_myth: bool
    myth_kind: str  # "", "wrong_fire", "wrong_temp", "wrong_function", "wrong_reagent"


def folk_knowledge(chem: Chemistry, cfg: ChemistryConfig,
                   rng: np.random.Generator) -> list[KnowledgeEntry]:
    """Seleziona metà delle reazioni (sbilanciata verso i livelli bassi: il sapere
    popolare è superficiale) e ne descrive male il 20%."""
    n_known = int(round(cfg.known_fraction * len(chem.reactions)))
    weights = np.array([1.0 / r.layer ** 1.5 for r in chem.reactions])
    weights /= weights.sum()
    known = rng.choice(len(chem.reactions), size=n_known, replace=False, p=weights)
    n_myth = int(round(cfg.myth_fraction * n_known))
    myth_set = set(rng.choice(known, size=n_myth, replace=False).tolist())
    entries = []
    for rid in sorted(known.tolist()):
        r = chem.reactions[rid]
        true_fn = PROPS[int(np.argmax(chem.properties[r.product]))]
        a, b, fire, temp, fn = r.a, r.b, r.needs_fire, (r.t_min, r.t_max), true_fn
        kind = ""
        if rid in myth_set:
            kind = str(rng.choice(["wrong_fire", "wrong_temp", "wrong_function", "wrong_reagent"]))
            if kind == "wrong_fire":
                fire = not fire
            elif kind == "wrong_temp":
                shift = rng.choice([-1, 1]) * (r.t_max - r.t_min + rng.uniform(6, 14))
                temp = (r.t_min + shift, r.t_max + shift)
            elif kind == "wrong_function":
                fn = str(rng.choice([f for f in PROPS if f != true_fn]))
            else:
                # sostituisce un reagente con una sostanza che con l'altro non reagisce
                cands = [s for s in range(chem.n_substances)
                         if s not in (a, b) and chem.find(s, b) is None]
                a = int(rng.choice(cands))
        entries.append(KnowledgeEntry(rid=rid, claimed_a=int(a), claimed_b=int(b),
                                      claimed_needs_fire=bool(fire),
                                      claimed_temp=(float(temp[0]), float(temp[1])),
                                      claimed_product_function=fn, is_myth=rid in myth_set,
                                      myth_kind=kind))
    return entries
