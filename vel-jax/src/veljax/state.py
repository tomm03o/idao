"""Stato del mondo JAX: struttura di array a capacità fissa (pytree).

Ogni campo ha la stessa semantica del campo omonimo di `vel.world.VelWorld` e
`vel.ecology.Ecology`. Gli individui occupano slot fissi; `alive` dice quali sono
in uso. Gli id (`aid`) crescono come nel mondo numpy e non si riusano.
"""
from __future__ import annotations

import jax
from flax import struct


@struct.dataclass
class VelState:
    alive: jax.Array          # bool (N,)
    aid: jax.Array            # int32 id unico, -1 se mai usato
    y: jax.Array
    x: jax.Array
    heading: jax.Array        # 0..7 nell'ordine di NEIGHBORS
    genome: jax.Array         # f32 (N, 32)
    sex: jax.Array            # 0 femmina, 1 maschio
    age: jax.Array            # tick
    lifespan: jax.Array       # tick
    energy: jax.Array
    salt: jax.Array
    integrity: jax.Array
    core_temp: jax.Array
    parasite: jax.Array
    move_progress: jax.Array
    calm: jax.Array           # bool
    mate_cooldown: jax.Array  # tick
    pregnant_until: jax.Array  # tick, -1 se non gravida
    partner_genome: jax.Array  # f32 (N, 32)
    lineage: jax.Array
    generation: jax.Array
    mother: jax.Array         # aid della madre, -1 per i fondatori
    father: jax.Array         # aid del padre (partner al concepimento), -1 se ignoto
    partner_aid: jax.Array    # partner dell'ultimo concepimento (VelWorld.partner_id)
    drive_prev: jax.Array
    pain: jax.Array
    pleasure: jax.Array
    # intento persistente (come VelWorld.intent): -1 = nessuno (vale riposo)
    intent: jax.Array
    intent_dir: jax.Array
    target_slot: jax.Array    # bersaglio risolto al momento della decisione
    target_aid: jax.Array     # per verificare che lo slot non sia stato riusato
    # proposta di accoppiamento pendente (VelWorld._mate_props): verso chi e quando
    prop_aid: jax.Array
    prop_tick: jax.Array
    last_intent: jax.Array
    last_ok: jax.Array


@struct.dataclass
class AnimalState:
    y: jax.Array
    x: jax.Array
    energy: jax.Array
    age: jax.Array
    lifespan: jax.Array
    hp: jax.Array
    large: jax.Array
    alive: jax.Array


@struct.dataclass
class State:
    vel: VelState
    herb: AnimalState
    pred: AnimalState
    plants: jax.Array
    cultivated: jax.Array
    algae: jax.Array
    meat: jax.Array
    parasite: jax.Array
    cache_food: jax.Array     # depositi nascosti (cfg.info), griglie
    cache_salt: jax.Array
    cache_y: jax.Array        # tabella a K fisso dei depositi attivi
    cache_x: jax.Array
    cache_kind: jax.Array     # 0 cibo, 1 sale
    cache_stock0: jax.Array
    cache_expire: jax.Array
    cache_live: jax.Array
    cache_key: jax.Array      # chiave DEDICATA: stessi depositi tra ablazioni dello stesso seme
    cache_count: jax.Array    # contatore dei depositi creati (fold_in)
    fire: jax.Array
    shelter: jax.Array
    salt_state: jax.Array
    temp_field: jax.Array
    next_id: jax.Array
    n_births: jax.Array
    n_deaths: jax.Array
    deaths_by_cause: jax.Array  # int32 (9,), indici in CAUSES


# Cause grezze come in VelWorld._physiology & co. (prima di CAUSE_MAP).
CAUSES = ("cold", "heat", "starvation", "salt", "parasite", "injury", "old_age", "killed", "predator")
C_COLD, C_HEAT, C_STARV, C_SALT, C_PARA, C_INJURY, C_OLD, C_KILLED, C_PRED = range(9)
