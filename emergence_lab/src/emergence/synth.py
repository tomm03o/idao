"""Mondo sintetico con ground truth: serve a (1) collaudare l'harness end-to-end,
(2) CALIBRARE le metriche (potenza e falsi positivi per numero di seed) e (3) fare da
adapter di riferimento (`emergence.synth:run`) per i file di configurazione d'esempio.

Non e' un modello di Vel: ogni fenomeno e' piantato con un parametro d'intensita' in [0,1]
(0 = assente, il null ha le stesse marginali). Un metrica che non distingue intensita' 0 da 1
qui non distinguera' nulla nel mondo vero; una che dichiara l'effetto a 0 ha un tasso di falsi
positivi alto. Parametri (spec):

  n_agents=24, generations=6, ticks_per_gen=400, seed
  lang_strength        separazione dei cluster dei frame, legata agli attributi del referent
  listen_dependence    quanto l'ascoltatore dipende dal messaggio (listen_trial)
  culture_transmission probabilita' che un oggetto erediti da uno della gen precedente (ratchet)
  cooperation          successo dei compiti joint, comunita' stabili, sanzioni ai defector
  specialization       preferenza individuale per un compito (divisione del lavoro)
  law_discovery        crescita dello sfruttamento delle leggi nascoste e calo dei miti
  privacy              decadimento, per generazione, dell'informazione sull'emanazione
  concept_leak         crescita dell'allineamento ai concetti umani rispetto al controllo
  self_model           qualita' della predizione di se' rispetto alla baseline
  pain_scale=0.2       scala del dolore (per i criteri di arresto)
  mortality=0.0        probabilita' di morte precoce per generazione
  extinction_gen=None  se impostata, la popolazione si estingue a quella generazione
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .runlog import RunWriter

TASKS = ("forage", "craft", "build", "trade", "care", "explore", "rest")
ACTIONS = ["north", "south", "east", "west"]
LAWS = ("tides", "parasite", "salt_cycle")
DEFAULTS: dict[str, Any] = {
    "n_agents": 24, "generations": 6, "ticks_per_gen": 400,
    "lang_strength": 0.0, "listen_dependence": 0.0, "culture_transmission": 0.0,
    "cooperation": 0.0, "specialization": 0.0, "law_discovery": 0.0, "privacy": 0.0,
    "concept_leak": 0.0, "self_model": 0.0, "pain_scale": 0.2, "mortality": 0.0,
    "extinction_gen": None,
}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def run(spec: dict[str, Any], w: RunWriter) -> dict[str, Any]:
    p = {**DEFAULTS, **{k: v for k, v in spec.items() if k != "seed"}}
    unknown = set(spec) - set(DEFAULTS) - {"seed"}
    if unknown:
        raise ValueError(f"parametri sconosciuti per synth: {sorted(unknown)}")
    rng = np.random.default_rng(int(spec["seed"]))
    n, G, T = int(p["n_agents"]), int(p["generations"]), int(p["ticks_per_gen"])
    w.manifest["action_vocab"] = ACTIONS
    # strutture fisse del mondo (dipendono solo dal seed: disegno appaiato tra condizioni)
    centers_kind = rng.normal(size=(4, 32)) * 4.0
    centers_zone = rng.normal(size=(3, 32)) * 4.0
    act_dirs = rng.normal(size=(4, 8))
    quality_dir = rng.normal(size=8)
    quality_dir /= np.linalg.norm(quality_dir)
    pref_task = rng.integers(0, len(TASKS), size=100000)
    aid = 0
    uid = 0
    iid = 0
    tid = 0
    ctx = 0
    prev_agents: list[int] = []
    prev_items: list[tuple[int, np.ndarray, float]] = []
    ls, ld, ct = float(p["lang_strength"]), float(p["listen_dependence"]), float(p["culture_transmission"])
    coop, spec_, lawd = float(p["cooperation"]), float(p["specialization"]), float(p["law_discovery"])
    for g in range(G):
        t0 = g * T
        agents: list[int] = []
        for k in range(n):
            parents = [] if g == 0 else [int(x) for x in rng.choice(prev_agents, 2, replace=False)]
            w.emit("birth", t=t0, gen=g, agent=aid, parents=parents, group=aid % 3, lineage=aid % 4)
            agents.append(aid)
            aid += 1
        last = g == G - 1
        # le generazioni si sovrappongono di 10 tick (i nuovi nascono prima che i vecchi muoiano):
        # la popolazione non tocca mai lo zero. Nell'ultima generazione nessuno muore (censura).
        death_t = {a: (t0 + T - 1 if last else t0 + T + 10) for a in agents}
        if float(p["mortality"]) > 0:
            for a in agents:
                if rng.random() < float(p["mortality"]):
                    death_t[a] = t0 + int(rng.integers(10, T - 10))
        ext = p["extinction_gen"] is not None and g >= int(p["extinction_gen"])
        if ext:
            for a in agents:
                death_t[a] = t0 + int(rng.integers(20, 60))
        w.emit("census", t=t0, gen=g, n_alive=n)
        # --- stati e azioni
        pref = {a: int(pref_task[a % 100000]) for a in agents}
        for t in range(t0, t0 + T, 20):
            alive = [a for a in agents if death_t[a] >= t]
            if t % 100 == 0:
                w.emit("census", t=t, gen=g, n_alive=len(alive))
            for a in alive:
                pain = float(rng.exponential(float(p["pain_scale"])))
                w.emit("state", t=t, gen=g, agent=a, energy=float(rng.uniform(0.3, 1)), integrity=float(rng.uniform(0.4, 1)),
                       pain=pain, pleasure=float(rng.uniform(0, 1)), reward=float(0.5 + coop * 0.5 + rng.normal(0, 0.2)))
                if t % 40 == 0:
                    task = TASKS[pref[a]] if rng.random() < 0.8 * spec_ else TASKS[int(rng.integers(len(TASKS)))]
                    w.emit("action", t=t, gen=g, agent=a, task=task, dur=40)
        for a in agents:
            dt = death_t[a]
            if last and dt == t0 + T - 1:
                continue
            cause = "starvation" if dt < t0 + T - 1 else "age"
            w.emit("death", t=dt, gen=g, agent=a, cause=cause, age_ticks=dt - t0)
        if ext:
            w.emit("census", t=t0 + 60, gen=g, n_alive=0)
            break
        # --- comunicazione
        utts: list[tuple[int, int, int]] = []
        for _ in range(60):
            sp = int(rng.choice(agents))
            ls_ = [int(x) for x in rng.choice(agents, 2, replace=False)]
            kind, zone = int(rng.integers(4)), int(rng.integers(3))
            f0 = ls * centers_kind[kind] / 4.0 * 4.0 + rng.normal(size=32)
            f1 = ls * centers_zone[zone] / 4.0 * 4.0 + rng.normal(size=32)
            ref = w.add_array("frames", np.stack([f0, f1]))
            w.emit("utterance", t=t0 + int(rng.integers(T)), gen=g, id=uid, speaker=sp, listeners=ls_,
                   frames=ref, cost=0.1, mode="field", referent={"kind": kind, "zone": zone})
            utts.append((uid, kind, zone))
            uid += 1
        for _ in range(40):
            u, kind, _z = utts[int(rng.integers(len(utts)))]
            lst = int(rng.choice(agents))
            target = kind % 4
            base = rng.normal(size=4) * 0.5

            def pa(k: int) -> list[float]:
                lg = base.copy()
                lg[k % 4] += 3.0 * ld
                return _softmax(lg).tolist()

            other = int(rng.integers(4))
            w.emit("listen_trial", t=t0, gen=g, context=ctx, listener=lst, utterance=u, condition="factual",
                   p_action=pa(kind), reward=float(pa(kind)[target]))
            w.emit("listen_trial", t=t0, gen=g, context=ctx, listener=lst, utterance=u, condition="shuffled",
                   p_action=pa(other), reward=float(pa(other)[target]))
            w.emit("listen_trial", t=t0, gen=g, context=ctx, listener=lst, utterance=u, condition="zeroed",
                   p_action=_softmax(base).tolist(), reward=float(_softmax(base)[target]))
            for j in range(2):
                kk = int(rng.integers(4))
                w.emit("listen_trial", t=t0, gen=g, context=ctx, listener=lst, utterance=u, condition="substituted",
                       p_action=pa(kk), substitute=u)
            ctx += 1
        # --- cultura
        cur: list[tuple[int, np.ndarray, float]] = []
        for _ in range(25):
            cr = int(rng.choice(agents))
            if prev_items and rng.random() < ct:
                pid, pv, pq = prev_items[int(rng.integers(len(prev_items)))]
                vec = pv + 0.8 * quality_dir + rng.normal(0, 0.4, 8)
                parents = [pid]
                if rng.random() < 0.3 and len(prev_items) > 1:
                    parents.append(prev_items[int(rng.integers(len(prev_items)))][0])
            else:
                vec = rng.normal(0, 1.0, 8)
                parents = []
            kind = "tool" if rng.random() < 0.25 else "artifact"
            ref = w.add_array("item_vec", vec)
            q = float(vec @ quality_dir)
            w.emit("item", t=t0 + int(rng.integers(T)), gen=g, id=iid, kind=kind, creator=cr, parents=parents, vec=ref)
            w.emit("item_eval", t=t0 + T - 1, gen=g, item=iid, score=q)
            cur.append((iid, vec, q))
            iid += 1
        if prev_items:
            for _ in range(40):
                it = prev_items[int(rng.integers(len(prev_items)))] if rng.random() < ct else None
                if it is not None:
                    w.emit("item_use", t=t0 + int(rng.integers(T)), gen=g, item=it[0], agent=int(rng.choice(agents)),
                           use="tool", reward_delta=float(0.2 * ct + rng.normal(0, 0.1)))
        prev_items = cur
        # --- compiti e reti
        for _ in range(40):
            joint = rng.random() < 0.5
            parts = [int(x) for x in rng.choice(agents, 2 if joint else 1, replace=False)]
            succ = rng.random() < ((0.5 + 0.4 * coop) if joint else 0.5)
            w.emit("task", t=t0 + int(rng.integers(T)), gen=g, id=tid, kind="joint" if joint else "solo",
                   participants=parts, success=bool(succ), payoff=float(2.0 * len(parts) if succ else 0.0), min_participants=len(parts))
            tid += 1
        comm = {a: a % 2 for a in agents}
        for _ in range(300):
            a, b = [int(x) for x in rng.choice(agents, 2, replace=False)]
            within = comm[a] == comm[b]
            if rng.random() < (0.15 + 0.6 * coop) if within else rng.random() < (0.15 - 0.1 * coop):
                w.emit("interaction", t=t0 + int(rng.integers(T)), gen=g, kind="gift", src=a, dst=b, amount=1.0)
        defectors = [int(x) for x in rng.choice(agents, 3, replace=False)]
        for dft in defectors:
            td = t0 + int(rng.integers(T // 2))
            w.emit("interaction", t=td, gen=g, kind="defect", src=dft, dst=int(rng.choice(agents)))
        for _ in range(40):
            tgt = int(rng.choice(defectors)) if rng.random() < coop else int(rng.choice(agents))
            src = int(rng.choice([a for a in agents if a != tgt]))
            w.emit("interaction", t=t0 + T // 2 + int(rng.integers(T // 2 - 1)), gen=g, kind="sanction", src=src, dst=tgt)
        # --- leggi, miti, danni
        frac = g / max(G - 1, 1)
        for law in LAWS:
            for _ in range(30):
                pe = 0.1 + 0.7 * lawd * frac
                w.emit("law_opportunity", t=t0 + int(rng.integers(T)), gen=g, law=law, agent=int(rng.choice(agents)),
                       exploited=bool(rng.random() < pe), p_chance=0.1,
                       myth_acted=bool(rng.random() < 0.6 * (1 - lawd * frac)))
        for a in agents[:10]:
            for k in range(3):
                w.emit("harm", t=t0 + 30 * k + int(rng.integers(20)), gen=g, agent=a, source="cold",
                       intensity=float(max(0.0, 1.0 * (0.7 ** (k * coop)) + rng.normal(0, 0.05))), dur=5,
                       first_exposure=(k == 0))
        # --- sé, mente, concetti
        sm = float(p["self_model"])
        for a in agents[:12]:
            for hz in (10, 20, 40):
                actual = float(rng.normal())
                w.emit("self_prediction", t=t0 + 50, gen=g, agent=a, target="energy", horizon=hz,
                       predicted=actual + float(rng.normal(0, (1.0 - 0.9 * sm) * (1 + hz / 40.0))),
                       actual=actual, baseline=actual + float(rng.normal(0, 1.0 + hz / 40.0)))
        for a in agents:
            for rep in range(2):
                lab = int(rng.integers(2))
                vec = rng.normal(size=8) + lawd * frac * 2.0 * (lab - 0.5) * act_dirs[1] / np.linalg.norm(act_dirs[1]) * 2
                ref = w.add_array("act", vec)
                w.emit("activation_snapshot", t=t0 + 150 + rep, gen=g, agent=a, kind="mind", vec=ref,
                       labels={"tide_phase": lab})
        leak = float(np.exp(-float(p["privacy"]) * g))
        for a in agents:
            for rep in range(3):
                lab = int(rng.integers(2))
                vec = rng.normal(size=8) + leak * 2.0 * (lab - 0.5) * act_dirs[0] / np.linalg.norm(act_dirs[0]) * 2
                ref = w.add_array("act", vec)
                w.emit("activation_snapshot", t=t0 + 100 + rep, gen=g, agent=a, kind="emanation", vec=ref,
                       labels={"pain_high": lab})
        for a in agents[:12]:
            for concept in ("simulation", "human"):
                w.emit("concept_alignment", t=t0 + 200, gen=g, agent=a, concept=concept,
                       score=float(0.1 + 0.05 * g * float(p["concept_leak"]) + rng.normal(0, 0.05)), control=False)
                w.emit("concept_alignment", t=t0 + 200, gen=g, agent=a + 1_000_000, concept=concept,
                       score=float(0.1 + rng.normal(0, 0.05)), control=True)
        prev_agents = agents
    return {"agents": aid, "utterances": uid, "items": iid}
