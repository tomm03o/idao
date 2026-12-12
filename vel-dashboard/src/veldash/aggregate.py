"""Aggregazione in streaming degli eventi di un run (schema eventi v1.0 di emergence_lab).

Nessun evento viene conservato: ogni evento aggiorna contatori e serie temporali a bin. Le serie
hanno una larghezza di bin condivisa che raddoppia quando il numero di bin supera `max_bins` (la
fusione di due bin adiacenti e' esatta perche' si conservano somma, conteggio e massimo).
Cosi' la memoria e' limitata anche per run da centinaia di milioni di eventi, e lo stesso codice
serve per un run in corso (si chiama `feed` a ogni giro) e per uno finito.
"""
from __future__ import annotations

import math
import random
from collections import Counter, OrderedDict, defaultdict
from typing import Any, Iterable, Mapping

HOSTILE = {"theft", "attack", "exclude", "sanction"}
MAX_AGENTS = 200_000
MAX_LINEAGES_OUT = 16


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    return None


def _vec(v: Any) -> list[float] | None:
    if isinstance(v, (list, tuple)) and v:
        out = [_num(x) for x in v]
        return None if any(x is None for x in out) else out  # type: ignore[return-value]
    f = _num(v)
    return None if f is None else [f]


class Binner:
    """Serie temporali a bin con somma/conteggio/massimo; larghezza condivisa che raddoppia."""

    def __init__(self, width: int = 1, max_bins: int = 600) -> None:
        self.w = max(1, int(width))
        self.max_bins = int(max_bins)
        self.s: dict[str, dict[int, list[float]]] = defaultdict(dict)
        self.t_min: int | None = None
        self.t_max: int | None = None

    def add(self, name: str, t: int, v: float) -> None:
        if self.t_min is None or t < self.t_min:
            self.t_min = t
        if self.t_max is None or t > self.t_max:
            self.t_max = t
        while (self.t_max - self.t_min) // self.w + 1 > self.max_bins:  # type: ignore[operator]
            self._coarsen()
        b = t // self.w
        d = self.s[name]
        c = d.get(b)
        if c is None:
            d[b] = [v, 1.0, v]
        else:
            c[0] += v
            c[1] += 1.0
            if v > c[2]:
                c[2] = v

    def _coarsen(self) -> None:
        self.w *= 2
        for name, d in self.s.items():
            nd: dict[int, list[float]] = {}
            for b, c in d.items():
                k = b // 2
                o = nd.get(k)
                if o is None:
                    nd[k] = list(c)
                else:
                    o[0] += c[0]
                    o[1] += c[1]
                    o[2] = max(o[2], c[2])
            self.s[name] = nd

    def snapshot(self) -> dict[str, Any]:
        if self.t_min is None:
            return {"w": self.w, "t0": 0, "len": 0, "series": {}}
        b0 = self.t_min // self.w
        n = self.t_max // self.w - b0 + 1  # type: ignore[operator]
        out: dict[str, Any] = {}
        for name, d in self.s.items():
            sm = [0.0] * n
            cn = [0] * n
            mx = [None] * n
            for b, c in d.items():
                i = b - b0
                if 0 <= i < n:
                    sm[i] = round(c[0], 6)
                    cn[i] = int(c[1])
                    mx[i] = round(c[2], 6)
            out[name] = {"sum": sm, "n": cn, "max": mx}
        return {"w": self.w, "t0": b0 * self.w, "len": n, "series": out}


class RunAggregator:
    def __init__(self, world_size: int | None = None, ticks_per_day: int | None = None, grid: int = 64) -> None:
        self.world_size = world_size
        self.ticks_per_day = ticks_per_day
        self.grid = grid
        self.cell = max(1, int(math.ceil((world_size or 256) / grid)))
        self.bin = Binner()
        self.counts: Counter[str] = Counter()
        self.n_events = 0
        self.bad_events = 0
        self.gen_max = 0
        self.t_max = 0
        # popolazione
        self.agents: dict[int, dict[str, Any]] = {}
        self.births = 0
        self.founders = 0
        self.peak_alive = 0
        self.last_alive: int | None = None
        self.last_census_t: int | None = None
        self.lin_births: Counter[Any] = Counter()
        self.lin_deaths: Counter[Any] = Counter()
        self.lin_seen: "OrderedDict[Any, None]" = OrderedDict()
        self.deaths: Counter[str] = Counter()
        self.death_age: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.age_res: list[float] = []
        self.age_seen = 0
        self.rng = random.Random(0)
        # comportamento e mondo
        self.actions: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        self.inter: Counter[str] = Counter()
        self.harm: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.tasks: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.utt = {"n": 0, "cost": 0.0, "listeners": 0.0}
        self.utt_mode: Counter[str] = Counter()
        self.listen: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])  # n, somma TV, n reward, somma reward
        self._pending: "OrderedDict[tuple, dict[str, list[float]]]" = OrderedDict()
        self.items = {"n": 0, "uses": Counter(), "kinds": Counter(), "eval_n": 0, "eval_sum": 0.0, "roots": 0}
        self.laws: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])  # opp, sfruttate, somma p_chance, mito
        self.selfpred: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # n, err, err baseline
        self.concept: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"real": [0.0, 0.0], "control": [0.0, 0.0]})
        self.act_snapshots: Counter[str] = Counter()
        self.stop: dict[str, Any] | None = None
        # mappa
        self.occ: Counter[tuple[int, int]] = Counter()
        self.death_cells: Counter[tuple[int, int, str]] = Counter()
        self.death_marks: list[tuple[int, int, str, int]] = []
        self._handlers = {
            "census": self._census, "birth": self._birth, "death": self._death, "state": self._state,
            "action": self._action, "utterance": self._utterance, "listen_trial": self._listen,
            "interaction": self._interaction, "task": self._task, "item": self._item, "item_use": self._item_use,
            "item_eval": self._item_eval, "law_opportunity": self._law, "harm": self._harm,
            "self_prediction": self._selfpred, "activation_snapshot": self._act, "concept_alignment": self._concept,
            "run_stop": self._run_stop,
        }

    # ------------------------------------------------------------------ ingresso
    def feed(self, events: Iterable[Mapping[str, Any]]) -> int:
        n = 0
        for ev in events:
            n += 1
            self.n_events += 1
            typ = ev.get("type")
            self.counts[typ] += 1  # type: ignore[index]
            t = ev.get("t")
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
                self.bad_events += 1
                continue
            t = int(t)
            if t > self.t_max:
                self.t_max = t
            g = ev.get("gen")
            if isinstance(g, int) and g > self.gen_max:
                self.gen_max = g
            h = self._handlers.get(typ)  # type: ignore[arg-type]
            if h is None:
                continue
            try:
                h(t, ev)
            except Exception:  # noqa: BLE001  (un evento malformato non deve fermare la dashboard)
                self.bad_events += 1
        return n

    # ------------------------------------------------------------------ gestori
    def _cell(self, pos: Any) -> tuple[int, int] | None:
        v = _vec(pos)
        if v is None or len(v) < 2:
            return None
        return int(v[0]) // self.cell, int(v[1]) // self.cell

    def _agent(self, aid: int) -> dict[str, Any]:
        a = self.agents.get(aid)
        if a is None:
            if len(self.agents) >= MAX_AGENTS:
                self.agents.pop(next(iter(self.agents)))
            a = self.agents[aid] = {"lin": None, "pos": None, "st": None}
        return a

    def _lin_seen(self, lin: Any) -> None:
        if lin is not None and lin not in self.lin_seen:
            self.lin_seen[lin] = None

    def _census(self, t: int, e: Mapping[str, Any]) -> None:
        n = _num(e.get("n_alive"))
        if n is None:
            return
        self.last_alive, self.last_census_t = int(n), t
        self.peak_alive = max(self.peak_alive, int(n))
        self.bin.add("pop.alive", t, n)
        for k in ("n_births", "n_deaths"):
            v = _num(e.get(k))
            if v is not None:
                self.bin.add(f"census.{k}", t, v)
        per: Counter[Any] = Counter(a["lin"] for a in self.agents.values() if a["lin"] is not None)
        for lin, c in per.items():
            self.bin.add(f"lin.{lin}", t, c)

    def _birth(self, t: int, e: Mapping[str, Any]) -> None:
        aid = e.get("agent")
        if not isinstance(aid, int):
            return
        a = self._agent(aid)
        lin = e.get("lineage", e.get("group"))
        a["lin"] = lin
        c = self._cell(e.get("pos"))
        if c:
            a["pos"] = _vec(e.get("pos"))[:2]  # type: ignore[index]
        self.births += 1
        parents = e.get("parents")
        if isinstance(parents, list) and not parents:
            self.founders += 1
        if lin is not None:
            self.lin_births[lin] += 1
            self._lin_seen(lin)
        self.bin.add("pop.births", t, 1)
        self.peak_alive = max(self.peak_alive, len(self.agents))

    def _death(self, t: int, e: Mapping[str, Any]) -> None:
        cause = str(e.get("cause", "other"))
        self.deaths[cause] += 1
        self.bin.add("pop.deaths", t, 1)
        self.bin.add(f"death.{cause}", t, 1)
        age = _num(e.get("age_ticks"))
        if age is not None:
            d = self.death_age[cause]
            d[0] += age
            d[1] += 1
            self.age_seen += 1
            if len(self.age_res) < 4000:
                self.age_res.append(age)
            else:
                j = self.rng.randrange(self.age_seen)
                if j < 4000:
                    self.age_res[j] = age
        aid = e.get("agent")
        a = self.agents.pop(aid, None) if isinstance(aid, int) else None
        if a is not None:
            if a["lin"] is not None:
                self.lin_deaths[a["lin"]] += 1
            if a["pos"] is not None:
                p = a["pos"]
                cell = (int(p[0]) // self.cell, int(p[1]) // self.cell, cause)
                self.death_cells[cell] += 1
                self.death_marks.append((int(p[0]), int(p[1]), cause, t))
                if len(self.death_marks) > 600:
                    del self.death_marks[:100]

    def _state(self, t: int, e: Mapping[str, Any]) -> None:
        aid = e.get("agent")
        vals = {k: _num(e.get(k)) for k in ("energy", "integrity", "pain", "pleasure", "reward")}
        for k, v in vals.items():
            if v is not None:
                self.bin.add(f"state.{k}", t, v)
        for k in ("salt", "temp"):
            v = _num(e.get(k))
            if v is not None:
                self.bin.add(f"state.{k}", t, v)
        if isinstance(aid, int):
            a = self._agent(aid)
            a["st"] = vals
            pv = _vec(e.get("pos"))
            if pv and len(pv) >= 2:
                a["pos"] = pv[:2]
                self.occ[(int(pv[0]) // self.cell, int(pv[1]) // self.cell)] += 1

    def _action(self, t: int, e: Mapping[str, Any]) -> None:
        task = str(e.get("task", "?"))
        dur = _num(e.get("dur")) or 0.0
        a = self.actions[task]
        a[0] += 1
        a[1] += dur
        self.bin.add(f"action.{task}", t, dur)

    def _utterance(self, t: int, e: Mapping[str, Any]) -> None:
        self.utt["n"] += 1
        c = _num(e.get("cost"))
        if c is not None:
            self.utt["cost"] += c
            self.bin.add("utt.cost", t, c)
        ls = e.get("listeners")
        if isinstance(ls, list):
            self.utt["listeners"] += len(ls)
        self.utt_mode[str(e.get("mode") or "field")] += 1
        self.bin.add("utt.n", t, 1)

    def _listen(self, t: int, e: Mapping[str, Any]) -> None:
        cond = str(e.get("condition"))
        p = _vec(e.get("p_action"))
        r = _num(e.get("reward"))
        s = self.listen[cond]
        if r is not None:
            s[2] += 1
            s[3] += r
        if p is None:
            return
        key = (e.get("context"), e.get("listener"), e.get("utterance"))
        slot = self._pending.get(key)
        if slot is None:
            slot = self._pending[key] = {}
            if len(self._pending) > 20_000:
                self._pending.popitem(last=False)
        slot[cond] = p
        fact = slot.get("factual")
        if fact is None:
            return
        for c2, q in list(slot.items()):
            if c2 == "factual" or len(q) != len(fact):
                continue
            tv = 0.5 * sum(abs(a - b) for a, b in zip(fact, q))
            st = self.listen[c2]
            st[0] += 1
            st[1] += tv
            self.bin.add(f"listen.tv.{c2}", t, tv)
            del slot[c2]

    def _interaction(self, t: int, e: Mapping[str, Any]) -> None:
        k = str(e.get("kind", "?"))
        self.inter[k] += 1
        self.bin.add(f"inter.{k}", t, 1)
        if k in HOSTILE:
            self.bin.add("inter.hostile", t, 1)

    def _task(self, t: int, e: Mapping[str, Any]) -> None:
        kind = str(e.get("kind", "?"))
        s = self.tasks[kind]
        s[0] += 1
        ok = 1.0 if e.get("success") else 0.0
        s[1] += ok
        pay = _num(e.get("payoff"))
        if pay is not None:
            s[2] += pay
        self.bin.add(f"task.success.{kind}", t, ok)

    def _item(self, t: int, e: Mapping[str, Any]) -> None:
        self.items["n"] += 1
        self.items["kinds"][str(e.get("kind", "?"))] += 1
        if not e.get("parents"):
            self.items["roots"] += 1
        self.bin.add("item.created", t, 1)

    def _item_use(self, t: int, e: Mapping[str, Any]) -> None:
        self.items["uses"][str(e.get("use", "?"))] += 1
        self.bin.add("item.used", t, 1)
        d = _num(e.get("reward_delta"))
        if d is not None:
            self.bin.add("item.reward_delta", t, d)

    def _item_eval(self, t: int, e: Mapping[str, Any]) -> None:
        s = _num(e.get("score"))
        if s is not None:
            self.items["eval_n"] += 1
            self.items["eval_sum"] += s
            self.bin.add("item.eval", t, s)

    def _law(self, t: int, e: Mapping[str, Any]) -> None:
        s = self.laws[str(e.get("law", "?"))]
        s[0] += 1
        ex = 1.0 if e.get("exploited") else 0.0
        s[1] += ex
        pc = _num(e.get("p_chance")) or 0.0
        s[2] += pc
        if e.get("myth_acted"):
            s[3] += 1
        self.bin.add("law.exploited", t, ex)
        self.bin.add("law.chance", t, pc)

    def _harm(self, t: int, e: Mapping[str, Any]) -> None:
        src = str(e.get("source", "?"))
        inten = _num(e.get("intensity")) or 0.0
        dur = _num(e.get("dur")) or 0.0
        s = self.harm[src]
        s[0] += 1
        s[1] += inten * dur
        if e.get("first_exposure"):
            s[2] += 1
        self.bin.add(f"harm.{src}", t, inten * dur)

    def _selfpred(self, t: int, e: Mapping[str, Any]) -> None:
        p, a, b = _vec(e.get("predicted")), _vec(e.get("actual")), _vec(e.get("baseline"))
        if p is None or a is None or len(p) != len(a):
            return
        err = sum(abs(x - y) for x, y in zip(p, a)) / len(a)
        s = self.selfpred[str(e.get("target", "?"))]
        s[0] += 1
        s[1] += err
        self.bin.add("selfpred.err", t, err)
        if b is not None and len(b) == len(a):
            be = sum(abs(x - y) for x, y in zip(b, a)) / len(a)
            s[2] += be
            self.bin.add("selfpred.base_err", t, be)

    def _act(self, t: int, e: Mapping[str, Any]) -> None:
        self.act_snapshots[str(e.get("kind", "?"))] += 1

    def _concept(self, t: int, e: Mapping[str, Any]) -> None:
        sc = _num(e.get("score"))
        if sc is None:
            return
        key = "control" if e.get("control") else "real"
        s = self.concept[str(e.get("concept", "?"))][key]
        s[0] += 1
        s[1] += sc
        self.bin.add(f"concept.{key}", t, sc)

    def _run_stop(self, t: int, e: Mapping[str, Any]) -> None:
        self.stop = {"t": t, "reason": e.get("reason"), "detail": e.get("detail")}

    # ------------------------------------------------------------------ uscita
    def _now(self) -> dict[str, Any]:
        keys = ("energy", "integrity", "pain", "pleasure")
        acc: dict[str, list[float]] = {k: [] for k in keys}
        for a in self.agents.values():
            st = a["st"]
            if st:
                for k in keys:
                    if st.get(k) is not None:
                        acc[k].append(st[k])  # type: ignore[arg-type]
        out: dict[str, Any] = {"n_alive_tracked": len(self.agents)}
        for k, v in acc.items():
            if not v:
                continue
            lo, hi = min(v), max(v)
            nb = 16
            span = (hi - lo) or 1.0
            h = [0] * nb
            for x in v:
                h[min(nb - 1, int((x - lo) / span * nb))] += 1
            out[k] = {"n": len(v), "mean": sum(v) / len(v), "min": lo, "max": hi, "hist": h}
        return out

    def _lineages(self) -> list[dict[str, Any]]:
        per: Counter[Any] = Counter(a["lin"] for a in self.agents.values() if a["lin"] is not None)
        ids = sorted(self.lin_seen, key=lambda x: (-per.get(x, 0), -self.lin_births[x], str(x)))
        return [{"id": i, "alive": per.get(i, 0), "births": self.lin_births[i], "deaths": self.lin_deaths[i]}
                for i in ids[:MAX_LINEAGES_OUT]]

    def _map(self) -> dict[str, Any]:
        alive = []
        for aid, a in list(self.agents.items())[-400:]:
            if a["pos"] is not None:
                st = a["st"] or {}
                alive.append([int(a["pos"][0]), int(a["pos"][1]), a["lin"], st.get("energy"), st.get("pain")])
        occ = [[x, y, n] for (x, y), n in self.occ.items()]
        dc: dict[tuple[int, int], Counter[str]] = defaultdict(Counter)
        for (x, y, cause), n in self.death_cells.items():
            dc[(x, y)][cause] += n
        deaths = [[x, y, dict(c)] for (x, y), c in dc.items()]
        return {"size": self.world_size, "cell": self.cell, "grid": self.grid, "alive": alive, "occ": occ,
                "deaths": deaths, "death_marks": [list(m) for m in self.death_marks[-200:]]}

    @staticmethod
    def _ratio(a: float, b: float) -> float | None:
        return a / b if b else None

    def snapshot(self, with_map: bool = True) -> dict[str, Any]:
        ages = sorted(self.age_res)
        q = [ages[int(p * (len(ages) - 1))] for p in (0.1, 0.25, 0.5, 0.75, 0.9)] if ages else []
        out: dict[str, Any] = {
            "n_events": self.n_events, "bad_events": self.bad_events, "counts": dict(self.counts),
            "t_max": self.t_max, "gen_max": self.gen_max, "ticks_per_day": self.ticks_per_day,
            "population": {"alive": self.last_alive if self.last_alive is not None else len(self.agents),
                           "tracked": len(self.agents), "peak": self.peak_alive, "births": self.births,
                           "founders": self.founders, "deaths": sum(self.deaths.values()),
                           "last_census_t": self.last_census_t},
            "deaths": dict(self.deaths),
            "death_age": {c: self._ratio(s[0], s[1]) for c, s in self.death_age.items()},
            "age_quantiles": q,
            "lineages": self._lineages(),
            "now": self._now(),
            "actions": {k: {"n": int(v[0]), "dur": v[1]} for k, v in self.actions.items()},
            "interactions": dict(self.inter),
            "harm": {k: {"n": int(v[0]), "dose": v[1], "first": int(v[2])} for k, v in self.harm.items()},
            "tasks": {k: {"n": int(v[0]), "success": self._ratio(v[1], v[0]), "payoff": self._ratio(v[2], v[0])}
                      for k, v in self.tasks.items()},
            "utterances": {**self.utt, "modes": dict(self.utt_mode),
                           "mean_cost": self._ratio(self.utt["cost"], self.utt["n"])},
            "listen": {k: {"n": int(v[0]), "tv": self._ratio(v[1], v[0]), "reward": self._ratio(v[3], v[2])}
                       for k, v in self.listen.items()},
            "items": {"n": self.items["n"], "kinds": dict(self.items["kinds"]), "uses": dict(self.items["uses"]),
                      "roots": self.items["roots"], "eval_mean": self._ratio(self.items["eval_sum"], self.items["eval_n"])},
            "laws": {k: {"opportunities": int(v[0]), "exploited_rate": self._ratio(v[1], v[0]),
                         "chance_rate": self._ratio(v[2], v[0]), "myth_acted": int(v[3])} for k, v in self.laws.items()},
            "self_prediction": {k: {"n": int(v[0]), "err": self._ratio(v[1], v[0]),
                                    "base_err": self._ratio(v[2], v[0]) if v[2] else None}
                                for k, v in self.selfpred.items()},
            "concepts": {c: {k: {"n": int(v[0]), "mean": self._ratio(v[1], v[0])} for k, v in d.items()}
                         for c, d in self.concept.items()},
            "activation_snapshots": dict(self.act_snapshots),
            "stop": self.stop,
            "bins": self.bin.snapshot(),
        }
        if with_map:
            out["map"] = self._map()
        return out
