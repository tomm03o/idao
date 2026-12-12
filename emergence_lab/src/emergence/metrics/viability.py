"""Viabilita' della popolazione: il GATE primario di ogni esperimento (nota 01, pratica 8).

Se la popolazione si estingue o collassa, tutte le altre metriche (lingua, cultura, societa')
sono prive di significato: il runner deve guardare queste per prime. Tutte le grandezze di
questo modulo sono DESCRITTIVE (conteggi, tempi, quote): nessuna ha un null perche' non
affermano un'emergenza ma dicono se il mondo e' abitabile. La viabilita' va riportata per
SEED e aggregata tra seed (un seed estinto non e' "rumore": e' un esito).

Famiglia `viab` (prefisso `viab.`). Dati usati, nell'ordine di preferenza (param `source`):
  * `census`  : serie (t, n_alive) dagli eventi `census`;
  * `events`  : serie ricostruita da `birth` (+1) e `death` (-1), sommando per tick (le
                nascite dello stesso tick precedono le morti: nessuna falsa estinzione).
Se non c'e' ne' census ne' birth, le metriche di popolazione sono `degenerate`; quelle che
dipendono da altri eventi (run_stop, last_tick, generations_reached) restano calcolate.

Metriche (value):
  viab.extinct              1.0 se n_alive raggiunge 0 (in qualunque serie disponibile:
                            census o ricostruzione da eventi), altrimenti 0.0. meta.tick =
                            primo tick con n_alive == 0. Con census la risoluzione e' la
                            cadenza del census: una estinzione tra due census puo' sfuggire
                            (la serie da eventi, se esiste, la rileva).
  viab.n_alive_min          minimo di n_alive.
  viab.n_alive_mean         media di n_alive PESATA NEL TEMPO (funzione a gradini: il valore
                            vale fino all'osservazione successiva). series: media per generazione.
  viab.n_alive_final        ultimo n_alive osservato.
  viab.last_tick            ultimo tick di qualunque evento (o manifest.last_t se maggiore).
  viab.generations_reached  (massimo `gen` osservato) + 1.
  viab.mean_lifespan        media di death.age_ticks (series: per generazione di morte).
                            ATTENZIONE: e' distorta verso il basso dal TRONCAMENTO a fine run
                            (i vivi non entrano). meta: n_deaths, n_censored (vivi a fine run,
                            noti solo se ci sono i `birth`), rmst (restricted mean survival
                            time dalla curva KM).
  viab.lifespan_median_km   mediana di Kaplan-Meier dove i vivi a fine run sono CENSURATI
                            (eta' = last_tick - tick di nascita). degenerate se la curva non
                            scende mai sotto 0.5 (mediana oltre l'orizzonte osservato).
  viab.cause_share.<causa>  quota delle morti per ciascuna causa di schema.DEATH_CAUSES
                            (anche zeri, per avere nomi stabili tra seed); series per gen.
  viab.births_per_death     nascite / morti (escluse le fondazioni, parents == [], se
                            `exclude_founders`); > 1 = popolazione che cresce, < 1 che cala.
                            series per generazione (generazioni senza morti omesse). Senza
                            birth/death usa le somme dei campi n_births/n_deaths del census.
  viab.stability            coefficiente di variazione (sd/media) di n_alive sull'ULTIMA META'
                            del run, campionando la serie a gradini su `n_grid` punti. Nessun
                            null: si riporta il valore. Soglia di lettura (param `cv_stable`,
                            default 0.25; in meta.stable): per N = 16-32 il solo rumore
                            demografico (Poisson) da' CV ~ 1/sqrt(N) = 0.18-0.25, quindi
                            CV <= 0.25 = popolazione piatta entro il rumore; 0.25-0.5 = oscilla;
                            > 0.5 = boom-bust o collasso in corso. Un CV basso a n molto
                            piccolo (< 5) NON e' stabilita': leggerlo insieme a n_alive_min
                            e n_alive_final. degenerate se la popolazione e' estinta a fine run.
  viab.run_stopped          1.0 se esiste un evento run_stop, altrimenti 0.0; meta: reason,
                            detail, tick del primo run_stop, manifest_status.

Parametri: source ("auto"|"census"|"events"), n_grid (200), cv_stable (0.25),
exclude_founders (True).

Cosa NON dimostrano: una popolazione viabile non e' una popolazione che si evolve o apprende;
n_alive costante puo' essere il simulatore che rimpiazza i morti con nascite forzate (guardare
births_per_death e cause_share). La mediana KM presuppone censura non informativa (i vivi a
fine run non sono i piu' sani per costruzione: e' ragionevole ma non verificabile).
"""
from __future__ import annotations

import numpy as np

from ..runlog import RunReader
from ..schema import DEATH_CAUSES
from .base import MetricValue, degenerate, metric


# ---------------------------------------------------------------- serie di popolazione
def _census_series(run: RunReader) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    ev = run.events("census")
    if not ev:
        return None
    t = np.array([e["t"] for e in ev], dtype=float)
    n = np.array([e["n_alive"] for e in ev], dtype=float)
    g = np.array([e["gen"] for e in ev], dtype=int)
    o = np.argsort(t, kind="stable")
    return t[o], n[o], g[o]


def _events_series(run: RunReader) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    births, deaths = run.events("birth"), run.events("death")
    if not births:
        return None
    tt = np.array([e["t"] for e in births] + [e["t"] for e in deaths], dtype=float)
    dd = np.array([1.0] * len(births) + [-1.0] * len(deaths))
    gg = np.array([e["gen"] for e in births] + [e["gen"] for e in deaths], dtype=int)
    order = np.argsort(tt, kind="stable")
    tt, dd, gg = tt[order], dd[order], gg[order]
    uniq, start = np.unique(tt, return_index=True)
    net = np.add.reduceat(dd, start)
    gen_last = gg[np.append(start[1:], len(tt)) - 1]
    return uniq, np.cumsum(net), gen_last


def _pick_series(run: RunReader, source: str):
    cs = _census_series(run) if source in ("auto", "census") else None
    es = _events_series(run) if source in ("auto", "events") else None
    if source == "census":
        return cs, "census", cs, es
    if source == "events":
        return es, "events", cs, es
    if cs is not None:
        return cs, "census", cs, es
    return es, "events", cs, es


def _step_weights(t: np.ndarray) -> np.ndarray:
    """Durata per cui ogni osservazione 'vale' (fino alla successiva); l'ultima pesa 0."""
    if t.size == 1:
        return np.ones(1)
    w = np.diff(t, append=t[-1])
    if w.sum() <= 0:
        return np.ones_like(t)
    return w


def _step_sample(t: np.ndarray, n: np.ndarray, grid: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(t, grid, side="right") - 1
    return n[np.clip(idx, 0, len(n) - 1)]


# ---------------------------------------------------------------- Kaplan-Meier
def _kaplan_meier(dur: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ritorna (tempi distinti con eventi, S dopo ciascuno)."""
    order = np.argsort(dur, kind="stable")
    dur, event = dur[order], event[order]
    times = np.unique(dur[event == 1])
    s = 1.0
    out_s = np.empty(times.size)
    for i, tm in enumerate(times):
        at_risk = int(np.sum(dur >= tm))
        d = int(np.sum((dur == tm) & (event == 1)))
        s *= 1.0 - d / at_risk
        out_s[i] = s
    return times, out_s


def _rmst(times: np.ndarray, surv: np.ndarray, horizon: float) -> float:
    """Area sotto la curva KM da 0 a `horizon` (curva a gradini, S(0)=1)."""
    if times.size == 0:
        return float(horizon)
    tm = np.concatenate([[0.0], np.minimum(times, horizon)])
    sv = np.concatenate([[1.0], surv])
    return float(np.sum(sv[:-1] * np.diff(tm)) + sv[-1] * max(0.0, horizon - tm[-1]))


def _last_tick(run: RunReader) -> int | None:
    last = []
    for ty in run.types_present():
        ev = run.events(ty)
        if ev:
            last.append(int(ev[-1]["t"]))
    m = run.manifest.get("last_t")
    if isinstance(m, (int, float)) and m >= 0:
        last.append(int(m))
    return max(last) if last else None


@metric("viab", requires=())
def viab(
    run: RunReader,
    rng: np.random.Generator,
    source: str = "auto",
    n_grid: int = 200,
    cv_stable: float = 0.25,
    exclude_founders: bool = True,
) -> list[MetricValue]:
    """Metriche di viabilita' (vedi docstring del modulo). Nessun null: sono descrittive."""
    if source not in ("auto", "census", "events"):
        raise ValueError("source deve essere auto|census|events")
    out: list[MetricValue] = []
    deaths = run.events("death")
    births = run.events("birth")
    last_tick = _last_tick(run)

    series, src_name, cs, es = _pick_series(run, source)
    pop_note = ""
    if series is not None and src_name == "events" and np.min(series[1]) < 0:
        series = None
        pop_note = "n_alive ricostruito negativo: birth incompleti (fondatori mancanti?)"
    if series is None:
        why = pop_note or "ne' census ne' birth: serie di popolazione non ricostruibile"
        for nm in ("extinct", "n_alive_min", "n_alive_mean", "n_alive_final", "stability"):
            out.append(degenerate(f"viab.{nm}", why))
        t_arr = n_arr = g_arr = None
    else:
        t_arr, n_arr, g_arr = series
        # estinzione: ogni serie disponibile
        ext_tick = None
        for s in (cs, es):
            if s is None or (s is es and np.min(s[1]) < 0):
                continue
            z = np.where(s[1] <= 0)[0]
            if z.size:
                tk = float(s[0][z[0]])
                ext_tick = tk if ext_tick is None else min(ext_tick, tk)
        out.append(MetricValue(
            "viab.extinct", 1.0 if ext_tick is not None else 0.0, n=int(t_arr.size),
            meta={"tick": ext_tick, "source": src_name,
                  "census_resolution_warning": src_name == "census" and es is None}))
        out.append(MetricValue("viab.n_alive_min", float(n_arr.min()), n=int(n_arr.size),
                               meta={"source": src_name}))
        w = _step_weights(t_arr)
        mean_tw = float(np.sum(n_arr * w) / w.sum())
        ser = {}
        for g in np.unique(g_arr):
            m = g_arr == g
            ser[int(g)] = float(np.sum(n_arr[m] * w[m]) / w[m].sum()) if w[m].sum() > 0 \
                else float(n_arr[m].mean())
        out.append(MetricValue("viab.n_alive_mean", mean_tw, n=int(n_arr.size), series=ser,
                               meta={"source": src_name, "weighting": "time"}))
        out.append(MetricValue("viab.n_alive_final", float(n_arr[-1]), n=int(n_arr.size),
                               meta={"source": src_name}))

    # ultimo tick, generazioni
    if last_tick is None:
        out.append(degenerate("viab.last_tick", "nessun evento"))
    else:
        out.append(MetricValue("viab.last_tick", float(last_tick), n=1))
    gens = run.generations()
    if not gens:
        out.append(degenerate("viab.generations_reached", "nessun evento"))
    else:
        out.append(MetricValue("viab.generations_reached", float(max(gens) + 1), n=len(gens),
                               meta={"gens_with_events": len(gens)}))

    # durata di vita
    if not deaths:
        out.append(degenerate("viab.mean_lifespan", "nessuna morte registrata"))
        out.append(degenerate("viab.lifespan_median_km", "nessuna morte registrata"))
    else:
        ages = np.array([e["age_ticks"] for e in deaths], dtype=float)
        by_gen: dict[int, list[float]] = {}
        for e in deaths:
            by_gen.setdefault(e["gen"], []).append(float(e["age_ticks"]))
        ser = {g: float(np.mean(v)) for g, v in sorted(by_gen.items())}
        dead_ids = {e["agent"] for e in deaths}
        cens = np.array([], dtype=float)
        if births and last_tick is not None:
            cens = np.array([max(0.0, last_tick - b["t"]) for b in births
                             if b["agent"] not in dead_ids], dtype=float)
        dur = np.concatenate([ages, cens])
        evt = np.concatenate([np.ones(ages.size, int), np.zeros(cens.size, int)])
        tm, sv = _kaplan_meier(dur, evt)
        horizon = float(dur.max())
        rm = _rmst(tm, sv, horizon)
        out.append(MetricValue(
            "viab.mean_lifespan", float(ages.mean()), n=int(ages.size), series=ser,
            meta={"n_deaths": int(ages.size), "n_censored": int(cens.size),
                  "rmst": rm, "rmst_horizon": horizon,
                  "truncation_known": bool(births),
                  "sd": float(ages.std(ddof=1)) if ages.size > 1 else None},
            note="" if births else "senza birth il troncamento non e' noto: mean_lifespan e' solo delle morti"))
        below = np.where(sv <= 0.5)[0]
        if below.size == 0:
            out.append(degenerate("viab.lifespan_median_km",
                                  "la curva KM non scende sotto 0.5: mediana oltre l'orizzonte",
                                  n=int(dur.size), n_censored=int(cens.size), rmst=rm))
        else:
            out.append(MetricValue("viab.lifespan_median_km", float(tm[below[0]]), n=int(dur.size),
                                   meta={"n_deaths": int(ages.size), "n_censored": int(cens.size)}))

    # cause di morte
    if not deaths:
        out.append(degenerate("viab.cause_share", "nessuna morte registrata"))
    else:
        causes = np.array([e["cause"] for e in deaths])
        gens_d = np.array([e["gen"] for e in deaths])
        for c in DEATH_CAUSES:
            m = causes == c
            ser = {int(g): float(np.mean(causes[gens_d == g] == c)) for g in np.unique(gens_d)}
            out.append(MetricValue(f"viab.cause_share.{c}", float(m.mean()), n=int(causes.size),
                                   series=ser, meta={"count": int(m.sum())}))

    # nascite per morte
    nb: dict[int, int] = {}
    nd: dict[int, int] = {}
    if births or deaths:
        for b in births:
            if exclude_founders and not b["parents"]:
                continue
            nb[b["gen"]] = nb.get(b["gen"], 0) + 1
        for d in deaths:
            nd[d["gen"]] = nd.get(d["gen"], 0) + 1
        bsrc = "events"
    else:
        cen = run.events("census")
        bsrc = "census"
        for e in cen:
            if "n_births" in e:
                nb[e["gen"]] = nb.get(e["gen"], 0) + e["n_births"]
            if "n_deaths" in e:
                nd[e["gen"]] = nd.get(e["gen"], 0) + e["n_deaths"]
    tot_d = sum(nd.values())
    if tot_d == 0:
        out.append(degenerate("viab.births_per_death", "nessuna morte: rapporto non definito",
                              births=int(sum(nb.values()))))
    else:
        ser = {g: nb.get(g, 0) / nd[g] for g in sorted(nd) if nd[g] > 0}
        out.append(MetricValue("viab.births_per_death", sum(nb.values()) / tot_d, n=int(tot_d),
                               series=ser, meta={"births": int(sum(nb.values())),
                                                 "deaths": int(tot_d), "source": bsrc,
                                                 "exclude_founders": bool(exclude_founders)}))

    # stabilita' sull'ultima meta' del run
    if t_arr is not None:
        t0, t1 = float(t_arr[0]), float(t_arr[-1])
        if n_arr[-1] <= 0:
            out.append(degenerate("viab.stability", "popolazione estinta a fine run", n=int(t_arr.size)))
        elif t1 <= t0 or t_arr.size < 3:
            out.append(degenerate("viab.stability", "serie troppo corta per una finestra finale",
                                  n=int(t_arr.size)))
        else:
            grid = np.linspace(t0 + 0.5 * (t1 - t0), t1, int(n_grid))
            v = _step_sample(t_arr, n_arr, grid)
            mu = float(v.mean())
            if mu <= 0:
                out.append(degenerate("viab.stability", "popolazione nulla nell'ultima meta'"))
            else:
                cv = float(v.std() / mu)
                out.append(MetricValue(
                    "viab.stability", cv, n=int(n_grid),
                    meta={"stable": bool(cv <= cv_stable), "cv_threshold": float(cv_stable),
                          "poisson_cv_expected": float(1 / np.sqrt(mu)), "mean_last_half": mu,
                          "min_last_half": float(v.min()), "source": src_name}))

    # run_stop
    stops = run.events("run_stop")
    meta = {"manifest_status": run.status}
    if stops:
        meta.update(reason=stops[0]["reason"], detail=stops[0].get("detail"), tick=int(stops[0]["t"]))
    out.append(MetricValue("viab.run_stopped", 1.0 if stops else 0.0, n=len(stops), meta=meta))
    return out
