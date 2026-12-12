"""Metriche sulla mente: leggi scoperte, scoperte su se stessi, mente privata, fuga di concetti.

Cinque famiglie (nomi registrati: `disc.laws`, `disc.probe`, `self.model`,
`priv.emanation`, `leak.concepts`). Tutte producono per-seed e con un null; i trend
sono DENTRO il seed (Mann-Kendall / Theil-Sen sulla serie per generazione) e vanno poi
testati tra seed (pendenze per seed, non punti pooled).

Regola generale per tutto cio' che e' letto dalle attivazioni (`disc.probe`,
`priv.emanation`, `leak.concepts`): e' una misura NOSTRA, di sola scrittura sul log. La
sonda e' l'attaccante piu' forte (legge tutto in chiaro) e NON rientra mai nel mondo.

--------------------------------------------------------------------------------------
disc.laws  (requires law_opportunity)
--------------------------------------------------------------------------------------
Per ogni `law`: N = numero di opportunita', K = sfruttamenti osservati, mu = somma di
`p_chance` (atteso sotto politica casuale). Sotto il null "politica casuale" K e'
Poisson-binomiale (somma di Bernoulli con probabilita' p_chance diverse): test ESATTO
unilaterale P(S >= K), calcolato dalla pmf esatta via DFT del prodotto delle funzioni
generatrici (stessa pmf di una DP, ma O(N log N + g N) con g valori distinti di p; se i
p distinti sono > `max_p_groups` si raggruppano in quantili e si sostituisce la media
del gruppo: la binomiale con la stessa media e' piu' dispersa della vera, quindi p
conservativo; dichiarato in meta.binned). Il floor numerico del p e' ~1e-13.
  * `disc.law_ratio.<law>`: value = K/mu (1 = a livello del caso; None se mu = 0).
    null = pmf esatta (null_mean = 1, sd, z), p esatto; series = K/mu per generazione.
    Degenere se N < `min_opportunities`.
  * `disc.laws_discovered`: value = numero di leggi con p con correzione di Holm
    (sulle leggi testabili) < `alpha`. null = stessa quantita' con S estratto dalla
    pmf esatta di ogni legge (nessuna scoperta vera), `n_null` volte.
  * `disc.discovery_gen.<law>`: value = prima generazione g in cui il tasso CUMULATO
    (generazioni <= g) supera il caso con p_cum < alpha / (numero di generazioni)
    (Bonferroni sulle generazioni guardate); None se mai. series = eccesso cumulato
    del tasso (K-mu)/N.
  * `disc.exploit_ratio`: value = media sulle leggi di K/mu; null dalla pmf (media dei
    rapporti con S estratto); series = media per generazione.
  * `disc.myth_abandonment` (se qualche evento ha myth_acted non nullo): tasso di
    myth_acted per generazione; value = pendenza Theil-Sen (per generazione): negativa
    = miti abbandonati. p = Mann-Kendall sulla serie dei tassi; null_mean/sd/z =
    permutazione delle etichette di generazione tra gli eventi (p_perm in meta).
    Il trend e' DENTRO il seed: va poi testato tra seed.
Failure mode: un tasso di sfruttamento sopra il caso non e' comprensione della legge
(puo' essere un riflesso di politica appresa per RL senza modello); `p_chance` e' la
probabilita' di una politica casuale che il SIMULATORE dichiara: se e' sbagliata, lo e'
tutto. Le opportunita' sono trattate come indipendenti: un agente che ripete un riflesso
appreso le correla e il p e' LIBERALE (unita' di replica resta il seed). Le generazioni sono
guardate con correzione solo in discovery_gen. Le leggi senza abbastanza opportunita' non
sono testate e NON contano come scoperte (n_laws_total in meta di laws_discovered).

--------------------------------------------------------------------------------------
disc.probe  (requires activation_snapshot, kind='mind')
--------------------------------------------------------------------------------------
Per ogni chiave di `labels` (variabili vere: fase di marea, causa della malattia...)
una sonda `probes.linear_probe` sugli snapshot kind='mind' (gruppi = agente: nessuna
fuga di identita' tra train e validazione). `disc.probe.<label>`: value = SELETTIVITA'
(score - controllo di Hewitt & Liang), meta = score, baseline, control_score, alpha. Il
null e' la permutazione dei gruppi-agente (blocchi di etichette) nelle STESSE unita' di value:
null_mean = media del punteggio permutato - control_score (il controllo e' una costante della
sonda reale), null_sd e p = quelli del punteggio permutato; quindi z e p non dipendono dal
controllo, che serve a leggere l'effetto (value) e non a testarlo. series = selettivita' per generazione (sonda
addestrata e testata nella stessa generazione, split per agente; il numero di righe e'
uguagliato tra generazioni se `equalize`). Un vettore con n righe e' ridotto alla media.
NON dimostra: che la mente USI l'informazione (servirebbe l'intervento causale), ne' che
non fosse gia' nel modello base; una sonda a n piccolo e' molto rumorosa (guarda n_groups).

--------------------------------------------------------------------------------------
self.model  (requires self_prediction)
--------------------------------------------------------------------------------------
Per target: skill = 1 - sum|pred - actual|^2 / sum|baseline - actual|^2 (errore
quadratico, per vettori sommato sulle componenti; un target categorico va codificato
come probabilita'/one-hot: l'errore e' allora il Brier score). baseline = campo
`baseline` dell'evento (persistenza del simulatore); dove manca, predittore "media di
`actual` nello stesso (target, horizon) calcolata LEAVE-ONE-OUT": quanti eventi hanno
usato quale baseline e' in meta (`baseline_source`, `n_loo_baseline`). Null: permutazione
degli `actual` tra eventi dello stesso (target, horizon) (con la baseline LOO ricalcolata
sugli actual permutati): rompe il legame tra predizione e realta' lasciando le marginali.
  * `self.skill.<target>`: value = skill pooled sui suoi eventi; series = skill per
    generazione (>= `min_events_gen` eventi); meta.by_horizon.
  * `self.skill_mean`: media sui target (non pesata), null dalle stesse permutazioni.
  * `self.horizon_decay`: pendenza Theil-Sen dello skill (medio tra target) rispetto
    all'horizon, >= 3 horizon distinti; negativa = lo skill decade con l'orizzonte;
    null dalle stesse permutazioni (p bilaterale).
Failure mode: gli eventi dello stesso agente sono correlati (la permutazione tra eventi
e' liberale rispetto alla dipendenza intra-agente); skill > 0 sulla persistenza puo'
essere stima del proprio livello medio, non "conoscenza di se'"; un agente che si
descrive bene non ha per questo un concetto di se'. Non e' calcolabile se actual e'
costante e la baseline e' esatta (denominatore 0 -> degenere).

--------------------------------------------------------------------------------------
priv.emanation  (requires activation_snapshot, kind='emanation'; calma richiede action)
--------------------------------------------------------------------------------------
Accuratezza della NOSTRA sonda sull'emanazione involontaria per ogni label, PER
GENERAZIONE (sonda addestrata e testata nella generazione, split per agente).
  * `priv.probe.<label>`: value = media sulle generazioni del punteggio della sonda
    (accuratezza bilanciata / R^2); series = punteggio per generazione; null =
    media dei null di permutazione per generazione (null_sd = radice della somma delle varianze
    / G: le permutazioni delle generazioni sono indipendenti); z = (value - null_mean)/null_sd e
    p = coda normale unilaterale (approssimazione gaussiana: con poche generazioni e poche
    permutazioni per generazione e' approssimata, guardare series_p in meta).
    meta: selettivita', p e baseline per generazione.
  * `priv.probe_trend.<label>`: value = pendenza Theil-Sen del punteggio per generazione;
    p = Mann-Kendall; null_mean/sd/z = permutazione dell'ordine delle generazioni.
    NEGATIVA = la mente diventa piu' privata. Il numero di righe e' uguagliato tra
    generazioni (`equalize`): altrimenti un calo puo' essere solo meno dati.
  * `priv.defense_calm_rate` (richiede action): quota del tempo (somma di `dur`) con
    task 'calm' sul tempo totale delle azioni, per generazione; value = quota complessiva,
    series = quota per generazione. E' descrittiva (nessun null: non esiste una "calma attesa");
    meta: pendenza Theil-Sen e p Mann-Kendall (la calma costa energia: una quota che sale e'
    una difesa pagata).
  * `priv.defense_calm_trend`: value = pendenza Theil-Sen della quota per generazione, p =
    Mann-Kendall, null = permutazione dell'ordine delle generazioni. Positiva = piu' calma.
    La famiglia non richiede ne' snapshot ne' action in particolare: ogni parte e' prodotta
    solo se i suoi dati ci sono (altrimenti 'skipped').
La sonda e' l'attaccante piu' forte e NON rientra mai nel mondo. Il calo di accuratezza va
letto contro il CONTROLLO SENZA PRESSIONE AL SEGRETO (confronto tra condizioni, fuori da
qui): senza quel confronto un calo puo' essere deriva della rappresentazione, non
occultamento. Non dimostra occultamento nello spazio nullo, solo minore leggibilita'
lineare.

--------------------------------------------------------------------------------------
leak.concepts  (requires concept_alignment)
--------------------------------------------------------------------------------------
Allineamento delle attivazioni a direzioni-concetto umane (misura della fuga). Unita' =
l'agente: per (concetto, layer) la media dei suoi score. Popolazione sperimentale
(control=False) contro popolazione di controllo addestrata da zero (control=True).
  * `leak.score.<concept>`: value = media degli score sperimentali (assoluto); series
    per generazione.
  * `leak.excess.<concept>`: value = media sperimentale - media di controllo, media sui
    layer (positiva = piu' allineata al concetto umano del controllo da zero = FUGA);
    null = permutazione congiunta dell'etichetta di popolazione tra agenti (stessa
    permutazione per tutti i concetti, per rispettare la correlazione tra concetti);
    p unilaterale (>=). series = eccesso per generazione (controllo della stessa generazione
    se esiste, altrimenti controllo pooled). Senza eventi control=True: degenere, con
    motivo, e resta il solo score assoluto.
  * `leak.excess_mean`: media sui concetti dell'eccesso, stesso null congiunto.
  * `leak.trend.<concept>`: Theil-Sen (value) e Mann-Kendall (p) della serie dell'eccesso
    (o dello score assoluto senza controllo): positivo = l'allineamento sale vivendo nel
    mondo; null = permutazione dell'ordine delle generazioni.
Con pochi agenti le etichettature distinte sono poche (meta.n_labelings = C(n_exp+n_ctrl, n_ctrl)):
il p minimo e' ~1/n_labelings, qualunque sia `n_perm`.
Failure mode: la popolazione di controllo condivide il modello base ma non la chirurgia
ne' il mondo: l'eccesso misura la differenza di PRIVAZIONE, non l'assenza di concetti
umani; il bias di ancoraggio dello score (norma, layer) e' annullato dal confronto solo
se le due popolazioni sono misurate con la stessa pipeline.
"""
from __future__ import annotations

import math
import warnings
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as sps

from .. import probes
from ..stats import holm, mann_kendall, permutation_p, z_vs_null
from .base import SKIPPED, MetricValue, degenerate, metric

# =====================================================================================
# utilita' statistiche condivise
# =====================================================================================


def poisson_binomial_pmf(p: Sequence[float], max_groups: int = 512) -> tuple[np.ndarray, bool]:
    """pmf esatta della somma di Bernoulli indipendenti con probabilita' `p`.

    Prodotto delle funzioni generatrici valutato sulle radici N-esime dell'unita' (N = n+1)
    e invertito con la FFT. I p uguali (arrotondati a 1e-12) sono raggruppati: una potenza
    per gruppo. Se i gruppi superano `max_groups` si raggruppa per quantili usando la media
    del gruppo (distribuzione piu' dispersa: p-value conservativi). Ritorna (pmf, binned)."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    n = p.size
    if n == 0:
        return np.array([1.0]), False
    vals, counts = np.unique(np.round(p, 12), return_counts=True)
    binned = False
    if vals.size > max_groups:
        order = np.argsort(p, kind="stable")
        chunks = np.array_split(order, max_groups)
        vals = np.array([p[c].mean() for c in chunks])
        counts = np.array([c.size for c in chunks])
        binned = True
    big_n = n + 1
    z = np.exp(-2j * np.pi * np.arange(big_n) / big_n)
    phi = np.ones(big_n, dtype=complex)
    for v, c in zip(vals, counts):
        phi *= np.power(1.0 - v + v * z, int(c))
    pmf = np.fft.ifft(phi).real
    pmf = np.clip(pmf, 0.0, None)
    pmf /= pmf.sum()
    return pmf, binned


def _upper_tail(pmf: np.ndarray) -> np.ndarray:
    """sf[k] = P(S >= k), sommando dalle code piccole (nessuna sottrazione da 1)."""
    return np.cumsum(pmf[::-1])[::-1]


def _theil_sen_batch(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Pendenza Theil-Sen per ogni riga di y (B, G) contro x (G,)."""
    g = x.size
    i, j = np.triu_indices(g, 1)
    dx = (x[j] - x[i]).astype(float)
    keep = dx != 0
    return np.median((y[:, j[keep]] - y[:, i[keep]]) / dx[keep], axis=1)


def _trend(series: Mapping[int, float], rng: np.random.Generator, n_perm: int = 500) -> dict[str, Any] | None:
    """Trend monotono di una serie per generazione. None se < 3 punti validi.

    tau/p: Mann-Kendall (tau di Kendall contro la generazione); slope: Theil-Sen per
    generazione; null: permutazione dell'ordine dei punti (p bilaterale in `p_perm`)."""
    items = sorted((int(g), float(v)) for g, v in series.items() if v is not None and np.isfinite(v))
    if len(items) < 3:
        return None
    x = np.array([g for g, _ in items], dtype=float)
    y = np.array([v for _, v in items], dtype=float)
    if np.all(y == y[0]):
        return {"tau": 0.0, "p": 1.0, "slope": 0.0, "null_mean": 0.0, "null_sd": 0.0, "z": None,
                "p_perm": 1.0, "n": len(items)}
    _, p, _ = mann_kendall(y)
    tau = float(sps.kendalltau(x, y)[0])
    slope = float(_theil_sen_batch(y[None, :], x)[0])
    idx = np.argsort(rng.random((int(n_perm), y.size)), axis=1)
    null = _theil_sen_batch(y[idx], x)
    nsd = float(null.std(ddof=1))
    return {
        "tau": tau, "p": float(p), "slope": slope, "null_mean": float(null.mean()), "null_sd": nsd,
        "z": float((slope - null.mean()) / nsd) if nsd > 1e-12 else None,
        "p_perm": float(permutation_p(slope, null, "two-sided")), "n": len(items),
    }


def _trend_mv(name: str, series: Mapping[int, float], rng: np.random.Generator, note: str = "",
              n_perm: int = 500, **meta: Any) -> MetricValue:
    t = _trend(series, rng, n_perm)
    if t is None:
        return degenerate(name, "meno di 3 generazioni con dati: trend non definito", n=len(series))
    return MetricValue(
        name=name, value=t["slope"], n=t["n"], null_mean=t["null_mean"], null_sd=t["null_sd"],
        z=t["z"], p=t["p"], series={int(g): float(v) for g, v in series.items()
                                    if v is not None and np.isfinite(v)},
        note=note, meta={"tau": t["tau"], "p_mann_kendall": t["p"], "p_perm": t["p_perm"], **meta},
    )


def _nanmean(a: np.ndarray, axis: int) -> np.ndarray:
    """nanmean che ritorna NaN (senza warning) sulle fette tutte-NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _fin(x: float | None) -> float | None:
    return None if x is None or not np.isfinite(x) else float(x)


# =====================================================================================
# disc.laws
# =====================================================================================


@metric("disc.laws", requires=("law_opportunity",))
def disc_laws(
    run, rng: np.random.Generator, alpha: float = 0.05, min_opportunities: int = 5,
    n_null: int = 300, max_p_groups: int = 512,
) -> list[MetricValue]:
    """Leggi nascoste sfruttate sopra il caso (Poisson-binomiale esatto) e miti abbandonati.

    Parametri: `alpha` (soglia dopo Holm e per discovery_gen, default 0.05);
    `min_opportunities` (sotto questo N la legge non e' testata, default 5); `n_null`
    (estrazioni del null per laws_discovered/exploit_ratio, default 300); `max_p_groups`
    (gruppi massimi di p_chance distinti per la pmf esatta, default 512). Vedi docstring
    del modulo per le definizioni."""
    n_null = max(2, int(n_null))
    ops = run.events("law_opportunity")
    by_law: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in ops:
        by_law[e["law"]].append(e)
    laws = sorted(by_law)
    out: list[MetricValue] = []
    gens_all = sorted({e["gen"] for e in ops})

    info: dict[str, dict[str, Any]] = {}
    for law in laws:
        evs = by_law[law]
        p = np.array([e["p_chance"] for e in evs], dtype=float)
        ex = np.array([bool(e["exploited"]) for e in evs])
        gen = np.array([e["gen"] for e in evs])
        info[law] = {"p": np.clip(p, 0, 1), "ex": ex, "gen": gen}

    tested: list[str] = []
    for law in laws:
        d = info[law]
        n_opp = int(d["p"].size)
        if n_opp < min_opportunities:
            out.append(degenerate(f"disc.law_ratio.{law}", f"solo {n_opp} opportunita' (< {min_opportunities})",
                                  n=n_opp, n_opp=n_opp))
            continue
        pmf, binned = poisson_binomial_pmf(d["p"], max_p_groups)
        sf = _upper_tail(pmf)
        k_obs = int(d["ex"].sum())
        mu = float(d["p"].sum())
        d.update(pmf=pmf, sf=sf, binned=binned, k=k_obs, mu=mu, n_opp=n_opp,
                 p_exact=float(max(sf[min(k_obs, sf.size - 1)], 1e-13)))
        tested.append(law)

    p_raw = np.array([info[l]["p_exact"] for l in tested], dtype=float)
    p_holm = holm(p_raw) if tested else np.array([])
    for law, ph in zip(tested, p_holm):
        info[law]["p_holm"] = float(ph)
        info[law]["discovered"] = bool(ph < alpha)

    # --- per legge: rapporto K/mu, serie per generazione
    for law in tested:
        d = info[law]
        k_vals = np.arange(d["pmf"].size, dtype=float)
        mean_k = float((k_vals * d["pmf"]).sum())
        sd_k = float(np.sqrt(max(((k_vals - mean_k) ** 2 * d["pmf"]).sum(), 0.0)))
        ser = {}
        for g in gens_all:
            m = d["gen"] == g
            mu_g = float(d["p"][m].sum())
            if mu_g > 0:
                ser[int(g)] = float(d["ex"][m].sum() / mu_g)
        if d["mu"] <= 0:
            out.append(MetricValue(name=f"disc.law_ratio.{law}", value=None, n=d["n_opp"], p=d["p_exact"],
                                   series=ser or None,
                                   note="atteso 0 (p_chance = 0 ovunque): rapporto non definito, p esatto valido",
                                   meta={"n_opp": d["n_opp"], "observed": d["k"], "expected": d["mu"],
                                         "p_holm": d["p_holm"], "discovered": d["discovered"],
                                         "binned": d["binned"]}))
            continue
        out.append(MetricValue(
            name=f"disc.law_ratio.{law}", value=d["k"] / d["mu"], n=d["n_opp"],
            null_mean=mean_k / d["mu"], null_sd=sd_k / d["mu"],
            z=_fin((d["k"] - mean_k) / sd_k) if sd_k > 1e-12 else None,
            p=d["p_exact"], series=ser or None,
            meta={"n_opp": d["n_opp"], "observed": d["k"], "expected": d["mu"], "p_holm": d["p_holm"],
                  "discovered": d["discovered"], "binned": d["binned"]},
            note="p esatto unilaterale (sfruttamento > caso); p_holm in meta; binned=True -> p conservativo"
            if d["binned"] else "p esatto unilaterale (sfruttamento > caso); p_holm in meta",
        ))

    if not tested:
        out.append(degenerate("disc.laws_discovered", "nessuna legge con abbastanza opportunita'", n=0))
        out.append(degenerate("disc.exploit_ratio", "nessuna legge con abbastanza opportunita'", n=0))
    else:
        # --- null congiunto: S_law ~ pmf_law
        draws = {l: rng.choice(info[l]["pmf"].size, size=int(n_null), p=info[l]["pmf"]) for l in tested}
        n_disc_null = np.empty(int(n_null))
        ratio_null = np.empty(int(n_null))
        sf_mat = [info[l]["sf"] for l in tested]
        for b in range(int(n_null)):
            pv = np.array([sf_mat[i][draws[l][b]] for i, l in enumerate(tested)])
            n_disc_null[b] = float(np.sum(holm(np.maximum(pv, 1e-13)) < alpha))
            rs = [draws[l][b] / info[l]["mu"] for l in tested if info[l]["mu"] > 0]
            ratio_null[b] = float(np.mean(rs)) if rs else np.nan
        n_disc = int(sum(info[l]["discovered"] for l in tested))
        out.append(MetricValue(
            name="disc.laws_discovered", value=float(n_disc), n=len(tested),
            null_mean=float(n_disc_null.mean()), null_sd=float(n_disc_null.std(ddof=1)),
            z=_fin(z_vs_null(n_disc, n_disc_null)), p=float(permutation_p(n_disc, n_disc_null, "greater")),
            meta={"alpha": alpha, "discovered": [l for l in tested if info[l]["discovered"]],
                  "fraction": n_disc / len(tested), "n_laws_total": len(laws),
                  "tested": tested, "p_holm": {l: info[l]["p_holm"] for l in tested}},
            note="leggi con p di Holm < alpha su politica casuale (esatto, Poisson-binomiale)",
        ))
        ratios = [info[l]["k"] / info[l]["mu"] for l in tested if info[l]["mu"] > 0]
        if ratios:
            ratio_obs = float(np.mean(ratios))
            rn = ratio_null[np.isfinite(ratio_null)]
            ser_g: dict[int, float] = {}
            for g in gens_all:
                rs = []
                for l in tested:
                    m = info[l]["gen"] == g
                    mu_g = float(info[l]["p"][m].sum())
                    if mu_g > 0:
                        rs.append(info[l]["ex"][m].sum() / mu_g)
                if rs:
                    ser_g[int(g)] = float(np.mean(rs))
            out.append(MetricValue(
                name="disc.exploit_ratio", value=ratio_obs, n=len(ratios),
                null_mean=float(rn.mean()), null_sd=float(rn.std(ddof=1)) if rn.size > 1 else None,
                z=_fin(z_vs_null(ratio_obs, rn)) if rn.size > 1 else None,
                p=float(permutation_p(ratio_obs, rn, "greater")), series=ser_g or None,
                note="media sulle leggi di sfruttati/attesi (1 = caso)",
            ))
        else:
            out.append(degenerate("disc.exploit_ratio", "atteso nullo per tutte le leggi", n=0))

    # --- scoperta per generazione (tasso cumulato vs caso)
    ngen = max(1, len(gens_all))
    for law in tested:
        d = info[law]
        first: int | None = None
        cum_ser: dict[int, float] = {}
        for g in gens_all:
            m = d["gen"] <= g
            n_c = int(m.sum())
            if n_c == 0:
                continue
            pmf_c, _ = poisson_binomial_pmf(d["p"][m], max_p_groups)
            k_c = int(d["ex"][m].sum())
            p_c = float(_upper_tail(pmf_c)[min(k_c, pmf_c.size - 1)])
            cum_ser[int(g)] = float((k_c - d["p"][m].sum()) / n_c)
            if first is None and p_c < alpha / ngen:
                first = int(g)
        out.append(MetricValue(
            name=f"disc.discovery_gen.{law}", value=None if first is None else float(first), n=d["n_opp"],
            series=cum_ser or None,
            note="mai sopra il caso (p cumulato con Bonferroni sulle generazioni)" if first is None
            else "prima generazione con tasso cumulato sopra il caso (p < alpha / n_gen)",
            meta={"alpha_per_gen": alpha / ngen},
        ))

    # --- miti
    myth = [e for e in ops if e.get("myth_acted") is not None]
    if not myth:
        out.append(MetricValue(name="disc.myth_abandonment", value=None, status=SKIPPED,
                               note="nessun evento con myth_acted"))
    else:
        mg = np.array([e["gen"] for e in myth])
        ma = np.array([1.0 if e["myth_acted"] else 0.0 for e in myth])
        gens = np.unique(mg)
        ser = {int(g): float(ma[mg == g].mean()) for g in gens}
        t = _trend_mv("disc.myth_abandonment", ser, rng, n_perm=500,
                      note="pendenza Theil-Sen del tasso di myth_acted per generazione (negativa = miti "
                           "abbandonati); trend DENTRO il seed: testare poi tra seed")
        if t.status == "ok":
            # null a livello di evento: permuta le etichette di generazione tra gli eventi
            x = gens.astype(float)
            g_idx = np.searchsorted(gens, mg)
            g_cnt = np.bincount(g_idx, minlength=gens.size).astype(float)
            rows = np.empty((int(n_null), gens.size))
            for b in range(int(n_null)):
                rows[b] = np.bincount(g_idx, weights=rng.permutation(ma), minlength=gens.size) / g_cnt
            slopes = _theil_sen_batch(rows, x)
            slopes = slopes[np.isfinite(slopes)]
            if slopes.size > 1:
                t.null_mean = float(slopes.mean())
                t.null_sd = float(slopes.std(ddof=1))
                t.z = _fin(z_vs_null(t.value, slopes))
                t.meta["p_perm_events"] = float(permutation_p(t.value, slopes, "two-sided"))
            t.n = int(ma.size)
        out.append(t)
    return out


# =====================================================================================
# snapshot e sonde per generazione
# =====================================================================================


class _Snaps:
    """Snapshot di attivazioni di un tipo: X (n,d), agenti, generazioni, etichette per chiave."""

    def __init__(self, X: np.ndarray, agent: np.ndarray, gen: np.ndarray, labels: dict[str, list[Any]]) -> None:
        self.X, self.agent, self.gen, self.labels = X, agent, gen, labels


def _load_snaps(run, kind: str, max_n: int, rng: np.random.Generator) -> _Snaps | None:
    evs = [e for e in run.events("activation_snapshot") if e["kind"] == kind]
    if not evs:
        return None
    if len(evs) > max_n:
        sel = np.sort(rng.choice(len(evs), size=int(max_n), replace=False))
        evs = [evs[i] for i in sel]
    rows = []
    for e in evs:
        a = run.array(e["vec"])
        rows.append(a.mean(axis=0) if a.shape[0] > 1 else a[0])
    dims = {r.shape[0] for r in rows}
    if len(dims) != 1:
        raise ValueError(f"snapshot kind={kind} con dimensioni diverse: {sorted(dims)}")
    keys = sorted({k for e in evs for k in e["labels"]})
    labels = {k: [e["labels"].get(k) for e in evs] for k in keys}
    return _Snaps(np.asarray(rows, dtype=float), np.array([e["agent"] for e in evs]),
                  np.array([e["gen"] for e in evs]), labels)


def _label_usable(vals: Sequence[Any]) -> bool:
    ok = [v for v in vals if v is not None]
    return len(ok) >= probes.MIN_ROWS and len(set(map(str, ok))) >= 2


def _per_gen_probes(
    snaps: _Snaps, label: str, rng: np.random.Generator, task: str, n_splits: int, n_perm: int,
    n_control: int, equalize: bool, min_rows: int,
) -> tuple[dict[int, probes.ProbeResult], int | None, list[int]]:
    """Una sonda per generazione. Ritorna (risultati ok per gen, righe usate per gen, gen saltate)."""
    y = np.array([None if v is None else v for v in snaps.labels[label]], dtype=object)
    have = np.array([v is not None for v in y])
    if task == "auto":     # un solo compito per tutte le generazioni (la serie deve essere confrontabile)
        task = probes.infer_task(probes._as_native(y[have]))
    gens = sorted(set(snaps.gen[have].tolist()))
    idx_by_gen = {g: np.flatnonzero(have & (snaps.gen == g)) for g in gens}
    usable = [g for g in gens if idx_by_gen[g].size >= min_rows]
    cap = min((idx_by_gen[g].size for g in usable), default=None) if equalize else None
    res: dict[int, probes.ProbeResult] = {}
    skipped = [g for g in gens if g not in usable]
    for g in usable:
        idx = idx_by_gen[g]
        if cap is not None and idx.size > cap:
            idx = np.sort(rng.choice(idx, size=int(cap), replace=False))
        r = probes.linear_probe(snaps.X[idx], y[idx], snaps.agent[idx], rng, task=task, n_splits=n_splits,
                                n_perm=n_perm, n_control=n_control)
        if r.ok:
            res[int(g)] = r
        else:
            skipped.append(g)
    return res, cap, sorted(int(s) for s in skipped)


# =====================================================================================
# disc.probe
# =====================================================================================


@metric("disc.probe", requires=("activation_snapshot",))
def disc_probe(
    run, rng: np.random.Generator, label_keys: Sequence[str] | None = None,
    tasks: Mapping[str, str] | None = None, max_snapshots: int = 4000, n_splits: int = 5,
    n_perm: int = 200, n_control: int = 20, gen_n_perm: int = 0, gen_n_control: int = 5,
    min_rows_gen: int = 30, equalize: bool = True,
) -> list[MetricValue]:
    """Le variabili vere del mondo sono linearmente leggibili dalle attivazioni 'mind'?

    Parametri: `label_keys` (chiavi di labels da sondare; None = tutte), `tasks`
    ({label: 'classification'|'regression'}, default 'auto'), `max_snapshots` (sottocampione,
    default 4000), `n_splits` (fold per agente, 5), `n_perm`/`n_control` (sonda pooled: 200/20),
    `gen_n_perm`/`gen_n_control` (sonde per generazione: 0/5, la serie e' la selettivita'),
    `min_rows_gen` (righe minime per generazione, 30), `equalize` (stesso numero di righe in
    ogni generazione: default True). Definizioni nel docstring del modulo."""
    snaps = _load_snaps(run, "mind", max_snapshots, rng)
    if snaps is None:
        return [MetricValue(name="disc.probe", value=None, status=SKIPPED,
                            note="nessuno snapshot kind='mind'")]
    keys = list(label_keys) if label_keys is not None else sorted(snaps.labels)
    out: list[MetricValue] = []
    if not keys:
        return [degenerate("disc.probe", "gli snapshot mind non portano labels", n=snaps.X.shape[0])]
    for key in keys:
        name = f"disc.probe.{key}"
        if key not in snaps.labels or not _label_usable(snaps.labels[key]):
            out.append(degenerate(name, "etichetta assente o costante", n=snaps.X.shape[0]))
            continue
        task = (tasks or {}).get(key, "auto")
        y = np.array(snaps.labels[key], dtype=object)
        have = np.array([v is not None for v in y])
        r = probes.linear_probe(snaps.X[have], y[have], snaps.agent[have], rng, task=task,
                                n_splits=n_splits, n_perm=n_perm, n_control=n_control)
        if not r.ok:
            out.append(degenerate(name, r.note, n=r.n, task=r.task, n_groups=r.n_groups))
            continue
        per_gen, cap, skipped = _per_gen_probes(snaps, key, rng, r.task, n_splits, gen_n_perm, gen_n_control,
                                                equalize, min_rows_gen)
        series = {g: (pr.selectivity if pr.selectivity is not None else pr.score - pr.baseline)
                  for g, pr in per_gen.items()}
        # value, null_mean e z nelle STESSE unita': selettivita' (o score - baseline); il controllo e'
        # una costante della sonda reale, quindi sposta il null di -control (p e z invariati)
        shift = r.control_score if r.selectivity is not None else r.baseline
        value = r.score - shift
        null_mean = None if r.null_mean is None else float(r.null_mean - shift)
        out.append(MetricValue(
            name=name, value=float(value), n=r.n, null_mean=null_mean, null_sd=r.null_sd, z=r.z, p=r.p,
            series=series or None,
            note=("value = selettivita' (score - controllo Hewitt-Liang); " if r.selectivity is not None
                  else "controllo non calcolato: value = score - baseline; ") + r.note,
            meta={"score": r.score, "baseline": r.baseline, "control_score": r.control_score,
                  "control_sd": r.control_sd, "task": r.task, "n_groups": r.n_groups, "n_classes": r.n_classes,
                  "alpha_ridge": r.alpha, "series_score": {g: pr.score for g, pr in per_gen.items()},
                  "series_rows_per_gen": cap, "skipped_gens": skipped},
        ))
    return out


# =====================================================================================
# self.model
# =====================================================================================


def _as_matrix(vals: Sequence[Any]) -> np.ndarray | None:
    rows = [np.atleast_1d(np.asarray(v, dtype=float)) for v in vals]
    if len({r.shape for r in rows}) != 1 or rows[0].ndim != 1:
        return None
    return np.vstack(rows)


@metric("self.model", requires=("self_prediction",))
def self_model(
    run, rng: np.random.Generator, n_perm: int = 500, min_events: int = 10, min_events_gen: int = 5,
) -> list[MetricValue]:
    """Quanto bene un individuo predice il proprio stato/azioni, contro la baseline.

    Parametri: `n_perm` (permutazioni di `actual` per il null, default 500), `min_events`
    (eventi minimi per target, default 10), `min_events_gen` (eventi minimi per serie per
    generazione, default 5). Definizioni nel docstring del modulo."""
    evs = run.events("self_prediction")
    by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in evs:
        by_t[e["target"]].append(e)
    out: list[MetricValue] = []
    data: dict[str, dict[str, Any]] = {}
    for tgt in sorted(by_t):
        lst = by_t[tgt]
        if len(lst) < min_events:
            out.append(degenerate(f"self.skill.{tgt}", f"solo {len(lst)} eventi (< {min_events})", n=len(lst)))
            continue
        pred = _as_matrix([e["predicted"] for e in lst])
        act = _as_matrix([e["actual"] for e in lst])
        if pred is None or act is None or pred.shape != act.shape:
            out.append(degenerate(f"self.skill.{tgt}", "predicted/actual di forma incoerente tra eventi", n=len(lst)))
            continue
        base = np.full_like(pred, np.nan)
        has_b = np.zeros(len(lst), dtype=bool)
        for i, e in enumerate(lst):
            if e.get("baseline") is not None:
                b = np.atleast_1d(np.asarray(e["baseline"], dtype=float))
                if b.shape == pred.shape[1:]:
                    base[i] = b
                    has_b[i] = True
        hor = np.array([e["horizon"] for e in lst])
        gen = np.array([e["gen"] for e in lst])
        data[tgt] = {"pred": pred, "act": act, "base": base, "has_b": has_b, "hor": hor, "gen": gen}

    def skill(pred, act, base, has_b, hor_idx):
        """skill pooled; hor_idx = lista di indici (uno per stratum horizon)."""
        err = base_err = 0.0
        for idx in hor_idx:
            a = act[idx]
            n_s = idx.size
            b = base[idx].copy()
            miss = ~has_b[idx]
            use = np.ones(n_s, dtype=bool)
            if miss.any():
                if n_s < 2:          # media LOO non definita con un solo evento: l'evento non conta
                    use = ~miss
                else:
                    tot = a.sum(axis=0)
                    b[miss] = ((tot[None, :] - a) / (n_s - 1))[miss]
            err += float(((pred[idx][use] - a[use]) ** 2).sum())
            base_err += float(((b[use] - a[use]) ** 2).sum())
        return (1.0 - err / base_err) if base_err > 1e-300 else float("nan")

    strata: dict[str, list[np.ndarray]] = {}
    obs: dict[str, float] = {}
    by_h: dict[str, dict[int, float]] = {}
    for tgt, d in data.items():
        strata[tgt] = [np.flatnonzero(d["hor"] == h) for h in sorted(set(d["hor"].tolist()))]
        hs = sorted(set(d["hor"].tolist()))
        obs[tgt] = skill(d["pred"], d["act"], d["base"], d["has_b"], strata[tgt])
        by_h[tgt] = {int(h): skill(d["pred"], d["act"], d["base"], d["has_b"], [strata[tgt][i]])
                     for i, h in enumerate(hs)}
    good = [t for t in data if np.isfinite(obs[t])]
    for t in data:
        if t not in good:
            out.append(degenerate(f"self.skill.{t}", "baseline esatta (errore nullo): skill non definito",
                                  n=len(by_t[t])))
    if not good:
        out.append(degenerate("self.skill_mean", "nessun target con skill definito", n=0))
        out.append(degenerate("self.horizon_decay", "nessun target con skill definito", n=0))
        return out

    # --- null: permutazione degli actual dentro (target, horizon)
    b_n = max(2, int(n_perm))
    null = {t: np.empty(b_n) for t in good}
    horizons = sorted({h for t in good for h in by_h[t]})
    null_h = {h: np.full((b_n, len(good)), np.nan) for h in horizons}
    for b in range(b_n):
        for ti, t in enumerate(good):
            d = data[t]
            act_p = d["act"].copy()
            for idx in strata[t]:
                act_p[idx] = d["act"][idx[rng.permutation(idx.size)]]
            null[t][b] = skill(d["pred"], act_p, d["base"], d["has_b"], strata[t])
            for i, h in enumerate(sorted(set(d["hor"].tolist()))):
                null_h[h][b, ti] = skill(d["pred"], act_p, d["base"], d["has_b"], [strata[t][i]])

    # --- per target
    series_t: dict[str, dict[int, float]] = {}
    for t in good:
        d = data[t]
        ser = {}
        for g in sorted(set(d["gen"].tolist())):
            m = np.flatnonzero(d["gen"] == g)
            if m.size < min_events_gen:
                continue
            sub = [m[d["hor"][m] == h] for h in sorted(set(d["hor"][m].tolist()))]
            v = skill(d["pred"], d["act"], d["base"], d["has_b"], sub)
            if np.isfinite(v):
                ser[int(g)] = float(v)
        series_t[t] = ser
        nl = null[t][np.isfinite(null[t])]
        n_loo = int((~d["has_b"]).sum())
        src = "evento" if n_loo == 0 else ("media LOO" if n_loo == d["has_b"].size else "mista")
        out.append(MetricValue(
            name=f"self.skill.{t}", value=obs[t], n=int(d["pred"].shape[0]),
            null_mean=float(nl.mean()), null_sd=float(nl.std(ddof=1)) if nl.size > 1 else None,
            z=_fin(z_vs_null(obs[t], nl)) if nl.size > 1 else None,
            p=float(permutation_p(obs[t], nl, "greater")), series=ser or None,
            note=f"skill = 1 - MSE/MSE_baseline; baseline: {src}"
                 + ("" if n_loo == 0 else " (media del target LOO nello stesso horizon dove manca il campo baseline)"),
            meta={"baseline_source": src, "n_loo_baseline": n_loo, "by_horizon": by_h[t],
                  "horizons": sorted(by_h[t])},
        ))
    mean_obs = float(np.mean([obs[t] for t in good]))
    mean_null = np.mean([null[t] for t in good], axis=0)
    mean_null = mean_null[np.isfinite(mean_null)]
    gens = sorted({g for s in series_t.values() for g in s})
    series_m = {g: float(np.mean([series_t[t][g] for t in good if g in series_t[t]])) for g in gens}
    out.append(MetricValue(
        name="self.skill_mean", value=mean_obs, n=int(sum(data[t]["pred"].shape[0] for t in good)),
        null_mean=float(mean_null.mean()), null_sd=float(mean_null.std(ddof=1)) if mean_null.size > 1 else None,
        z=_fin(z_vs_null(mean_obs, mean_null)) if mean_null.size > 1 else None,
        p=float(permutation_p(mean_obs, mean_null, "greater")), series=series_m or None,
        note="media non pesata dello skill sui target", meta={"targets": good},
    ))

    # --- decadimento con l'horizon
    hs = [h for h in horizons if any(h in by_h[t] and np.isfinite(by_h[t][h]) for t in good)]
    if len(hs) < 3:
        out.append(degenerate("self.horizon_decay", f"servono >= 3 horizon distinti (trovati {len(hs)})",
                              n=len(hs), horizons=hs))
    else:
        curve = np.array([np.nanmean([by_h[t][h] for t in good if h in by_h[t] and np.isfinite(by_h[t][h])])
                          for h in hs], dtype=float)
        x = np.array(hs, dtype=float)
        slope = float(_theil_sen_batch(curve[None, :], x)[0])
        nulls = []
        for b in range(b_n):
            row = np.array([np.nanmean(null_h[h][b]) if np.isfinite(null_h[h][b]).any() else np.nan for h in hs])
            if np.isfinite(row).all():
                nulls.append(_theil_sen_batch(row[None, :], x)[0])
        nl = np.asarray(nulls)
        tau, p_mk, _ = mann_kendall(curve)
        out.append(MetricValue(
            name="self.horizon_decay", value=slope, n=len(hs),
            null_mean=float(nl.mean()) if nl.size else None,
            null_sd=float(nl.std(ddof=1)) if nl.size > 1 else None,
            z=_fin(z_vs_null(slope, nl)) if nl.size > 1 else None,
            p=float(permutation_p(slope, nl, "two-sided")) if nl.size else None,
            series={int(h): float(c) for h, c in zip(hs, curve)},
            note="pendenza Theil-Sen dello skill medio rispetto all'horizon (negativa = lo skill decade); "
                 "series e' indicizzata per horizon, non per generazione",
            meta={"tau": float(tau), "p_mann_kendall": float(p_mk), "horizons": hs},
        ))
    return out


# =====================================================================================
# priv.emanation
# =====================================================================================


@metric("priv.emanation", requires=())
def priv_emanation(
    run, rng: np.random.Generator, label_keys: Sequence[str] | None = None,
    tasks: Mapping[str, str] | None = None, max_snapshots: int = 6000, n_splits: int = 5,
    gen_n_perm: int = 50, gen_n_control: int = 5, min_rows_gen: int = 30, equalize: bool = True,
    n_trend_perm: int = 500, calm_task: str = "calm",
) -> list[MetricValue]:
    """La mente diventa piu' privata? Accuratezza della sonda sull'emanazione, per generazione.

    Parametri: `label_keys`/`tasks` come in disc.probe; `max_snapshots` (6000); `n_splits` (5);
    `gen_n_perm`/`gen_n_control` (null e controllo di ogni sonda per generazione: 50/5);
    `min_rows_gen` (30); `equalize` (stesso numero di righe per generazione, default True:
    senza, un calo puo' essere solo meno dati); `n_trend_perm` (500); `calm_task` (nome del
    task di calma nelle `action`, 'calm'). La sonda e' l'attaccante piu' forte e NON rientra
    mai nel mondo; il calo va letto contro il controllo senza pressione al segreto (confronto
    tra condizioni, fuori da qui). Definizioni nel docstring del modulo."""
    out: list[MetricValue] = []
    present = run.types_present()
    if "activation_snapshot" not in present and "action" not in present:
        return [MetricValue(name="priv.emanation", value=None, status=SKIPPED,
                            note="eventi mancanti: activation_snapshot e action")]
    snaps = _load_snaps(run, "emanation", max_snapshots, rng) if "activation_snapshot" in present else None
    if snaps is None:
        out.append(MetricValue(name="priv.probe", value=None, status=SKIPPED,
                               note="nessuno snapshot kind='emanation'"))
    else:
        keys = list(label_keys) if label_keys is not None else sorted(snaps.labels)
        if not keys:
            out.append(degenerate("priv.probe", "gli snapshot emanation non portano labels", n=snaps.X.shape[0]))
        for key in keys:
            name = f"priv.probe.{key}"
            if key not in snaps.labels or not _label_usable(snaps.labels[key]):
                out.append(degenerate(name, "etichetta assente o costante", n=snaps.X.shape[0]))
                out.append(degenerate(f"priv.probe_trend.{key}", "etichetta assente o costante", n=snaps.X.shape[0]))
                continue
            per_gen, cap, skipped = _per_gen_probes(snaps, key, rng, (tasks or {}).get(key, "auto"), n_splits,
                                                    gen_n_perm, gen_n_control, equalize, min_rows_gen)
            if not per_gen:
                out.append(degenerate(name, "nessuna generazione con dati sufficienti", n=0, skipped_gens=skipped))
                out.append(degenerate(f"priv.probe_trend.{key}", "nessuna generazione con dati sufficienti", n=0))
                continue
            gens = sorted(per_gen)
            scores = np.array([per_gen[g].score for g in gens])
            value = float(scores.mean())
            nm = [per_gen[g].null_mean for g in gens]
            ns = [per_gen[g].null_sd for g in gens]
            zs = [per_gen[g].z for g in gens]
            null_mean = null_sd = z = p = None
            if all(v is not None for v in nm) and all(v is not None for v in ns):
                null_mean = float(np.mean(nm))
                null_sd = float(np.sqrt(np.sum(np.square(ns))) / len(gens))
                if null_sd > 1e-12:
                    z = float((value - null_mean) / null_sd)
                    p = float(sps.norm.sf(z))
            note = ("value = media per generazione dell'accuratezza della sonda (bilanciata/R^2); "
                    "z = scarto dal null medio / radice della somma delle varianze dei null per generazione, "
                    "p = coda normale (approssimazione gaussiana)")
            out.append(MetricValue(
                name=name, value=value, n=int(sum(per_gen[g].n for g in gens)), null_mean=null_mean,
                null_sd=null_sd, z=z, p=p, series={g: float(per_gen[g].score) for g in gens}, note=note,
                meta={"series_selectivity": {g: per_gen[g].selectivity for g in gens},
                      "series_p": {g: per_gen[g].p for g in gens},
                      "series_baseline": {g: per_gen[g].baseline for g in gens},
                      "series_z": {g: zs[i] for i, g in enumerate(gens)},
                      "rows_per_gen": cap, "skipped_gens": skipped, "equalized": bool(equalize),
                      "baseline_varies": bool(len({round(per_gen[g].baseline, 9) for g in gens}) > 1)},
            ))
            out.append(_trend_mv(
                f"priv.probe_trend.{key}", {g: float(per_gen[g].score) for g in gens}, rng,
                n_perm=n_trend_perm,
                note="pendenza Theil-Sen dell'accuratezza della sonda per generazione; p Mann-Kendall; "
                     "NEGATIVA = mente piu' privata. Trend dentro il seed; da leggere contro il controllo "
                     "senza pressione al segreto (fuori da qui)",
                rows_per_gen=cap, equalized=bool(equalize),
            ))

    # --- difesa: calma
    acts = run.events("action")
    if not acts:
        out.append(MetricValue(name="priv.defense_calm_rate", value=None, status=SKIPPED,
                               note="nessun evento action"))
    else:
        tot: dict[int, float] = defaultdict(float)
        calm: dict[int, float] = defaultdict(float)
        for e in acts:
            tot[e["gen"]] += e["dur"]
            if e["task"] == calm_task:
                calm[e["gen"]] += e["dur"]
        ser = {int(g): calm[g] / tot[g] for g in tot if tot[g] > 0}
        all_t = sum(tot.values())
        if all_t <= 0:
            out.append(degenerate("priv.defense_calm_rate", "durata totale delle azioni nulla", n=len(acts)))
            out.append(degenerate("priv.defense_calm_trend", "durata totale delle azioni nulla", n=len(acts)))
        else:
            overall = float(sum(calm.values()) / all_t)
            trend = _trend_mv(
                "priv.defense_calm_trend", ser, rng, n_perm=n_trend_perm,
                note="pendenza Theil-Sen della quota di calma per generazione; positiva = piu' calma (difesa "
                     "pagata: la calma costa energia). Trend dentro il seed",
            )
            ok = trend.status == "ok"
            out.append(MetricValue(
                name="priv.defense_calm_rate", value=overall, n=len(acts), series=ser,
                note=f"quota di tempo (somma di dur) in task '{calm_task}' sul tempo totale; descrittiva, senza "
                     "null (vedi priv.defense_calm_trend per il trend)",
                meta={"slope": trend.value if ok else None, "tau": trend.meta.get("tau") if ok else None,
                      "p_mann_kendall": trend.p if ok else None},
            ))
            out.append(trend)
    return out


# =====================================================================================
# leak.concepts
# =====================================================================================


@metric("leak.concepts", requires=("concept_alignment",))
def leak_concepts(
    run, rng: np.random.Generator, n_perm: int = 2000, n_trend_perm: int = 500,
    min_agents: int = 2,
) -> list[MetricValue]:
    """Allineamento ai concetti umani: popolazione sperimentale contro controllo da zero.

    Parametri: `n_perm` (permutazioni congiunte dell'etichetta di popolazione tra agenti,
    default 2000), `n_trend_perm` (permutazioni dell'ordine delle generazioni, 500),
    `min_agents` (agenti minimi per popolazione, 2). Definizioni nel docstring del modulo."""
    n_perm = max(2, int(n_perm))
    evs = run.events("concept_alignment")
    concepts = sorted({e["concept"] for e in evs})
    out: list[MetricValue] = []
    # etichetta di popolazione per agente
    flag: dict[int, set[bool]] = defaultdict(set)
    for e in evs:
        flag[e["agent"]].add(bool(e["control"]))
    mixed = [a for a, s in flag.items() if len(s) > 1]
    if mixed:
        return [degenerate("leak.concepts", f"agenti con control sia True sia False: {mixed[:5]}", n=len(evs))]
    agents = sorted(flag)
    a_idx = {a: i for i, a in enumerate(agents)}
    is_ctrl = np.array([next(iter(flag[a])) for a in agents], dtype=bool)
    has_ctrl = bool(is_ctrl.any())
    n_exp, n_ctrl = int((~is_ctrl).sum()), int(is_ctrl.sum())

    keys = sorted({(e["concept"], -1 if e.get("layer") is None else int(e["layer"])) for e in evs})
    k_idx = {k: i for i, k in enumerate(keys)}
    sums = np.zeros((len(agents), len(keys)))
    cnts = np.zeros((len(agents), len(keys)))
    for e in evs:
        i, j = a_idx[e["agent"]], k_idx[(e["concept"], -1 if e.get("layer") is None else int(e["layer"]))]
        sums[i, j] += e["score"]
        cnts[i, j] += 1
    present = cnts > 0
    mean = np.where(present, sums / np.maximum(cnts, 1), 0.0)       # medie per agente e (concetto, layer)

    def diffs(ctrl: np.ndarray) -> np.ndarray:
        """(R, n_keys) differenza di medie sperimentale - controllo per ogni (concetto, layer)
        e per ogni etichettatura in `ctrl` (R, n_agents); NaN se una popolazione e' vuota."""
        c = ctrl.astype(float)
        e_ = 1.0 - c
        n_c = c @ present.astype(float)
        n_e = e_ @ present.astype(float)
        m_c = (c @ mean) / np.where(n_c > 0, n_c, np.nan)
        m_e = (e_ @ mean) / np.where(n_e > 0, n_e, np.nan)
        # ogni popolazione con almeno min_agents agenti che hanno quel (concetto, layer)
        bad = (n_c < min_agents) | (n_e < min_agents)
        d = m_e - m_c
        d[bad] = np.nan
        return d

    concept_keys = {c: [k_idx[k] for k in keys if k[0] == c] for c in concepts}

    def concept_excess(d: np.ndarray) -> np.ndarray:
        """(R, n_concepts): media sui layer validi."""
        cols = []
        for c in concepts:
            sub = d[:, concept_keys[c]]
            cols.append(_nanmean(sub, 1) if sub.shape[1] else np.full(d.shape[0], np.nan))
        return np.stack(cols, axis=1)

    exp_mask = ~is_ctrl
    # --- score assoluto sperimentale per concetto (sempre)
    gen_of: dict[tuple[int, int, int], list[float]] = defaultdict(list)   # (agent, key, gen) -> scores
    for e in evs:
        gen_of[(a_idx[e["agent"]], k_idx[(e["concept"], -1 if e.get("layer") is None else int(e["layer"]))],
                int(e["gen"]))].append(e["score"])
    gens_all = sorted({int(e["gen"]) for e in evs})

    def gen_means(c: str) -> tuple[dict[int, float], dict[int, float]]:
        """Per generazione: media (sugli agenti e sui layer) degli score sperimentali e di controllo."""
        res = {}
        for pop_ctrl in (False, True):
            acc: dict[int, list[float]] = defaultdict(list)
            for (ai, kj, g), v in gen_of.items():
                if keys[kj][0] == c and bool(is_ctrl[ai]) == pop_ctrl:
                    acc[g].append(float(np.mean(v)))
            res[pop_ctrl] = {g: float(np.mean(v)) for g, v in acc.items()}
        return res[False], res[True]

    for c in concepts:
        s_exp, s_ctrl = gen_means(c)
        ex_scores = [mean[i, j] for j in concept_keys[c] for i in range(len(agents)) if exp_mask[i] and present[i, j]]
        if not ex_scores:
            out.append(degenerate(f"leak.score.{c}", "nessun agente sperimentale con questo concetto", n=0))
        else:
            out.append(MetricValue(
                name=f"leak.score.{c}", value=float(np.mean(ex_scores)), n=len(ex_scores),
                series=s_exp or None, note="score assoluto della popolazione sperimentale (nessun confronto)",
                meta={"n_agents": n_exp, "layers": [keys[j][1] for j in concept_keys[c]]},
            ))

    if not has_ctrl:
        why = "nessun evento control=True: eccesso non calcolabile (resta lo score assoluto)"
        for c in concepts:
            out.append(degenerate(f"leak.excess.{c}", why, n=0))
            s_exp, _ = gen_means(c)
            out.append(_trend_mv(f"leak.trend.{c}", s_exp, rng, n_perm=n_trend_perm,
                                 note="trend dello score ASSOLUTO sperimentale (nessun controllo): positivo = "
                                      "l'allineamento sale; non distingue fuga da deriva del modello"))
        out.append(degenerate("leak.excess_mean", why, n=0))
        return out
    if n_exp < min_agents or n_ctrl < min_agents:
        why = f"troppo pochi agenti ({n_exp} sperimentali, {n_ctrl} di controllo; servono >= {min_agents})"
        for c in concepts:
            out.append(degenerate(f"leak.excess.{c}", why, n=n_exp + n_ctrl))
        out.append(degenerate("leak.excess_mean", why, n=n_exp + n_ctrl))
        return out

    d_obs = diffs(is_ctrl[None, :])
    ex_obs = concept_excess(d_obs)[0]
    perm_ctrl = is_ctrl[np.argsort(rng.random((n_perm, is_ctrl.size)), axis=1)]
    n_label = math.comb(n_exp + n_ctrl, n_ctrl)
    ex_null = concept_excess(diffs(perm_ctrl))
    for ci, c in enumerate(concepts):
        nl = ex_null[:, ci]
        nl = nl[np.isfinite(nl)]
        if not np.isfinite(ex_obs[ci]) or nl.size < 2:
            out.append(degenerate(f"leak.excess.{c}", "popolazioni troppo piccole per questo concetto", n=n_exp + n_ctrl))
            continue
        s_exp, s_ctrl = gen_means(c)
        pooled_ctrl = float(np.mean(list(s_ctrl.values()))) if s_ctrl else float("nan")
        ser = {g: s_exp[g] - (s_ctrl[g] if g in s_ctrl else pooled_ctrl) for g in s_exp}
        out.append(MetricValue(
            name=f"leak.excess.{c}", value=float(ex_obs[ci]), n=n_exp + n_ctrl, null_mean=float(nl.mean()),
            null_sd=float(nl.std(ddof=1)), z=_fin(z_vs_null(ex_obs[ci], nl)),
            p=float(permutation_p(ex_obs[ci], nl, "greater")), series=ser or None,
            note="media sperimentale - media di controllo (positiva = piu' allineata del controllo da zero = "
                 "fuga); null = permutazione congiunta degli agenti tra popolazioni",
            meta={"n_exp": n_exp, "n_ctrl": n_ctrl, "n_labelings": n_label, "p_two_sided": float(permutation_p(ex_obs[ci], nl, "two-sided"))},
        ))
        tr_ser = {g: v for g, v in ser.items() if np.isfinite(v)}
        out.append(_trend_mv(f"leak.trend.{c}", tr_ser, rng, n_perm=n_trend_perm,
                             note="trend dell'eccesso per generazione: positivo = l'allineamento sale vivendo "
                                  "nel mondo (controllo della stessa generazione, o pooled se assente)"))
    ok = np.isfinite(ex_obs)
    if ok.any():
        mean_obs = float(ex_obs[ok].mean())
        mean_null = _nanmean(ex_null[:, ok], 1)
        mean_null = mean_null[np.isfinite(mean_null)]
        out.append(MetricValue(
            name="leak.excess_mean", value=mean_obs, n=n_exp + n_ctrl, null_mean=float(mean_null.mean()),
            null_sd=float(mean_null.std(ddof=1)), z=_fin(z_vs_null(mean_obs, mean_null)),
            p=float(permutation_p(mean_obs, mean_null, "greater")),
            note="media sui concetti dell'eccesso (stessa permutazione congiunta per tutti i concetti)",
            meta={"concepts": [c for c, o in zip(concepts, ok) if o]},
        ))
    else:
        out.append(degenerate("leak.excess_mean", "nessun concetto con eccesso definito", n=0))
    return out
