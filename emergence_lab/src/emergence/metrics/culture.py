"""Cultura cumulativa, apertura evolutiva e uso di strumenti (prefissi `cult.` e `tool.`).

Fonti: note di ricerca 03 (§1.3 Hughes et al. 2024, §2 cultura cumulativa, §3 strumenti) e 01.
Tutti i dati vengono dal log (schema.py): eventi `item` (provenienza ESPLICITA in `parents`,
vettore opzionale `vec` nell'array `item_vec`), `item_use`, `item_eval`, `birth`, `death`.
Nessuna inferenza con LLM, nessun giudizio di agenti.

Convenzioni comuni
------------------
* Ordine di creazione = ordine per `t` (stabile: a parita' di `t` vale l'ordine di emissione).
  Un genitore e' VALIDO solo se esiste ed e' precedente nell'ordine di creazione; genitori
  assenti, creati dopo, o l'item stesso sono ignorati e contati in `meta` come `dangling_missing`,
  `dangling_later` (tra questi `self_ref`). Un id duplicato conserva il primo evento.
* Se un item ha `vec` con piu' righe (`n>1`) si usa la media delle righe.
* Ogni metrica non banale ha un null (z, p, null_mean, null_sd) con rng passato: stesso log +
  stesso seed = stessi numeri. Dati insufficienti -> `degenerate(...)`.
* `value` None solo con status degenerate. Le serie sono {gen: valore}.
* L'unita' di replica e' il SEED: i p qui sono p entro-run (contro il null del run), non
  sostituiscono il test tra seed del modulo di confronto.

======================================================================================
FAMIGLIA `cult.provenance`  (requires: item)
======================================================================================
DAG di provenienza da `item.parents`.
  cult.n_items          numero di item nel (sotto)grafo.
  cult.depth_max        lunghezza (in archi) del percorso piu' lungo radice -> item. Serie: massimo
                        cumulato per generazione di creazione. Null = alberi ricorsivi casuali.
  cult.depth_vs_random  z della profondita' massima vs il null (value = z; null_mean=0, null_sd=1
                        in scala z; i valori grezzi del null sono in meta.depth_null_mean/sd).
  cult.depth_mean       profondita' media degli item (serie: media per generazione). Null idem.
  cult.recombination    frazione di item con >= 2 genitori VALIDI (distinti, esistenti, precedenti,
                        non l'item stesso; un item con 1 solo genitore valido e altri dangling NON e'
                        ricombinazione). DESCRITTIVA, senza null: sotto il null "stessi k_i per
                        item" e' invariante per costruzione, e un null che redistribuisce i legami
                        in eccesso con rimpiazzo misura solo la (dis)persione dei k_i (verificato:
                        p<0.05 nel 100% dei mondi in cui ogni item ha al piu' 2 genitori, cioe' un
                        falso positivo sistematico per "ricombinazione"). Il test di ricombinazione
                        di LINEE INDIPENDENTI e' `cult.recombination.independent` (con null). Inoltre
  cult.recombination.independent  tra gli item multi-genitore (campione <= max_multi), frazione i
                        cui genitori sono mutuamente non discendenti l'uno dell'altro (ricombinazione
                        di linee indipendenti, non "genitore + suo antenato"); null = alberi casuali
                        con gli stessi k (a due code). Confronti di ascendenza troncati a
                        ancestor_cap passi: i casi indecisi sono esclusi (meta.undecided).
  cult.branching        figli medi per item che ha almeno un figlio (= legami / item interni).
                        Alto = poche radici di cultura molto copiate. Null = alberi casuali.
  cult.root_fraction    frazione di item senza genitore valido (descrittivo: invariante sotto il
                        null a k fissi, quindi senza null). Un item con soli genitori dangling e'
                        una radice.
Null (alberi ricorsivi casuali): stessi tempi di creazione (stesso ordine), stesso numero k_i di
genitori validi per item, genitori scelti uniformemente (senza reinserimento) tra gli item gia'
esistenti. `n_null` repliche, ridotte automaticamente se n_items*n_null supera `null_budget`.
Con `by_kind=True` si ripete tutto sul sottografo indotto da ciascun kind (suffisso `.<kind>`);
genitori di altro kind diventano 'cross_kind' (non contano) e l'item puo' risultare radice.
Failure mode noti: la profondita' sotto alberi casuali cresce ~ ln n, quindi la profondita' grezza non
dice nulla: conta solo l'eccesso sul null; la provenienza e' quella che il simulatore LOGGA (se
non logga letture/copie la profondita' e' sottostimata); "genitore" non implica miglioramento.
NON dimostra cultura cumulativa: profondita' e' solo struttura; serve il ratchet con controllo.

======================================================================================
FAMIGLIA `cult.retention`  (requires: item, item_use; death/birth usati se presenti)
======================================================================================
Usi considerati: `item_use.use` in `uses` (default read, copy, edit, tool; non `consume`). Si
scartano usi di item sconosciuti o precedenti la creazione dell'item (contati in meta).
  cult.post_mortem_use       frazione degli usi compiuti DOPO la morte del creatore E da agenti
                             nati DOPO la morte del creatore (trasmissione a chi non ha mai
                             conosciuto il creatore). Creatore senza evento death = vivo a fine
                             run; utente senza evento birth = nascita ignota => non conta (meta
                             n_unknown_birth). Senza eventi birth o senza eventi death: degenerate.
                             meta.value_among_dead_creators = stessa frazione limitata agli usi
                             compiuti quando il creatore e' gia' morto (rimuove il confondente
                             "finestra d'opportunita'": item recenti non possono essere usati post mortem).
  cult.post_mortem_use.any   come sopra senza il vincolo sulla nascita dell'utente (include gli
                             anziani che conoscevano il creatore: confondente di coetanei).
  Null: gli agenti utilizzatori sono permutati tra gli eventi d'uso consecutivi nel tempo (blocchi
  di <= `perm_block` eventi, entro la stessa `gen` dell'evento se permute_within_gen) -> rompe
  l'associazione item-utilizzatore mantenendo le marginali di tempi d'uso, item e utilizzatori E la
  demografia (chi usa all'istante t e' vivo circa a t: permutare su tutta la gen produrrebbe
  utilizzatori non ancora nati/gia' morti e un null distorto, con molti falsi positivi). p a una coda.
  cult.half_life            tempo mediano (tick) fra creazione e ULTIMO uso, stimato con
                             Kaplan-Meier (implementato qui) censurando gli item il cui ultimo uso
                             cade negli ultimi `censor_frac` (default 5%) del run. Solo item usati
                             almeno una volta (include_unused=True aggiunge gli item mai usati come
                             eventi di durata 0). Mediana non raggiunta => degenerate (meta.km_*).
                             Null: a parita' di numero di usi per item, tempi d'uso uniformi in
                             [creazione, fine run] (nessun abbandono); NB non e' la permutazione
                             degli utilizzatori perche' questa non cambia l'ultimo uso. A due code:
                             sotto il null = moda/abbandono rapido, sopra = uso sostenuto.
  cult.cross_gen_use        frazione degli item della generazione g usati nella generazione
                             g+lag (lag=2); value = media sulle g con >= min_items_gen item e con
                             g+lag presente nel run; serie per g. `user_gen='event'` (default)
                             usa la `gen` dell'evento d'uso, `'birth'` la generazione di nascita
                             dell'utente (richiede birth). Null: ogni evento d'uso ri-sceglie
                             l'item UNIFORMEMENTE tra quelli gia' creati a quell'istante (si
                             mantengono tempi ed etichette di generazione; si rompe solo
                             l'associazione generazione-di-creazione/generazione-d'uso).
                             La semplice permutazione delle etichette violerebbe il vincolo
                             "usato dopo la creazione" e darebbe falsi positivi sistematici (~70%
                             verificato su un mondo senza trasmissione); la popolarita' concentrata
                             (pochi item molto usati) abbassa la copertura reale rispetto al null:
                             conservativo, non produce falsi positivi.
Failure mode: gli item sopravvivono anche per inerzia dell'ambiente (tracce che non decadono);
l'uso e' una proxy di rilevanza, non di valore; con run brevi la censura domina.
NON dimostra: che l'item sia utile (vedi tool.reward_gain) ne' trasmissione intenzionale.

======================================================================================
FAMIGLIA `cult.fidelity`  (requires: item con vec)
======================================================================================
Per ogni coppia genitore-figlio valida con vec non nulli: similarita' coseno.
  cult.fidelity.mean    media delle similarita' (serie: per generazione del figlio). Null: ogni
                        genitore e' sostituito da un item casuale dello STESSO kind del genitore
                        (null_scope='same_gen' default: stessa generazione del genitore, esclusi
                        genitore e figlio -> controlla il drift e la distribuzione di quella
                        generazione; 'earlier': qualunque item precedente al figlio). p a una
                        coda per permutazione (fedelta' maggiore del caso).
  cult.innovation_rate  frazione di figli la cui MIGLIORE similarita' coi genitori NON supera il
                        percentile (100 - `innovation_q`) = 95 della stessa statistica (migliore
                        similarita' su k_i candidati) calcolata con pari casuali (null): innovazione
                        = il figlio non assomiglia ai suoi genitori piu' di quanto un pari casuale
                        assomigli a lui (un figlio indipendente e' innovazione; NON serve che sia
                        anti-correlato al genitore). Sotto il null ~ 1 - innovation_q/100 (~0.95:
                        nessuna copia rilevabile); copia fedele -> ~0. A due code. Serie per
                        generazione. Alta fedelta' E bassa innovazione = copia.
Parametri: n_null, max_pairs (sottocampione delle coppie), null_scope, innovation_q, min_pairs.
Failure mode: il coseno dipende dallo spazio di `vec` (se e' dominato da una componente comune la
fedelta' e' gonfiata: il null same_gen lo controlla in parte); non misura la conservazione
FUNZIONALE (servirebbero hash di contenuto/componenti funzionali, non nello schema).

======================================================================================
FAMIGLIA `cult.novelty`  (requires: item con vec)  -- test di Hughes et al. 2024
======================================================================================
Matrice L[g, G] (g < G) = perdita di un osservatore addestrato sugli item delle generazioni <= g e
valutato sugli item della generazione G. Osservatori (riportati separatamente, mai fusi):
  gauss : gaussiana con covarianza Ledoit-Wolf (+ ridge) nel sottospazio PCA di dimensione
          `pca_dim` (PCA fissata sull'insieme di tutti gli item eleggibili: e' una
          rappresentazione comune, non un addestramento sul futuro; vale lo stesso sotto il
          null); perdita = NLL media per item.
  knn   : NLL media sotto la stima di densita' k-NN di Kozachenko-Leonenko nel sottospazio PCA di
          dimensione `knn_dim` (k = `knn_k`): d*log r_k + log V_d + psi(n) - psi(k). NON si usa la
          sola distanza r_k: nel training annidato e' monotona decrescente per costruzione
          (learnability = 1 deterministica anche sotto il null, quindi p = 1 sempre e nessuna
          dichiarazione possibile); la correzione psi(n) toglie l'effetto banale della dimensione.
  cult.novelty.<obs>      Novelty = media sulle g della correlazione di Spearman tra G e L[g,G]
                          (> 0: i futuri sono sempre piu' difficili). Serie {g: rho}.
  cult.learnability.<obs> Learnability = media sulle G di -Spearman(g, L[g,G]) (> 0: piu' storia
                          aiuta). Serie {G: valore}.
  cult.open_ended         1.0 se per TUTTI gli osservatori (require='all'; 'any' per almeno
                          uno) novelty>0 e learnability>0 con p < alpha contro il null, 0.0
                          altrimenti. Non e' una prova di open-endedness: e' "nessuna evidenza di
                          saturazione entro l'orizzonte" + non-rumore.
Null: permutazione delle etichette di generazione degli item (si conservano le dimensioni per
generazione), `n_perm` repliche, p a una coda (maggiore del caso). Il null controlla l'effetto banale
"piu' dati aiutano" (il training annidato ha la stessa dimensione sotto il null). Spearman medio
SATURA a 1 (e a -1): con osservatori su dati eterogenei il null raggiunge il tetto con probabilita'
non piccola (~8% per k-NN), e un p con pareggi non puo' scendere sotto ~0.08 anche con effetto
massimo. Il p e' quindi calcolato sulla statistica composta (Spearman medio, pareggi spezzati da un
guadagno di perdita standardizzato con la sd per item; ordine lessicografico): e' una funzione
deterministica dei dati etichettati, quindi il test per permutazione resta esatto. `value` resta il
Spearman medio (meta.gain_std = guadagno standardizzato).
Eleggibili: generazioni con >= `min_items` item con vec; servono >= 3 generazioni eleggibili
(<= `max_gens`, sottocampionate equispaziate; <= `max_items_per_gen` item per generazione,
sottocampionati con rng), altrimenti degenerate. Le righe/colonne di L con meno di `min_points`
(default 2) punti sono ignorate: con 3 sole generazioni ogni correlazione ha 2 punti (rho = +-1), il
null per permutazione ne tiene conto ma la potenza e' minima.
Il "noisy TV" e' filtrato cosi' (verificato nei test): rumore STAZIONARIO non ha novelty (L piatta
lungo G, novelty ~0); un processo che ripete sempre gli stessi item ha novelty ~0 ma learnability alta;
rumore con varianza CRESCENTE ha novelty alta e per l'osservatore gaussiano anche learnability alta
(la varianza recente si apprende), mentre per il k-NN la storia non aiuta (regioni nuove): e' dichiarato
open-ended solo con require='any'. Per questo `require='all'` e' il default: la learnability del solo
osservatore parametrico NON e' un filtro sufficiente contro il rumore non stazionario. Varianza
totale nulla (tutti gli item identici) -> degenerate (L costante, Spearman indefinita).
Failure mode: la scelta dell'osservatore e' arbitraria (per questo due); con vec a bassa
dimensione o poche generazioni la potenza e' bassa; se `vec` e' una proiezione del contenuto
puo' non catturare la novita' semantica; crescita della popolazione => piu' dati di training.

======================================================================================
FAMIGLIA `cult.ratchet`  (requires: item, item_eval)
======================================================================================
Per generazione di CREAZIONE dell'item (join item_eval -> item; piu' valutazioni dello stesso
item sono mediate; `evaluator` filtra) si riportano massimo e mediana dello `score`.
  cult.ratchet.max          guadagno del massimo (ultima gen - prima gen); serie = massimo per gen.
  cult.ratchet.median       idem per la mediana (serie = mediana per gen).
  cult.ratchet.max_slope    pendenza Theil-Sen del massimo per generazione (unita' di score per
                            generazione osservata, non per etichetta); meta.tau, meta.mk_p da
                            Mann-Kendall. Null: permutazione delle etichette di generazione degli
                            item valutati (conserva dimensioni: il massimo cresce per caso con piu'
                            item!), p a una coda.
  cult.ratchet.monotone_gens lunghezza (numero di aumenti) della piu' lunga sequenza di aumenti
                            consecutivi del massimo (sequenza di k aumenti = k+1 generazioni).
                            Stesso null. Le generazioni senza item valutati sono saltate.
ATTENZIONE: il claim "ratchet" (cultura cumulativa) richiede il CONFRONTO TRA CONDIZIONI (con/senza
trasmissione, gruppo di sostituzione): lo fa il modulo di confronto; qui c'e' solo la serie. Un
massimo crescente puo' venire da apprendimento individuale o da piu' item/piu' agenti.
Servono >= `min_gens` (3) generazioni con item valutati, altrimenti degenerate.

======================================================================================
FAMIGLIA `tool.use`  (requires: item, item_use)
======================================================================================
Uso di strumenti = item_use di item kind='tool' OPPURE use='tool'.
  tool.use_rate    eventi d'uso strumento per 1000 tick di run (serie: per generazione, sui tick
                   coperti dagli eventi di quella gen). meta.per_1000_agent_ticks se si
                   conoscono nascite/morti. Descrittivo: nessun null (un conteggio non ha
                   significato senza il confronto con l'agente casuale, da fare tra condizioni).
  tool.reward_gain media di reward_delta sugli usi con reward_delta noto (serie per gen). IC
                   bootstrap `ci` in meta (percentile, resampling per agente se cluster=True:
                   gli usi dello stesso agente non sono indipendenti). Null: inversione di segno
                   (per agente se cluster) -> p a due code. Misura la contingenza uso -> guadagno
                   SOLO se il simulatore calcola reward_delta contro il controfattuale.
  tool.chain_depth profondita' massima della catena di provenienza ristretta agli item kind='tool'
                   (strumento costruito con strumenti); null = alberi casuali come cult.depth_max;
                   serie: massimo cumulato per generazione.
  tool.adoption    agenti distinti nati (evento birth) che usano almeno uno strumento / agenti
                   nati (serie: coorte per generazione di nascita). Null: gli stessi eventi
                   d'uso assegnati a agenti nati uniformi a caso (a due code: adozione concentrata
                   o diffusa rispetto al caso). Senza birth: degenerate.
Failure mode: il contatto con oggetti puo' essere incidentale (l'agente casuale li tocca):
il tasso grezzo non basta, il confronto con un baseline di agenti casuali e' tra condizioni.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats as sps
from scipy.special import digamma
from scipy.spatial import cKDTree
from sklearn.covariance import ledoit_wolf

from ..stats import mann_kendall, permutation_p
from .base import MetricValue, degenerate, metric

USES_DEFAULT = ("read", "copy", "edit", "tool")


# ----------------------------------------------------------------------------------------
# utilita' comuni
# ----------------------------------------------------------------------------------------
def _fin(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _mv(
    name: str, value: float | None, null: np.ndarray | None = None, tail: str = "greater",
    n: int = 0, series: dict[int, float] | None = None, note: str = "", **meta: Any,
) -> MetricValue:
    """MetricValue con null (null_mean/null_sd/z/p) se `null` ha >= 2 valori finiti."""
    v = _fin(value)
    if v is None:
        return degenerate(name, note or "valore non calcolabile", n=n, **meta)
    out = MetricValue(name=name, value=v, n=int(n), series=series, note=note, meta=dict(meta))
    if null is not None:
        nn = np.asarray(null, dtype=float)
        nn = nn[np.isfinite(nn)]
        if nn.size >= 2:
            m, sd = float(nn.mean()), float(nn.std(ddof=1))
            out.null_mean, out.null_sd = m, sd
            out.z = (v - m) / sd if sd > 1e-12 else None
            out.p = float(permutation_p(v, nn, tail))
            out.meta["n_null"] = int(nn.size)
        else:
            out.note = (note + "; " if note else "") + "null non disponibile"
    return out


def _series(by: dict[int, list[float]], fn=np.mean) -> dict[int, float]:
    return {int(g): float(fn(v)) for g, v in sorted(by.items()) if len(v)}


@dataclass
class _Items:
    n: int
    id: np.ndarray
    t: np.ndarray
    gen: np.ndarray
    kind: np.ndarray
    creator: np.ndarray
    parents: list[list[int]]
    vec_ref: list[Any]
    pos: dict[int, int]
    n_dup: int = 0


def _load_items(run) -> _Items:
    evs = run.events("item")
    seen: dict[int, int] = {}
    rows = []
    dup = 0
    for e in evs:
        i = int(e["id"])
        if i in seen:
            dup += 1
            continue
        seen[i] = len(rows)
        rows.append(e)
    n = len(rows)
    return _Items(
        n=n,
        id=np.array([int(e["id"]) for e in rows], dtype=np.int64),
        t=np.array([int(e["t"]) for e in rows], dtype=np.int64),
        gen=np.array([int(e["gen"]) for e in rows], dtype=np.int64),
        kind=np.array([str(e["kind"]) for e in rows], dtype=object),
        creator=np.array([int(e["creator"]) for e in rows], dtype=np.int64),
        parents=[[int(p) for p in e.get("parents", [])] for e in rows],
        vec_ref=[e.get("vec") for e in rows],
        pos=seen, n_dup=dup,
    )


def _load_vecs(run, it: _Items) -> np.ndarray | None:
    """Matrice (n_items, d) di vec (NaN dove manca/non leggibile). None se nessun item ha vec."""
    out: np.ndarray | None = None
    for i, ref in enumerate(it.vec_ref):
        if not ref:
            continue
        try:
            v = np.asarray(run.array(ref), dtype=float).mean(axis=0)
        except (IndexError, FileNotFoundError, OSError, KeyError):
            continue
        if out is None:
            out = np.full((it.n, v.shape[0]), np.nan)
        if v.shape[0] != out.shape[1] or not np.isfinite(v).all():
            continue
        out[i] = v
    return out


def _life_maps(run) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    birth: dict[int, int] = {}
    birth_gen: dict[int, int] = {}
    death: dict[int, int] = {}
    for e in run.events("birth"):
        birth.setdefault(int(e["agent"]), int(e["t"]))
        birth_gen.setdefault(int(e["agent"]), int(e["gen"]))
    for e in run.events("death"):
        death.setdefault(int(e["agent"]), int(e["t"]))
    return birth, birth_gen, death


def _run_span(run) -> tuple[int, int, dict[int, tuple[int, int]]]:
    """(t_min, t_max, {gen: (t_min, t_max)}) su tutti gli eventi del run."""
    lo, hi = None, None
    gspan: dict[int, list[int]] = {}
    for ty in run.types_present():
        for e in run.events(ty):
            t, g = e["t"], e["gen"]
            lo = t if lo is None or t < lo else lo
            hi = t if hi is None or t > hi else hi
            s = gspan.get(g)
            if s is None:
                gspan[g] = [t, t]
            else:
                if t < s[0]:
                    s[0] = t
                if t > s[1]:
                    s[1] = t
    t_last = int(run.manifest.get("last_t", hi if hi is not None else 0) or 0)
    return int(lo or 0), max(int(hi or 0), t_last), {g: (a, b) for g, (a, b) in gspan.items()}


# ----------------------------------------------------------------------------------------
# DAG di provenienza
# ----------------------------------------------------------------------------------------
@dataclass
class _Graph:
    n: int
    flat: list[int]            # genitori validi (posizioni nel sottografo), concatenati
    off: list[int]             # offset: genitori di i = flat[off[i]:off[i+1]]
    k: np.ndarray              # numero di genitori validi per nodo
    gen: np.ndarray
    missing: int = 0
    later: int = 0
    self_ref: int = 0
    cross_kind: int = 0
    multi: list[int] = field(default_factory=list)


def _build_graph(it: _Items, sel: np.ndarray | None = None) -> _Graph:
    idx = np.arange(it.n) if sel is None else np.flatnonzero(sel)
    sub = np.full(it.n, -1, dtype=np.int64)
    sub[idx] = np.arange(idx.size)
    flat: list[int] = []
    off = [0]
    miss = later = selfr = cross = 0
    for i in idx:
        seen: set[int] = set()
        for pid in it.parents[i]:
            p = it.pos.get(pid)
            if p is None:
                miss += 1
            elif p == i:
                selfr += 1
                later += 1
            elif p > i:
                later += 1
            elif sub[p] < 0:
                cross += 1
            elif p not in seen:
                seen.add(p)
                flat.append(int(sub[p]))
        off.append(len(flat))
    k = np.diff(np.asarray(off, dtype=np.int64))
    return _Graph(
        n=int(idx.size), flat=flat, off=off, k=k, gen=it.gen[idx], missing=miss, later=later,
        self_ref=selfr, cross_kind=cross, multi=[int(i) for i in np.flatnonzero(k >= 2)],
    )


def _depth_flat(flat: list[int], off: list[int], n: int) -> np.ndarray:
    d = [0] * n
    for i in range(n):
        a, b = off[i], off[i + 1]
        if b > a:
            m = 0
            for j in range(a, b):
                v = d[flat[j]]
                if v > m:
                    m = v
            d[i] = m + 1
    return np.asarray(d, dtype=np.int64)


def _is_ancestor(flat: list[int], off: list[int], a: int, b: int, cap: int) -> bool | None:
    """a (< b) e' antenato di b? None se si superano `cap` espansioni."""
    stack, seen, steps = [b], {b}, 0
    while stack:
        x = stack.pop()
        for j in range(off[x], off[x + 1]):
            p = flat[j]
            if p == a:
                return True
            if p > a and p not in seen:
                seen.add(p)
                stack.append(p)
        steps += 1
        if steps > cap:
            return None
    return False


def _independent_fraction(flat, off, sample: list[int], cap: int) -> tuple[float, int]:
    """(frazione indipendenti tra gli indecisi esclusi, n indecisi)."""
    ok = tot = undecided = 0
    for i in sample:
        ps = sorted(flat[off[i]:off[i + 1]])
        related, unknown = False, False
        for x in range(len(ps)):
            for y in range(x + 1, len(ps)):
                r = _is_ancestor(flat, off, ps[x], ps[y], cap)
                if r is True:
                    related = True
                    break
                if r is None:
                    unknown = True
            if related:
                break
        if related:
            tot += 1
        elif unknown:
            undecided += 1
        else:
            tot += 1
            ok += 1
    return (ok / tot if tot else float("nan")), undecided


def _graph_stats(flat, off, n: int, sample: list[int], cap: int, want_indep: bool) -> dict[str, Any]:
    d = _depth_flat(flat, off, n)
    ch = np.bincount(np.asarray(flat, dtype=np.int64), minlength=n) if flat else np.zeros(n, int)
    n_int = int((ch > 0).sum())
    out: dict[str, Any] = {
        "depth": d, "depth_max": float(d.max()) if n else 0.0, "depth_mean": float(d.mean()) if n else 0.0,
        "branching": (len(flat) / n_int) if n_int else float("nan"), "max_children": int(ch.max()) if n else 0,
    }
    if want_indep and sample:
        out["indep"], out["undecided"] = _independent_fraction(flat, off, sample, cap)
    return out


def _null_flat(rng: np.random.Generator, g: _Graph) -> list[int]:
    owner = np.repeat(np.arange(g.n), g.k)
    flat = np.floor(rng.random(owner.size) * owner).astype(np.int64).tolist()
    for i in g.multi:
        a, b = g.off[i], g.off[i + 1]
        if len(set(flat[a:b])) < b - a:
            flat[a:b] = rng.choice(i, size=b - a, replace=False).tolist()
    return flat


def _prov_metrics(
    g: _Graph, suffix: str, rng: np.random.Generator, n_null: int, null_budget: int,
    cap: int, max_multi: int, min_items: int, base: str = "cult",
) -> list[MetricValue]:
    sfx = f".{suffix}" if suffix else ""
    names = ["depth_max", "depth_vs_random", "depth_mean", "recombination",
             "recombination.independent", "branching", "root_fraction", "n_items"]
    dang = dict(dangling_missing=g.missing, dangling_later=g.later, self_ref=g.self_ref,
                cross_kind=g.cross_kind)
    if g.n < min_items:
        return [degenerate(f"{base}.{x}{sfx}", f"meno di {min_items} item", n=g.n, **dang) for x in names]
    n_eff = int(max(20, min(n_null, null_budget // max(g.n, 1))))
    sample = g.multi
    if len(sample) > max_multi:
        sample = sorted(rng.choice(sample, size=max_multi, replace=False).tolist())
    real = _graph_stats(g.flat, g.off, g.n, sample, cap, True)
    nd, nm, nb, ni = [], [], [], []
    for _ in range(n_eff):
        fl = _null_flat(rng, g)
        s = _graph_stats(fl, g.off, g.n, sample, cap, True)
        nd.append(s["depth_max"]); nm.append(s["depth_mean"]); nb.append(s["branching"])
        ni.append(s.get("indep", float("nan")))
    nd, nm, nb, ni = map(np.asarray, (nd, nm, nb, ni))
    # serie
    by: dict[int, list[float]] = {}
    for gg, dd in zip(g.gen, real["depth"]):
        by.setdefault(int(gg), []).append(float(dd))
    cum, run_max = {}, 0.0
    for gg in sorted(by):
        run_max = max(run_max, max(by[gg]))
        cum[gg] = run_max
    n_roots = int((g.k == 0).sum())
    meta = dict(n_items=g.n, n_roots=n_roots, **dang, n_null_eff=n_eff)
    out: list[MetricValue] = []
    out.append(MetricValue(f"{base}.n_items{sfx}", float(g.n), n=g.n, meta=dict(meta)))
    out.append(_mv(f"{base}.depth_max{sfx}", real["depth_max"], nd, "greater", g.n, series=cum, **meta))
    sd = float(nd.std(ddof=1)) if nd.size > 1 else 0.0
    if sd > 1e-12:
        z = (real["depth_max"] - float(nd.mean())) / sd
        mv = MetricValue(f"{base}.depth_vs_random{sfx}", z, n=g.n, null_mean=0.0, null_sd=1.0, z=z,
                         p=float(permutation_p(real["depth_max"], nd, "greater")),
                         meta=dict(meta, depth=real["depth_max"], depth_null_mean=float(nd.mean()),
                                   depth_null_sd=sd, n_null=int(nd.size)))
        out.append(mv)
    else:
        out.append(degenerate(f"{base}.depth_vs_random{sfx}", "varianza nulla del null di profondita'", n=g.n, **meta))
    out.append(_mv(f"{base}.depth_mean{sfx}", real["depth_mean"], nm, "greater", g.n,
                   series=_series(by), **meta))
    rec = float((g.k >= 2).sum()) / g.n
    out.append(MetricValue(f"{base}.recombination{sfx}", rec, n=g.n,
                           note="descrittivo (invariante sotto il null a k fissi)",
                           meta=dict(meta, n_multi=int((g.k >= 2).sum()))))
    if "indep" in real and np.isfinite(real["indep"]):
        out.append(_mv(f"{base}.recombination.independent{sfx}", real["indep"], ni, "two-sided",
                       len(sample), undecided=real.get("undecided", 0), **meta))
    else:
        out.append(degenerate(f"{base}.recombination.independent{sfx}",
                              "nessun item multi-genitore decidibile", n=len(sample), **meta))
    if np.isfinite(real["branching"]):
        out.append(_mv(f"{base}.branching{sfx}", real["branching"], nb, "two-sided", g.n,
                       max_children=real["max_children"], **meta))
    else:
        out.append(degenerate(f"{base}.branching{sfx}", "nessun legame di provenienza valido", n=g.n, **meta))
    out.append(MetricValue(f"{base}.root_fraction{sfx}", n_roots / g.n, n=g.n,
                           note="descrittivo (invariante sotto il null a k fissi)", meta=dict(meta)))
    return out


@metric("cult.provenance", requires=("item",))
def cult_provenance(
    run, rng: np.random.Generator, n_null: int = 200, null_budget: int = 4_000_000,
    by_kind: bool = False, min_items: int = 10, ancestor_cap: int = 5000, max_multi: int = 300,
) -> list[MetricValue]:
    """Provenienza (vedi docstring del modulo). Parametri: n_null (repliche del null di alberi
    casuali), null_budget (tetto di item*repliche), by_kind (ripete per kind), min_items (sotto
    questa soglia: degenerate), ancestor_cap (passi massimi nel confronto di ascendenza),
    max_multi (item multi-genitore campionati per `recombination.independent`)."""
    it = _load_items(run)
    if it.n == 0:
        return [degenerate("cult.n_items", "nessun item", n=0)]
    out = _prov_metrics(_build_graph(it), "", rng, n_null, null_budget, ancestor_cap, max_multi, min_items)
    if it.n_dup:
        for m in out:
            m.meta["duplicate_ids"] = it.n_dup
    if by_kind:
        for kind in sorted(set(it.kind.tolist())):
            sel = it.kind == kind
            out += _prov_metrics(_build_graph(it, sel), kind, rng, n_null, null_budget,
                                 ancestor_cap, max_multi, min_items)
    return out


# ----------------------------------------------------------------------------------------
# retention
# ----------------------------------------------------------------------------------------
def _kaplan_meier(dur: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stimatore di Kaplan-Meier. Ritorna (tempi distinti degli eventi, S(t) subito dopo)."""
    dur = np.asarray(dur, dtype=float)
    obs = np.asarray(observed, dtype=bool)
    order = np.argsort(dur, kind="stable")
    dur, obs = dur[order], obs[order]
    n = dur.size
    times = np.unique(dur[obs])
    if times.size == 0:
        return times, np.array([])
    lo = np.searchsorted(dur, times, side="left")          # a rischio: dur >= t
    at_risk = n - lo
    d = np.bincount(np.searchsorted(times, dur[obs]), minlength=times.size)
    return times, np.cumprod(1.0 - d / at_risk)


def _km_median(dur: np.ndarray, observed: np.ndarray) -> float | None:
    times, s = _kaplan_meier(dur, observed)
    if times.size == 0:
        return None
    hit = np.flatnonzero(s <= 0.5)
    return float(times[hit[0]]) if hit.size else None


@dataclass
class _Uses:
    item: np.ndarray
    agent: np.ndarray
    t: np.ndarray
    gen: np.ndarray
    n_unknown_item: int = 0
    n_before_creation: int = 0


def _collect_uses(run, it: _Items, uses: tuple[str, ...]) -> _Uses:
    a_item, a_ag, a_t, a_g = [], [], [], []
    unk = bef = 0
    for e in run.events("item_use"):
        if e["use"] not in uses:
            continue
        p = it.pos.get(int(e["item"]))
        if p is None:
            unk += 1
            continue
        if e["t"] < it.t[p]:
            bef += 1
            continue
        a_item.append(p); a_ag.append(int(e["agent"])); a_t.append(int(e["t"])); a_g.append(int(e["gen"]))
    return _Uses(np.array(a_item, dtype=np.int64), np.array(a_ag, dtype=np.int64),
                 np.array(a_t, dtype=np.int64), np.array(a_g, dtype=np.int64), unk, bef)


def _within_group_perm(rng: np.random.Generator, groups: list[np.ndarray], n: int) -> np.ndarray:
    perm = np.arange(n)
    for idx in groups:
        if idx.size > 1:
            perm[idx] = rng.permutation(idx)
    return perm


def _time_blocks(t: np.ndarray, gen: np.ndarray | None, block: int) -> list[np.ndarray]:
    """Gruppi di eventi consecutivi nel tempo (entro la stessa `gen` se data), di <= `block` eventi."""
    out: list[np.ndarray] = []
    labels = [None] if gen is None else list(np.unique(gen))
    for lb in labels:
        ix = np.arange(t.size) if lb is None else np.flatnonzero(gen == lb)
        ix = ix[np.argsort(t[ix], kind="stable")]
        if ix.size == 0:
            continue
        out += [c for c in np.array_split(ix, max(1, int(math.ceil(ix.size / max(block, 2)))))]
    return out


def _half_life(it: _Items, u: _Uses, t_end: int, censor_frac: float, t0: int,
               include_unused: bool) -> tuple[np.ndarray, np.ndarray]:
    """(durate, osservato) per item; osservato=False se censurato a fine run."""
    n = it.n
    last = np.full(n, -1, dtype=np.int64)
    np.maximum.at(last, u.item, u.t)
    used = last >= 0
    grace = censor_frac * max(t_end - t0, 1)
    dur = np.where(used, last - it.t, 0).astype(float)
    cens = used & ((t_end - last) <= grace)
    dur = np.where(cens, t_end - it.t, dur)
    keep = used.copy()
    if include_unused:
        unused = ~used
        cens_un = unused & ((t_end - it.t) <= grace)
        dur = np.where(cens_un, t_end - it.t, dur)
        cens = cens | cens_un
        keep = np.ones(n, dtype=bool)
    return dur[keep], ~cens[keep]


@metric("cult.retention", requires=("item", "item_use"))
def cult_retention(
    run, rng: np.random.Generator, n_null: int = 200, uses: tuple[str, ...] = USES_DEFAULT,
    permute_within_gen: bool = True, censor_frac: float = 0.05, include_unused: bool = False,
    lag: int = 2, user_gen: str = "event", min_items_gen: int = 3, min_uses: int = 20,
    perm_block: int = 50,
) -> list[MetricValue]:
    """Ritenzione culturale (vedi docstring del modulo). Parametri: n_null; uses (tipi d'uso
    contati); permute_within_gen (il null permuta gli utilizzatori entro la gen dell'evento);
    censor_frac (frazione finale del run entro cui l'ultimo uso e' censurato); include_unused
    (item mai usati come eventi di durata 0); lag (g -> g+lag); user_gen ('event'|'birth');
    min_items_gen (item minimi per generazione in cross_gen_use); min_uses (usi minimi);
    perm_block (numero massimo di eventi d'uso consecutivi nel tempo entro cui si permutano gli
    utilizzatori per il null di post_mortem_use: tiene l'utilizzatore permutato vivo (circa)
    allo stesso istante; piu' piccolo = null piu' fedele alla demografia, meno permutazioni)."""
    it = _load_items(run)
    u = _collect_uses(run, it, tuple(uses))
    nu = int(u.item.size)
    base_meta = dict(n_uses=nu, n_unknown_item=u.n_unknown_item, n_before_creation=u.n_before_creation)
    if nu < min_uses:
        return [degenerate(f"cult.{x}", f"meno di {min_uses} usi validi", n=nu, **base_meta)
                for x in ("post_mortem_use", "post_mortem_use.any", "half_life", "cross_gen_use")]
    birth, birth_gen, death = _life_maps(run)
    t0, t_end, _ = _run_span(run)
    out: list[MetricValue] = []

    # --- post mortem ---------------------------------------------------------------
    if not birth or not death:
        why = "eventi death assenti" if not death else "eventi birth assenti"
        out.append(degenerate("cult.post_mortem_use", why, n=nu, **base_meta))
        out.append(degenerate("cult.post_mortem_use.any", why, n=nu, **base_meta))
    else:
        inf = np.inf
        d_creator = np.array([death.get(int(c), inf) for c in it.creator[u.item]], dtype=float)
        tu = u.t.astype(float)
        after = tu > d_creator
        b_user = np.array([birth.get(int(a), np.nan) for a in u.agent], dtype=float)
        n_unk_birth = int(np.isnan(b_user).sum())
        dead = np.isfinite(d_creator)

        def stat(bu: np.ndarray) -> tuple[float, float]:
            strict = after & (bu > d_creator)  # NaN > x e' False
            return float(strict.mean()), float(after.mean())

        v_strict, v_any = stat(b_user)
        groups = _time_blocks(u.t, u.gen if permute_within_gen else None, perm_block)
        ns, na = np.empty(n_null), np.empty(n_null)
        for r in range(n_null):
            perm = _within_group_perm(rng, groups, nu)
            ns[r], na[r] = stat(b_user[perm])
        meta = dict(base_meta, n_unknown_birth=n_unk_birth, creator_dead_fraction=float(after.mean()),
                    creator_ever_dead_fraction=float(dead.mean()), perm_block=perm_block,
                    permute_within_gen=permute_within_gen)
        if after.any():
            # usi compiuti quando il creatore e' GIA' morto: toglie la finestra d'opportunita'
            meta["value_among_dead_creators"] = float((after & (b_user > d_creator))[after].mean())
        by: dict[int, list[float]] = {}
        for g, s in zip(u.gen, after & (b_user > d_creator)):
            by.setdefault(int(g), []).append(float(s))
        out.append(_mv("cult.post_mortem_use", v_strict, ns, "greater", nu, series=_series(by), **meta))
        out.append(_mv("cult.post_mortem_use.any", v_any, na, "greater", nu, **meta))

    # --- half life -----------------------------------------------------------------
    dur, obs = _half_life(it, u, t_end, censor_frac, t0, include_unused)
    if dur.size < 5 or obs.sum() < 3:
        out.append(degenerate("cult.half_life", "troppo pochi item con ultimo uso osservato",
                              n=int(dur.size), n_observed=int(obs.sum()), **base_meta))
    else:
        med = _km_median(dur, obs)
        times, surv = _kaplan_meier(dur, obs)
        kmeta = dict(base_meta, n_items_used=int(dur.size), n_censored=int((~obs).sum()),
                     km_min_survival=float(surv.min()) if surv.size else 1.0,
                     km_last_event_time=float(times.max()) if times.size else None,
                     include_unused=include_unused)
        if med is None:
            out.append(degenerate("cult.half_life", "mediana di Kaplan-Meier non raggiunta (dati censurati)",
                                  n=int(dur.size), **kmeta))
        else:
            # null: stesso numero di usi per item, tempi uniformi in [creazione, fine run]
            cnt = np.bincount(u.item, minlength=it.n)
            idx = np.flatnonzero(cnt > 0) if not include_unused else np.arange(it.n)
            cnt_i = np.maximum(cnt[idx], 1)
            tc = it.t[idx].astype(float)
            grace = censor_frac * max(t_end - t0, 1)
            nulls = []
            for _ in range(n_null):
                last = tc + (t_end - tc) * rng.random(idx.size) ** (1.0 / cnt_i)
                cens = (t_end - last) <= grace
                d_n = np.where(cens, t_end - tc, last - tc)
                m = _km_median(d_n, ~cens)
                if m is not None:
                    nulls.append(m)
            kmeta["null_median_reached"] = len(nulls)
            out.append(_mv("cult.half_life", med, np.asarray(nulls) if len(nulls) >= 2 else None,
                           "two-sided", int(dur.size), **kmeta))

    # --- uso cross-generazionale -------------------------------------------------------
    if user_gen == "birth":
        lab = np.array([birth_gen.get(int(a), -1) for a in u.agent], dtype=np.int64)
        keep = lab >= 0
    elif user_gen == "event":
        lab, keep = u.gen.copy(), np.ones(nu, dtype=bool)
    else:
        raise ValueError("user_gen deve essere 'event' o 'birth'")
    gens_run = set(run.generations())
    gens_items = {int(g): np.flatnonzero(it.gen == g) for g in np.unique(it.gen)}
    targets = [g for g, ix in gens_items.items() if ix.size >= min_items_gen and (g + lag) in gens_run]
    if not targets or keep.sum() < min_uses:
        out.append(degenerate("cult.cross_gen_use", "nessuna generazione con item e con g+lag osservata",
                              n=int(keep.sum()), lag=lag, **base_meta))
    else:
        ui, ul, ut = u.item[keep], lab[keep], u.t[keep]
        n_it = it.n
        # null: ogni evento d'uso ri-sceglie l'item UNIFORMEMENTE tra quelli gia' creati a quell'istante
        # (mantiene tempi ed etichette; rispetta il vincolo "usato dopo la creazione", che permutare le
        # etichette di generazione violerebbe). Pesare per la popolarita' osservata amplificherebbe il
        # rumore di campionamento dei conteggi (copertura sotto-stimata nel null => falsi positivi)
        t_order = np.argsort(it.t, kind="stable")
        ct_sorted = it.t[t_order]
        n_avail = np.searchsorted(ct_sorted, ut, side="right")

        def cross(labels: np.ndarray, items: np.ndarray) -> dict[int, float]:
            keys = np.unique(labels * n_it + items)
            res = {}
            for g in targets:
                ix = gens_items[g]
                res[g] = float(np.isin((g + lag) * n_it + ix, keys).mean())
            return res

        ser = cross(ul, ui)
        val = float(np.mean(list(ser.values())))
        def redraw() -> np.ndarray:
            return t_order[np.minimum((rng.random(ui.size) * n_avail).astype(np.int64),
                                      np.maximum(n_avail - 1, 0))]

        nulls = np.array([np.mean(list(cross(ul, redraw()).values())) for _ in range(n_null)])
        out.append(_mv("cult.cross_gen_use", val, nulls, "greater", int(keep.sum()), series=ser,
                       lag=lag, user_gen=user_gen, **base_meta))
    return out


# ----------------------------------------------------------------------------------------
# fedelta' di trasmissione
# ----------------------------------------------------------------------------------------
@metric("cult.fidelity", requires=("item",))
def cult_fidelity(
    run, rng: np.random.Generator, n_null: int = 200, max_pairs: int = 20000,
    null_scope: str = "same_gen", innovation_q: float = 5.0, min_pairs: int = 20,
) -> list[MetricValue]:
    """Fedelta' di trasmissione (vedi docstring del modulo). Parametri: n_null; max_pairs
    (coppie genitore-figlio campionate); null_scope ('same_gen' | 'earlier'); innovation_q
    (un figlio e' innovazione se la sua migliore similarita' coi genitori non supera il percentile 100-innovation_q del null); min_pairs (minimo di coppie)."""
    if null_scope not in ("same_gen", "earlier"):
        raise ValueError("null_scope deve essere 'same_gen' o 'earlier'")
    it = _load_items(run)
    X = _load_vecs(run, it)
    if X is None:
        return [degenerate("cult.fidelity.mean", "nessun item con vec", n=0),
                degenerate("cult.innovation_rate", "nessun item con vec", n=0)]
    nrm = np.linalg.norm(X, axis=1)
    ok = np.isfinite(nrm) & (nrm > 1e-12)
    U = np.zeros_like(X)
    U[ok] = X[ok] / nrm[ok, None]
    g = _build_graph(it)
    child = np.repeat(np.arange(g.n), g.k)
    parent = np.asarray(g.flat, dtype=np.int64)
    m = ok[child] & ok[parent]
    child, parent = child[m], parent[m]
    n_pairs_all = int(child.size)
    if n_pairs_all > max_pairs:
        sel = np.sort(rng.choice(n_pairs_all, size=max_pairs, replace=False))
        child, parent = child[sel], parent[sel]
    P = int(child.size)
    names = ("cult.fidelity.mean", "cult.innovation_rate")
    if P < min_pairs:
        return [degenerate(x, f"meno di {min_pairs} coppie genitore-figlio con vec", n=P) for x in names]
    sims = np.einsum("ij,ij->i", U[child], U[parent])

    # pool di candidati per il null
    kind, gen = it.kind, it.gen
    pools: dict[Any, np.ndarray] = {}
    gid = np.empty(P, dtype=np.int64)
    key_id: dict[Any, int] = {}
    for j in range(P):
        key = (kind[parent[j]], gen[parent[j]]) if null_scope == "same_gen" else kind[parent[j]]
        if key not in key_id:
            key_id[key] = len(key_id)
            if null_scope == "same_gen":
                pools[key] = np.flatnonzero((kind == key[0]) & (gen == key[1]) & ok)
            else:
                pools[key] = np.flatnonzero((kind == key) & ok)
        gid[j] = key_id[key]
    nsim = np.full((n_null, P), np.nan)
    for key, arr in pools.items():
        cols = np.flatnonzero(gid == key_id[key])
        par_rank = np.searchsorted(arr, parent[cols])
        if null_scope == "earlier":
            hi = np.searchsorted(arr, child[cols])           # candidati: posizione < figlio
            par_in = par_rank < hi
            size = hi - par_in.astype(int)
        else:
            hi = np.full(cols.size, arr.size)
            size = hi - 1                                    # il genitore e' nel pool
        valid = size >= 1
        if not valid.any():
            continue
        cc = cols[valid]
        sz = size[valid]
        pr = par_rank[valid]
        d_dim = U.shape[1]
        step = max(1, int(4_000_000 // max(cc.size * d_dim, 1)))
        for r0 in range(0, n_null, step):
            nr = min(step, n_null - r0)
            cand = np.zeros((nr, cc.size), dtype=np.int64)
            bad = np.ones((nr, cc.size), dtype=bool)
            for _ in range(8):                               # ripesca se esce il figlio stesso
                r = np.floor(rng.random((nr, cc.size)) * sz).astype(np.int64)
                r = r + (r >= pr)
                new = arr[np.minimum(r, arr.size - 1)]
                cand = np.where(bad, new, cand)
                bad = cand == child[cc]
                if not bad.any():
                    break
            s = np.einsum("rcj,cj->rc", U[cand], U[child[cc]])
            s[bad] = np.nan
            nsim[r0:r0 + nr][:, cc] = s
    fin = np.isfinite(nsim)
    cnt_fin = fin.sum(axis=1)
    null_mean = np.where(cnt_fin > 0, np.where(fin, nsim, 0.0).sum(axis=1) / np.maximum(cnt_fin, 1), np.nan)
    fid = float(sims.mean())

    # per figlio: migliore similarita' tra i genitori
    order = np.argsort(child, kind="stable")
    ch_s, sims_s = child[order], sims[order]
    starts = np.flatnonzero(np.r_[True, ch_s[1:] != ch_s[:-1]])
    best = np.maximum.reduceat(sims_s, starts)
    child_ids = ch_s[starts]
    nsim_s = nsim[:, order]
    nbest = np.fmax.reduceat(nsim_s, starts, axis=1)
    thr = float(np.nanpercentile(nbest, 100.0 - innovation_q)) if np.isfinite(nbest).any() else float("nan")
    meta = dict(n_pairs=P, n_pairs_total=n_pairs_all, n_children=int(child_ids.size), null_scope=null_scope,
                innovation_threshold=_fin(thr))
    by_f: dict[int, list[float]] = {}
    for c, s in zip(child[order], sims_s):
        by_f.setdefault(int(it.gen[c]), []).append(float(s))
    out = [_mv("cult.fidelity.mean", fid, null_mean, "greater", P, series=_series(by_f), **meta)]
    if not np.isfinite(thr):
        out.append(degenerate("cult.innovation_rate", "null di similarita' non disponibile", n=int(child_ids.size), **meta))
    else:
        innov = best < thr
        rate = float(innov.mean())
        valid_n = np.isfinite(nbest)
        null_rate = np.array([float((nbest[r][valid_n[r]] < thr).mean()) if valid_n[r].any() else np.nan
                              for r in range(n_null)])
        by_i: dict[int, list[float]] = {}
        for c, s in zip(child_ids, innov):
            by_i.setdefault(int(it.gen[c]), []).append(float(s))
        out.append(_mv("cult.innovation_rate", rate, null_rate, "two-sided", int(child_ids.size),
                       series=_series(by_i), **meta))
    return out


# ----------------------------------------------------------------------------------------
# novelty / learnability (Hughes et al. 2024)
# ----------------------------------------------------------------------------------------
def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2 or not np.isfinite(y).all() or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    rx, ry = sps.rankdata(x), sps.rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float(rx @ rx) * float(ry @ ry))
    return float(rx @ ry / den) if den > 0 else float("nan")


def _gauss_loss(Ztr: np.ndarray, Zev: np.ndarray, ridge: float) -> np.ndarray:
    k = Ztr.shape[1]
    mu = Ztr.mean(axis=0)
    cov, _ = ledoit_wolf(Ztr)
    cov = np.atleast_2d(cov)
    cov = cov + (ridge * np.trace(cov) / k + 1e-12) * np.eye(k)
    _, logdet = np.linalg.slogdet(cov)
    d = Zev - mu
    maha = np.einsum("ij,ij->i", d @ np.linalg.inv(cov), d)
    return 0.5 * (k * math.log(2 * math.pi) + logdet + maha)


def _knn_loss(Ztr: np.ndarray, Zev: np.ndarray, k: int, eps: float) -> np.ndarray:
    """NLL di un item di valutazione sotto la stima di densita' k-NN (Kozachenko-Leonenko):
    -log p(x) = d*log r_k(x) + log V_d + psi(n) - psi(k), con r_k distanza dal k-esimo vicino nel
    training. La correzione psi(n) rende la perdita (quasi) non distorta rispetto a n: con dati
    stazionari il valore atteso e' piatto in n. La semplice distanza r_k, invece, e' monotona
    decrescente nel training annidato per costruzione (learnability = 1 sempre, anche sotto il
    null: test vuoto)."""
    n, d = Ztr.shape
    kk = min(k, n)
    dist, _ = cKDTree(Ztr).query(Zev, k=kk)
    r = np.maximum(dist if kk == 1 else dist[:, -1], eps)
    log_vd = 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1.0)
    return d * np.log(r) + log_vd + float(digamma(n)) - float(digamma(kk))


def _loss_matrix(obs: str, Zg: np.ndarray, Zk: np.ndarray, lab: np.ndarray, m: int, knn_k: int,
                 ridge: float, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """(L, S): L[g, G] = perdita media su G dell'osservatore addestrato su <= g; S[g, G] = sd delle
    perdite per item (scala per standardizzare i guadagni)."""
    L = np.full((m, m), np.nan)
    S = np.full((m, m), np.nan)
    for g in range(m - 1):
        tr, ev = lab <= g, lab > g
        if obs == "gauss":
            loss = _gauss_loss(Zg[tr], Zg[ev], ridge)
        else:
            loss = _knn_loss(Zk[tr], Zk[ev], knn_k, eps)
        lev = lab[ev]
        cnt = np.bincount(lev, minlength=m)
        sums = np.bincount(lev, weights=loss, minlength=m)
        sq = np.bincount(lev, weights=loss * loss, minlength=m)
        for G in range(g + 1, m):
            mean = sums[G] / cnt[G]
            L[g, G] = mean
            S[g, G] = math.sqrt(max(sq[G] / cnt[G] - mean * mean, 0.0)) if cnt[G] > 1 else float("nan")
    return L, S


def _nov_learn(L: np.ndarray, S: np.ndarray, min_points: int
               ) -> tuple[float, float, dict[int, float], dict[int, float], float, float]:
    """(novelty, learnability, righe, colonne, guadagno_novelty, guadagno_learnability).
    I guadagni sono differenze di perdita standardizzate con la sd per item (statistica continua usata
    SOLO per spezzare i pareggi del Spearman nel p di permutazione, vedi docstring del modulo)."""
    m = L.shape[0]
    rows, cols = {}, {}
    gn, gl = [], []
    for g in range(m - 1):
        Gs = np.arange(g + 1, m)
        if Gs.size >= min_points:
            r = _spearman(Gs, L[g, Gs])
            if np.isfinite(r):
                rows[g] = r
                sc = float(np.nanmean(S[g, Gs]))
                if sc > 1e-12:
                    gn.append((L[g, Gs[-1]] - L[g, Gs[0]]) / sc)
    for G in range(1, m):
        gs = np.arange(0, G)
        if gs.size >= min_points:
            r = _spearman(gs, L[gs, G])
            if np.isfinite(r):
                cols[G] = -r
                sc = float(np.nanmean(S[gs, G]))
                if sc > 1e-12:
                    gl.append((L[gs[0], G] - L[gs[-1], G]) / sc)
    nov = float(np.mean(list(rows.values()))) if rows else float("nan")
    lea = float(np.mean(list(cols.values()))) if cols else float("nan")
    return nov, lea, rows, cols, (float(np.mean(gn)) if gn else 0.0), (float(np.mean(gl)) if gl else 0.0)


def _tb(rho: float, gain: float) -> float:
    """Statistica composta: rho con i pareggi spezzati (per ordine lessicografico) dal guadagno."""
    return rho + 1e-7 * math.atan(gain) / (math.pi / 2) if math.isfinite(rho) else float("nan")


@metric("cult.novelty", requires=("item",))
def cult_novelty(
    run, rng: np.random.Generator, observers: tuple[str, ...] = ("gauss", "knn"), n_perm: int = 100,
    min_items: int = 20, max_items_per_gen: int = 200, max_gens: int = 20, pca_dim: int = 5,
    knn_k: int = 5, ridge: float = 1e-6, min_points: int = 2, alpha: float = 0.05,
    require: str = "all", knn_dim: int = 8,
) -> list[MetricValue]:
    """Novelty/learnability alla Hughes et al. (vedi docstring del modulo). Parametri:
    observers ('gauss', 'knn'); n_perm (permutazioni delle etichette di generazione); min_items
    (item con vec minimi per generazione eleggibile); max_items_per_gen, max_gens
    (sottocampionamento); pca_dim (dimensione del sottospazio dell'osservatore gaussiano);
    knn_k; knn_dim (dimensione PCA dello spazio dell'osservatore k-NN); ridge (regolarizzazione
    relativa della covarianza); min_points (punti minimi per una
    correlazione di riga/colonna); alpha (soglia di significativita' di open_ended);
    require ('all' | 'any': osservatori che devono dichiarare open-endedness)."""
    names = [f"cult.{k}.{o}" for o in observers for k in ("novelty", "learnability")] + ["cult.open_ended"]

    def all_deg(why: str, **meta: Any) -> list[MetricValue]:
        return [degenerate(x, why, **meta) for x in names]

    for o in observers:
        if o not in ("gauss", "knn"):
            raise ValueError(f"osservatore sconosciuto: {o}")
    it = _load_items(run)
    X = _load_vecs(run, it)
    if X is None:
        return all_deg("nessun item con vec")
    ok = np.isfinite(X).all(axis=1)
    gens = [int(g) for g in np.unique(it.gen[ok]) if (it.gen[ok] == g).sum() >= min_items]
    if len(gens) < 3:
        return all_deg(f"servono >= 3 generazioni con >= {min_items} item con vec (trovate {len(gens)})",
                       n=int(ok.sum()))
    if len(gens) > max_gens:
        gens = sorted({gens[i] for i in np.linspace(0, len(gens) - 1, max_gens).round().astype(int)})
    idx_l, lab_l = [], []
    for r, g in enumerate(gens):
        ix = np.flatnonzero(ok & (it.gen == g))
        if ix.size > max_items_per_gen:
            ix = np.sort(rng.choice(ix, size=max_items_per_gen, replace=False))
        idx_l.append(ix)
        lab_l.append(np.full(ix.size, r))
    idx, lab = np.concatenate(idx_l), np.concatenate(lab_l)
    Xs = X[idx]
    m = len(gens)
    # sottospazio PCA fisso (comune a tutti gli osservatori e al null)
    Xc = Xs - Xs.mean(axis=0)
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    if sv.size == 0 or sv[0] <= 1e-10:
        return all_deg("varianza nulla: tutti gli item sono identici", n=int(idx.size))
    rank = int((sv > 1e-9 * sv[0]).sum())
    kdim = max(1, min(pca_dim, rank, int(min(np.bincount(lab))) - 1))
    kk_dim = max(1, min(knn_dim, rank))
    Zk = Xc @ Vt[:kk_dim].T
    Z = Zk[:, :kdim]
    eps = 1e-9 * float(sv[0]) / math.sqrt(max(idx.size, 1))
    nm = {"gauss": "gauss", "knn": "knn"}
    obs_res: dict[str, tuple] = {}
    for o in observers:
        L, S = _loss_matrix(o, Z, Zk, lab, m, knn_k, ridge, eps)
        obs_res[o] = (*_nov_learn(L, S, min_points), L)
    null_nov = {o: np.empty(n_perm) for o in observers}
    null_lea = {o: np.empty(n_perm) for o in observers}
    null_nov_tb = {o: np.empty(n_perm) for o in observers}
    null_lea_tb = {o: np.empty(n_perm) for o in observers}
    for r in range(n_perm):
        pl = rng.permutation(lab)
        for o in observers:
            Lp, Sp = _loss_matrix(o, Z, Zk, pl, m, knn_k, ridge, eps)
            n_, l_, _, _, gn_, gl_ = _nov_learn(Lp, Sp, min_points)
            null_nov[o][r], null_lea[o][r] = n_, l_
            null_nov_tb[o][r], null_lea_tb[o][r] = _tb(n_, gn_), _tb(l_, gl_)
    out: list[MetricValue] = []
    decl: dict[str, bool] = {}
    base = dict(generations=gens, n_items=int(idx.size), pca_dim=kdim, knn_dim=kk_dim, n_perm=n_perm)
    for o in observers:
        nov, lea, rows, cols, gain_n, gain_l, L = obs_res[o]
        meta = dict(base, L=np.round(L, 4).tolist())
        mn = _mv(f"cult.novelty.{nm[o]}", nov, null_nov[o], "greater", int(idx.size),
                 series={gens[g]: v for g, v in rows.items()}, gain_std=gain_n, **meta)
        ml = _mv(f"cult.learnability.{nm[o]}", lea, null_lea[o], "greater", int(idx.size),
                 series={gens[g]: v for g, v in cols.items()}, gain_std=gain_l, **meta)
        for mv, tb, tbn in ((mn, _tb(nov, gain_n), null_nov_tb[o]), (ml, _tb(lea, gain_l), null_lea_tb[o])):
            tbn = tbn[np.isfinite(tbn)]
            if mv.value is not None and np.isfinite(tb) and tbn.size >= 2:
                mv.p = float(permutation_p(tb, tbn, "greater"))
        out += [mn, ml]
        decl[o] = bool(mn.value is not None and ml.value is not None and mn.value > 0 and ml.value > 0
                       and mn.p is not None and ml.p is not None and mn.p < alpha and ml.p < alpha)
    flags = list(decl.values())
    claim = all(flags) if require == "all" else any(flags)
    if all(x.status != "ok" for x in out):
        out.append(degenerate("cult.open_ended", "novelty/learnability non calcolabili", n=int(idx.size), **base))
    else:
        out.append(MetricValue("cult.open_ended", 1.0 if claim else 0.0, n=int(idx.size),
                               meta=dict(base, per_observer=decl, alpha=alpha, require=require)))
    return out


# ----------------------------------------------------------------------------------------
# ratchet
# ----------------------------------------------------------------------------------------
def _theil_sen(y: np.ndarray) -> float:
    i, j = np.triu_indices(y.size, 1)
    return float(np.median((y[j] - y[i]) / (j - i)))


def _longest_increase_run(y: np.ndarray) -> int:
    best = cur = 0
    for a, b in zip(y[:-1], y[1:]):
        cur = cur + 1 if b > a else 0
        best = max(best, cur)
    return best


@metric("cult.ratchet", requires=("item", "item_eval"))
def cult_ratchet(
    run, rng: np.random.Generator, n_perm: int = 500, evaluator: str | None = None,
    min_gens: int = 3,
) -> list[MetricValue]:
    """Serie del ratchet (vedi docstring del modulo: il claim richiede il confronto tra
    condizioni). Parametri: n_perm (permutazioni delle etichette di generazione); evaluator
    (filtra gli item_eval per evaluator; None = tutti, mediati per item); min_gens (generazioni
    minime con item valutati)."""
    names = ("cult.ratchet.max", "cult.ratchet.median", "cult.ratchet.max_slope", "cult.ratchet.monotone_gens")
    it = _load_items(run)
    sc: dict[int, list[float]] = {}
    for e in run.events("item_eval"):
        if evaluator is not None and e.get("evaluator") != evaluator:
            continue
        p = it.pos.get(int(e["item"]))
        if p is not None:
            sc.setdefault(p, []).append(float(e["score"]))
    pos = np.array(sorted(sc), dtype=np.int64)
    if pos.size == 0:
        return [degenerate(x, "nessun item_eval collegato a un item", n=0) for x in names]
    score = np.array([np.mean(sc[p]) for p in pos])
    gen = it.gen[pos]
    ug = np.unique(gen)
    if ug.size < min_gens:
        return [degenerate(x, f"servono >= {min_gens} generazioni con item valutati (trovate {ug.size})",
                           n=int(pos.size)) for x in names]
    order = np.argsort(gen, kind="stable")
    gen_s, score_s = gen[order], score[order]
    starts = np.flatnonzero(np.r_[True, gen_s[1:] != gen_s[:-1]])

    def series_of(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mx = np.maximum.reduceat(s, starts)
        md = np.array([np.median(c) for c in np.split(s, starts[1:])])
        return mx, md

    mx, md = series_of(score_s)
    ser_max = {int(g): float(v) for g, v in zip(ug, mx)}
    ser_med = {int(g): float(v) for g, v in zip(ug, md)}
    tau, mkp, _ = mann_kendall(mx)
    slope, mono, gain = _theil_sen(mx), _longest_increase_run(mx), float(mx[-1] - mx[0])
    gain_med = float(md[-1] - md[0])
    ns, nm_, ng, ngm = (np.empty(n_perm) for _ in range(4))
    for r in range(n_perm):
        pm, pd = series_of(rng.permutation(score_s))
        ns[r], nm_[r], ng[r], ngm[r] = _theil_sen(pm), _longest_increase_run(pm), pm[-1] - pm[0], pd[-1] - pd[0]
    meta = dict(n_items=int(pos.size), n_gens=int(ug.size), items_per_gen=np.diff(np.r_[starts, gen_s.size]).tolist())
    return [
        _mv("cult.ratchet.max", gain, ng, "greater", int(pos.size), series=ser_max, **meta),
        _mv("cult.ratchet.median", gain_med, ngm, "greater", int(pos.size), series=ser_med, **meta),
        _mv("cult.ratchet.max_slope", slope, ns, "greater", int(pos.size), series=ser_max,
            tau=_fin(tau), mk_p=_fin(mkp), **meta),
        _mv("cult.ratchet.monotone_gens", float(mono), nm_, "greater", int(pos.size), series=ser_max, **meta),
    ]


# ----------------------------------------------------------------------------------------
# strumenti
# ----------------------------------------------------------------------------------------
@metric("tool.use", requires=("item", "item_use"))
def tool_use(
    run, rng: np.random.Generator, n_null: int = 500, n_boot: int = 2000, cluster: bool = True,
    min_n: int = 5, min_tools: int = 3, ancestor_cap: int = 5000,
) -> list[MetricValue]:
    """Uso di strumenti (vedi docstring del modulo). Parametri: n_null (repliche dei null);
    n_boot (bootstrap dell'IC di reward_gain); cluster (bootstrap e inversione di segno per
    agente invece che per uso); min_n (usi minimi con reward_delta noto); min_tools (strumenti
    minimi per chain_depth); ancestor_cap (passi massimi del confronto di ascendenza)."""
    names = ("tool.use_rate", "tool.reward_gain", "tool.chain_depth", "tool.adoption")
    it = _load_items(run)
    is_tool_item = it.kind == "tool"
    ev = []
    unk = 0
    for e in run.events("item_use"):
        p = it.pos.get(int(e["item"]))
        if p is None:
            unk += 1
            if e["use"] == "tool":
                ev.append((e, -1))
            continue
        if is_tool_item[p] or e["use"] == "tool":
            ev.append((e, p))
    out: list[MetricValue] = []
    t0, t_end, gspan = _run_span(run)
    if not ev:
        out += [degenerate(x, "nessun uso di strumenti", n=0, n_unknown_item=unk)
                for x in ("tool.use_rate", "tool.reward_gain", "tool.adoption")]
    else:
        nU = len(ev)
        span = max(t_end - t0 + 1, 1)
        by_g: dict[int, int] = {}
        for e, _ in ev:
            by_g[e["gen"]] = by_g.get(e["gen"], 0) + 1
        ser = {int(g): 1000.0 * c / max(gspan[g][1] - gspan[g][0] + 1, 1) for g, c in sorted(by_g.items())}
        birth, birth_gen, death = _life_maps(run)
        meta = dict(n_uses=nU, n_unknown_item=unk, span_ticks=span)
        if birth:
            at = sum(max(min(death.get(a, t_end), t_end) - b, 0) for a, b in birth.items())
            if at > 0:
                meta["per_1000_agent_ticks"] = 1000.0 * nU / at
        out.append(MetricValue("tool.use_rate", 1000.0 * nU / span, n=nU, series=ser,
                               note="descrittivo: nessun null (confronto con agenti casuali tra condizioni)",
                               meta=meta))
        # reward gain
        rd = [(int(e["agent"]), float(e["reward_delta"]), e["gen"]) for e, _ in ev
              if e.get("reward_delta") is not None]
        if len(rd) < min_n:
            out.append(degenerate("tool.reward_gain", f"meno di {min_n} usi con reward_delta noto", n=len(rd), **meta))
        else:
            ag = np.array([a for a, _, _ in rd])
            dl = np.array([d for _, d, _ in rd])
            if cluster and np.unique(ag).size >= 2:
                ua, inv = np.unique(ag, return_inverse=True)
                ssum, scnt = np.bincount(inv, weights=dl), np.bincount(inv).astype(float)
                bi = rng.integers(0, ua.size, size=(n_boot, ua.size))
                boots = ssum[bi].sum(axis=1) / scnt[bi].sum(axis=1)
                sg = rng.choice([-1.0, 1.0], size=(n_null, ua.size))
                nulls = (sg * ssum).sum(axis=1) / scnt.sum()
                unit = "agent"
            else:
                bi = rng.integers(0, dl.size, size=(n_boot, dl.size))
                boots = dl[bi].mean(axis=1)
                nulls = (rng.choice([-1.0, 1.0], size=(n_null, dl.size)) * dl).mean(axis=1)
                unit = "use"
            lo, hi = np.quantile(boots, [0.025, 0.975])
            gb: dict[int, list[float]] = {}
            for _, d, g in rd:
                gb.setdefault(int(g), []).append(d)
            out.append(_mv("tool.reward_gain", float(dl.mean()), nulls, "two-sided", len(rd), series=_series(gb),
                           ci=[float(lo), float(hi)], ci_level=0.95, resample_unit=unit,
                           n_agents=int(np.unique(ag).size), **meta))
        # adozione
        if not birth:
            out.append(degenerate("tool.adoption", "eventi birth assenti", n=nU, **meta))
        else:
            users = {int(e["agent"]) for e, _ in ev}
            born = set(birth)
            adopters = users & born
            N = len(born)
            frac = len(adopters) / N
            nu_ev = sum(1 for e, _ in ev if int(e["agent"]) in born)
            born_arr = np.arange(N)
            nulls = np.array([np.unique(rng.integers(0, N, size=nu_ev)).size / N for _ in range(n_null)]) \
                if nu_ev else None
            coh_n: dict[int, int] = {}
            coh_a: dict[int, int] = {}
            for a, g in birth_gen.items():
                coh_n[g] = coh_n.get(g, 0) + 1
                coh_a[g] = coh_a.get(g, 0) + (1 if a in users else 0)
            out.append(_mv("tool.adoption", frac, nulls, "two-sided", N,
                           series={int(g): coh_a[g] / c for g, c in sorted(coh_n.items())},
                           n_adopters=len(adopters), n_users_without_birth=len(users - born),
                           n_uses_by_born=nu_ev, **meta))
    # catena di strumenti
    sel = is_tool_item
    if int(sel.sum()) < min_tools:
        out.append(degenerate("tool.chain_depth", f"meno di {min_tools} item kind='tool'", n=int(sel.sum())))
    else:
        gr = _build_graph(it, sel)
        full = _prov_metrics(gr, "", rng, min(n_null, 200), 4_000_000, ancestor_cap, 0, min_tools, base="tool")
        cd = next(m for m in full if m.name == "tool.depth_max")
        cd.name = "tool.chain_depth"
        out.append(cd)
    return out
