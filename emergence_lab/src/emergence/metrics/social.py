"""Cooperazione, struttura sociale, divisione del lavoro e benessere (prefissi `coop.`, `dol.`, `welfare.`).

Fonti: note di ricerca 03 (§4 divisione del lavoro, §5 struttura sociale e cooperazione) e 01
(pratiche 3 e 8). Tutti i dati vengono dal log (schema.py); nessuna inferenza con LLM. Dove lo
schema non contiene un dato necessario, la metrica NON lo inventa: e' `degenerate` e il motivo e'
nel campo `note`.

Convenzioni comuni
------------------
* Unita' di replica = il SEED. I p qui sono p ENTRO-RUN contro il null del run (permutazione /
  rewiring), con correzione +1 (Phipson & Smyth). Non sostituiscono il test tra seed del modulo di
  confronto. Stesso log + stesso seed = stessi numeri (tutta la casualita' passa da `rng`).
* "Finestra di generazione" = tutti gli eventi con lo stesso `gen`. Il valore complessivo di una
  metrica per-finestra e' la MEDIA sulle finestre valide; il suo null e' la media delle
  finestre alla b-esima estrazione, cosi' z/p valgono per il valore riportato. `series` = {gen: v}.
* Tempo vissuto di un agente = intervalli tra `state` consecutivi dello stesso agente
  (`reward` di uno state = accumulato dallo state precedente). Il primo intervallo parte dalla
  nascita (`birth.t`) se nota (param `use_birth`), altrimenti il primo state di ogni agente e'
  scartato (numeratore e denominatore). L'intervallo e' attribuito alla generazione dello state
  che lo chiude. Il dolore osservato in uno state e' assunto costante sull'intervallo che chiude
  (discretizzazione: picchi tra due state sfuggono; `welfare.pain_max` e' un minorante).
* Pochi dati o varianza nulla -> `degenerate(...)`. Valori finiti o None.

======================================================================================
FAMIGLIA `coop.outcomes`  (requires: state; peace richiede anche interaction)
======================================================================================
Esiti sociali (Perolat et al. 2018, arXiv 1707.06600) per finestra di generazione.
  coop.efficiency      reward totale / agente-tick vissuti (pooled su tutte le finestre; series
                       per gen). Nessun null (scala della reward arbitraria). ATTENZIONE: U puo'
                       SALIRE PER SFRUTTAMENTO (pochi agenti accumulano, altri perdono): va
                       letta SEMPRE insieme a coop.equality.
  coop.equality        1 - Gini (stats.gini) dei reward cumulati per agente nella finestra
                       (media sulle finestre; se un cumulato e' negativo la distribuzione e'
                       traslata di -min: meta.shifted). Null = i TASSI di reward per intervallo
                       (reward/dt) sono permutati tra gli intervalli della finestra tenendo dt e
                       agente: "il reward non dipende dall'agente" (include il rumore di
                       campionamento e le diverse durate di vita). Due code. meta.equality_rate =
                       stessa misura sui tassi per agente (tolta la differenza di durata di vita).
  coop.sustainability  tempo medio normalizzato dei reward POSITIVI: per agente, media di
                       u = (t_fine_intervallo - inizio osservazione)/(durata osservazione
                       dell'agente nella finestra) sugli intervalli con reward > 0; poi media
                       sugli agenti e sulle finestre. ~0.5 = reward distribuiti uniformemente;
                       > 0.5 = reward concentrati tardi (puo' essere accumulo/hoarding tardivo,
                       Perolat); < 0.5 = esaurimento precoce. Null = reward permutati DENTRO
                       l'agente (due code).
  coop.peace           1 - (interazioni ostili [schema.HOSTILE_KINDS] per agente-tick,
                       normalizzate al MASSIMO tra le finestre). Value = media sulle finestre.
                       Con una sola finestra il massimo e' la finestra stessa (peace = 0
                       per costruzione): degenerate, a meno di dare `peace_ref` (tasso
                       ostile di riferimento: peace = 1 - min(1, tasso/peace_ref)). Se non c'e'
                       alcuna interazione nel run: degenerate. meta.rate_by_gen = tassi grezzi.
Parametri: use_birth (True), n_null (200), min_agents (2), min_agent_ticks (1.0),
peace_ref (None).
Cosa NON dimostrano: U, E, S, P sono descrittive di UN mondo; non dicono che la cooperazione sia
emersa. Equality sale anche se tutti stanno ugualmente male; sustainability e' giocabile con
accumulo tardivo; peace conta solo azioni ostili esplicite dello schema.

======================================================================================
FAMIGLIA `coop.tasks`  (requires: task)
======================================================================================
Compiti del mondo solo/joint.
  coop.joint_success       frazione di joint con success (series per gen; meta: IC di Wilson).
                           Null = etichette joint/solo permutate tra tutti i compiti (dice se il
                           tasso di successo dei joint differisce da quello del pool); due code.
  coop.solo_success        idem per i solo (stesse estrazioni del null).
  coop.joint_payoff_gain   (payoff per partecipante dei joint RIUSCITI) - (payoff per
                           partecipante dei solo; param `solo_scope`: "successful" [default,
                           confronta riusciti con riusciti] | "all"). payoff per partecipante =
                           payoff/len(participants) (`payoff_is_total`=True; False se lo schema del
                           tuo simulatore gia' da' il payoff a testa). meta: IC bootstrap (sui
                           compiti, `n_boot`) ci_lo/ci_hi, medie, guadagno con tutti i solo. Null =
                           etichette joint/solo permutate nel pool dei compiti ammissibili, due
                           code. Series per gen.
  coop.joint_rate          joint per 1000 tick (tick = estensione [min t, max t] degli eventi del
                           run; series per gen sull'estensione della generazione).
Parametri: n_null (500), n_boot (1000), solo_scope, payoff_is_total, min_per_kind (3), ci_alpha.
Cosa NON dimostrano: un guadagno joint > solo puo' venire dalla selezione dei compiti (i joint
sono proposti ai compiti piu' redditizi o agli agenti migliori) e non dalla cooperazione. Servono
la baseline "defect-all" o l'ablazione del simulatore. Il bootstrap e' sui compiti dello stesso
run (non indipendenti): l'IC e' ottimista.

======================================================================================
FAMIGLIA `coop.network`  (requires: interaction)
======================================================================================
Grafo pesato non orientato (modularita', comunita') e orientato (reciprocita') su finestre
CONSECUTIVE NON SOVRAPPOSTE di `window` tick (finestra k = [t0 + k W, t0 + (k+1) W), t0 = primo
tick utile). Pesi per tipo (param `weights`; default gift 1, trade 1, care 1, teach 1, imitate 0.5,
contact 0.1; peso 0 = tipo ignorato; theft/attack/... non entrano mai nel grafo di affiliazione).
Nodi = agenti con almeno un arco nella finestra (gli agenti isolati non sono nel grafo). Una
finestra e' "valida" con >= `min_edges` archi non orientati (default 5) e >= `min_nodes` nodi (4).
Una finestra senza eventi non esiste: due finestre sono "consecutive" solo se adiacenti.
  coop.modularity           modularita' pesata Q di networkx.greedy_modularity_communities,
                            media sulle finestre (series per gen della finestra = gen
                            maggioritaria). I grafi con 16-32 nodi hanno Q ALTA ANCHE A CASO:
                            null = REWIRING che preserva i gradi E le componenti connesse (double edge swap come networkx.double_edge_swap, 5m
                            scambi) con pesi degli archi permutati; z/p (una coda: struttura di
                            comunita' oltre il caso). Value = Q grezza; meta.q_excess = Q - media null.
                            Se ci sono piu' di `max_modularity_windows` (20) finestre valide se ne
                            campionano a caso (rng) quelle per Q e null.
  coop.edge_persistence     P(arco in w+1 | arco in w) (archi non orientati, peso >= min_edge_weight),
                            pooled sulle coppie adiacenti con >= min_edges archi in w. Null = i
                            nodi della finestra w+1 sono ripermutati a caso nell'insieme degli
                            agenti attivi in w o w+1 (la struttura di w+1 resta, l'identita' si
                            rompe): esclude "il grafo e' denso" e "ci sono hub".
  coop.community_persistence NMI medio (info-like, sqrt) tra le partizioni (greedy modularity) di
                            finestre consecutive sugli agenti in comune (>= `min_common` = 6; se
                            una delle due partizioni ristretta ha una sola comunita' la coppia e'
                            scartata, meta.n_pairs_single_community). Null = etichette della
                            finestra w+1 permutate tra gli agenti in comune.
  coop.reciprocity          correlazione di Pearson, sulle coppie ordinate (i,j) di agenti attivi
                            in entrambe le finestre, tra il flusso i->j in w e j->i in w+1
                            (flussi = somma dei pesi), pooled sulle coppie adiacenti (>= 4 agenti
                            in comune). Null = le destinazioni di ogni agente j in w+1 sono
                            permutate (tiene l'attivita' in uscita di ogni agente). Una coda.
                            Non separa la reciprocita' DIREZIONALE dalla semplice stabilita' di
                            relazioni simmetriche (i<->j amici in entrambe le finestre).
  coop.hostile_rate         interazioni ostili (HOSTILE_KINDS) per agente-tick. Denominatore:
                            intervalli degli `state` se ci sono, altrimenti tempo vissuto da
                            birth/death, altrimenti (approssimazione dichiarata in meta.exposure)
                            agenti attivi nella gen x estensione. Nessun null. series per gen.
Parametri: window (1000), weights, min_edges (5), min_nodes (4), min_edge_weight (0.0), min_common
(6), n_null (100), max_modularity_windows (20).
Cosa NON dimostrano: archi persistenti e comunita' stabili possono dipendere da prossimita' spaziale
o dal luogo di spawn, non da affiliazione; il grafo e' costruito da interazioni, non da
"amicizia" dichiarata. La modularita' del campione piccolo e' gestita dal rewiring ma i gradi
preservati includono gia' parte della struttura.

======================================================================================
FAMIGLIA `coop.sanction`  (requires: interaction)
======================================================================================
  coop.sanction_given_defect  Per ogni evento di punizione (kind in `punish_kinds`, default
                            sanction/attack/exclude) con mittente s, destinatario d al tick t:
                            D(t) = agenti che hanno compiuto 'defect' (come src) in [t-H, t).
                            Candidati = agenti vivi a t (birth/death; se mancano: tra prima e
                            ultima osservazione) diversi da s. p_def = (#punizioni verso un
                            defector recente) / (somma sugli eventi dei defector candidati) = prob.
                            che una data punizione scelga UN dato defector; p_oth idem per i non
                            defector. Value = p_def - p_oth (> 0: i defector sono presi di mira
                            piu' degli altri). Null = destinatari permutati tra gli eventi dentro
                            blocchi di `block_ticks` (default 4H); gli eventi il cui destinatario
                            permutato non e' un candidato valido restano con il destinatario
                            originale (meta.null_fixed_fraction). Una coda. meta: p_def, p_oth,
                            ratio, n_events, retaliation_share (quota delle punizioni a
                            defector che avevano defezionato proprio verso il punitore: ritorsione
                            diadica vs sanzione di terza parte).
Parametri: H (200), punish_kinds, block_ticks (None = 4H), max_events (20000), min_events (10),
n_null (200).
Cosa NON dimostra: ritorsione e sanzione di terza parte sono distinte solo da retaliation_share;
i defector possono essere bersagli perche' piu' vicini/visibili (non corretto); 'defect' e'
dichiarato dal simulatore: non si inferisce.

======================================================================================
FAMIGLIA `dol.index`  (requires: action)
======================================================================================
Matrice agente x classe di compito per finestra di generazione; tempo = somma di `dur` (le classi
sono le stringhe `action.task` presenti nel log: nessuna classe inventata; `exclude_tasks` per
togliere es. 'rest').
  dol.gorelick          I(X;Y)/H(Y) (Gorelick et al. 2004; X = agente, Y = compito, p_ij = tempo
                        dell'agente i nel compito j / tempo totale); 0 = tutti hanno lo stesso mix,
                        1 = specializzazione perfetta. Media sulle finestre. Null = le etichette di
                        compito sono permutate tra i SEGMENTI di tutti gli agenti (le durate
                        restano attaccate all'agente => i totali per agente sono IDENTICI al
                        reale; `dur_strata` > 1 permuta dentro bin di durata per conservare anche
                        l'eventuale dipendenza durata-compito). Il valore grezzo e' distorto
                        verso l'alto con pochi segmenti per agente: il null misura quel bias.
                        meta: gorelick_indiv (I/H(X)), switch_rate (frazione di segmenti
                        consecutivi di uno stesso agente con compito diverso).
  dol.gorelick_excess   valore meno media del null (corregge il bias di campione finito); null
                        CENTRATO (null_mean = 0, stessi null_sd, z, p). Questa e' la quantita'
                        da riportare.
  dol.role_entropy      entropia (bit) del compito DOMINANTE (argmax del tempo) tra gli agenti,
                        media sulle finestre. E' DIVERSITA' DEI RUOLI, non specializzazione: con
                        compiti iid e totali di compito bilanciati puo' essere alta tanto quanto
                        con specialisti; si legge con dol.gorelick_excess. Null come sopra, due code.
  dol.n_roles_effective 2^entropia dei ruoli (numero effettivo di ruoli), null idem.
Parametri: n_null (200), min_agents (4), min_agent_time (1), exclude_tasks (()), dur_strata (1).
CONFONDITORI (non controllabili dal solo log; DICHIARARLI nel report): (1) specializzazione dovuta
al LUOGO o alla posizione di nascita (gli agenti fanno cio' che c'e' dove stanno) senza alcuna
divisione cooperativa; (2) costo di cambio compito (switching cost): la specializzazione sale con
la complessita' intrinseca del compito anche senza divisione del lavoro (PMC3427090; vedi
switch_rate); (3) granularita' della tassonomia dei compiti (cambia tutto); (4) dipendenza durata-
compito: se i compiti hanno durate diverse il null a etichette libere e' leggermente
anti-conservativo (usare dur_strata); (5) i segmenti dello stesso agente non sono indipendenti
(autocorrelazione temporale): il null li tratta come scambiabili.

======================================================================================
FAMIGLIA `dol.complementarity`  (requires: interaction, action)
======================================================================================
  dol.complementarity   frazione dei doni/scambi (kind in `exchange_kinds`, default gift/trade)
                        tra agenti con ruolo dominante DIVERSO. Ruolo = compito dominante nella
                        stessa finestra di generazione (stessi dati di dol.index; richiede quindi
                        anche `action`: senza azioni la famiglia e' 'skipped'). Null = ruoli permutati
                        tra gli agenti con ruolo (due code: anche lo scambio tra uguali e'
                        informativo). meta: expected (media null), excess, n_events. Series per gen.
                        degenerate se < `min_events` scambi o un solo ruolo.
Cosa NON dimostra: se i ruoli sono definiti da compiti 'trade'/'care' lo scambio puo' essere
circolare; lo scambio tra ruoli diversi non prova un guadagno (il guadagno di gruppo con
specialisti vs generalisti forzati richiede una ablazione del simulatore).

======================================================================================
FAMIGLIA `welfare.pain`  (requires: state)
======================================================================================
Tutte DESCRITTIVE (nessun null): servono come criteri di stop etici e come monitor di benessere.
  welfare.pain_mean            dolore medio pesato per tempo (agente-tick), series per gen
                               (se non esiste alcun intervallo: media sulle osservazioni).
  welfare.pain_max             massimo del dolore osservato (series: max per gen); minorante del
                               vero massimo (campionamento).
  welfare.pain_cum_per_agent   media sugli agenti di sum(pain*dt) (dolore cumulato); meta: mediana,
                               p95, per_tick_mean. Cresce con la durata di vita: leggere con meta.
  welfare.pain_cum_per_agent_p95 95-esimo percentile (stesso dato).
  welfare.pain_time_above      frazione di agente-tick con pain > `pain_threshold` (default 0.5: la
                               SCALA del dolore e' del simulatore, la soglia va calibrata sul run
                               pilota). series per gen.
Parametri: pain_threshold (0.5), use_birth (True).
La famiglia richiede solo `state`: la ricerca prevedeva anche `harm`, ma il dolore e' gia' negli
state; le metriche sulle esposizioni stanno in `welfare.avoidance`.

======================================================================================
FAMIGLIA `welfare.avoidance`  (requires: harm)
======================================================================================
Apprendimento dell'evitamento per coppia (agente, source) da harm.first_exposure e ordine
temporale. Una coppia e' ammessa se la sua prima esposizione ha first_exposure=True
(`require_flagged_first`) e ha >= `min_exposures` (2) esposizioni.
  welfare.avoidance_learning       riduzione relativa dell'intensita': 1 - sum(m_dopo)/sum(I_1),
                                   con I_1 = intensita' della prima esposizione e m_dopo = media
                                   delle successive di ciascuna coppia (pooled). > 0 = le esposizioni
                                   successive sono meno intense. Wilcoxon appaiato I_1 vs m_dopo
                                   (alternativa 'greater') in meta.wilcoxon_p. Null = ORDINE
                                   TEMPORALE permutato dentro la coppia (la "prima" e' una
                                   esposizione scelta a caso tra le sue); z/p su questo null.
                                   Series per gen della prima esposizione.
  welfare.avoidance_learning_rate  stessa idea sul TASSO di ri-esposizione: dopo la prima, la
                                   finestra [t1, fine osservazione] dell'agente (morte o ultimo
                                   tick del run) e' divisa a meta'; riduzione = 1 - sum(tasso 2a
                                   meta')/sum(tasso 1a meta'), includendo le coppie senza
                                   ri-esposizioni. Null = ri-esposizioni uniformi nel tempo (ogni
                                   ri-esposizione cade nella prima meta' con p = 1/2). Wilcoxon in meta.
Parametri: n_null (500), min_exposures (2), require_flagged_first (True), min_window (20).
Confonditori: il calo puo' essere HABITUATION, regressione verso la media, pericolo che si
esaurisce o agenti che migrano, e sopravvivenza (chi ha piu' esposizioni e' sopravvissuto): senza un
controllo con agenti ingenui esposti alla stessa source nello stesso periodo non e'
"apprendimento". La permutazione NON corregge il tempo-che-passa comune a tutti gli agenti.

======================================================================================
FAMIGLIA `welfare.care`  (requires: interaction, state)
======================================================================================
  welfare.care_of_injured  Per ogni evento `care` (kind in `care_kinds`) src -> dst: lo stato di
                          ogni candidato (agenti vivi diversi da src con almeno uno state) e'
                          l'ultimo `integrity` noto a t (non piu' vecchio di `max_staleness` tick
                          se dato). 'Ferito' = integrity <= quantile `injury_quantile` (default
                          0.2) di tutti gli integrity osservati nel run. Value = rapporto
                          p_ferito / p_altri, dove p_ferito = (#care verso un ferito)/(somma sugli
                          eventi dei feriti candidati) e p_altri idem (1 = nessuna preferenza).
                          Null = destinatari permutati tra gli eventi dentro blocchi di
                          `block_ticks` (default 500). Una coda. degenerate se p_altri = 0.
Parametri: injury_quantile (0.2), care_kinds (("care",)), max_staleness (None), block_ticks (500),
max_events (20000), min_events (10), n_null (200).
Cosa NON dimostra: la cura puo' seguire la vicinanza/parentela (non osservata) e non il bisogno;
l'integrity e' quella dello schema, non una valutazione di agenti.

======================================================================================
FAMIGLIA `welfare.pain_task_switch`  (requires: action, state)
======================================================================================
  welfare.pain_task_switch  PROXY DEBOLE. Spearman tra il dolore medio di un agente in una finestra
                          di `window` tick (media degli state nella finestra) e l'indicatore
                          "ha cambiato classe di compito nella finestra" (almeno un segmento
                          `action` che inizia nella finestra ha un compito diverso dal segmento
                          precedente dello stesso agente), pooled su coppie (agente, finestra);
                          `lag` = 1 mette il dolore nella finestra w e il cambio nella w+1. Null =
                          indicatori permutati DENTRO l'agente (tiene i livelli per agente: il test
                          riguarda solo l'accoppiamento intra-agente). Due code. meta: n,
                          rho_pain_vs_n_segments (diagnostica: piu' segmenti = piu' occasioni di
                          cambiare). Le classi di compito sono quelle presenti nel log.
Parametri: window (100), lag (0), min_n (30), n_null (500).
Cosa NON dimostra: dolore -> riorientamento del comportamento: il cambio compito ha molte cause
(fame, tempo, spazio); la direzione causale non e' identificata.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np
from scipy import stats as sps

from .. import info
from ..runlog import RunReader
from ..schema import HOSTILE_KINDS
from ..stats import bootstrap_diff_ci, gini, permutation_p, z_vs_null
from .base import MetricValue, degenerate, metric

DEFAULT_EDGE_WEIGHTS: dict[str, float] = {
    "gift": 1.0, "trade": 1.0, "care": 1.0, "teach": 1.0, "imitate": 0.5, "contact": 0.1,
}


# ======================================================================================
# utilita' comuni
# ======================================================================================
def _fin(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def _null_fields(obs: float, null: Sequence[float] | np.ndarray, tail: str = "greater") -> dict[str, Any]:
    """null_mean/null_sd/z/p dal vettore del null (vuoto se il null non e' utilizzabile)."""
    a = np.asarray(null, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 2 or not np.isfinite(obs):
        return {}
    z = z_vs_null(float(obs), a)
    return {
        "null_mean": float(a.mean()),
        "null_sd": float(a.std(ddof=1)),
        "z": _fin(z),
        "p": float(permutation_p(float(obs), a, tail)),
    }


def _perm_within(rng: np.random.Generator, groups: np.ndarray) -> np.ndarray:
    """Indici che permutano a caso DENTRO ciascun gruppo. `groups` deve essere non decrescente
    (gruppi contigui): la posizione i riceve un elemento dello stesso gruppo di i."""
    return np.lexsort((rng.random(groups.size), groups))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-12 else float("nan")


def _run_last_t(run: RunReader) -> int:
    last = [int(run.events(ty)[-1]["t"]) for ty in run.types_present() if run.events(ty)]
    m = run.manifest.get("last_t")
    if isinstance(m, (int, float)) and m >= 0:
        last.append(int(m))
    return max(last) if last else 0


def _gen_spans(run: RunReader) -> dict[int, tuple[int, int]]:
    """{gen: (primo tick, ultimo tick)} su tutti i tipi di evento."""
    lo: dict[int, int] = {}
    hi: dict[int, int] = {}
    for ty in run.types_present():
        for e in run.events(ty):
            g, t = e["gen"], e["t"]
            if g not in lo or t < lo[g]:
                lo[g] = t
            if g not in hi or t > hi[g]:
                hi[g] = t
    return {g: (lo[g], hi[g]) for g in sorted(lo)}


@dataclass
class _Intervals:
    """Intervalli di osservazione tra state consecutivi dello stesso agente."""

    agent: np.ndarray
    gen: np.ndarray
    t0: np.ndarray
    t1: np.ndarray
    reward: np.ndarray
    pain: np.ndarray
    integrity: np.ndarray
    n_dropped: int

    @property
    def dt(self) -> np.ndarray:
        return self.t1 - self.t0

    def __len__(self) -> int:
        return int(self.agent.size)


def _state_intervals(run: RunReader, use_birth: bool = True) -> _Intervals:
    birth_t = {b["agent"]: b["t"] for b in run.events("birth")} if use_birth else {}
    last: dict[int, int] = {}
    rows: list[tuple] = []
    dropped = 0
    for e in run.events("state"):
        a, t = e["agent"], e["t"]
        if a in last:
            t0: int | None = last[a]
        elif a in birth_t and birth_t[a] <= t:
            t0 = birth_t[a]
        else:
            t0 = None
        last[a] = t
        if t0 is None:
            dropped += 1
            continue
        rows.append((a, e["gen"], t0, t, e["reward"], e["pain"], e["integrity"]))
    if rows:
        ag, ge, t0s, t1s, rw, pn, it = (np.array(c) for c in zip(*rows))
    else:
        ag = ge = np.zeros(0, dtype=int)
        t0s = t1s = rw = pn = it = np.zeros(0)
    return _Intervals(ag.astype(int), ge.astype(int), t0s.astype(float), t1s.astype(float),
                      rw.astype(float), pn.astype(float), it.astype(float), dropped)


def _lifetimes(run: RunReader) -> dict[int, tuple[float, float]]:
    """{agente: (inizio, fine)}: birth/death se noti; altrimenti prima/ultima osservazione
    (state, interaction, action). Senza death ma con birth la fine e' l'ultimo tick del run."""
    birth = {b["agent"]: b["t"] for b in run.events("birth")}
    death = {d["agent"]: d["t"] for d in run.events("death")}
    first: dict[int, int] = {}
    last: dict[int, int] = {}

    def seen(a: int, t: int) -> None:
        if a not in first or t < first[a]:
            first[a] = t
        if a not in last or t > last[a]:
            last[a] = t

    for e in run.events("state"):
        seen(e["agent"], e["t"])
    for e in run.events("action"):
        seen(e["agent"], e["t"])
    for e in run.events("interaction"):
        seen(e["src"], e["t"])
        seen(e["dst"], e["t"])
    t_last = _run_last_t(run)
    out: dict[int, tuple[float, float]] = {}
    for a in set(first) | set(birth) | set(death):
        s = birth.get(a, first.get(a, death.get(a)))
        if a in death:
            e_ = death[a]
        elif a in birth:
            e_ = t_last
        else:
            e_ = last.get(a, s)
        out[a] = (float(s), float(max(e_, s)))
    return out


def _exposure_by_gen(run: RunReader, iv: _Intervals | None = None, use_birth: bool = True
                     ) -> tuple[dict[int, float], str]:
    """Agente-tick vissuti per generazione e la fonte del dato."""
    spans = _gen_spans(run)
    if iv is None and "state" in run.types_present():
        iv = _state_intervals(run, use_birth)
    if iv is not None and len(iv) and float(iv.dt.sum()) > 0:
        return {g: float(iv.dt[iv.gen == g].sum()) for g in spans}, "state_intervals"
    if run.events("birth") or run.events("death"):
        lt = _lifetimes(run)
        s = np.array([v[0] for v in lt.values()])
        e = np.array([v[1] for v in lt.values()])
        return ({g: float(np.maximum(0.0, np.minimum(e, hi + 1) - np.maximum(s, lo)).sum())
                 for g, (lo, hi) in spans.items()}, "lifetimes")
    act: dict[int, set[int]] = {}
    for ev in run.events("interaction"):
        act.setdefault(ev["gen"], set()).update((ev["src"], ev["dst"]))
    return ({g: float(len(act.get(g, ())) * (hi - lo + 1)) for g, (lo, hi) in spans.items()},
            "active_agents_x_span")


# ======================================================================================
# 1. coop.outcomes
# ======================================================================================
def _equality(cum: np.ndarray) -> tuple[float, bool]:
    c = np.asarray(cum, dtype=float)
    shifted = bool(c.min() < 0)
    if shifted:
        c = c - c.min()
    return 1.0 - gini(c), shifted


@metric("coop.outcomes", requires=("state",))
def coop_outcomes(
    run: RunReader,
    rng: np.random.Generator,
    use_birth: bool = True,
    n_null: int = 200,
    min_agents: int = 2,
    min_agent_ticks: float = 1.0,
    peace_ref: float | None = None,
) -> list[MetricValue]:
    """Esiti sociali per finestra di generazione (vedi docstring del modulo, famiglia coop.outcomes).

    Parametri: use_birth, n_null (permutazioni per equality e sustainability), min_agents (agenti
    minimi per finestra), min_agent_ticks (tempo minimo osservato per contare un agente),
    peace_ref (tasso ostile di riferimento per la normalizzazione di peace).
    U puo' salire per sfruttamento: leggere coop.efficiency con coop.equality."""
    iv = _state_intervals(run, use_birth)
    if len(iv) == 0 or float(iv.dt.sum()) <= 0:
        why = "nessun intervallo tra state consecutivi (servono >= 2 state per agente o birth)"
        return [degenerate(f"coop.{n}", why) for n in ("efficiency", "equality", "sustainability", "peace")]
    gens = sorted({int(g) for g in iv.gen})
    out: list[MetricValue] = []

    eff_ser: dict[int, float] = {}
    eq_obs: dict[int, float] = {}
    eq_rate: dict[int, float] = {}
    eq_null: dict[int, np.ndarray] = {}
    su_obs: dict[int, float] = {}
    su_null: dict[int, np.ndarray] = {}
    shifted_any = False
    tot_r = tot_t = 0.0

    for g in gens:
        m = iv.gen == g
        a_all, dt, rw = iv.agent[m], iv.dt[m], iv.reward[m]
        ag_u, ag_i = np.unique(a_all, return_inverse=True)
        t_agent = np.bincount(ag_i, weights=dt, minlength=ag_u.size)
        keep_a = t_agent >= min_agent_ticks
        keep = keep_a[ag_i]
        if keep.sum() == 0:
            continue
        a_i = ag_i[keep]
        # rimappa gli indici
        u2, a_i = np.unique(a_i, return_inverse=True)
        dt, rw = dt[keep], rw[keep]
        t0, t1 = iv.t0[m][keep], iv.t1[m][keep]
        n_a = u2.size
        if dt.sum() > 0:
            eff_ser[g] = float(rw.sum() / dt.sum())
            tot_r += float(rw.sum())
            tot_t += float(dt.sum())
        if n_a < min_agents:
            continue
        # --- equality
        cum = np.bincount(a_i, weights=rw, minlength=n_a)
        if np.all(cum == 0):
            continue
        eq, sh = _equality(cum)
        shifted_any = shifted_any or sh
        eq_obs[g] = eq
        t_ag = np.bincount(a_i, weights=dt, minlength=n_a)
        rate_ag = np.where(t_ag > 0, cum / np.maximum(t_ag, 1e-12), 0.0)
        if np.any(rate_ag != 0):
            eq_rate[g] = _equality(rate_ag)[0]
        pos = dt > 0
        rates = rw[pos] / dt[pos]
        fixed = np.bincount(a_i[~pos], weights=rw[~pos], minlength=n_a)
        a_pos, dt_pos = a_i[pos], dt[pos]
        draws = np.empty(n_null)
        for b in range(n_null):
            c = np.bincount(a_pos, weights=rng.permutation(rates) * dt_pos, minlength=n_a) + fixed
            draws[b] = _equality(c)[0]
        eq_null[g] = draws
        # --- sustainability
        order = np.lexsort((t1, a_i))
        a_s, t0_s, t1_s, rw_s = a_i[order], t0[order], t1[order], rw[order]
        st = np.full(n_a, np.inf)
        en = np.full(n_a, -np.inf)
        np.minimum.at(st, a_s, t0_s)
        np.maximum.at(en, a_s, t1_s)
        span = en - st
        ok_a = span > 0
        if ok_a.sum() >= min_agents:
            u = (t1_s - st[a_s]) / np.where(span[a_s] > 0, span[a_s], 1.0)

            def _sus(rew: np.ndarray) -> float:
                p = (rew > 0).astype(float)
                num = np.bincount(a_s, weights=u * p, minlength=n_a)
                den = np.bincount(a_s, weights=p, minlength=n_a)
                good = ok_a & (den > 0)
                return float((num[good] / den[good]).mean()) if good.any() else float("nan")

            s_obs = _sus(rw_s)
            if np.isfinite(s_obs):
                su_obs[g] = s_obs
                su_null[g] = np.array([_sus(rw_s[_perm_within(rng, a_s)]) for _ in range(n_null)])

    # --- efficiency
    if tot_t <= 0:
        out.append(degenerate("coop.efficiency", "nessun agente-tick vissuto"))
    else:
        out.append(MetricValue("coop.efficiency", tot_r / tot_t, n=int(len(iv)), series=eff_ser,
                               meta={"total_reward": tot_r, "agent_ticks": tot_t,
                                     "n_dropped_first_states": int(iv.n_dropped),
                                     "warning": "U puo' salire per sfruttamento: leggere con coop.equality"}))
    # --- equality
    if not eq_obs:
        out.append(degenerate("coop.equality", "meno di min_agents agenti o reward nullo in ogni finestra"))
    else:
        gk = sorted(eq_obs)
        v = float(np.mean([eq_obs[g] for g in gk]))
        nulls = np.mean([eq_null[g] for g in gk], axis=0)
        out.append(MetricValue(
            "coop.equality", v, n=len(gk), series={g: eq_obs[g] for g in gk},
            meta={"shifted": shifted_any, "n_null": int(n_null),
                  "equality_rate": float(np.mean(list(eq_rate.values()))) if eq_rate else None,
                  "equality_rate_series": {int(g): float(x) for g, x in eq_rate.items()}},
            **_null_fields(v, nulls, "two-sided")))
    # --- sustainability
    if not su_obs:
        out.append(degenerate("coop.sustainability", "nessuna finestra con >= min_agents agenti con reward positivi"))
    else:
        gk = sorted(su_obs)
        v = float(np.mean([su_obs[g] for g in gk]))
        nulls = np.mean([su_null[g] for g in gk], axis=0)
        out.append(MetricValue("coop.sustainability", v, n=len(gk), series={g: su_obs[g] for g in gk},
                               meta={"n_null": int(n_null)}, **_null_fields(v, nulls, "two-sided")))
    # --- peace
    inter = run.events("interaction")
    if not inter:
        out.append(degenerate("coop.peace", "nessun evento interaction nel run"))
    else:
        host: dict[int, int] = {}
        for e in inter:
            if e["kind"] in HOSTILE_KINDS:
                host[e["gen"]] = host.get(e["gen"], 0) + 1
        expo = {g: float(iv.dt[iv.gen == g].sum()) for g in gens}
        rate = {g: host.get(g, 0) / expo[g] for g in gens if expo[g] > 0}
        if not rate:
            out.append(degenerate("coop.peace", "nessun agente-tick vissuto"))
        elif peace_ref is None and len(rate) < 2:
            out.append(degenerate("coop.peace", "una sola finestra: la normalizzazione al massimo "
                                  "tra le finestre non e' definita (dare peace_ref)",
                                  n=len(rate), rate_by_gen={int(g): float(r) for g, r in rate.items()}))
        else:
            ref = float(peace_ref) if peace_ref is not None else max(rate.values())
            ser = {g: (1.0 - min(1.0, r / ref)) if ref > 0 else 1.0 for g, r in rate.items()}
            out.append(MetricValue(
                "coop.peace", float(np.mean(list(ser.values()))), n=len(ser), series=ser,
                meta={"reference_rate": ref, "normalisation": "peace_ref" if peace_ref is not None else "max_window",
                      "rate_by_gen": {int(g): float(r) for g, r in rate.items()},
                      "n_hostile": int(sum(host.values()))}))
    return out


# ======================================================================================
# 2. coop.tasks
# ======================================================================================
@metric("coop.tasks", requires=("task",))
def coop_tasks(
    run: RunReader,
    rng: np.random.Generator,
    n_null: int = 500,
    n_boot: int = 1000,
    solo_scope: str = "successful",
    payoff_is_total: bool = True,
    min_per_kind: int = 3,
    ci_alpha: float = 0.05,
) -> list[MetricValue]:
    """Compiti solo/joint (vedi docstring del modulo, famiglia coop.tasks)."""
    if solo_scope not in ("successful", "all"):
        raise ValueError("solo_scope deve essere successful|all")
    tasks = run.events("task")
    joint = np.array([e["kind"] == "joint" for e in tasks])
    succ = np.array([bool(e["success"]) for e in tasks])
    gen = np.array([e["gen"] for e in tasks])
    npart = np.array([max(1, len(e["participants"])) for e in tasks], dtype=float)
    payoff = np.array([float(e["payoff"]) for e in tasks])
    pp = payoff / npart if payoff_is_total else payoff
    nj, ns = int(joint.sum()), int((~joint).sum())
    out: list[MetricValue] = []

    # ---- successo
    if nj < min_per_kind or ns < min_per_kind:
        why = f"servono >= {min_per_kind} compiti per tipo (joint={nj}, solo={ns})"
        out += [degenerate("coop.joint_success", why, n=nj), degenerate("coop.solo_success", why, n=ns)]
    else:
        s = succ.astype(float)
        jr, sr = float(s[joint].mean()), float(s[~joint].mean())
        nj_draw = np.empty(n_null)
        ns_draw = np.empty(n_null)
        for b in range(n_null):
            m = np.zeros(joint.size, dtype=bool)
            m[rng.permutation(joint.size)[:nj]] = True
            nj_draw[b], ns_draw[b] = s[m].mean(), s[~m].mean()

        def _ser(mask: np.ndarray) -> dict[int, float]:
            return {int(g): float(s[mask & (gen == g)].mean()) for g in np.unique(gen[mask])}

        def _wilson(k: int, n: int) -> list[float]:
            ci = sps.binomtest(k, n).proportion_ci(method="wilson")
            return [float(ci.low), float(ci.high)]

        out.append(MetricValue("coop.joint_success", jr, n=nj, series=_ser(joint),
                               meta={"n_success": int(s[joint].sum()), "wilson95": _wilson(int(s[joint].sum()), nj),
                                     "pooled_rate": float(s.mean())},
                               **_null_fields(jr, nj_draw, "two-sided")))
        out.append(MetricValue("coop.solo_success", sr, n=ns, series=_ser(~joint),
                               meta={"n_success": int(s[~joint].sum()), "wilson95": _wilson(int(s[~joint].sum()), ns),
                                     "pooled_rate": float(s.mean())},
                               **_null_fields(sr, ns_draw, "two-sided")))

    # ---- guadagno di payoff
    jm = joint & succ
    sm = (~joint) & (succ if solo_scope == "successful" else np.ones_like(succ))
    a, b_ = pp[jm], pp[sm]
    if a.size < min_per_kind or b_.size < min_per_kind:
        out.append(degenerate("coop.joint_payoff_gain",
                              f"servono >= {min_per_kind} joint riusciti e solo ammissibili "
                              f"(joint riusciti={a.size}, solo={b_.size})", n=int(a.size + b_.size)))
    else:
        gain = float(a.mean() - b_.mean())
        pool = np.concatenate([a, b_])
        na = a.size
        null = np.empty(n_null)
        for k in range(n_null):
            pm = rng.permutation(pool.size)
            null[k] = pool[pm[:na]].mean() - pool[pm[na:]].mean()
        lo, hi = bootstrap_diff_ci(a, b_, rng=rng, n_boot=n_boot, alpha=ci_alpha)
        ser: dict[int, float] = {}
        for g in np.unique(gen):
            ag, bg = pp[jm & (gen == g)], pp[sm & (gen == g)]
            if ag.size and bg.size:
                ser[int(g)] = float(ag.mean() - bg.mean())
        solo_all = pp[~joint]
        out.append(MetricValue(
            "coop.joint_payoff_gain", gain, n=int(a.size + b_.size), series=ser or None,
            meta={"ci_lo": _fin(lo), "ci_hi": _fin(hi), "ci_alpha": ci_alpha, "ci_unit": "tasks_within_run",
                  "mean_joint": float(a.mean()), "mean_solo": float(b_.mean()),
                  "n_joint": int(a.size), "n_solo": int(b_.size), "solo_scope": solo_scope,
                  "gain_vs_all_solo": float(a.mean() - solo_all.mean()) if solo_all.size else None},
            **_null_fields(gain, null, "two-sided")))

    # ---- tasso di joint
    if nj == 0:
        out.append(degenerate("coop.joint_rate", "nessun compito joint", n=0))
    else:
        spans = _gen_spans(run)
        lo_t = min(v[0] for v in spans.values())
        hi_t = max(v[1] for v in spans.values())
        span = hi_t - lo_t + 1
        ser = {}
        for g in np.unique(gen[joint]):
            sg = spans[int(g)]
            ser[int(g)] = float((joint & (gen == g)).sum() / (sg[1] - sg[0] + 1) * 1000.0)
        out.append(MetricValue("coop.joint_rate", nj / span * 1000.0, n=nj, series=ser,
                               meta={"span_ticks": int(span), "joint_share": float(joint.mean())}))
    return out


# ======================================================================================
# 3. coop.network
# ======================================================================================
@dataclass
class _Win:
    idx: int
    gen: int
    n_events: int
    u: np.ndarray          # flussi orientati (indici agente)
    v: np.ndarray
    w: np.ndarray
    ukey: np.ndarray       # archi non orientati unici (min*n+max), ordinati
    uw: np.ndarray         # peso dell'arco non orientato
    nodes: np.ndarray      # agenti con almeno un arco


def _build_windows(run: RunReader, weights: Mapping[str, float], window: int
                   ) -> tuple[list[_Win], int, np.ndarray]:
    ev = [e for e in run.events("interaction") if weights.get(e["kind"], 0.0) > 0 and e["src"] != e["dst"]]
    if not ev:
        return [], 0, np.zeros(0, dtype=int)
    t = np.array([e["t"] for e in ev], dtype=np.int64)
    gens = np.array([e["gen"] for e in ev], dtype=np.int64)
    src = np.array([e["src"] for e in ev], dtype=np.int64)
    dst = np.array([e["dst"] for e in ev], dtype=np.int64)
    wt = np.array([weights[e["kind"]] for e in ev], dtype=float)
    ids, inv = np.unique(np.concatenate([src, dst]), return_inverse=True)
    n = int(ids.size)
    s, d = inv[: len(ev)], inv[len(ev):]
    widx = (t - t.min()) // int(window)
    order = np.argsort(widx, kind="stable")
    widx, s, d, wt, gens = widx[order], s[order], d[order], wt[order], gens[order]
    bounds = np.flatnonzero(np.diff(widx)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [widx.size]])
    wins: list[_Win] = []
    for a, b in zip(starts, ends):
        ss, dd, ww = s[a:b], d[a:b], wt[a:b]
        key = ss * n + dd
        uk, kinv = np.unique(key, return_inverse=True)
        fw = np.bincount(kinv, weights=ww)
        u, v = uk // n, uk % n
        lo_, hi_ = np.minimum(u, v), np.maximum(u, v)
        und = lo_ * n + hi_
        ukey, uinv = np.unique(und, return_inverse=True)
        uw = np.bincount(uinv, weights=fw)
        g = int(np.bincount(gens[a:b] - gens[a:b].min()).argmax() + gens[a:b].min())
        nodes = np.unique(np.concatenate([u, v]))
        wins.append(_Win(int(widx[a]), g, int(b - a), u, v, fw, ukey, uw, nodes))
    return wins, n, ids


def _graph(win: _Win, n: int) -> nx.Graph:
    G = nx.Graph()
    G.add_weighted_edges_from(zip((win.ukey // n).tolist(), (win.ukey % n).tolist(), win.uw.tolist()))
    return G


def _greedy(G: nx.Graph) -> tuple[list[set], float]:
    comms = nx.community.greedy_modularity_communities(G, weight="weight")
    return [set(c) for c in comms], float(nx.community.modularity(G, comms, weight="weight"))


def _double_edge_swap(edges: list[tuple[int, int]], rng: np.random.Generator, n_swaps: int,
                      max_tries: int) -> list[tuple[int, int]]:
    """Rewiring che preserva i gradi: scelti due archi (a,b),(c,d) li si sostituisce con (a,d),(c,b)
    (orientamento casuale) se i quattro nodi sono distinti e i nuovi archi non esistono. Stessa
    operazione di networkx.double_edge_swap, senza il suo costo su grafi densi (dove gli scambi
    possibili sono pochi e nx esaurisce i tentativi lentamente). Se non si arriva a `n_swaps`
    entro `max_tries` il rewiring parziale e' comunque valido."""
    m = len(edges)
    if m < 2:
        return list(edges)
    es = [list(e) for e in edges]
    big = 1 << 31
    present = {min(a, b) * big + max(a, b) for a, b in edges}
    pick = rng.integers(0, m, size=(max_tries, 2)).tolist()
    flip = (rng.random(max_tries) < 0.5).tolist()
    done = 0
    for (i, j), fl in zip(pick, flip):
        if i == j:
            continue
        a, b = es[i]
        c, d = es[j]
        if fl:
            c, d = d, c
        if a == c or a == d or b == c or b == d:
            continue
        k1, k2 = min(a, d) * big + max(a, d), min(c, b) * big + max(c, b)
        if k1 in present or k2 in present:
            continue
        present.discard(min(a, b) * big + max(a, b))
        present.discard(min(c, d) * big + max(c, d))
        present.add(k1)
        present.add(k2)
        es[i] = [a, d]
        es[j] = [c, b]
        done += 1
        if done >= n_swaps:
            break
    return [(a, b) for a, b in es]


def _components(edges: list[tuple[int, int]]) -> list[list[int]]:
    """Indici degli archi raggruppati per componente connessa (union-find)."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for i, (a, _b) in enumerate(edges):
        groups.setdefault(find(a), []).append(i)
    return list(groups.values())


def _rewired_q(edges: list[tuple[int, int]], wts: np.ndarray, rng: np.random.Generator) -> float:
    """Modularita' di un rewiring che preserva i gradi E le componenti connesse osservate.

    Rewiring dentro ogni componente (non tra componenti): se la finestra contiene coorti che non
    interagiscono tra loro (generazioni non sovrapposte, bande isolate), la struttura a blocchi e'
    un fatto di demografia, non di cooperazione; un null che mescola le coorti la scambierebbe per
    comunita' (verificato: falso positivo al 100% su una rete casuale a coorti)."""
    m = len(edges)
    new: list[tuple[int, int]] = [None] * m  # type: ignore[list-item]
    for idx in _components(edges):
        sub = [edges[i] for i in idx]
        nswap = max(4, 5 * len(sub))
        rew = _double_edge_swap(sub, rng, nswap, nswap * 10)
        for i, e in zip(idx, rew):
            new[i] = e
    H = nx.Graph()
    H.add_weighted_edges_from((a, b, float(w)) for (a, b), w in zip(new, wts[rng.permutation(m)]))
    comms = nx.community.greedy_modularity_communities(H, weight="weight")
    return float(nx.community.modularity(H, comms, weight="weight"))


def _nmi_enc(x: np.ndarray, y: np.ndarray, kx: int, ky: int) -> float:
    c = np.bincount(x * ky + y, minlength=kx * ky).reshape(kx, ky).astype(float)
    hx = info.entropy_counts(c.sum(1))
    hy = info.entropy_counts(c.sum(0))
    den = np.sqrt(hx * hy)
    return float(info.mi_from_table(c) / den) if den > 1e-12 else 0.0


@metric("coop.network", requires=("interaction",))
def coop_network(
    run: RunReader,
    rng: np.random.Generator,
    window: int = 1000,
    weights: Mapping[str, float] | None = None,
    min_edges: int = 5,
    min_nodes: int = 4,
    min_edge_weight: float = 0.0,
    min_common: int = 6,
    n_null: int = 100,
    max_modularity_windows: int = 20,
) -> list[MetricValue]:
    """Rete sociale su finestre di `window` tick (vedi docstring del modulo, famiglia coop.network).

    Parametri: window (tick), weights ({kind: peso}; default gift/trade/care/teach 1, imitate 0.5,
    contact 0.1), min_edges, min_nodes, min_edge_weight, min_common (agenti in comune per la
    persistenza di comunita'), n_null (estrazioni del null), max_modularity_windows."""
    wts = dict(DEFAULT_EDGE_WEIGHTS)
    if weights is not None:
        wts.update({str(k): float(v) for k, v in weights.items()})
    out: list[MetricValue] = []
    wins, n, _ids = _build_windows(run, wts, int(window))
    valid = [w for w in wins if w.ukey.size >= min_edges and w.nodes.size >= min_nodes]
    names = ("modularity", "edge_persistence", "community_persistence", "reciprocity")

    if not valid:
        why = (f"nessuna finestra con >= {min_edges} archi e >= {min_nodes} nodi "
               f"(finestre non vuote: {len(wins)}, window={window})")
        out += [degenerate(f"coop.{nm}", why, n=len(wins)) for nm in names]
    else:
        # ---- modularita' + partizioni
        parts: dict[int, dict[int, int]] = {}
        qobs: dict[int, float] = {}
        for w in valid:
            G = _graph(w, n)
            comms, q = _greedy(G)
            qobs[w.idx] = q
            parts[w.idx] = {a: ci for ci, c in enumerate(comms) for a in c}
        sel = valid
        if len(valid) > max_modularity_windows:
            pick = np.sort(rng.choice(len(valid), size=max_modularity_windows, replace=False))
            sel = [valid[i] for i in pick]
        qnull = np.zeros((len(sel), n_null))
        for wi, w in enumerate(sel):
            edges = list(zip((w.ukey // n).tolist(), (w.ukey % n).tolist()))
            for b in range(n_null):
                qnull[wi, b] = _rewired_q(edges, w.uw, rng)
        qmean = float(np.mean([qobs[w.idx] for w in sel]))
        nullm = qnull.mean(axis=0)
        by_gen: dict[int, list[float]] = {}
        for w in sel:
            by_gen.setdefault(w.gen, []).append(qobs[w.idx])
        nf = _null_fields(qmean, nullm, "greater")
        out.append(MetricValue(
            "coop.modularity", qmean, n=len(sel), series={g: float(np.mean(v)) for g, v in sorted(by_gen.items())},
            meta={"q_excess": float(qmean - nf["null_mean"]) if nf else None, "n_windows": len(sel),
                  "n_valid_windows": len(valid), "n_null": int(n_null),
                  "mean_nodes": float(np.mean([w.nodes.size for w in sel])),
                  "mean_edges": float(np.mean([w.ukey.size for w in sel])), "window": int(window)}, **nf))

        # ---- coppie adiacenti
        vmap = {w.idx: w for w in valid}
        pairs = [(vmap[k], vmap[k + 1]) for k in sorted(vmap) if (k + 1) in vmap]
        wmap = {w.idx: w for w in wins}
        epairs = [(vmap[k], wmap[k + 1]) for k in sorted(vmap) if (k + 1) in wmap]
        # edge persistence (w valida, w+1 qualsiasi non vuota)
        epairs = [(a, b) for a, b in epairs]
        if not epairs:
            out.append(degenerate("coop.edge_persistence", "nessuna coppia di finestre adiacenti"))
        else:
            tot = 0
            pers_obs = 0
            ser_num: dict[int, int] = {}
            ser_den: dict[int, int] = {}
            prep = []
            for a, b in epairs:
                ka = a.ukey[a.uw > min_edge_weight]
                kb = b.ukey[b.uw > min_edge_weight]
                if ka.size == 0:
                    continue
                U = np.union1d(a.nodes, b.nodes)
                pos = np.full(n, -1, dtype=np.int64)
                pos[U] = np.arange(U.size)
                pb_u, pb_v = pos[kb // n], pos[kb % n]
                p = int(np.isin(kb, ka).sum())
                tot += int(ka.size)
                pers_obs += p
                ser_num[a.gen] = ser_num.get(a.gen, 0) + p
                ser_den[a.gen] = ser_den.get(a.gen, 0) + int(ka.size)
                prep.append((ka, U, pb_u, pb_v))
            if tot == 0 or not prep:
                out.append(degenerate("coop.edge_persistence", "nessun arco nelle finestre valide"))
            else:
                v = pers_obs / tot
                nd = np.zeros(n_null)
                for b in range(n_null):
                    acc = 0
                    for ka, U, pu, pv in prep:
                        perm = U[rng.permutation(U.size)]
                        nu, nv = perm[pu], perm[pv]
                        nk = np.minimum(nu, nv) * n + np.maximum(nu, nv)
                        acc += int(np.isin(nk, ka).sum())
                    nd[b] = acc / tot
                out.append(MetricValue(
                    "coop.edge_persistence", v, n=int(tot),
                    series={g: ser_num[g] / ser_den[g] for g in sorted(ser_den)},
                    meta={"n_pairs": len(prep), "n_edges_w": int(tot)}, **_null_fields(v, nd, "greater")))

        # community persistence
        cp = []
        single = 0
        lab_by_win: dict[int, np.ndarray] = {}   # etichette (0..K-1) dei nodi della finestra, ordinate per agente
        node_by_win: dict[int, np.ndarray] = {}
        for k, pk in parts.items():
            nodes_k = np.array(sorted(pk))
            node_by_win[k] = nodes_k
            lab_by_win[k] = np.unique(np.array([pk[a] for a in nodes_k]), return_inverse=True)[1]
        used_win: set[int] = set()
        for a, b in pairs:
            na, nb = node_by_win[a.idx], node_by_win[b.idx]
            common = np.intersect1d(na, nb)
            if common.size < min_common:
                continue
            ia, ib = np.searchsorted(na, common), np.searchsorted(nb, common)
            xa = np.unique(lab_by_win[a.idx][ia], return_inverse=True)[1]
            xb = np.unique(lab_by_win[b.idx][ib], return_inverse=True)[1]
            if int(xa.max()) < 1 or int(xb.max()) < 1:
                single += 1
                continue
            cp.append((a, b, ia, ib))
            used_win.update((a.idx, b.idx))
        if not cp:
            out.append(degenerate("coop.community_persistence",
                                  f"nessuna coppia con >= {min_common} agenti in comune e >= 2 comunita' per partizione",
                                  n_pairs_single_community=single))
        else:
            def _pair_nmi(labs: dict[int, np.ndarray]) -> list[float]:
                res = []
                for a, b, ia, ib in cp:
                    xa = np.unique(labs[a.idx][ia], return_inverse=True)[1]
                    xb = np.unique(labs[b.idx][ib], return_inverse=True)[1]
                    res.append(_nmi_enc(xa, xb, int(xa.max()) + 1, int(xb.max()) + 1))
                return res

            obs = _pair_nmi(lab_by_win)
            v = float(np.mean(obs))
            # null: in OGNI finestra le etichette sono ripermutate tra gli agenti (identita' casuale);
            # la stessa partizione permutata e' condivisa dalle due coppie in cui compare, come nel dato.
            nd = np.empty(n_null)
            for b in range(n_null):
                labs = {k: lab_by_win[k][rng.permutation(lab_by_win[k].size)] for k in sorted(used_win)}
                nd[b] = float(np.mean(_pair_nmi(labs)))
            ser: dict[int, list[float]] = {}
            for (a, *_), o in zip(cp, obs):
                ser.setdefault(a.gen, []).append(o)
            out.append(MetricValue(
                "coop.community_persistence", v, n=len(cp),
                series={g: float(np.mean(x)) for g, x in sorted(ser.items())},
                meta={"n_pairs_single_community": single, "min_common": int(min_common)},
                **_null_fields(v, nd, "greater")))

        # reciprocity
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        rp: list[tuple[np.ndarray, np.ndarray]] = []
        for a, b in pairs:
            C = np.intersect1d(a.nodes, b.nodes)
            if C.size < 4:
                continue
            pos = np.full(n, -1, dtype=np.int64)
            pos[C] = np.arange(C.size)

            def _flow(win: _Win) -> np.ndarray:
                F = np.zeros((C.size, C.size))
                m = (pos[win.u] >= 0) & (pos[win.v] >= 0)
                np.add.at(F, (pos[win.u[m]], pos[win.v[m]]), win.w[m])
                return F

            Fa, Fb = _flow(a), _flow(b)
            off = ~np.eye(C.size, dtype=bool)
            xs.append(Fa[off])
            ys.append(Fb.T[off])
            rp.append((Fb, off))
        if not xs:
            out.append(degenerate("coop.reciprocity", "nessuna coppia di finestre con >= 4 agenti in comune"))
        else:
            x_all = np.concatenate(xs)
            r_obs = _pearson(x_all, np.concatenate(ys))
            if not np.isfinite(r_obs):
                out.append(degenerate("coop.reciprocity", "varianza nulla dei flussi", n=int(x_all.size)))
            else:
                nd = np.empty(n_null)
                for b in range(n_null):
                    yy = []
                    for Fb, off in rp:
                        R = Fb[off].reshape(Fb.shape[0], Fb.shape[0] - 1)
                        Rp = rng.permuted(R, axis=1)
                        Fp = np.zeros_like(Fb)
                        Fp[off] = Rp.ravel()
                        yy.append(Fp.T[off])
                    nd[b] = _pearson(x_all, np.concatenate(yy))
                out.append(MetricValue("coop.reciprocity", r_obs, n=int(x_all.size),
                                       meta={"n_pairs": len(xs), "n_null": int(n_null)},
                                       **_null_fields(r_obs, nd, "greater")))

    # ---- hostile_rate (non dipende dalle finestre)
    host: dict[int, int] = {}
    n_int = 0
    for e in run.events("interaction"):
        n_int += 1
        if e["kind"] in HOSTILE_KINDS:
            host[e["gen"]] = host.get(e["gen"], 0) + 1
    expo, src_name = _exposure_by_gen(run)
    tot_e = sum(expo.values())
    if tot_e <= 0:
        out.append(degenerate("coop.hostile_rate", "agente-tick vissuti non determinabili", n=n_int))
    else:
        ser = {g: host.get(g, 0) / x for g, x in expo.items() if x > 0}
        out.append(MetricValue("coop.hostile_rate", sum(host.values()) / tot_e, n=n_int, series=ser,
                               meta={"n_hostile": int(sum(host.values())), "agent_ticks": float(tot_e),
                                     "exposure": src_name,
                                     "hostile_share": float(sum(host.values()) / n_int) if n_int else None}))
    return out


# ======================================================================================
# 4. targeting: motore comune a coop.sanction e welfare.care_of_injured
# ======================================================================================
@dataclass
class _Targeting:
    """E eventi diretti (src -> dst) x A agenti. cand[e,a] = a puo' essere bersaglio dell'evento e;
    flag[e,a] (sottoinsieme di cand) = a ha lo stato di interesse (defector recente / ferito)."""

    t: np.ndarray
    gen: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    cand: np.ndarray
    flag: np.ndarray
    block: np.ndarray

    def __post_init__(self) -> None:
        self.n_flag = self.flag.sum(axis=1).astype(float)
        self.n_other = self.cand.sum(axis=1).astype(float) - self.n_flag
        self.rows = np.arange(self.t.size)

    def rates(self, dst: np.ndarray, sel: np.ndarray | None = None) -> tuple[float, float]:
        h = self.flag[self.rows, dst].astype(float)
        if sel is None:
            sel = np.ones(self.t.size, dtype=bool)
        num_f, den_f = float(h[sel].sum()), float(self.n_flag[sel].sum())
        num_o, den_o = float((1.0 - h)[sel].sum()), float(self.n_other[sel].sum())
        pf = num_f / den_f if den_f > 0 else float("nan")
        po = num_o / den_o if den_o > 0 else float("nan")
        return pf, po

    def permuted_dst(self, rng: np.random.Generator) -> tuple[np.ndarray, float]:
        idx = np.lexsort((rng.random(self.t.size), self.block))
        cand_dst = self.dst[idx]
        ok = self.cand[self.rows, cand_dst]
        new = np.where(ok, cand_dst, self.dst)
        return new, float(1.0 - ok.mean())


def _run_targeting_test(td: _Targeting, rng: np.random.Generator, n_null: int, stat: str
                        ) -> tuple[float, float, float, np.ndarray, float, dict[int, float]]:
    """Statistica osservata + null. stat: 'diff' (p_flag - p_other) o 'ratio' (p_flag/p_other).
    Ritorna (stat, p_flag, p_other, null, frazione fixed del null, serie per gen)."""

    def f(pf: float, po: float) -> float:
        if stat == "diff":
            return pf - po if np.isfinite(pf) and np.isfinite(po) else float("nan")
        return pf / po if np.isfinite(pf) and np.isfinite(po) and po > 0 else float("nan")

    pf, po = td.rates(td.dst)
    obs = f(pf, po)
    null = np.empty(n_null)
    fixed = 0.0
    for b in range(n_null):
        nd, fx = td.permuted_dst(rng)
        null[b] = f(*td.rates(nd))
        fixed += fx
    ser: dict[int, float] = {}
    for g in np.unique(td.gen):
        v = f(*td.rates(td.dst, td.gen == g))
        if np.isfinite(v):
            ser[int(g)] = float(v)
    return obs, pf, po, null, fixed / max(1, n_null), ser


def _subsample_sorted(rng: np.random.Generator, n: int, max_n: int) -> np.ndarray:
    if n <= max_n:
        return np.arange(n)
    return np.sort(rng.choice(n, size=max_n, replace=False))


@metric("coop.sanction", requires=("interaction",))
def coop_sanction(
    run: RunReader,
    rng: np.random.Generator,
    H: int = 200,
    punish_kinds: Sequence[str] = ("sanction", "attack", "exclude"),
    block_ticks: int | None = None,
    max_events: int = 20000,
    min_events: int = 10,
    n_null: int = 200,
) -> list[MetricValue]:
    """Sanzione dei defector (vedi docstring del modulo, famiglia coop.sanction).

    Parametri: H (orizzonte in tick entro cui un 'defect' rende defector), punish_kinds,
    block_ticks (blocco della permutazione dei destinatari; default 4H), max_events
    (sottocampionamento), min_events, n_null."""
    name = "coop.sanction_given_defect"
    inter = run.events("interaction")
    punish = [e for e in inter if e["kind"] in set(punish_kinds) and e["src"] != e["dst"]]
    defects = [e for e in inter if e["kind"] == "defect"]
    if not defects:
        return [degenerate(name, "nessun evento 'defect' nel log")]
    if len(punish) < min_events:
        return [degenerate(name, f"meno di {min_events} eventi di punizione ({len(punish)})", n=len(punish))]
    sel = _subsample_sorted(rng, len(punish), max_events)
    punish = [punish[i] for i in sel]
    lt = _lifetimes(run)
    agents = np.array(sorted(set(lt) | {e["src"] for e in inter} | {e["dst"] for e in inter}))
    aidx = {int(a): i for i, a in enumerate(agents)}
    A, E = agents.size, len(punish)
    t = np.array([e["t"] for e in punish], dtype=float)
    gen = np.array([e["gen"] for e in punish])
    src = np.array([aidx[e["src"]] for e in punish])
    dst = np.array([aidx[e["dst"]] for e in punish])
    start = np.array([lt.get(int(a), (-np.inf, np.inf))[0] for a in agents])
    end = np.array([lt.get(int(a), (-np.inf, np.inf))[1] for a in agents])
    cand = (start[None, :] <= t[:, None]) & (t[:, None] <= end[None, :])
    cand[np.arange(E), src] = False
    cand[np.arange(E), dst] = True  # il bersaglio osservato e' per definizione candidato
    # defector recenti: 'defect' come src in [t-H, t)
    dtimes: dict[int, list[int]] = {}
    pair_times: dict[tuple[int, int], list[int]] = {}
    for e in defects:
        a = aidx[e["src"]]
        dtimes.setdefault(a, []).append(e["t"])
        if e["dst"] in aidx:
            pair_times.setdefault((a, aidx[e["dst"]]), []).append(e["t"])
    recent = np.zeros((E, A), dtype=bool)
    for a, ts in dtimes.items():
        arr = np.sort(np.array(ts, dtype=float))
        recent[:, a] = (np.searchsorted(arr, t, side="left") - np.searchsorted(arr, t - H, side="left")) > 0
    flag = recent & cand
    bt = int(block_ticks) if block_ticks else 4 * int(H)
    block = (t // max(1, bt)).astype(np.int64)
    td = _Targeting(t, gen, src, dst, cand, flag, block)
    if td.n_flag.sum() <= 0:
        return [degenerate(name, "nessun defector recente tra i candidati degli eventi di punizione", n=E)]
    obs, pf, po, null, fixed, ser = _run_targeting_test(td, rng, n_null, "diff")
    if not np.isfinite(obs):
        return [degenerate(name, "p_def o p_oth non definiti (nessun candidato non-defector?)", n=E)]
    hit = flag[np.arange(E), dst]
    retaliation = None
    if hit.any():
        n_ret = 0
        for e_i in np.flatnonzero(hit):
            arr = pair_times.get((int(dst[e_i]), int(src[e_i])))
            if arr:
                a_ = np.sort(np.array(arr, dtype=float))
                n_ret += int((np.searchsorted(a_, t[e_i], "left") - np.searchsorted(a_, t[e_i] - H, "left")) > 0)
        retaliation = n_ret / int(hit.sum())
    return [MetricValue(
        name, float(obs), n=E, series=ser or None,
        meta={"p_def": _fin(pf), "p_oth": _fin(po), "ratio": _fin(pf / po) if po > 0 else None,
              "n_events": E, "n_defect_events": len(defects), "n_hits_on_defectors": int(hit.sum()),
              "hit_share": float(hit.mean()), "expected_hit_share_uniform": float((td.n_flag / np.maximum(td.n_flag + td.n_other, 1)).mean()),
              "retaliation_share": _fin(retaliation), "null_fixed_fraction": float(fixed),
              "H": int(H), "block_ticks": bt},
        **_null_fields(obs, null, "greater"))]


# ======================================================================================
# 5. dol.index / dol.complementarity
# ======================================================================================
def _gorelick(T: np.ndarray) -> tuple[float, float, float] | None:
    """(I/H(Y), I/H(X), H(Y)) da una matrice agente x compito di tempi."""
    hy = info.entropy_counts(T.sum(0))
    hx = info.entropy_counts(T.sum(1))
    if hy <= 1e-12:
        return None
    mi = info.mi_from_table(T)
    return mi / hy, (mi / hx if hx > 1e-12 else float("nan")), hy


def _dominant_entropy(T: np.ndarray) -> float:
    dom = T.argmax(axis=1)
    return info.entropy_counts(np.bincount(dom, minlength=T.shape[1]))


@dataclass
class _GenSegments:
    agent: np.ndarray      # indici 0..A-1 (compressi)
    task: np.ndarray       # indici 0..K-1
    dur: np.ndarray
    strata: np.ndarray
    n_agents: int
    n_tasks: int
    agent_ids: np.ndarray
    task_names: list[str]


def _gen_segments(run: RunReader, exclude: Sequence[str], min_agent_time: float, dur_strata: int
                  ) -> dict[int, _GenSegments]:
    acts = [e for e in run.events("action") if e["task"] not in set(exclude) and e["dur"] > 0]
    out: dict[int, _GenSegments] = {}
    by: dict[int, list[dict]] = {}
    for e in acts:
        by.setdefault(e["gen"], []).append(e)
    for g, evs in sorted(by.items()):
        ag = np.array([e["agent"] for e in evs])
        tk = np.array([e["task"] for e in evs])
        du = np.array([e["dur"] for e in evs], dtype=float)
        au, ai = np.unique(ag, return_inverse=True)
        tot = np.bincount(ai, weights=du, minlength=au.size)
        keep = (tot >= min_agent_time)[ai]
        if not keep.any():
            continue
        ai, tk, du = ai[keep], tk[keep], du[keep]
        au2, ai = np.unique(ai, return_inverse=True)
        tn, ti = np.unique(tk, return_inverse=True)
        if dur_strata > 1:
            qs = np.quantile(du, np.linspace(0, 1, dur_strata + 1)[1:-1])
            st = np.searchsorted(qs, du, side="right")
        else:
            st = np.zeros(du.size, dtype=int)
        o = np.argsort(st, kind="stable")
        out[g] = _GenSegments(ai[o], ti[o], du[o], st[o], int(au2.size), int(tn.size), au[au2], list(tn))
    return out


def _tmatrix(sg: _GenSegments, task: np.ndarray) -> np.ndarray:
    return np.bincount(sg.agent * sg.n_tasks + task, weights=sg.dur,
                       minlength=sg.n_agents * sg.n_tasks).reshape(sg.n_agents, sg.n_tasks)


@metric("dol.index", requires=("action",))
def dol_index(
    run: RunReader,
    rng: np.random.Generator,
    n_null: int = 200,
    min_agents: int = 4,
    min_agent_time: float = 1.0,
    exclude_tasks: Sequence[str] = (),
    dur_strata: int = 1,
) -> list[MetricValue]:
    """Divisione del lavoro azione-basata (vedi docstring del modulo, famiglia dol.index).

    Parametri: n_null, min_agents (per finestra), min_agent_time (tempo minimo di un agente nella
    finestra), exclude_tasks (classi di compito da ignorare), dur_strata (bin di durata dentro cui
    si permutano le etichette)."""
    names = ("gorelick", "gorelick_excess", "role_entropy", "n_roles_effective")
    segs = _gen_segments(run, exclude_tasks, min_agent_time, int(dur_strata))
    used: list[int] = []
    gor: dict[int, float] = {}
    gor_i: dict[int, float] = {}
    ent: dict[int, float] = {}
    nul_g: dict[int, np.ndarray] = {}
    nul_e: dict[int, np.ndarray] = {}
    sw: list[float] = []
    n_seg = 0
    for g, sg in segs.items():
        if sg.n_agents < min_agents or sg.n_tasks < 2:
            continue
        T = _tmatrix(sg, sg.task)
        r = _gorelick(T)
        if r is None:
            continue
        used.append(g)
        gor[g], gor_i[g], _hy = r
        ent[g] = _dominant_entropy(T)
        ng = np.empty(n_null)
        ne = np.empty(n_null)
        for b in range(n_null):
            lab = sg.task[_perm_within(rng, sg.strata)]
            Tb = _tmatrix(sg, lab)
            rb = _gorelick(Tb)
            ng[b] = rb[0] if rb else 0.0
            ne[b] = _dominant_entropy(Tb)
        nul_g[g], nul_e[g] = ng, ne
        n_seg += int(sg.dur.size)
    if not used:
        why = (f"nessuna generazione con >= {min_agents} agenti e >= 2 classi di compito "
               f"(generazioni con azioni: {len(segs)})")
        return [degenerate(f"dol.{nm}", why) for nm in names]
    # switch rate (segmenti consecutivi dello stesso agente, ordinati per t)
    seq: dict[int, list[str]] = {}
    for e in run.events("action"):
        if e["task"] not in set(exclude_tasks) and e["dur"] > 0:
            seq.setdefault(e["agent"], []).append(e["task"])
    n_pairs = sum(max(0, len(v) - 1) for v in seq.values())
    n_sw = sum(sum(1 for a, b in zip(v[:-1], v[1:]) if a != b) for v in seq.values())
    switch_rate = n_sw / n_pairs if n_pairs else None

    out: list[MetricValue] = []
    v_g = float(np.mean([gor[g] for g in used]))
    nm_g = np.mean([nul_g[g] for g in used], axis=0)
    ser_g = {g: gor[g] for g in used}
    f_g = _null_fields(v_g, nm_g, "greater")
    out.append(MetricValue(
        "dol.gorelick", v_g, n=len(used), series=ser_g,
        meta={"gorelick_indiv": _fin(np.nanmean([gor_i[g] for g in used])), "switch_rate": _fin(switch_rate),
              "n_segments": n_seg, "n_null": int(n_null), "dur_strata": int(dur_strata),
              "confounders": "luogo/spawn, switching cost, tassonomia dei compiti"}, **f_g))
    if f_g:
        centred = nm_g - nm_g.mean()
        ex = v_g - f_g["null_mean"]
        f_x = _null_fields(ex, centred, "greater")
        f_x["null_mean"] = 0.0  # null centrato per costruzione
        out.append(MetricValue(
            "dol.gorelick_excess", ex, n=len(used), series={g: gor[g] - float(nul_g[g].mean()) for g in used},
            meta={"raw": v_g, "raw_null_mean": f_g["null_mean"], "centered_null": True}, **f_x))
    else:
        out.append(degenerate("dol.gorelick_excess", "null non utilizzabile", n=len(used)))
    v_e = float(np.mean([ent[g] for g in used]))
    nm_e = np.mean([nul_e[g] for g in used], axis=0)
    f_e = _null_fields(v_e, nm_e, "two-sided")
    out.append(MetricValue("dol.role_entropy", v_e, n=len(used), series={g: ent[g] for g in used},
                           meta={"unit": "bit", "max_bits": float(np.mean([np.log2(segs[g].n_tasks) for g in used]))},
                           **f_e))
    v_n = float(np.mean([2.0 ** ent[g] for g in used]))
    nm_n = np.mean([2.0 ** nul_e[g] for g in used], axis=0)
    out.append(MetricValue("dol.n_roles_effective", v_n, n=len(used),
                           series={g: float(2.0 ** ent[g]) for g in used},
                           **_null_fields(v_n, nm_n, "two-sided")))
    return out


@metric("dol.complementarity", requires=("interaction", "action"))
def dol_complementarity(
    run: RunReader,
    rng: np.random.Generator,
    exchange_kinds: Sequence[str] = ("gift", "trade"),
    n_null: int = 500,
    min_events: int = 10,
    min_agents: int = 4,
    min_agent_time: float = 1.0,
    exclude_tasks: Sequence[str] = (),
) -> list[MetricValue]:
    """Complementarieta' degli scambi tra ruoli (vedi docstring del modulo, famiglia dol.complementarity)."""
    name = "dol.complementarity"
    segs = _gen_segments(run, exclude_tasks, min_agent_time, 1)
    kinds = set(exchange_kinds)
    ex_by_gen: dict[int, list[tuple[int, int]]] = {}
    for e in run.events("interaction"):
        if e["kind"] in kinds and e["src"] != e["dst"]:
            ex_by_gen.setdefault(e["gen"], []).append((e["src"], e["dst"]))
    per: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for g, sg in segs.items():
        if sg.n_agents < min_agents or g not in ex_by_gen:
            continue
        T = _tmatrix(sg, sg.task)
        role = T.argmax(axis=1)
        pos = {int(a): i for i, a in enumerate(sg.agent_ids)}
        pr = [(pos[s], pos[d]) for s, d in ex_by_gen[g] if s in pos and d in pos]
        if not pr:
            continue
        arr = np.array(pr)
        per[g] = (role, arr[:, 0], arr[:, 1])
    n_ev = sum(v[1].size for v in per.values())
    if n_ev < min_events:
        return [degenerate(name, f"meno di {min_events} scambi tra agenti con ruolo noto ({n_ev})", n=n_ev)]
    if all(np.unique(r).size < 2 for r, _, _ in per.values()):
        return [degenerate(name, "un solo ruolo dominante in ogni finestra", n=n_ev)]
    obs_num = sum(int((r[s] != r[d]).sum()) for r, s, d in per.values())
    v = obs_num / n_ev
    null = np.empty(n_null)
    for b in range(n_null):
        num = 0
        for r, s, d in per.values():
            rp = rng.permutation(r)
            num += int((rp[s] != rp[d]).sum())
        null[b] = num / n_ev
    nf = _null_fields(v, null, "two-sided")
    ser = {int(g): float((r[s] != r[d]).mean()) for g, (r, s, d) in per.items()}
    return [MetricValue(name, float(v), n=n_ev, series=ser,
                        meta={"expected": nf.get("null_mean"), "excess": float(v - nf["null_mean"]) if nf else None,
                              "n_events": n_ev, "n_windows": len(per), "exchange_kinds": sorted(kinds)}, **nf)]


# ======================================================================================
# 6. welfare
# ======================================================================================
@metric("welfare.pain", requires=("state",))
def welfare_pain(
    run: RunReader,
    rng: np.random.Generator,
    pain_threshold: float = 0.5,
    use_birth: bool = True,
) -> list[MetricValue]:
    """Dolore osservato (descrittivo; vedi docstring del modulo, famiglia welfare.pain).

    Parametri: pain_threshold (soglia di pain_time_above, nella scala del simulatore), use_birth."""
    states = run.events("state")
    iv = _state_intervals(run, use_birth)
    pains_all = np.array([e["pain"] for e in states], dtype=float)
    gens_all = np.array([e["gen"] for e in states])
    out: list[MetricValue] = []
    # --- mean
    if len(iv) and float(iv.dt.sum()) > 0:
        w = iv.dt
        pm = float((iv.pain * w).sum() / w.sum())
        ser = {int(g): float((iv.pain[iv.gen == g] * w[iv.gen == g]).sum() / w[iv.gen == g].sum())
               for g in np.unique(iv.gen) if w[iv.gen == g].sum() > 0}
        out.append(MetricValue("welfare.pain_mean", pm, n=int(len(iv)), series=ser,
                               meta={"weighting": "agent_ticks", "obs_mean": float(pains_all.mean()),
                                     "n_dropped_first_states": int(iv.n_dropped)}))
    else:
        out.append(MetricValue("welfare.pain_mean", float(pains_all.mean()), n=int(pains_all.size),
                               series={int(g): float(pains_all[gens_all == g].mean()) for g in np.unique(gens_all)},
                               meta={"weighting": "observations"},
                               note="nessun intervallo tra state: media sulle osservazioni, non sul tempo"))
    # --- max
    out.append(MetricValue("welfare.pain_max", float(pains_all.max()), n=int(pains_all.size),
                           series={int(g): float(pains_all[gens_all == g].max()) for g in np.unique(gens_all)},
                           meta={"p99": float(np.percentile(pains_all, 99)), "note": "minorante: solo gli istanti campionati"}))
    # --- cumulato per agente
    if len(iv) == 0 or float(iv.dt.sum()) <= 0:
        out.append(degenerate("welfare.pain_cum_per_agent", "nessun intervallo tra state (dt) per integrare il dolore"))
        out.append(degenerate("welfare.pain_cum_per_agent_p95", "nessun intervallo tra state (dt) per integrare il dolore"))
        out.append(degenerate("welfare.pain_time_above", "nessun intervallo tra state (dt)"))
        return out
    au, ai = np.unique(iv.agent, return_inverse=True)
    cum = np.bincount(ai, weights=iv.pain * iv.dt, minlength=au.size)
    tt = np.bincount(ai, weights=iv.dt, minlength=au.size)
    ser = {}
    for g in np.unique(iv.gen):
        m = iv.gen == g
        a_g, a_i = np.unique(iv.agent[m], return_inverse=True)
        ser[int(g)] = float(np.bincount(a_i, weights=(iv.pain * iv.dt)[m], minlength=a_g.size).mean())
    p95 = float(np.percentile(cum, 95))
    meta = {"n_agents": int(au.size), "median": float(np.median(cum)), "p95": p95,
            "per_tick_mean": float(cum.sum() / tt.sum()), "max": float(cum.max())}
    out.append(MetricValue("welfare.pain_cum_per_agent", float(cum.mean()), n=int(au.size), series=ser, meta=meta))
    out.append(MetricValue("welfare.pain_cum_per_agent_p95", p95, n=int(au.size), meta=meta))
    # --- tempo sopra soglia
    above = (iv.pain > pain_threshold).astype(float)
    ser2 = {int(g): float((above * iv.dt)[iv.gen == g].sum() / iv.dt[iv.gen == g].sum())
            for g in np.unique(iv.gen) if iv.dt[iv.gen == g].sum() > 0}
    out.append(MetricValue("welfare.pain_time_above", float((above * iv.dt).sum() / iv.dt.sum()), n=int(len(iv)),
                           series=ser2, meta={"threshold": float(pain_threshold), "weighting": "agent_ticks",
                                              "obs_fraction": float((pains_all > pain_threshold).mean())}))
    return out


def _wilcoxon_greater(a: np.ndarray, b: np.ndarray) -> float | None:
    d = a - b
    d = d[np.isfinite(d)]
    if d.size < 2 or np.all(d == 0):
        return None
    try:
        return float(sps.wilcoxon(d, alternative="greater").pvalue)
    except ValueError:
        return None


@metric("welfare.avoidance", requires=("harm",))
def welfare_avoidance(
    run: RunReader,
    rng: np.random.Generator,
    n_null: int = 500,
    min_exposures: int = 2,
    require_flagged_first: bool = True,
    min_window: int = 20,
) -> list[MetricValue]:
    """Apprendimento dell'evitamento del danno (vedi docstring del modulo, famiglia welfare.avoidance).

    Parametri: n_null, min_exposures (esposizioni minime per coppia agente-source),
    require_flagged_first (ammette solo coppie la cui prima esposizione e' first_exposure=True),
    min_window (lunghezza minima in tick della finestra di osservazione per la variante a tasso)."""
    n1, n2 = "welfare.avoidance_learning", "welfare.avoidance_learning_rate"
    groups: dict[tuple[int, str], list[dict]] = {}
    for e in run.events("harm"):
        groups.setdefault((e["agent"], e["source"]), []).append(e)
    pairs = []
    excl_flag = 0
    for key, evs in groups.items():
        if require_flagged_first and not evs[0]["first_exposure"]:
            excl_flag += 1
            continue
        pairs.append((key, evs))
    elig = [(k, ev) for k, ev in pairs if len(ev) >= min_exposures]
    if not elig:
        why = (f"nessuna coppia (agente, source) con prima esposizione marcata e >= {min_exposures} esposizioni "
               f"(coppie={len(groups)}, escluse per flag={excl_flag})")
        return [degenerate(n1, why, n=len(groups)), degenerate(n2, why, n=len(groups))]
    out: list[MetricValue] = []
    # ---- intensita'
    inten = [np.array([e["intensity"] for e in ev], dtype=float) for _, ev in elig]
    cnt = np.array([x.size for x in inten])
    x1 = np.array([x[0] for x in inten])
    xr = np.array([x[1:].mean() for x in inten])
    gen1 = np.array([ev[0]["gen"] for _, ev in elig])
    if x1.sum() <= 0:
        out.append(degenerate(n1, "intensita' della prima esposizione nulla", n=len(elig)))
    else:
        red = 1.0 - xr.sum() / x1.sum()
        flat = np.concatenate(inten)
        starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        sums = np.array([x.sum() for x in inten])
        nd = np.empty(n_null)
        for b in range(n_null):
            k = rng.integers(0, cnt)
            first = flat[starts + k]
            nd[b] = 1.0 - ((sums - first) / (cnt - 1)).sum() / first.sum() if first.sum() > 0 else np.nan
        ser = {}
        for g in np.unique(gen1):
            m = gen1 == g
            if x1[m].sum() > 0:
                ser[int(g)] = float(1.0 - xr[m].sum() / x1[m].sum())
        out.append(MetricValue(
            n1, float(red), n=len(elig), series=ser or None,
            meta={"wilcoxon_p": _wilcoxon_greater(x1, xr), "median_pair_reduction":
                  _fin(np.median(np.where(x1 > 0, 1 - xr / np.where(x1 > 0, x1, 1), np.nan)[x1 > 0])),
                  "n_pairs": len(elig), "n_excluded_unflagged_first": int(excl_flag),
                  "mean_I1": float(x1.mean()), "mean_Irest": float(xr.mean()), "n_agents": int(len({k[0] for k, _ in elig})),
                  "n_sources": int(len({k[1] for k, _ in elig}))},
            **_null_fields(float(red), nd, "greater")))
    # ---- tasso di ri-esposizione (include le coppie senza ri-esposizioni)
    death = {d["agent"]: d["t"] for d in run.events("death")}
    t_last = _run_last_t(run)
    rows = []
    for (a, _src), ev in pairs:
        t1 = ev[0]["t"]
        end = death.get(a, t_last)
        L = end - t1
        if L < min_window:
            continue
        times = np.array([e["t"] for e in ev[1:]], dtype=float)
        times = times[times <= end]
        half = t1 + L / 2.0
        ne = int((times <= half).sum())
        nl = int(times.size - ne)
        rows.append((ev[0]["gen"], L / 2.0, ne, nl))
    if not rows:
        out.append(degenerate(n2, f"nessuna coppia con finestra di osservazione >= {min_window} tick"))
    else:
        g_, h_, ne_, nl_ = (np.array(c) for c in zip(*rows))
        re = ne_ / h_
        rl = nl_ / h_
        tot_n = ne_ + nl_
        if re.sum() <= 0:
            out.append(degenerate(n2, "nessuna ri-esposizione nella prima meta' delle finestre: tasso non confrontabile",
                                  n=len(rows)))
        else:
            red2 = 1.0 - rl.sum() / re.sum()
            nd2 = np.empty(n_null)
            for b in range(n_null):
                e_ = rng.binomial(tot_n, 0.5)
                l_ = tot_n - e_
                den = float((e_ / h_).sum())
                nd2[b] = 1.0 - float((l_ / h_).sum()) / den if den > 0 else np.nan
            ser = {}
            for g in np.unique(g_):
                m = g_ == g
                if re[m].sum() > 0:
                    ser[int(g)] = float(1.0 - rl[m].sum() / re[m].sum())
            out.append(MetricValue(
                n2, float(red2), n=len(rows), series=ser or None,
                meta={"wilcoxon_p": _wilcoxon_greater(re, rl), "n_pairs": len(rows),
                      "n_re_exposures": int(tot_n.sum()), "n_pairs_without_reexposure": int((tot_n == 0).sum())},
                **_null_fields(float(red2), nd2, "greater")))
    return out


@metric("welfare.care", requires=("interaction", "state"))
def welfare_care(
    run: RunReader,
    rng: np.random.Generator,
    injury_quantile: float = 0.2,
    care_kinds: Sequence[str] = ("care",),
    max_staleness: float | None = None,
    block_ticks: int = 500,
    max_events: int = 20000,
    min_events: int = 10,
    n_null: int = 200,
) -> list[MetricValue]:
    """Cura verso i feriti (vedi docstring del modulo, famiglia welfare.care).

    Parametri: injury_quantile (quantile di integrity sotto cui un agente e' 'ferito'), care_kinds,
    max_staleness (tick massimi dall'ultimo state per fidarsi dell'integrity; None = nessun limite),
    block_ticks (blocco della permutazione dei destinatari), max_events, min_events, n_null."""
    name = "welfare.care_of_injured"
    care = [e for e in run.events("interaction") if e["kind"] in set(care_kinds) and e["src"] != e["dst"]]
    states = run.events("state")
    if len(care) < min_events:
        return [degenerate(name, f"meno di {min_events} eventi di cura ({len(care)})", n=len(care))]
    integ = np.array([e["integrity"] for e in states], dtype=float)
    thr = float(np.quantile(integ, injury_quantile))
    lt = _lifetimes(run)
    agents = np.array(sorted({e["agent"] for e in states} | {e["src"] for e in care} | {e["dst"] for e in care}))
    aidx = {int(a): i for i, a in enumerate(agents)}
    A = agents.size
    st_t: dict[int, list[float]] = {}
    st_v: dict[int, list[float]] = {}
    for e in states:
        st_t.setdefault(aidx[e["agent"]], []).append(e["t"])
        st_v.setdefault(aidx[e["agent"]], []).append(e["integrity"])
    # eventi la cui destinazione ha uno stato noto
    keep = []
    for i, e in enumerate(care):
        d = aidx[e["dst"]]
        ts = st_t.get(d)
        if ts is None:
            continue
        k = np.searchsorted(np.array(ts), e["t"], side="right") - 1
        if k < 0:
            continue
        if max_staleness is not None and e["t"] - ts[k] > max_staleness:
            continue
        keep.append(i)
    if len(keep) < min_events:
        return [degenerate(name, f"meno di {min_events} eventi di cura con stato noto del destinatario ({len(keep)})",
                           n=len(keep))]
    care = [care[i] for i in keep]
    sel = _subsample_sorted(rng, len(care), max_events)
    care = [care[i] for i in sel]
    E = len(care)
    t = np.array([e["t"] for e in care], dtype=float)
    gen = np.array([e["gen"] for e in care])
    src = np.array([aidx[e["src"]] for e in care])
    dst = np.array([aidx[e["dst"]] for e in care])
    start = np.array([lt.get(int(a), (-np.inf, np.inf))[0] for a in agents])
    end = np.array([lt.get(int(a), (-np.inf, np.inf))[1] for a in agents])
    alive = (start[None, :] <= t[:, None]) & (t[:, None] <= end[None, :])
    known = np.zeros((E, A), dtype=bool)
    injured = np.zeros((E, A), dtype=bool)
    for a, ts in st_t.items():
        arr = np.array(ts, dtype=float)
        vals = np.array(st_v[a], dtype=float)
        k = np.searchsorted(arr, t, side="right") - 1
        ok = k >= 0
        if max_staleness is not None:
            ok &= (t - arr[np.clip(k, 0, None)]) <= max_staleness
        known[:, a] = ok
        injured[:, a] = ok & (vals[np.clip(k, 0, None)] <= thr)
    cand = alive & known
    cand[np.arange(E), src] = False
    cand[np.arange(E), dst] = True
    flag = injured & cand
    block = (t // max(1, int(block_ticks))).astype(np.int64)
    td = _Targeting(t, gen, src, dst, cand, flag, block)
    if td.n_flag.sum() <= 0:
        return [degenerate(name, "nessun agente ferito tra i candidati degli eventi di cura", n=E, threshold=thr)]
    obs, pf, po, null, fixed, ser = _run_targeting_test(td, rng, n_null, "ratio")
    if not np.isfinite(obs):
        return [degenerate(name, "p_altri = 0 o non definito: rapporto non calcolabile", n=E, p_injured=_fin(pf))]
    hit = flag[np.arange(E), dst]
    return [MetricValue(
        name, float(obs), n=E, series=ser or None,
        meta={"p_injured": _fin(pf), "p_other": _fin(po), "difference": _fin(pf - po),
              "injury_threshold": thr, "injury_quantile": float(injury_quantile),
              "n_events": E, "n_hits_on_injured": int(hit.sum()), "hit_share": float(hit.mean()),
              "expected_hit_share_uniform": float((td.n_flag / np.maximum(td.n_flag + td.n_other, 1)).mean()),
              "null_fixed_fraction": float(fixed), "block_ticks": int(block_ticks)},
        **_null_fields(obs, null, "greater"))]


@metric("welfare.pain_task_switch", requires=("action", "state"))
def welfare_pain_task_switch(
    run: RunReader,
    rng: np.random.Generator,
    window: int = 100,
    lag: int = 0,
    min_n: int = 30,
    n_null: int = 500,
) -> list[MetricValue]:
    """Proxy debole dolore -> cambio di compito (vedi docstring del modulo, famiglia welfare.pain_task_switch).

    Parametri: window (tick), lag (0 = stessa finestra; 1 = dolore in w, cambio in w+1), min_n
    (coppie agente-finestra minime), n_null."""
    name = "welfare.pain_task_switch"
    t_min = min(run.events("state")[0]["t"], run.events("action")[0]["t"])
    # dolore medio per (agente, finestra)
    pain_sum: dict[tuple[int, int], list[float]] = {}
    gen_of: dict[tuple[int, int], int] = {}
    for e in run.events("state"):
        k = (e["agent"], int((e["t"] - t_min) // window))
        pain_sum.setdefault(k, []).append(e["pain"])
        gen_of.setdefault(k, e["gen"])
    # indicatore di cambio compito e numero di segmenti per (agente, finestra)
    last_task: dict[int, str] = {}
    switch: dict[tuple[int, int], int] = {}
    nseg: dict[tuple[int, int], int] = {}
    for e in run.events("action"):
        a = e["agent"]
        k = (a, int((e["t"] - t_min) // window))
        nseg[k] = nseg.get(k, 0) + 1
        sw = a in last_task and last_task[a] != e["task"]
        switch[k] = max(switch.get(k, 0), int(sw))
        last_task[a] = e["task"]
    rows = []
    for (a, w), ps in pain_sum.items():
        k2 = (a, w + lag)
        if k2 in switch:
            rows.append((a, w, float(np.mean(ps)), switch[k2], nseg[k2], gen_of[(a, w)]))
    if len(rows) < min_n:
        return [degenerate(name, f"meno di {min_n} coppie (agente, finestra) con dolore e azioni ({len(rows)})", n=len(rows))]
    rows.sort()
    ag = np.array([r[0] for r in rows])
    pain = np.array([r[2] for r in rows])
    sw = np.array([r[3] for r in rows], dtype=float)
    ns = np.array([r[4] for r in rows], dtype=float)
    gen = np.array([r[5] for r in rows])
    if np.ptp(pain) <= 1e-12 or np.ptp(sw) == 0:
        return [degenerate(name, "dolore costante o indicatore di cambio costante: correlazione non definita",
                           n=len(rows), switch_rate=float(sw.mean()))]
    rp = sps.rankdata(pain)
    n1 = int(sw.sum())
    n0 = sw.size - n1
    rank_val = np.array([(n0 + 1) / 2.0, n0 + (n1 + 1) / 2.0])
    obs = _pearson(rp, rank_val[sw.astype(int)])
    nd = np.empty(n_null)
    ag_sorted = ag  # ordinato per agente (rows ordinate)
    for b in range(n_null):
        nd[b] = _pearson(rp, rank_val[sw[_perm_within(rng, ag_sorted)].astype(int)])
    ser = {}
    for g in np.unique(gen):
        m = gen == g
        if m.sum() >= min_n and np.ptp(sw[m]) > 0 and np.ptp(pain[m]) > 1e-12:
            ser[int(g)] = float(sps.spearmanr(pain[m], sw[m]).statistic)
    rho_ns = sps.spearmanr(pain, ns).statistic if np.ptp(ns) > 0 else float("nan")
    return [MetricValue(
        name, float(obs), n=int(len(rows)), series=ser or None,
        meta={"switch_rate": float(sw.mean()), "rho_pain_vs_n_segments": _fin(rho_ns), "window": int(window),
              "lag": int(lag), "n_agents": int(np.unique(ag).size),
              "warning": "proxy debole: correlazionale, nessuna direzione causale"},
        **_null_fields(float(obs), nd, "two-sided"))]
