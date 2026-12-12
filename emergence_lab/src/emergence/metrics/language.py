"""Metriche del linguaggio emergente nel campo (frame continui 8 bande x 4 componenti = 32 dim).

Quattro famiglie registrate, tutte con prefisso `lang.`:

  lang.channel   (requires listen_trial)  il canale e' usato causalmente?
  lang.structure (requires utterance)     esiste struttura a cluster nei frame, ed e' semantica?
  lang.info      (requires utterance)     informazione messaggio<->referente, compositionalita', Zipf
  lang.dynamics  (requires utterance)     diversita' del campo, cluster nuovi e stabili, trasmissibilita'
                                          tra generazioni, dialetti

Convenzioni comuni
------------------
* Fonte dei dati: solo gli eventi `utterance` (frames -> array 'frames', referent = verita' del
  simulatore), `listen_trial` e `birth`. Per default si usano solo le utterance con mode='field'
  (le tracce chimiche, mode='trace', si escludono; `mode='any'` le include).
* Un frame e' "silenzioso" se la sua norma euclidea e' < `silence_norm` (default 1e-3): i frame
  silenziosi non entrano mai nei pool di clustering e valgono "id speciale" nelle stringhe di cluster.
* Spazio di lavoro: pool dei frame non silenziosi -> z-score per dimensione -> PCA a `d` componenti
  (default 6). I null e i fit sono tutti nello stesso spazio.
* Ogni valore non banale porta un null (null_mean, null_sd, z, p). I p sono con correzione +1
  (Phipson & Smyth). Dati insufficienti o varianza nulla -> `degenerate(...)`, mai NaN.
* Tutta la casualita' passa dal Generator `rng` (stesso log + stesso seed = stessi numeri); i
  sottocampionamenti (`max_utterances`, `max_points`, ...) tengono i tempi bassi.
* Limite generale: i frame della stessa utterance (e dello stesso parlante) sono correlati, ma i
  null parametrici trattano i frame come iid. Questo rende i test (a) e (b) di lang.structure
  leggermente anti-conservativi quando poche utterance contribuiscono molti frame simili: il
  test semantico (c) lavora invece a livello di utterance. Nessuna di queste misure prova che
  il canale sia "linguaggio": provano al piu' struttura, contenuto informativo e uso causale.

==========================================================================================
1. lang.channel
==========================================================================================
Input: eventi `listen_trial` raggruppati per (listener, context). Per ogni gruppo: riga fattuale
(media delle p_action con condition='factual'), righe sostituite (condition 'shuffled' e
'substituted', una riga per messaggio) e riga azzerata ('zeroed').

Metriche:
  lang.cic             CIC (Lowe et al. 2019) in bit: per contesto I(M;A) con M uniforme sui
                       messaggi {fattuale, sostituiti/mescolati} (il messaggio azzerato e'
                       ESCLUSO: non e' un messaggio alternativo ma l'assenza di messaggio),
                       cioe' H(media delle righe) - media(H(riga)); media sui contesti.
  lang.msg_shift_kl    media sui contesti di KL(p_fattuale || p_mescolato) in bit (mescolato =
                       righe 'shuffled'; se non ci sono, 'substituted'; media delle KL per riga).
  lang.msg_shift_zeroed media sui contesti di KL(p_fattuale || p_azzerato).
  lang.reward_drop     media sui contesti di reward_fattuale - reward_mescolato (stesse righe di
                       msg_shift_kl, solo i contesti con reward in entrambe le condizioni).
  lang.channel_used    1.0 se CIC > null (p<alpha) E reward_drop > 0 con p<alpha; 0.0 altrimenti.
                       E' la regola della ricerca 02: "comunicazione = CIC > null E calo di
                       reward con messaggi rimossi". Se il reward non e' loggato la regola non e'
                       valutabile: stato degenerate (il CIC resta riportato).

Null (perche' NON una permutazione delle etichette): p_action sono distribuzioni ESATTE della
policy dell'ascoltatore, e il CIC con M uniforme sulle righe di un contesto e' una divergenza
tra righe: NON dipende dall'identita' o dall'etichetta del messaggio, solo da quanto le righe
differiscono. Permutare le etichette di condizione DENTRO un contesto lascia quindi il CIC
invariato (null degenere = osservato), e permutare le righe TRA contesti dello stesso
ascoltatore fa salire il CIC di tutta la variazione dovuta al contesto (il null supera
l'osservato anche per un ascoltatore che usa i messaggi): in nessuno dei due casi il null
distingue "usa il messaggio" da "non lo usa". L'ipotesi nulla corretta e' "l'ascoltatore ignora
il messaggio", per la quale tutte le righe del contesto coincidono e il CIC e' 0 a meno di un
rumore di fondo numerico/comportamentale (non-linearita' della rete per input diversi che
non portano informazione). Percio':
  * null_mean = `cic_floor` (default 0.01 bit; `kl_floor` per le KL), il rumore di fondo
    dichiarato (parametro: va calibrato con un ascoltatore di controllo se disponibile);
  * p = test a inversione di segno (sign-flip, `n_perm` permutazioni) sulle differenze
    (valore_del_contesto - floor): sotto H0 le differenze sono simmetriche attorno a 0; l'unita'
    di replica e' il contesto. null_sd/z derivano dalla stessa distribuzione di inversione di
    segno.
  * Come riferimento la permutazione richiesta dalla ricerca (scambio delle righe-messaggio TRA
    contesti dello stesso ascoltatore, marginali conservate) e' riportata come DIAGNOSTICA, non come
    null: `meta['cic_cross_context']` = CIC medio dopo lo scambio (`n_cross` ripetizioni) e
    `meta['p_cross_context']` = frazione di scambi con CIC >= osservato. Se il contesto domina sulle
    azioni (caso tipico), il CIC scambiato supera l'osservato anche con ascoltatore che usa il
    messaggio: quel p e' conservativo (puo' solo mancare un effetto, mai inventarlo) e va letto
    come "il messaggio sposta l'ascoltatore piu' di quanto il contesto lo faccia variare".
  * reward_drop: sign-flip sulle differenze appaiate per contesto, null 0.
Failure mode noti: il CIC e' a un passo e condizionato solo al contesto loggato; messaggi sostituiti
fuori distribuzione possono muovere la rete senza che il canale sia "usato" (dipende dal floor);
un reward_drop non nullo con CIC ~ 0 indica un effetto di distribuzione, non di contenuto.
NON dimostra: che il contenuto del messaggio sia quello veicolato (serve lang.info), ne' che il
canale sia stato selezionato per comunicare (serve il controllo con ascoltatore da zero).

==========================================================================================
2. lang.structure
==========================================================================================
Input: frame non silenziosi di (fino a `max_utterances`) utterance, spazio standardizzato + PCA(d).
Tre test, ciascuno confrontato con un null GAUSSIANO a media/covarianza adattate (non uniforme:
un nube gaussiana batte sempre un null uniforme, vedi ricerca 02):

  (a) lang.cluster.bic_gain   BIC(k=1) - min_{k=2..K} BIC(GMM full-cov, k). Null: bootstrap
      parametrico dal fit a 1 componente (stessa n, stessa procedura di selezione). Un valore
      positivo e alto = piu' componenti spiegano i dati meglio di una sola gaussiana piena.
  lang.cluster.k_hat          argmin_k BIC (k=1..K). Null: lo stesso k_hat sui campioni bootstrap.
  (b) lang.cluster.split_half_ari  max su k in {2,4,8,16,K} (<= min(K, n/40)) dell'ARI medio tra k-means(k)
      addestrato sulla meta' A e predetto su B e k-means(k) addestrato su B (`n_splits` split
      casuali). Il massimo su k (stessa procedura sul null) evita di dipendere da k_hat, che il
      numero di parametri del GMM limita a n/(5 p) componenti. Null: stessa statistica su campioni
      del fit gaussiano a 1 componente. Una suddivisione stabile di una gaussiana e' possibile
      (la stabilita' non e' realta'): per questo si confronta con il null e non con 0.
  (c) lang.cluster.semantic_F.<attr>  rapporto di Fisher tra/dentro, F = [SS_tra/(g-1)] /
      [SS_dentro/(n-g)] per ogni attributo del referent (tutte le chiavi di utterance.referent),
      sulle medie dei frame di ogni utterance (spazio PCA). Si scartano i gruppi con 1 sola
      utterance; attributi quasi-continui (piu' di meta' dei valori singoletti) -> degenerate.
      Null: permutazione dei valori dell'attributo tra utterance (`n_perm`). In meta: p_holm
      (correzione di Holm sugli attributi). Domanda diretta: "la struttura e' semantica?"
  lang.cluster.structure_declared  1.0 se (a) E (b) battono il null con p<alpha E almeno un
      attributo ha p_holm<alpha; 0.0 altrimenti (con meta['reasons'] che spiega). Senza attributi
      di referent la dichiarazione non e' valutabile -> degenerate (con gli esiti di (a),(b) in meta).
Failure mode: BIC full-cov su dati molto non gaussiani (code pesanti, varieta' curve) tende a
spezzare: il null gaussiano lo rileva solo se i dati reali sono davvero piu' multimodali di una
gaussiana, ma una distribuzione unimodale fortemente non gaussiana puo' ancora essere
dichiarata (cluster != strutture 'fonemiche'). Verifica empirica (nostro log sintetico, singola
nube t di Student a 4 gdl anisotropa, 20 seed): il test BIC (a) la segnala 20/20 volte, lo
split-half (b) 0/20: per questo la dichiarazione richiede (a) E (b) E semantica, mai (a) da solo.
La struttura da idiosincrasia del parlante non e' lingua (vedi anche lang.dynamics.dialect). NON dimostra: che i cluster siano simboli
discreti di una lingua, ne' che la mappa cluster->significato sia composizionale.

==========================================================================================
3. lang.info
==========================================================================================
Discretizzazione: k-means (k = parametro `k`; se None, k_hat dal BIC GMM con K=`K`, almeno 2)
sul pool dei frame non silenziosi; ogni utterance -> stringa di T_max id di cluster (un id per
posizione di frame); frame silenziosi e posizioni oltre la fine dell'utterance valgono l'id
speciale k (PAD). Tutte le misure dipendono da questa discretizzazione (ricerca 02 par. 4, 6).
  lang.mi.<attr>   nmi_excess = (MI - media null)/sqrt(H(m)H(r)) tra stringa-messaggio e attributo,
                   null per permutazione dell'attributo tra utterance (info.perm_mi). value e'
                   gia' l'eccesso sul null, per cui null_mean = 0 in questa scala; MI grezza e
                   null in bit in meta. Lingua olistica (un messaggio per referente) = MI massima
                   ma non composizionale.
  lang.mi.joint    idem con il referente congiunto (tupla di tutti gli attributi).
  lang.posdis      Chaabouni 2020: media sulle posizioni j (con H(s_j)>0) di
                   [I(s_j;a1) - I(s_j;a2)]/H(s_j), a1 = attributo con MI massima, a2 = secondo.
                   Con un solo attributo a2 contribuisce 0. Null: permutazione congiunta degli
                   attributi tra utterance (conserva le marginali). Ceco ai codici
                   indipendenti dalla posizione.
  lang.bosdis      come posdis ma con n_c = numero di occorrenze del cluster c nel messaggio
                   (bag of symbols), media sui cluster c con H(n_c)>0 (PAD escluso).
  lang.topsim      Spearman tra distanze di referente (Hamming sugli attributi) e distanze di
                   messaggio (euclidea sui frame con zero-padding a T_max) su un sottocampione di
                   `max_utterances_topsim` utterance. Null di Mantel: permutazione simultanea di
                   righe e colonne della matrice dei messaggi (`n_perm_topsim`). Riporta z (anche in
                   meta). Una mappa liscia da input strutturati da' topsim alto 'gratis': va
                   confrontata con un parlante a pesi casuali.
  lang.zipf        tau di Kendall tra frequenza del referente (conteggio delle utterance con lo
                   stesso referente completo) e lunghezza del messaggio (n. frame non silenziosi),
                   per utterance. La legge di abbreviazione predice tau < 0: p = coda 'less',
                   null = permutazione delle lunghezze. Se > 80% dei messaggi ha la lunghezza
                   massima osservata (saturazione, ricerca 02 par. 5) o la frequenza e' costante,
                   status degenerate (tau in meta).
  lang.unique_ratio    messaggi distinti / utterance. Null: shuffle indipendente dei cluster-id in
                   ogni posizione tra utterance (conserva le marginali per posizione, rompe le
                   dipendenze tra posizioni).
  lang.message_entropy entropia in bit della distribuzione delle stringhe-messaggio; stesso null.
Failure mode: NMI cresce con k (il null per permutazione corregge solo il bias plug-in, non la
dipendenza dalla scelta di k); posdis/bosdis assumono #attributi ~ lunghezza e codici di
giustapposizione; topsim ha basso accordo con posdis/bosdis (Chaabouni). NON dimostra: che gli
ascoltatori usino quei cluster (serve lang.channel) ne' la generalizzazione a combinazioni nuove.

==========================================================================================
4. lang.dynamics (serie per generazione; value = media sulle generazioni valide)
==========================================================================================
Utterance campionate per generazione (`max_utterances_per_gen`), spazio condiviso tra generazioni.
  lang.field_diversity.pr     participation ratio (sum l)^2 / sum l^2 degli autovalori l della
                              covarianza dei frame (z-score globale a 32 dim) per generazione: la
                              DIMENSIONE EFFETTIVA del campo. E' invariante di scala: un campo che
                              collassa su un punto con rumore isotropo ha PR ALTO (non basso); per
                              questo non e' l'unico indicatore di collasso.
  lang.field_diversity.vendi  score di Vendi (Friedman & Dieng) con kernel RBF a banda fissa (mediana
                              delle distanze sul campo complessivo, uguale per tutte le generazioni):
                              exp(entropia degli autovalori di K/n) su <= `n_kernel` frame ~ numero di
                              "tipi di frame" distinti; cala quando il vocabolario di frame collassa.
  lang.field_diversity.dispersion  traccia della covarianza della generazione / varianza totale
                              globale: quanto il campo e' disperso rispetto all'insieme (cala se il
                              campo si contrae, anche isotropicamente).
                              Tutte e tre: stesso numero di frame per generazione (sottocampione).
                              Null (di tutte): etichette di generazione permutate tra UTTERANCE;
                              value = media delle generazioni, due code. meta: collapse_alarm
                              (True se una generazione cala piu' di `collapse_frac` rispetto al
                              massimo precedente E piu' di 2 errori standard bootstrap congiunti),
                              collapse_gens, se_per_gen, trend_tau/p (Mann-Kendall sulla serie).
  lang.novel_stable_clusters  per gen g (non la prima): centroidi k-means(`k_ref`) addestrati su
                              meta' dei frame di gen < g; soglia = percentile `thr_percentile`
                              delle distanze del held-out (l'altra meta'); outlier = frame di g
                              oltre soglia; k-means(`k_new`) sugli outlier con i cluster sovrapposti
                              fusi (una novita' ampia conta 1); un cluster conta se ha >= `min_count`
                              frame, >= `min_speakers` parlanti distinti (filtro di persistenza
                              anti noisy-TV / idiosincrasia di un parlante) E se e' compatto
                              rispetto alla sua novita' (RMS del cluster / distanza del suo
                              centroide dal centroide di riferimento piu' vicino <=
                              `compact_ratio`: le code di una nube gaussiana non lo soddisfano).
                              Null: stessa procedura con le etichette di generazione permutate tra
                              utterance (`n_perm_novel`). meta.persist_next_frac[g] = frazione dei
                              cluster contati in g ancora popolati (>= `min_count` frame entro 2
                              raggi) nella generazione successiva: persistenza nel tempo. Una
                              generazione e' "nuova" solo alla prima comparsa: dalla successiva i
                              suoi cluster fanno parte del riferimento.
  lang.decodability[.<attr>]  per g >= 1: regressione logistica addestrata sulle utterance della
                              generazione precedente (feature = media, primo e ultimo frame non
                              silenzioso, spazio PCA) per predire l'attributo del referent,
                              testata su g. value = accuratezza - baseline (classe maggioritaria
                              del training applicata al test); media sulle gen. Null: permutazione
                              dei referent di test (`n_perm_decod`). E' la trasmissibilita' tra
                              generazioni (apprendimento iterato); `lang.decodability` e' la media
                              sugli attributi.
  lang.dialect                Spearman tra la distanza MMD (kernel RBF, banda = mediana delle
                              distanze, stimatore non distorto, troncato a 0) delle
                              distribuzioni di frame dei parlanti e la distanza di parentela (cammino piu' breve nel grafo genitore-figlio
                              da birth.parents, troncato a `kin_max_hops`, non imparentati =
                              kin_max_hops+1; senza parentele connesse si usa birth.lineage 0/1).
                              Null di Mantel sui parlanti (`n_perm_dialect`), coda 'greater'.
  lang.dialect.within_between rapporto distanza media tra gruppi / dentro gruppi (birth.group,
                              altrimenti birth.lineage); null permutando le etichette di gruppo.
Failure mode: pr/vendi/dispersion dipendono dal numero di frame (per questo si equalizza) e
misurano cose diverse (vedi sopra); i dialetti confondono parlante e CONTENUTO (parlanti diversi
parlano di referent diversi: filtrare per referent se possibile); novita' =
rumore se il simulatore emette frame casuali: il filtro parlanti/compattezza e il null per
permutazione lo riducono ma non lo annullano; decodability misura trasmissione di informazione,
non comprensione dell'ascoltatore; dialetti tra gruppi possono riflettere solo la fisiologia
(bande sensibili ereditate) e non cultura. NON dimostra: evoluzione culturale cumulativa.
"""
from __future__ import annotations

import functools
import warnings
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as sps
from threadpoolctl import threadpool_limits
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from .. import info
from ..runlog import RunReader
from ..stats import holm, mann_kendall, permutation_p, z_vs_null
from .base import MetricValue, degenerate, metric

_EPS = 1e-12


# ----------------------------------------------------------------------------------------
# utilita' generiche
# ----------------------------------------------------------------------------------------
def _single_thread(fn):
    """Esegue la famiglia con BLAS/OpenMP a 1 thread: i problemi sono piccoli (k-means/GMM su
    ~1e3 punti, ripetuti centinaia di volte) e la sincronizzazione dei thread costa piu' del calcolo
    (10-20x piu' lento su macchine condivise). Non cambia i risultati."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with threadpool_limits(limits=1):
            return fn(*args, **kwargs)

    return wrapper


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def _finite(x: Any) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _null_stats(obs: float, null: Sequence[float], tail: str = "greater") -> dict[str, float | None]:
    a = np.asarray(list(null), dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return {"null_mean": None, "null_sd": None, "z": None, "p": None}
    z = z_vs_null(obs, a)
    return {
        "null_mean": float(a.mean()),
        "null_sd": float(a.std(ddof=1)),
        "z": float(z) if np.isfinite(z) else None,
        "p": float(permutation_p(obs, a, tail)),
    }


def _mv(name: str, value: float, n: int, null: Mapping[str, Any] | None = None, **kw: Any) -> MetricValue:
    if not _finite(value):
        return degenerate(name, "valore non finito", n=n)
    nul = dict(null or {})
    return MetricValue(name=name, value=float(value), n=int(n), **nul, **kw)


def _degs(names: Sequence[str], note: str, n: int = 0, **meta: Any) -> list[MetricValue]:
    return [degenerate(nm, note, n=n, **meta) for nm in names]


def _signflip(
    vals: np.ndarray, rng: np.random.Generator, floor: float = 0.0, n_perm: int = 500,
    tail: str = "greater",
) -> dict[str, float | None]:
    """Test a inversione di segno sulle differenze (vals - floor): sotto H0 la media dei valori e'
    `floor` e le differenze sono simmetriche attorno a 0. Ritorna null_mean/sd, z, p."""
    v = np.asarray(vals, float) - floor
    n = v.size
    obs = float(v.mean())
    if n < 2 or np.allclose(v, 0.0):
        return {"null_mean": float(floor), "null_sd": 0.0, "z": None, "p": 1.0 if n >= 2 else None}
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    null = (signs * v[None, :]).mean(axis=1)
    p = permutation_p(obs, null, tail)
    sd = float(null.std(ddof=1))
    return {
        "null_mean": float(floor + null.mean()),
        "null_sd": sd,
        "z": float(obs / sd) if sd > _EPS else None,
        "p": float(p),
    }


# ----------------------------------------------------------------------------------------
# caricamento utterance e spazio dei frame
# ----------------------------------------------------------------------------------------
@dataclass
class _Utt:
    id: int
    gen: int
    speaker: int
    referent: dict[str, Any] | None
    frames: np.ndarray  # (T, D) float64


def _load_utterances(
    run: RunReader,
    rng: np.random.Generator,
    max_total: int | None = None,
    max_per_gen: int | None = None,
    mode: str = "field",
) -> list[_Utt]:
    evs = run.events("utterance")
    if mode != "any":
        evs = [e for e in evs if (e.get("mode") or "field") == mode]
    idx = np.arange(len(evs))
    if max_per_gen is not None:
        by: dict[int, list[int]] = defaultdict(list)
        for i, e in enumerate(evs):
            by[int(e["gen"])].append(i)
        keep: list[int] = []
        for g in sorted(by):
            ii = np.asarray(by[g])
            if ii.size > max_per_gen:
                ii = rng.choice(ii, size=max_per_gen, replace=False)
            keep.extend(int(i) for i in ii)
        idx = np.asarray(sorted(keep), dtype=int)
    if max_total is not None and idx.size > max_total:
        idx = np.sort(rng.choice(idx, size=max_total, replace=False))
    out: list[_Utt] = []
    for i in idx:
        e = evs[int(i)]
        fr = np.asarray(run.array(e["frames"]), dtype=float)
        ref = e.get("referent")
        out.append(_Utt(int(e["id"]), int(e["gen"]), int(e["speaker"]), dict(ref) if ref else None, fr))
    return out


def _nonsilent(utts: Sequence[_Utt], silence_norm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frame non silenziosi di tutte le utterance: (frame, indice utterance, posizione nel messaggio)."""
    xs: list[np.ndarray] = []
    own: list[np.ndarray] = []
    pos: list[np.ndarray] = []
    dim = utts[0].frames.shape[1] if utts else 32
    for i, u in enumerate(utts):
        m = np.linalg.norm(u.frames, axis=1) >= silence_norm
        if m.any():
            xs.append(u.frames[m])
            own.append(np.full(int(m.sum()), i, dtype=int))
            pos.append(np.flatnonzero(m))
    if not xs:
        return np.zeros((0, dim)), np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    return np.vstack(xs), np.concatenate(own), np.concatenate(pos)


class _Space:
    """z-score per dimensione + PCA: lo spazio in cui si fanno cluster e null."""

    def __init__(self, pool: np.ndarray, d: int, rng: np.random.Generator) -> None:
        self.mean = pool.mean(axis=0)
        sd = pool.std(axis=0)
        self.std = np.where(sd < 1e-8, 1.0, sd)
        z = (pool - self.mean) / self.std
        self.flat = bool(sd.max() < 1e-8)  # tutti i frame identici: nessuna varianza da analizzare
        d_eff = int(max(1, min(d, z.shape[1], z.shape[0] - 1)))
        if not self.flat:
            sv = np.linalg.svd(z - z.mean(axis=0), compute_uv=False) ** 2
            rank = int((sv > 1e-9 * max(sv.sum(), _EPS)).sum())
            d_eff = int(max(1, min(d_eff, rank)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pca = PCA(n_components=d_eff, svd_solver="full", random_state=_seed(rng)).fit(z)
        self.d = d_eff

    def z(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.z(x))


def _sample_rows(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return np.sort(rng.choice(n, size=k, replace=False))


def _utt_means(x: np.ndarray, own: np.ndarray, n_utt: int) -> tuple[np.ndarray, np.ndarray]:
    """Media dei frame per utterance: (medie [n_utt, d], conteggio frame [n_utt])."""
    cnt = np.bincount(own, minlength=n_utt).astype(float)
    means = np.zeros((n_utt, x.shape[1]))
    for j in range(x.shape[1]):
        means[:, j] = np.bincount(own, weights=x[:, j], minlength=n_utt)
    nz = cnt > 0
    means[nz] /= cnt[nz][:, None]
    return means, cnt


# ----------------------------------------------------------------------------------------
# referenti
# ----------------------------------------------------------------------------------------
def _referent_table(utts: Sequence[_Utt]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Utterance con referent -> (indici, {attributo: codici int}, codici del referente completo).
    Valori convertiti a stringa (attributi categoriali); chiave assente -> '<NA>'."""
    idx = np.array([i for i, u in enumerate(utts) if u.referent], dtype=int)
    if idx.size == 0:
        return idx, {}, np.zeros(0, dtype=int)
    keys = sorted({k for i in idx for k in utts[i].referent})  # type: ignore[union-attr]
    attrs: dict[str, np.ndarray] = {}
    cols: list[list[str]] = []
    for k in keys:
        col = [str(utts[i].referent.get(k, "<NA>")) for i in idx]  # type: ignore[union-attr]
        cols.append(col)
        attrs[k] = info.encode(col)
    full = info.encode([tuple(c[j] for c in cols) for j in range(idx.size)])
    return idx, attrs, full


# ========================================================================================
# 1. lang.channel
# ========================================================================================
def _norm_rows(rows: Sequence[np.ndarray]) -> np.ndarray:
    a = np.clip(np.vstack(rows), 0.0, None)
    return a / np.clip(a.sum(axis=1, keepdims=True), _EPS, None)


@metric("lang.channel", requires=("listen_trial",))
@_single_thread
def lang_channel(
    run: RunReader,
    rng: np.random.Generator,
    cic_floor: float = 0.01,
    kl_floor: float = 0.01,
    n_perm: int = 500,
    n_cross: int = 20,
    min_contexts: int = 8,
    alpha: float = 0.05,
) -> list[MetricValue]:
    """Uso causale del canale (CIC, spostamento KL, calo di reward) con null a inversione di segno.

    Parametri: cic_floor / kl_floor = rumore di fondo in bit sotto l'ipotesi "il messaggio e'
    ignorato" (null_mean); n_perm = permutazioni del sign-flip; n_cross = ripetizioni del riferimento cross-contesto
    (permutazione delle righe sostituite tra contesti dello stesso ascoltatore); min_contexts = contesti minimi
    (altrimenti degenerate); alpha = soglia per `lang.channel_used`. Dettagli e motivazione del
    null nel docstring del modulo."""
    names = ["lang.cic", "lang.msg_shift_kl", "lang.msg_shift_zeroed", "lang.reward_drop", "lang.channel_used"]
    groups: dict[tuple[int, int], dict[str, list[tuple[np.ndarray, float | None]]]] = {}
    for e in run.events("listen_trial"):
        g = groups.setdefault((int(e["listener"]), int(e["context"])), defaultdict(list))
        g[e["condition"]].append((np.asarray(e["p_action"], float), e.get("reward")))

    ctx: list[dict[str, Any]] = []
    for (listener, context) in sorted(groups):
        g = groups[(listener, context)]
        fact = g.get("factual")
        if not fact:
            continue
        sizes = {len(p) for c in g.values() for p, _ in c}
        if len(sizes) != 1:
            continue
        shuf = g.get("shuffled", [])
        subs = g.get("substituted", [])
        repl_all = shuf + subs
        if not repl_all:
            continue
        kl_rows = shuf if shuf else subs
        pf = _norm_rows([np.mean([p for p, _ in fact], axis=0)])[0]
        zer = g.get("zeroed", [])
        rf = [r for _, r in fact if r is not None]
        rr = [r for _, r in kl_rows if r is not None]
        ctx.append({
            "listener": listener, "fact": pf,
            "repl_all": _norm_rows([p for p, _ in repl_all]),
            "repl_kl": _norm_rows([p for p, _ in kl_rows]),
            "zeroed": _norm_rows([np.mean([p for p, _ in zer], axis=0)])[0] if zer else None,
            "r_fact": float(np.mean(rf)) if rf else None,
            "r_repl": float(np.mean(rr)) if rr else None,
        })
    n_ctx = len(ctx)
    if n_ctx < min_contexts:
        return _degs(names, f"contesti validi insufficienti ({n_ctx} < {min_contexts})", n=n_ctx)

    cic = np.array([info.mutual_info_mixture(np.vstack([c["fact"][None, :], c["repl_all"]])) for c in ctx])
    kl_m = np.array([np.mean([info.kl_div(c["fact"], r) for r in c["repl_kl"]]) for c in ctx])
    kl_z = np.array([info.kl_div(c["fact"], c["zeroed"]) for c in ctx if c["zeroed"] is not None])
    dr = np.array([c["r_fact"] - c["r_repl"] for c in ctx if c["r_fact"] is not None and c["r_repl"] is not None])

    # riferimento: variazione dovuta solo al contesto (righe sostituite scambiate tra contesti
    # dello stesso ascoltatore, marginali conservate)
    by_l: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(ctx):
        by_l[c["listener"]].append(i)
    cross: list[float] = []
    for _ in range(n_cross):
        vals: list[float] = []
        for ids in by_l.values():
            if len(ids) < 2:
                continue
            pool = np.vstack([ctx[i]["repl_all"] for i in ids])
            pool = pool[rng.permutation(pool.shape[0])]
            o = 0
            for i in ids:
                m = ctx[i]["repl_all"].shape[0]
                vals.append(info.mutual_info_mixture(np.vstack([ctx[i]["fact"][None, :], pool[o:o + m]])))
                o += m
        if vals:
            cross.append(float(np.mean(vals)))
    cic_cross = float(np.mean(cross)) if cross else None
    p_cross = float((1 + sum(c >= float(cic.mean()) for c in cross)) / (len(cross) + 1)) if cross else None

    out: list[MetricValue] = []
    nul_c = _signflip(cic, rng, cic_floor, n_perm)
    out.append(_mv("lang.cic", float(cic.mean()), n_ctx, nul_c,
                   meta={"floor": cic_floor, "cic_cross_context": cic_cross, "p_cross_context": p_cross, "unit": "bit",
                         "n_listeners": len(by_l)}))
    nul_k = _signflip(kl_m, rng, kl_floor, n_perm)
    out.append(_mv("lang.msg_shift_kl", float(kl_m.mean()), n_ctx, nul_k, meta={"floor": kl_floor, "unit": "bit"}))
    if kl_z.size >= min_contexts:
        nul_z = _signflip(kl_z, rng, kl_floor, n_perm)
        out.append(_mv("lang.msg_shift_zeroed", float(kl_z.mean()), int(kl_z.size), nul_z,
                       meta={"floor": kl_floor, "unit": "bit"}))
    else:
        out.append(degenerate("lang.msg_shift_zeroed", "condizione 'zeroed' insufficiente", n=int(kl_z.size)))
    if dr.size >= min_contexts:
        nul_r = _signflip(dr, rng, 0.0, n_perm)
        out.append(_mv("lang.reward_drop", float(dr.mean()), int(dr.size), nul_r))
    else:
        out.append(degenerate("lang.reward_drop", "reward fattuale/mescolato non loggato abbastanza", n=int(dr.size)))

    cic_ok = nul_c["p"] is not None and nul_c["p"] < alpha and float(cic.mean()) > cic_floor
    if dr.size >= min_contexts:
        drop_ok = nul_r["p"] is not None and nul_r["p"] < alpha and float(dr.mean()) > 0
        out.append(MetricValue(
            "lang.channel_used", 1.0 if (cic_ok and drop_ok) else 0.0, n=n_ctx,
            note="CIC > null E reward_drop > 0 (regola ricerca 02)",
            meta={"cic_ok": bool(cic_ok), "reward_drop_ok": bool(drop_ok), "alpha": alpha}))
    else:
        out.append(degenerate("lang.channel_used", "reward non loggato: regola non valutabile", n=n_ctx,
                              cic_ok=bool(cic_ok)))
    return out


# ========================================================================================
# 2. lang.structure
# ========================================================================================
def _fit_gmm(x: np.ndarray, k: int, seed: int, n_init: int) -> GaussianMixture:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GaussianMixture(
            n_components=k, covariance_type="full", n_init=n_init if k > 1 else 1,
            reg_covar=1e-5, max_iter=200, random_state=seed,
        ).fit(x)


def _max_k(n: int, d: int, K: int) -> int:
    per_comp = d + d * (d + 1) // 2 + 1
    return int(max(1, min(K, n // (5 * per_comp))))


def _bic_curve(x: np.ndarray, K: int, rng: np.random.Generator, n_init: int, patience: int = 2) -> np.ndarray:
    """BIC di GMM full-cov per k = 1..k_max con arresto anticipato: ci si ferma quando `patience`
    valori consecutivi di k non migliorano il minimo corrente (stessa procedura su dati reali e
    null, quindi il confronto resta equo; sui dati gaussiani costa ~3 fit invece di K)."""
    k_max = _max_k(x.shape[0], x.shape[1], K)
    vals: list[float] = []
    best, worse = np.inf, 0
    for k in range(1, k_max + 1):
        b = float(_fit_gmm(x, k, _seed(rng), n_init).bic(x))
        vals.append(b)
        if b < best:
            best, worse = b, 0
        else:
            worse += 1
            if worse >= patience:
                break
    return np.array(vals)


def _bic_gain(curve: np.ndarray) -> tuple[float, int]:
    """BIC(1) - min_{k>=2} BIC(k) (puo' essere negativo) e k_hat = argmin. Curva di un solo punto -> (0, 1)."""
    if curve.size < 2:
        return 0.0, 1
    return float(curve[0] - curve[1:].min()), int(np.argmin(curve) + 1)


def _split_half_ari(
    x: np.ndarray, ks: Sequence[int], rng: np.random.Generator, n_splits: int, n_init: int = 2,
) -> tuple[float, int]:
    """Stabilita' split-half: per ogni k in `ks` ARI medio (su `n_splits` split casuali) tra
    k-means addestrato sulla meta' A e predetto su B e k-means addestrato su B. Ritorna
    (max_k ARI_k, k migliore). Si prende il massimo su k (stessa procedura sul null) perche' il k
    giusto non e' noto e un k troppo basso (BIC limitato dalla taglia del campione) rende l'ARI
    instabile anche per cluster ben separati."""
    n = x.shape[0]
    splits = []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        splits.append((perm[: n // 2], perm[n // 2:]))
    best, best_k = -np.inf, int(ks[0])
    for k in ks:
        vals: list[float] = []
        for a, b in splits:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ka = KMeans(k, n_init=n_init, random_state=_seed(rng)).fit(x[a])
                kb = KMeans(k, n_init=n_init, random_state=_seed(rng)).fit(x[b])
            vals.append(float(adjusted_rand_score(kb.labels_, ka.predict(x[b]))))
        m = float(np.mean(vals))
        if m > best:
            best, best_k = m, int(k)
    return float(best), best_k


def _fisher_ratio(feat: np.ndarray, y: np.ndarray, n_groups: int) -> float:
    cnt = np.bincount(y, minlength=n_groups).astype(float)
    n = feat.shape[0]
    grand = feat.mean(axis=0)
    ss_tot = float(((feat - grand) ** 2).sum())
    ss_b = 0.0
    for j in range(feat.shape[1]):
        m = np.bincount(y, weights=feat[:, j], minlength=n_groups) / np.clip(cnt, 1, None)
        ss_b += float((cnt * (m - grand[j]) ** 2).sum())
    ss_w = ss_tot - ss_b
    if ss_w <= _EPS or n_groups < 2 or n <= n_groups:
        return float("nan")
    return (ss_b / (n_groups - 1)) / (ss_w / (n - n_groups))


@metric("lang.structure", requires=("utterance",))
@_single_thread
def lang_structure(
    run: RunReader,
    rng: np.random.Generator,
    max_points: int = 2000,
    max_utterances: int = 5000,
    d: int = 6,
    K: int = 8,
    n_boot: int = 99,
    n_splits: int = 5,
    n_perm: int = 300,
    gmm_n_init: int = 2,
    silence_norm: float = 1e-3,
    min_points: int = 80,
    alpha: float = 0.05,
    mode: str = "field",
) -> list[MetricValue]:
    """Struttura a cluster nei frame: BIC-gain e split-half con null gaussiano + F semantico.

    Parametri: max_points = frame usati per (a),(b); max_utterances = utterance caricate;
    d = dimensioni PCA; K = massimo numero di componenti GMM (e di k per l'ARI); n_boot = campioni del null
    gaussiano (p minimo 1/(n_boot+1)); n_splits = split casuali per l'ARI; n_perm = permutazioni
    del test semantico; gmm_n_init = inizializzazioni GMM; silence_norm = soglia di silenzio;
    min_points = frame minimi; alpha = soglia per structure_declared; mode = 'field'|'trace'|'any'."""
    base_names = ["lang.cluster.bic_gain", "lang.cluster.split_half_ari", "lang.cluster.k_hat",
                  "lang.cluster.structure_declared"]
    utts = _load_utterances(run, rng, max_total=max_utterances, mode=mode)
    allx, own, _ = _nonsilent(utts, silence_norm)
    if allx.shape[0] < min_points:
        return _degs(base_names, f"frame non silenziosi insufficienti ({allx.shape[0]} < {min_points})",
                     n=int(allx.shape[0]))
    sel = _sample_rows(allx.shape[0], max_points, rng)
    space = _Space(allx[sel], d, rng)
    if space.flat:
        return _degs(base_names, "frame tutti identici: varianza nulla", n=int(allx.shape[0]))
    x = space(allx[sel])
    n, dd = x.shape
    if dd < 2:
        return _degs(base_names, "spazio a < 2 dimensioni (frame quasi costanti)", n=n)
    k_max = _max_k(n, dd, K)
    if k_max < 2:
        return _degs(base_names, "campione troppo piccolo per un GMM a 2 componenti", n=n)

    # (a) BIC con bootstrap parametrico dal fit a 1 componente
    curve = _bic_curve(x, K, rng, gmm_n_init)
    gain, k_hat = _bic_gain(curve)
    mu = x.mean(axis=0)
    cov = np.cov(x, rowvar=False) + 1e-8 * np.eye(dd)
    k_top = int(max(2, min(K, n // 40)))
    ari_ks = sorted({k for k in (2, 4, 8, 16, k_top) if 2 <= k <= k_top})
    null_gain: list[float] = []
    null_k: list[float] = []
    null_ari: list[float] = []
    for _ in range(n_boot):
        xb = rng.multivariate_normal(mu, cov, size=n, check_valid="ignore")
        cb = _bic_curve(xb, K, rng, gmm_n_init)
        gb, kb = _bic_gain(cb)
        null_gain.append(gb)
        null_k.append(kb)
        null_ari.append(_split_half_ari(xb, ari_ks, rng, n_splits)[0])
    ng = _null_stats(gain, null_gain)
    out: list[MetricValue] = [_mv(
        "lang.cluster.bic_gain", gain, n, ng,
        meta={"bic1": float(curve[0]), "bic_best": float(curve.min()), "k_max": k_max, "d": dd,
              "n_boot": n_boot, "null": "gaussiano a 1 componente (bootstrap parametrico)"})]
    # (b) stabilita' split-half
    ari, k_ari = _split_half_ari(x, ari_ks, rng, n_splits)
    na = _null_stats(ari, null_ari)
    out.append(_mv("lang.cluster.split_half_ari", ari, n, na,
                   meta={"k_best": k_ari, "k_values": ari_ks, "n_splits": n_splits,
                         "null": "gaussiano a 1 componente, stesso massimo su k"}))
    nk = _null_stats(float(k_hat), null_k)
    out.append(_mv("lang.cluster.k_hat", float(k_hat), n, nk, meta={"k_max": k_max, "bic": curve.tolist()}))

    # (c) rapporto di Fisher per attributo (utterance-level)
    xa = space(allx)
    means, cnt = _utt_means(xa, own, len(utts))
    ref_idx, attrs, _ = _referent_table(utts)
    keep = ref_idx[cnt[ref_idx] > 0] if ref_idx.size else ref_idx
    sem: list[MetricValue] = []
    pvals: list[float] = []
    sem_names: list[str] = []
    pos_in_ref = {int(i): j for j, i in enumerate(ref_idx)}
    for attr in sorted(attrs):
        nm = f"lang.cluster.semantic_F.{attr}"
        codes = attrs[attr][[pos_in_ref[int(i)] for i in keep]] if keep.size else np.zeros(0, dtype=int)
        if codes.size == 0:
            sem.append(degenerate(nm, "nessuna utterance con referent e frame non silenziosi"))
            continue
        c = info.encode(codes)
        counts = np.bincount(c)
        big = counts[c] >= 2
        if (~big).mean() > 0.5 or big.sum() < 6:
            sem.append(degenerate(nm, "attributo non categoriale o gruppi troppo piccoli", n=int(codes.size)))
            continue
        feat = means[keep][big]
        y = info.encode(c[big])
        g = int(y.max()) + 1
        if g < 2:
            sem.append(degenerate(nm, "attributo costante", n=int(big.sum())))
            continue
        f_obs = _fisher_ratio(feat, y, g)
        if not np.isfinite(f_obs):
            sem.append(degenerate(nm, "varianza dentro i gruppi nulla", n=int(big.sum())))
            continue
        null_f = [_fisher_ratio(feat, rng.permutation(y), g) for _ in range(n_perm)]
        st = _null_stats(f_obs, null_f)
        mv = _mv(nm, f_obs, int(big.sum()), st, meta={"n_groups": g})
        sem.append(mv)
        if mv.p is not None:
            pvals.append(mv.p)
            sem_names.append(nm)
    adj = holm(pvals)
    holm_by = dict(zip(sem_names, adj))
    for mv in sem:
        if mv.name in holm_by:
            mv.meta["p_holm"] = float(holm_by[mv.name])
    out.extend(sem)

    # dichiarazione
    a_ok = ng["p"] is not None and ng["p"] < alpha
    b_ok = na["p"] is not None and na["p"] < alpha
    sem_ok = bool(len(adj) and np.nanmin(adj) < alpha)
    detail = {"bic_gain_beats_null": bool(a_ok), "split_half_beats_null": bool(b_ok),
              "semantic_holm_ok": sem_ok, "n_attributes": len(attrs), "k_hat": k_hat}
    if not attrs or not pvals:
        out.append(degenerate("lang.cluster.structure_declared",
                              "nessun attributo semantico valutabile in utterance.referent", n=n, **detail))
    else:
        reasons = [r for r, ok in (("bic_gain", a_ok), ("split_half", b_ok), ("semantica", sem_ok)) if not ok]
        out.append(MetricValue(
            "lang.cluster.structure_declared", 1.0 if (a_ok and b_ok and sem_ok) else 0.0, n=n,
            note="" if not reasons else "non soddisfatti: " + ",".join(reasons), meta=detail))
    return out


# ========================================================================================
# 3. lang.info
# ========================================================================================
def _mi_codes(x: np.ndarray, y: np.ndarray, kx: int, ky: int) -> float:
    c = np.bincount(x * ky + y, minlength=kx * ky).reshape(kx, ky).astype(float)
    return info.mi_from_table(c)


def _disentanglement(syms: np.ndarray, attrs: np.ndarray, ks: int, ka: Sequence[int]) -> float:
    """Media su colonne j di syms (N x J) con H>0 di [I(s_j;a1) - I(s_j;a2)] / H(s_j)."""
    vals: list[float] = []
    for j in range(syms.shape[1]):
        s = syms[:, j]
        h = info.entropy_counts(np.bincount(s, minlength=ks))
        if h <= 1e-9:
            continue
        mis = sorted((_mi_codes(s, attrs[:, a], ks, ka[a]) for a in range(attrs.shape[1])), reverse=True)
        second = mis[1] if len(mis) > 1 else 0.0
        vals.append((mis[0] - second) / h)
    return float(np.mean(vals)) if vals else float("nan")


def _choose_k(x: np.ndarray, K: int, rng: np.random.Generator, n_init: int = 2) -> int:
    if _max_k(x.shape[0], x.shape[1], K) < 2:
        return 2
    _, k_hat = _bic_gain(_bic_curve(x, K, rng, n_init))
    return max(2, k_hat)


@metric("lang.info", requires=("utterance",))
@_single_thread
def lang_info(
    run: RunReader,
    rng: np.random.Generator,
    k: int | None = None,
    K: int = 8,
    d: int = 6,
    max_points: int = 3000,
    max_utterances: int = 3000,
    max_utterances_topsim: int = 400,
    n_perm: int = 200,
    n_perm_topsim: int = 200,
    silence_norm: float = 1e-3,
    saturation_frac: float = 0.8,
    min_utterances: int = 30,
    mode: str = "field",
) -> list[MetricValue]:
    """Informazione messaggio-referente, posdis/bosdis, topsim, Zipf, unicita' dei messaggi.

    Parametri: k = numero di cluster per discretizzare (None -> k_hat dal BIC GMM, >= 2);
    K = massimo per il BIC; d = dimensioni PCA; max_points = frame per il fit del k-means;
    max_utterances = utterance caricate; max_utterances_topsim = sottocampione per topsim
    (pairs = n(n-1)/2); n_perm / n_perm_topsim = permutazioni dei null; silence_norm = soglia di
    silenzio; saturation_frac = frazione di messaggi alla lunghezza massima oltre cui Zipf e'
    degenerate; min_utterances = utterance minime; mode = 'field'|'trace'|'any'."""
    names = ["lang.mi.joint", "lang.posdis", "lang.bosdis", "lang.topsim", "lang.zipf",
             "lang.unique_ratio", "lang.message_entropy"]
    utts = _load_utterances(run, rng, max_total=max_utterances, mode=mode)
    allx, own, pos = _nonsilent(utts, silence_norm)
    if len(utts) < min_utterances or allx.shape[0] < 20:
        return _degs(names, f"utterance/frame insufficienti ({len(utts)} utterance, {allx.shape[0]} frame)",
                     n=len(utts))
    sel = _sample_rows(allx.shape[0], max_points, rng)
    space = _Space(allx[sel], d, rng)
    if space.flat:
        return _degs(names, "frame tutti identici: varianza nulla", n=len(utts))
    xs = space(allx[sel])
    k_cl = int(k) if k is not None else _choose_k(xs, K, rng)
    k_cl = max(2, min(k_cl, xs.shape[0] // 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = KMeans(k_cl, n_init=3, random_state=_seed(rng)).fit(xs)
    lab = km.predict(space(allx))
    n_utt = len(utts)
    t_max = max(u.frames.shape[0] for u in utts)
    pad = k_cl
    codes = np.full((n_utt, t_max), pad, dtype=int)
    codes[own, pos] = lab
    msg = info.encode([tuple(r) for r in codes])
    lengths = np.bincount(own, minlength=n_utt)
    ks = k_cl + 1
    base_meta = {"k_clusters": k_cl, "t_max": t_max, "n_utterances": n_utt, "k_source": "param" if k else "bic"}
    out: list[MetricValue] = []

    # --- unique_ratio, message_entropy (null: shuffle per posizione)
    def _uniq_ent(c: np.ndarray) -> tuple[float, float]:
        _, cts = np.unique(c, axis=0, return_counts=True)
        return float(cts.size / c.shape[0]), info.entropy_counts(cts)

    ur, me = _uniq_ent(codes)
    nu: list[float] = []
    ne: list[float] = []
    for _ in range(n_perm):
        sh = np.column_stack([rng.permutation(codes[:, j]) for j in range(t_max)])
        u_, e_ = _uniq_ent(sh)
        nu.append(u_)
        ne.append(e_)
    out.append(_mv("lang.unique_ratio", ur, n_utt, _null_stats(ur, nu, "two-sided"), meta=dict(base_meta)))
    out.append(_mv("lang.message_entropy", me, n_utt, _null_stats(me, ne, "two-sided"),
                   meta={**base_meta, "unit": "bit"}))

    # --- misure con referente
    ref_idx, attrs, full = _referent_table(utts)
    if ref_idx.size < min_utterances:
        out.extend(_degs(["lang.mi.joint", "lang.posdis", "lang.bosdis", "lang.topsim", "lang.zipf"],
                         f"utterance con referent insufficienti ({ref_idx.size} < {min_utterances})",
                         n=int(ref_idx.size)))
        return out
    m_ref = msg[ref_idx]
    cod_ref = codes[ref_idx]
    nr = ref_idx.size
    live = [a for a in sorted(attrs) if attrs[a].max() > 0]
    for a in sorted(attrs):
        nm = f"lang.mi.{a}"
        if a not in live:
            out.append(degenerate(nm, "attributo costante", n=nr))
            continue
        r = info.perm_mi(m_ref, attrs[a], rng, n_perm)
        den = float(np.sqrt(r["h_x"] * r["h_y"]))
        sd = r["null_sd"] / den if den > _EPS else None
        out.append(_mv(nm, r["nmi_excess"], nr,
                       {"null_mean": 0.0, "null_sd": sd, "z": r["z"] if np.isfinite(r["z"]) else None, "p": r["p"]},
                       meta={**base_meta, "mi_bits": r["mi"], "mi_null_bits": r["null_mean"],
                             "h_message": r["h_x"], "h_attr": r["h_y"]}))
    if full.max() > 0:
        r = info.perm_mi(m_ref, full, rng, n_perm)
        den = float(np.sqrt(r["h_x"] * r["h_y"]))
        out.append(_mv("lang.mi.joint", r["nmi_excess"], nr,
                       {"null_mean": 0.0, "null_sd": r["null_sd"] / den if den > _EPS else None,
                        "z": r["z"] if np.isfinite(r["z"]) else None, "p": r["p"]},
                       meta={**base_meta, "mi_bits": r["mi"], "mi_null_bits": r["null_mean"]}))
    else:
        out.append(degenerate("lang.mi.joint", "referente costante", n=nr))

    # --- posdis / bosdis
    if not live:
        out.extend(_degs(["lang.posdis", "lang.bosdis"], "nessun attributo non costante", n=nr))
    else:
        A = np.column_stack([attrs[a] for a in live])
        ka = [int(A[:, j].max()) + 1 for j in range(A.shape[1])]
        counts = np.zeros((nr, k_cl), dtype=int)
        for c in range(k_cl):
            counts[:, c] = (cod_ref == c).sum(axis=1)
        kc = int(counts.max()) + 1

        def _pos(Am: np.ndarray) -> float:
            return _disentanglement(cod_ref, Am, ks, ka)

        def _bos(Am: np.ndarray) -> float:
            return _disentanglement(counts, Am, kc, ka)

        for nm, fn in (("lang.posdis", _pos), ("lang.bosdis", _bos)):
            obs = fn(A)
            if not np.isfinite(obs):
                out.append(degenerate(nm, "nessuna posizione/cluster con entropia > 0", n=nr))
                continue
            nul = [fn(A[rng.permutation(nr)]) for _ in range(n_perm)]
            out.append(_mv(nm, obs, nr, _null_stats(obs, nul),
                           meta={**base_meta, "attributes": live, "null": "permutazione congiunta degli attributi"}))

    # --- topsim
    sub = _sample_rows(nr, max_utterances_topsim, rng)
    ns = sub.size
    if ns < 10:
        out.append(degenerate("lang.topsim", "troppe poche utterance per topsim", n=ns))
    else:
        dim = utts[0].frames.shape[1]
        flat = np.zeros((ns, t_max * dim))
        for r_i, s_i in enumerate(sub):
            fr = utts[int(ref_idx[s_i])].frames
            flat[r_i, : fr.size] = fr.ravel()
        A_all = np.column_stack([attrs[a] for a in sorted(attrs)])[sub]
        dm = pdist(A_all, metric="hamming")
        ds = squareform(pdist(flat))
        iu = np.triu_indices(ns, 1)
        v_s = ds[iu]
        if dm.std() < _EPS or v_s.std() < _EPS:
            out.append(degenerate("lang.topsim", "distanze costanti (referenti o messaggi tutti uguali)", n=ns))
        else:
            rho = float(sps.spearmanr(dm, v_s).statistic)
            rm = sps.rankdata(dm)
            rm = (rm - rm.mean()) / rm.std()
            null_r = np.empty(n_perm_topsim)
            for b in range(n_perm_topsim):
                pi = rng.permutation(ns)
                vv = sps.rankdata(ds[np.ix_(pi, pi)][iu])
                null_r[b] = float(np.mean(rm * (vv - vv.mean()) / max(vv.std(), _EPS)))
            nst = _null_stats(rho, null_r)
            out.append(_mv("lang.topsim", rho, ns, nst,
                           meta={"z": nst["z"], "pairs": int(dm.size), "null": "Mantel (righe+colonne)",
                                 "referent_distance": "hamming", "message_distance": "euclidea sui frame, zero-padding"}))

    # --- zipf
    lens = lengths[ref_idx].astype(float)
    freq_codes = np.bincount(full)[full].astype(float)
    l_max = lens.max()
    sat = float((lens == l_max).mean())
    if sat > saturation_frac:
        out.append(degenerate("lang.zipf", f"lunghezze saturate: {sat:.0%} dei messaggi a lunghezza massima ({int(l_max)})",
                              n=nr, saturated_frac=sat, max_len=float(l_max)))
    elif freq_codes.std() < _EPS or lens.std() < _EPS:
        out.append(degenerate("lang.zipf", "frequenza o lunghezza costante", n=nr, saturated_frac=sat))
    else:
        tau = float(sps.kendalltau(freq_codes, lens).statistic)
        nul = [float(sps.kendalltau(freq_codes, rng.permutation(lens)).statistic) for _ in range(min(n_perm, 200))]
        st = _null_stats(tau, nul, "less")
        out.append(_mv("lang.zipf", tau, nr, st,
                       meta={"tail": "less (legge di abbreviazione: tau < 0)", "saturated_frac": sat,
                             "max_len": float(l_max), "n_referents": int(full.max()) + 1}))
    return out


# ========================================================================================
# 4. lang.dynamics
# ========================================================================================
DIV_NAMES = ("lang.field_diversity.pr", "lang.field_diversity.vendi", "lang.field_diversity.dispersion")


def _diversity(
    x: np.ndarray, sigma: float, total_var: float, rng: np.random.Generator, n_kernel: int = 300,
) -> np.ndarray:
    """(pr, vendi, dispersion) di un insieme di frame x (gia' standardizzati con la media/sd globali).

    pr          participation ratio (sum l)^2/sum l^2 degli autovalori della covarianza: dimensione
                effettiva (invariante di scala: NON cala se il campo si contrae in modo isotropo).
    vendi       score di Vendi con kernel RBF di banda `sigma` (fissa, uguale per tutte le
                generazioni): exp(entropia degli autovalori di K/n) su <= n_kernel frame; ~numero
                di "tipi di frame" distinti (1 se tutti i frame coincidono).
    dispersion  traccia della covarianza / varianza totale globale (1 = disperso quanto il campo
                complessivo; cala se il campo si contrae)."""
    nan3 = np.full(3, np.nan)
    if x.shape[0] < 3:
        return nan3
    lam = np.clip(np.linalg.eigvalsh(np.cov(x, rowvar=False)), 0.0, None)
    s = lam.sum()
    if s <= _EPS or total_var <= _EPS:
        return nan3
    pr = float(s**2 / (lam**2).sum())
    disp = float(s / total_var)
    xv = x if x.shape[0] <= n_kernel else x[rng.choice(x.shape[0], size=n_kernel, replace=False)]
    if sigma > _EPS:
        k = np.exp(-cdist(xv, xv, "sqeuclidean") / (2.0 * sigma**2)) / xv.shape[0]
        ev = np.clip(np.linalg.eigvalsh(k), 0.0, None)
        ev = ev[ev > 1e-15]
        ev = ev / ev.sum()                      # autovalori di K/n: sommano a 1 (k(x,x)=1)
        vendi = float(np.exp(-(ev * np.log(ev)).sum()))
    else:
        vendi = float("nan")
    return np.array([pr, vendi, disp])


def _stable_novel_clusters(
    ref: np.ndarray, new: np.ndarray, new_spk: np.ndarray, rng: np.random.Generator,
    k_ref: int, k_new: int, pct: float, min_speakers: int, min_count: int, compact_ratio: float,
) -> list[tuple[np.ndarray, float]] | None:
    """Cluster nuovi e stabili di `new` rispetto a `ref`: lista di (centroide, raggio RMS), oppure
    None se non calcolabile. Procedura: k-means(k_ref) su meta' di `ref`; soglia = percentile `pct` della
    distanza dal centroide piu' vicino sull'altra meta' (held-out); outlier = frame di `new` oltre la
    soglia; k-means(k) sugli outlier con i cluster sovrapposti fusi (centroidi a distanza <
    somma dei raggi RMS: una novita' ampia non conta piu' volte); un cluster conta se ha >=
    `min_count` frame, >= `min_speakers` parlanti distinti e raggio/separazione dal centroide di
    riferimento piu' vicino <= `compact_ratio`."""
    n_ref = ref.shape[0]
    if n_ref < max(4 * k_ref, 40) or new.shape[0] < 2 * min_count:
        return None
    perm = rng.permutation(n_ref)
    h = n_ref // 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = KMeans(k_ref, n_init=2, random_state=_seed(rng)).fit(ref[perm[:h]])
        thr = float(np.percentile(km.transform(ref[perm[h:]]).min(axis=1), pct))
        dist = km.transform(new).min(axis=1)
        out = dist > thr
        n_out = int(out.sum())
        if n_out < min_count:
            return []
        k2 = int(max(1, min(k_new, n_out // min_count)))
        xo, so = new[out], new_spk[out]
        k2m = KMeans(k2, n_init=2, random_state=_seed(rng)).fit(xo)
    lab = k2m.labels_.copy()
    # fusione dei cluster sovrapposti (union-find sui centroidi)
    parent = list(range(k2))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rad = np.array([np.sqrt(((xo[lab == c] - k2m.cluster_centers_[c]) ** 2).sum(axis=1).mean())
                    if (lab == c).any() else 0.0 for c in range(k2)])
    for i in range(k2):
        for j in range(i + 1, k2):
            if np.linalg.norm(k2m.cluster_centers_[i] - k2m.cluster_centers_[j]) < rad[i] + rad[j]:
                parent[find(j)] = find(i)
    roots = np.array([find(c) for c in range(k2)])
    lab = roots[lab]
    found: list[tuple[np.ndarray, float]] = []
    for c in np.unique(lab):
        m = lab == c
        if m.sum() < min_count or np.unique(so[m]).size < min_speakers:
            continue
        cen = xo[m].mean(axis=0)
        spread = float(np.sqrt(((xo[m] - cen) ** 2).sum(axis=1).mean()))
        sep = float(np.linalg.norm(km.cluster_centers_ - cen, axis=1).min())
        if sep > _EPS and spread / sep <= compact_ratio:
            found.append((cen, spread))
    return found


def _mmd_matrix(frames: list[np.ndarray], sigma: float) -> np.ndarray:
    """Distanza MMD (kernel RBF) tra le distribuzioni di frame: sqrt(max(MMD^2_unbiased, 0)).
    Lo stimatore non distorto esclude i termini diagonali, cosi' campioni di taglia diversa
    non producono distanze sistematicamente diverse."""
    g = 1.0 / (2.0 * sigma**2)
    s = len(frames)
    self_m = np.empty(s)
    for i, f in enumerate(frames):
        n = f.shape[0]
        k = np.exp(-g * cdist(f, f, "sqeuclidean"))
        self_m[i] = (k.sum() - n) / (n * (n - 1)) if n > 1 else 0.0
    m = np.zeros((s, s))
    for i in range(s):
        for j in range(i + 1, s):
            cross = np.exp(-g * cdist(frames[i], frames[j], "sqeuclidean")).mean()
            m[i, j] = m[j, i] = np.sqrt(max(self_m[i] + self_m[j] - 2.0 * cross, 0.0))
    return m


def _kin_matrix(
    births: Mapping[int, dict[str, Any]], speakers: Sequence[int], max_hops: int,
) -> tuple[np.ndarray, str]:
    adj: dict[int, set[int]] = defaultdict(set)
    for a, b in births.items():
        for p in b.get("parents") or []:
            adj[a].add(int(p))
            adj[int(p)].add(a)
    s = len(speakers)
    idx = {sp: i for i, sp in enumerate(speakers)}
    mat = np.full((s, s), float(max_hops + 1))
    np.fill_diagonal(mat, 0.0)
    linked = False
    for sp in speakers:
        dist = {sp: 0}
        q: deque[int] = deque([sp])
        while q:
            u = q.popleft()
            if dist[u] >= max_hops:
                continue
            for v in adj.get(u, ()):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for v, dv in dist.items():
            if v in idx and v != sp:
                mat[idx[sp], idx[v]] = dv
                linked = True
    if linked:
        return mat, "pedigree"
    lin = [births.get(sp, {}).get("lineage") for sp in speakers]
    if any(x is not None for x in lin) and len({x for x in lin}) > 1:
        m2 = np.array([[0.0 if lin[i] == lin[j] else 1.0 for j in range(s)] for i in range(s)])
        return m2, "lineage"
    return mat, "none"


@metric("lang.dynamics", requires=("utterance",))
@_single_thread
def lang_dynamics(
    run: RunReader,
    rng: np.random.Generator,
    max_utterances_per_gen: int = 1500,
    max_points_per_gen: int = 2000,
    d: int = 6,
    silence_norm: float = 1e-3,
    min_frames_per_gen: int = 50,
    collapse_frac: float = 0.3,
    n_perm: int = 100,
    n_boot_div: int = 30,
    n_kernel: int = 300,
    k_ref: int = 8,
    k_new: int = 4,
    thr_percentile: float = 95.0,
    min_speakers: int = 3,
    min_count: int = 10,
    compact_ratio: float = 0.5,
    n_perm_novel: int = 20,
    decod_attributes: Sequence[str] | None = None,
    n_perm_decod: int = 100,
    min_train: int = 30,
    min_test: int = 30,
    max_speakers: int = 60,
    min_frames_speaker: int = 30,
    frames_per_speaker: int = 120,
    n_perm_dialect: int = 500,
    kin_max_hops: int = 6,
    mode: str = "field",
) -> list[MetricValue]:
    """Dinamiche per generazione: diversita' del campo, cluster nuovi stabili, decodificabilita'
    tra generazioni, dialetti.

    Parametri: max_utterances_per_gen / max_points_per_gen = sottocampioni per generazione;
    d = PCA; silence_norm; min_frames_per_gen = frame minimi per una generazione valida;
    collapse_frac = calo relativo (vs massimo precedente) che fa scattare l'allarme di collasso (serve
    anche un calo > 2 errori standard bootstrap, `n_boot_div` ricampionamenti dei frame);
    n_perm = permutazioni per il null di diversita'; k_ref/k_new = cluster di riferimento e dei
    candidati nuovi; thr_percentile = percentile held-out della soglia di novita';
    min_speakers/min_count/compact_ratio = filtri di persistenza; n_perm_novel = ripetizioni del null di
    novita'; decod_attributes = attributi da decodificare (None = tutti); n_perm_decod;
    min_train/min_test = utterance minime; max_speakers, min_frames_speaker, frames_per_speaker,
    n_perm_dialect, kin_max_hops = dialetti; mode = 'field'|'trace'|'any'."""
    div_names = list(DIV_NAMES)
    utts = _load_utterances(run, rng, max_per_gen=max_utterances_per_gen, mode=mode)
    allx, own, _ = _nonsilent(utts, silence_norm)
    if allx.shape[0] < 2 * min_frames_per_gen:
        return _degs(div_names + ["lang.novel_stable_clusters", "lang.decodability", "lang.dialect",
                                  "lang.dialect.within_between"],
                     f"frame non silenziosi insufficienti ({allx.shape[0]})", n=int(allx.shape[0]))
    utt_gen = np.array([u.gen for u in utts])
    utt_spk = np.array([u.speaker for u in utts])
    fgen = utt_gen[own]
    gens_all = sorted(int(g) for g in np.unique(fgen))
    valid = [g for g in gens_all if int((fgen == g).sum()) >= min_frames_per_gen]
    out: list[MetricValue] = []

    # -------- diversita' del campo
    if not valid:
        out.extend(_degs(list(DIV_NAMES), "nessuna generazione con frame sufficienti"))
    else:
        n_eq = min(max_points_per_gen, min(int((fgen == g).sum()) for g in valid))
        z_all = (allx - allx.mean(axis=0)) / np.where(allx.std(axis=0) < 1e-8, 1.0, allx.std(axis=0))
        total_var = float(z_all.var(axis=0, ddof=1).sum())
        sub_d = z_all[_sample_rows(z_all.shape[0], 1000, rng)]
        sigma_k = float(np.median(pdist(sub_d))) if sub_d.shape[0] > 2 else 0.0
        series = {nm: {} for nm in DIV_NAMES}
        se = {nm: {} for nm in DIV_NAMES}
        for g in valid:
            rows = np.flatnonzero(fgen == g)
            rows = rows[_sample_rows(rows.size, n_eq, rng)]
            v0 = _diversity(z_all[rows], sigma_k, total_var, rng, n_kernel)
            bs = np.array([_diversity(z_all[rows[rng.integers(0, rows.size, rows.size)]], sigma_k,
                                      total_var, rng, n_kernel) for _ in range(n_boot_div)])
            for i, nm in enumerate(DIV_NAMES):
                series[nm][g] = float(v0[i])
                se[nm][g] = float(np.nanstd(bs[:, i], ddof=1)) if n_boot_div > 1 and np.isfinite(bs[:, i]).sum() > 1 else 0.0
        nulls = {nm: [] for nm in DIV_NAMES}
        if len(valid) >= 2:
            # null: etichette di generazione permutate tra UTTERANCE (i frame di una stessa
            # utterance restano insieme: sono correlati, e una permutazione per frame darebbe un
            # null troppo "fine" rispetto ai dati), stessa procedura di equalizzazione dei frame
            for _ in range(n_perm):
                pf = rng.permutation(utt_gen)[own]
                vals = []
                for g in valid:
                    rr = np.flatnonzero(pf == g)
                    if rr.size < 3:
                        continue
                    vals.append(_diversity(z_all[rr[_sample_rows(rr.size, n_eq, rng)]], sigma_k, total_var,
                                           rng, n_kernel))
                if vals:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m_ = np.nanmean(np.array(vals), axis=0)
                    for i, nm in enumerate(DIV_NAMES):
                        nulls[nm].append(float(m_[i]))
        for nm in DIV_NAMES:
            fin = {g: v for g, v in series[nm].items() if np.isfinite(v)}
            if not fin:
                out.append(degenerate(nm, "covarianza nulla in tutte le generazioni", n=n_eq))
                continue
            val = float(np.mean(list(fin.values())))
            # allarme di collasso: calo relativo > collapse_frac rispetto al massimo precedente E
            # calo > 2 errori standard congiunti (bootstrap sui frame): evita falsi allarmi da rumore
            alarm_gens: list[int] = []
            run_g: int | None = None
            for g in sorted(fin):
                if run_g is not None:
                    drop = fin[run_g] - fin[g]
                    sd_j = float(np.hypot(se[nm][g], se[nm][run_g]))
                    if fin[g] < (1.0 - collapse_frac) * fin[run_g] and drop > 2.0 * sd_j:
                        alarm_gens.append(g)
                if run_g is None or fin[g] >= fin[run_g]:
                    run_g = g
            tau, p_tr, _ = mann_kendall([fin[g] for g in sorted(fin)])
            nul = nulls[nm]
            out.append(_mv(nm, val, n_eq * len(fin), _null_stats(val, nul, "two-sided") if len(nul) > 1 else None,
                           series={g: fin[g] for g in sorted(fin)},
                           meta={"collapse_alarm": bool(alarm_gens), "collapse_gens": alarm_gens,
                                 "collapse_frac": collapse_frac, "frames_per_gen": n_eq,
                                 "se_per_gen": {int(g): se[nm][g] for g in sorted(fin)},
                                 "trend_tau": tau if np.isfinite(tau) else None,
                                 "trend_p": p_tr if np.isfinite(p_tr) else None,
                                 "null": "etichette di generazione permutate tra utterance"}))

    # -------- spazio condiviso per cluster / decodificabilita' / dialetti
    sel = _sample_rows(allx.shape[0], max(max_points_per_gen * 2, 1000), rng)
    space = _Space(allx[sel], d, rng)
    if space.flat:
        out.extend(_degs(["lang.novel_stable_clusters", "lang.decodability", "lang.dialect",
                          "lang.dialect.within_between"], "frame tutti identici: varianza nulla",
                         n=int(allx.shape[0])))
        return out
    xa = space(allx)
    spk_f = utt_spk[own]

    # -------- cluster nuovi e stabili
    out.append(_novel_metric(xa, own, fgen, spk_f, utt_gen, valid, rng, max_points_per_gen, k_ref, k_new,
                             thr_percentile, min_speakers, min_count, compact_ratio, n_perm_novel))

    # -------- decodificabilita'
    means, cnt = _utt_means(xa, own, len(utts))
    out.extend(_decodability(utts, xa, own, means, cnt, rng, decod_attributes, n_perm_decod, min_train, min_test))

    # -------- dialetti
    out.extend(_dialect(run, utts, xa, own, rng, max_speakers, min_frames_speaker, frames_per_speaker,
                        n_perm_dialect, kin_max_hops))
    return out


def _novel_metric(
    xa: np.ndarray, own: np.ndarray, fgen: np.ndarray, spk_f: np.ndarray, utt_gen: np.ndarray,
    valid: list[int], rng: np.random.Generator, max_pts: int, k_ref: int, k_new: int, pct: float,
    min_speakers: int, min_count: int, compact_ratio: float, n_perm: int,
) -> MetricValue:
    name = "lang.novel_stable_clusters"
    if len(valid) < 2:
        return degenerate(name, "servono almeno 2 generazioni valide")

    def counts(gen_of_frame: np.ndarray, with_persist: bool) -> tuple[dict[int, int], dict[int, float]]:
        res: dict[int, int] = {}
        pers: dict[int, float] = {}
        for gi, g in enumerate(valid[1:], start=1):
            new_i = np.flatnonzero(gen_of_frame == g)
            ref_i = np.flatnonzero((gen_of_frame < g) & np.isin(gen_of_frame, valid))
            new_i = new_i[_sample_rows(new_i.size, max_pts, rng)]
            ref_i = ref_i[_sample_rows(ref_i.size, 4 * max_pts, rng)]
            found = _stable_novel_clusters(xa[ref_i], xa[new_i], spk_f[new_i], rng, k_ref, k_new, pct,
                                           min_speakers, min_count, compact_ratio)
            if found is None:
                continue
            res[g] = len(found)
            if with_persist and found and gi + 1 < len(valid):
                nxt = xa[np.flatnonzero(gen_of_frame == valid[gi + 1])]
                alive = sum(1 for cen, r in found
                            if int((np.linalg.norm(nxt - cen, axis=1) <= 2.0 * max(r, _EPS)).sum()) >= min_count)
                pers[g] = alive / len(found)
        return res, pers

    obs, persist = counts(fgen, True)
    if not obs:
        return degenerate(name, "campioni insufficienti per i cluster di riferimento/nuovi")
    gens_ok = sorted(obs)
    val = float(np.mean([obs[g] for g in gens_ok]))
    null: list[float] = []
    for _ in range(n_perm):
        res, _p = counts(rng.permutation(utt_gen)[own], False)
        use = [res[g] for g in gens_ok if g in res]
        if use:
            null.append(float(np.mean(use)))
    return _mv(name, val, len(gens_ok), _null_stats(val, null) if len(null) > 1 else None,
               series={g: float(obs[g]) for g in gens_ok},
               meta={"k_ref": k_ref, "k_new": k_new, "thr_percentile": pct, "min_speakers": min_speakers,
                     "min_count": min_count, "compact_ratio": compact_ratio,
                     "persist_next_frac": {int(g): v for g, v in persist.items()},
                     "null": "etichette di generazione permutate tra utterance"})


def _utt_features(xa: np.ndarray, own: np.ndarray, means: np.ndarray, cnt: np.ndarray, n_utt: int) -> np.ndarray:
    """Feature per utterance: [media, primo frame, ultimo frame] non silenziosi."""
    d = xa.shape[1]
    first = np.zeros((n_utt, d))
    last = np.zeros((n_utt, d))
    order_first = np.unique(own, return_index=True)
    first[order_first[0]] = xa[order_first[1]]
    rev_idx = len(own) - 1 - np.unique(own[::-1], return_index=True)[1]
    last[np.unique(own)] = xa[rev_idx]
    return np.hstack([means, first, last])


def _decodability(
    utts: list[_Utt], xa: np.ndarray, own: np.ndarray, means: np.ndarray, cnt: np.ndarray,
    rng: np.random.Generator, attributes: Sequence[str] | None, n_perm: int, min_train: int, min_test: int,
) -> list[MetricValue]:
    name = "lang.decodability"
    ref_idx, attrs, _ = _referent_table(utts)
    ok = ref_idx[cnt[ref_idx] > 0] if ref_idx.size else ref_idx
    if ok.size == 0:
        return [degenerate(name, "nessuna utterance con referent e frame non silenziosi")]
    feats = _utt_features(xa, own, means, cnt, len(utts))
    pos = {int(i): j for j, i in enumerate(ref_idx)}
    gen = np.array([utts[int(i)].gen for i in ok])
    gens = sorted(int(g) for g in np.unique(gen))
    if len(gens) < 2:
        return [degenerate(name, "servono almeno 2 generazioni con referent")]
    use_attrs = [a for a in sorted(attrs) if attributes is None or a in attributes]
    results: list[MetricValue] = []
    per_attr_series: dict[str, dict[int, float]] = {}
    per_attr_null: dict[str, np.ndarray] = {}
    for a in use_attrs:
        y_all = attrs[a][[pos[int(i)] for i in ok]]
        series: dict[int, float] = {}
        nulls = np.zeros((n_perm, 0))
        null_cols: list[np.ndarray] = []
        for gi in range(1, len(gens)):
            tr = ok[gen == gens[gi - 1]]
            te = ok[gen == gens[gi]]
            ytr = y_all[gen == gens[gi - 1]]
            yte = y_all[gen == gens[gi]]
            if tr.size < min_train or te.size < min_test or np.unique(ytr).size < 2:
                continue
            ftr, fte = feats[tr], feats[te]
            mu, sd = ftr.mean(axis=0), np.where(ftr.std(axis=0) < 1e-8, 1.0, ftr.std(axis=0))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = LogisticRegression(max_iter=300, C=1.0).fit((ftr - mu) / sd, ytr)
            pred = clf.predict((fte - mu) / sd)
            maj = np.bincount(ytr).argmax()
            base = float((yte == maj).mean())
            acc = float((pred == yte).mean())
            series[gens[gi]] = acc - base
            null_cols.append(np.array([float((pred == rng.permutation(yte)).mean()) - base for _ in range(n_perm)]))
        if not series:
            results.append(degenerate(f"{name}.{a}", "coppie di generazioni consecutive non valutabili"))
            continue
        nulls = np.column_stack(null_cols).mean(axis=1)
        val = float(np.mean(list(series.values())))
        per_attr_series[a] = series
        per_attr_null[a] = nulls
        results.append(_mv(f"{name}.{a}", val, len(series), _null_stats(val, nulls), series=dict(series),
                           meta={"baseline": "classe maggioritaria del training sul test",
                                 "null": "referent di test permutati"}))
    if not per_attr_series:
        return [degenerate(name, "nessun attributo decodificabile")] + results
    gens_u = sorted({g for s in per_attr_series.values() for g in s})
    agg_series = {g: float(np.mean([s[g] for s in per_attr_series.values() if g in s])) for g in gens_u}
    val = float(np.mean(list(agg_series.values())))
    agg_null = np.mean(np.column_stack(list(per_attr_null.values())), axis=1)
    agg = _mv(name, val, len(gens_u), _null_stats(val, agg_null), series=agg_series,
              meta={"attributes": sorted(per_attr_series), "unit": "accuratezza - baseline maggioritaria"})
    return [agg] + results


def _dialect(
    run: RunReader, utts: list[_Utt], xa: np.ndarray, own: np.ndarray, rng: np.random.Generator,
    max_speakers: int, min_frames: int, per_speaker: int, n_perm: int, max_hops: int,
) -> list[MetricValue]:
    names = ["lang.dialect", "lang.dialect.within_between"]
    spk_of_frame = np.array([u.speaker for u in utts])[own]
    spks, counts = np.unique(spk_of_frame, return_counts=True)
    ok = [int(s) for s, c in zip(spks, counts) if c >= min_frames]
    if len(ok) < 4:
        return _degs(names, f"parlanti con frame sufficienti: {len(ok)} < 4", n=len(ok))
    if len(ok) > max_speakers:
        ok = sorted(int(s) for s in rng.choice(ok, size=max_speakers, replace=False))
    frames: list[np.ndarray] = []
    for s in ok:
        rows = np.flatnonzero(spk_of_frame == s)
        frames.append(xa[rows[_sample_rows(rows.size, per_speaker, rng)]])
    sub = np.vstack(frames)
    sub = sub[_sample_rows(sub.shape[0], 1000, rng)]
    sigma = float(np.median(pdist(sub)))
    if sigma <= _EPS:
        return _degs(names, "frame identici: banda del kernel nulla", n=len(ok))
    mmd = _mmd_matrix(frames, sigma)
    iu = np.triu_indices(len(ok), 1)
    births = {int(e["agent"]): e for e in run.events("birth")}
    out: list[MetricValue] = []

    kin, src = _kin_matrix(births, ok, max_hops)
    kv = kin[iu]
    mv_ = mmd[iu]
    if src == "none" or kv.std() < _EPS or mv_.std() < _EPS:
        out.append(degenerate("lang.dialect", "nessuna informazione di parentela variabile (birth.parents/lineage)",
                              n=len(ok), kin_source=src))
    else:
        rho = float(sps.spearmanr(kv, mv_).statistic)
        rk = sps.rankdata(mv_)
        rk = (rk - rk.mean()) / max(rk.std(), _EPS)
        nul = np.empty(n_perm)
        for b in range(n_perm):
            pi = rng.permutation(len(ok))
            vv = sps.rankdata(kin[np.ix_(pi, pi)][iu])
            nul[b] = float(np.mean(rk * (vv - vv.mean()) / max(vv.std(), _EPS)))
        out.append(_mv("lang.dialect", rho, len(ok), _null_stats(rho, nul),
                       meta={"kin_source": src, "pairs": int(kv.size), "sigma": sigma,
                             "null": "Mantel sui parlanti", "distance": "MMD RBF (mediana)"}))

    grp = [births.get(s, {}).get("group") for s in ok]
    gsrc = "group"
    if len({g for g in grp if g is not None}) < 2:
        grp = [births.get(s, {}).get("lineage") for s in ok]
        gsrc = "lineage"
    if any(g is None for g in grp) or len(set(grp)) < 2:
        out.append(degenerate("lang.dialect.within_between", "gruppi/lignaggi assenti o in numero < 2",
                              n=len(ok)))
    else:
        lab = info.encode(grp)

        def ratio(l: np.ndarray) -> float:
            same = (l[:, None] == l[None, :])[iu]
            if same.all() or not same.any():
                return float("nan")
            w = mv_[same].mean()
            return float(mv_[~same].mean() / w) if w > _EPS else float("nan")

        obs = ratio(lab)
        if not np.isfinite(obs):
            out.append(degenerate("lang.dialect.within_between", "nessuna coppia dentro/tra gruppi valida", n=len(ok)))
        else:
            nul = np.array([ratio(rng.permutation(lab)) for _ in range(n_perm)])
            out.append(_mv("lang.dialect.within_between", obs, len(ok), _null_stats(obs, nul),
                           meta={"group_source": gsrc, "n_groups": int(lab.max()) + 1,
                                 "null": "etichette di gruppo permutate tra parlanti"}))
    return out
