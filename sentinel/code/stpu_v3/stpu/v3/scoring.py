"""Scorer v3: sorpresa in eccesso -> p-value conformal per host e tipo di evento -> e-process -> sessione.

È lo schema migliore trovato in P1 (sessione + novità + calibrazione), con le correzioni che P1 stessa
chiedeva ("calibrare sempre per host, online") e i controlli che mancavano:

* **Eccesso, non NLL.** x_t = sum_f w_f (nll_f - H_f): si toglie la parte attesa (incertezza aleatoria).
* **p-value Mondrian per tipo di evento E per host** con arretramento sul pool (`CalibRef`): un host con
  abbastanza storia usa la propria distribuzione, uno nuovo quella della flotta. Con 3-4 host BETH l'FPR
  reale su host mai visti era 21-35% a soglia fissa: qui la soglia segue l'host.
* **e-process CUSUM** (calibratore misto di Vovk-Wang), **minimo p con Bonferroni**, **CUSUM per campo**,
  **novità d'identità** (comando, coppia padre->figlio, comando x classe uid) globale e per host.
* **ACAT** dei p-value conformal di queste statistiche (valida con dipendenza arbitraria), poi
  **massimo sulla sessione** (albero dei processi, tagliando gli archi da server).
* **Controlli per host** (`host_controls`): AUROC dentro lo stesso host e AUROC di un segnale che conosce
  SOLO l'host. Se il secondo si avvicina al primo, il punteggio misura l'host, non l'attacco (su BETH il
  controllo host-only da solo fa 0,888).
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..metrics import auroc, average_precision, tpr_at_fpr
from ..tokenizer import NONE
from .corpus import Corpus
from .model import V3_FIELDS

MIN_TYPE = 30         # eventi minimi per usare la referenza di un tipo
MIN_HOST_TYPE = 60    # eventi minimi (host, tipo) per usare la referenza dell'host
SHRINK_M = 20.0       # pseudo-conteggi del pool quando si usa la referenza dell'host


# ------------------------------------------------------------------------------------------- p-value
def upper_tail_p(x: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    """p conformal (1 + #{ref >= x}) / (n + 1)."""
    n = len(ref_sorted)
    return (1.0 + n - np.searchsorted(ref_sorted, x, side="left")) / (n + 1.0)


class CalibRef:
    """Referenza di calibrazione per (tipo di evento) con eventuale raffinamento per (host, tipo).

    p = (1 + k_host + m * P_pool(X >= x)) / (n_host + m + 1)   se (host, tipo) ha >= MIN_HOST_TYPE eventi
    p = P_pool_tipo(x)                                           altrimenti (host nuovo o tipo raro)
    p = P_pool_globale(x)                                        se il tipo ha < MIN_TYPE eventi

    Con m = 0 è il p conformal esatto dell'host; con m > 0 è uno stimatore con arretramento. La validità
    esatta vale solo per il caso pool/host puro: la copertura dell'arretramento si verifica con l'FPR
    realizzato (`tests/test_scoring_v3.py`, `host_controls`).
    """

    def __init__(self, x: np.ndarray, etype: np.ndarray, host: np.ndarray | None = None):
        self.pool = np.sort(x)
        self.by_type: dict[int, np.ndarray] = {}
        self.by_ht: dict[tuple[int, int], np.ndarray] = {}
        for e in np.unique(etype):
            m = etype == e
            if m.sum() >= MIN_TYPE:
                self.by_type[int(e)] = np.sort(x[m])
            if host is not None:
                for h in np.unique(host[m]):
                    mm = m & (host == h)
                    if mm.sum() >= MIN_HOST_TYPE:
                        self.by_ht[(int(h), int(e))] = np.sort(x[mm])

    def with_host_burnin(self, x: np.ndarray, etype: np.ndarray, host: np.ndarray) -> "CalibRef":
        """Copia che tiene pool e tipi di ``self`` ma usa il burn-in dell'host come referenza (host, tipo)."""
        new = CalibRef.__new__(CalibRef)
        new.pool, new.by_type = self.pool, self.by_type
        new.by_ht = dict(self.by_ht)
        for e in np.unique(etype):
            m = etype == e
            for h in np.unique(host[m]):
                mm = m & (host == h)
                if mm.sum() >= MIN_HOST_TYPE:
                    new.by_ht[(int(h), int(e))] = np.sort(x[mm])
        return new

    def pvalues(self, x: np.ndarray, etype: np.ndarray, host: np.ndarray | None = None) -> np.ndarray:
        p = upper_tail_p(x, self.pool)
        for e, ref in self.by_type.items():
            m = etype == e
            if m.any():
                p[m] = upper_tail_p(x[m], ref)
        if host is not None and self.by_ht:
            for (h, e), ref in self.by_ht.items():
                m = (etype == e) & (host == h)
                if not m.any():
                    continue
                pool = upper_tail_p(x[m], self.by_type.get(e, self.pool))
                k = len(ref) - np.searchsorted(ref, x[m], side="left")
                p[m] = (1.0 + k + SHRINK_M * pool) / (len(ref) + SHRINK_M + 1.0)
        return p


def log_e_mix(p: np.ndarray) -> np.ndarray:
    """log del calibratore misto di Vovk-Wang e(p) = (1 - p + p ln p) / (p (ln p)^2): un vero e-value."""
    p = np.clip(p, 1e-12, 1 - 1e-9)
    lp = np.log(p)
    return np.log((1 - p + p * lp) / (p * lp * lp))


def cusum_by_seq(le: np.ndarray, seq: np.ndarray, nseq: int) -> np.ndarray:
    """max_b [L_b - min_{a<=b} L_a] per sequenza (eventi ordinati per tempo dentro la sequenza)."""
    out = np.zeros(nseq)
    if len(seq) == 0:
        return out
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    ends = np.r_[starts[1:], len(seq)]
    for a, b in zip(starts, ends):
        L = np.concatenate([[0.0], np.cumsum(le[a:b])])
        out[seq[a]] = float((L - np.minimum.accumulate(L)).max())
    return out


def acat(p_mat: np.ndarray) -> np.ndarray:
    """Combinazione di Cauchy (Liu & Xie 2020) per colonne di p, valida con dipendenza arbitraria."""
    p = np.clip(p_mat, 1e-15, 1 - 1e-15)
    return np.mean(np.tan((0.5 - p) * np.pi), axis=1)


# ------------------------------------------------------------------------------------------- eventi
@dataclass
class EventTable:
    """Eventi scorati (uno per riga), ordinati per (sequenza, tempo)."""
    seq: np.ndarray       # indice sequenza
    host: np.ndarray      # indice host
    etype: np.ndarray     # token event
    x: np.ndarray         # eccesso pesato  sum_f w_f (nll_f - H_f)
    xf: np.ndarray        # [N, F] eccesso per campo
    s2: np.ndarray        # varianza attesa sum_f w_f^2 V_f
    evil: np.ndarray      # int8
    sus: np.ndarray


def flatten_events(c: Corpus, exc: np.ndarray, s2: np.ndarray, weights: dict[str, float]) -> EventTable:
    """exc: [W, L-1, F] sorpresa in eccesso per campo (nll - H); s2: [W, L-1] varianza attesa pesata.

    Entrambi vengono da `train.score_corpus` per i target 1..L-1 di ogni finestra; solo gli eventi con
    ``score`` vero (nuovi, non di contesto) entrano nella tabella."""
    w = np.array([weights[f] for f in V3_FIELDS], dtype=np.float32)
    m = c.valid[:, 1:] & c.score[:, 1:]
    exc = exc.astype(np.float32)
    x = (exc * w).sum(-1)
    seq = np.broadcast_to(c.seq_index[:, None], m.shape)
    hk = np.array([zlib.crc32(h.encode()) for h in c.hosts], dtype=np.int64)   # chiave host stabile fra corpus
    return EventTable(seq=seq[m].astype(np.int64), host=hk[c.seq_host[seq[m]]],
                      etype=c.tokens[:, 1:, 0][m].astype(np.int64), x=x[m], xf=exc[m], s2=s2[m].astype(np.float32),
                      evil=c.evil[:, 1:][m], sus=c.sus[:, 1:][m])


# ------------------------------------------------------------------------------------------- processi
def _per_seq_first(c: Corpus, col: int) -> np.ndarray:
    first = np.full(len(c.seq_names), NONE, dtype=np.int64)
    seen = np.zeros(len(c.seq_names), bool)
    for wi in range(len(c)):
        s = c.seq_index[wi]
        if not seen[s]:
            first[s] = c.tokens[wi, 0, col]
            seen[s] = True
    return first


def session_ids(c: Corpus, K: int = 8, daemon_frac: float = 0.5) -> np.ndarray:
    """Sessione = componente dell'albero dei processi dopo aver tagliato gli archi che partono da un server
    (>= K figli e vita >= daemon_frac della traccia dell'host). Nessun nome di programma scritto a mano."""
    S = len(c.seq_names)
    parent = c.seq_parent
    fan = np.bincount(parent[parent >= 0], minlength=S)
    host = c.seq_host
    t0h = pd.Series(c.seq_t0).groupby(host).transform("min").values
    t1h = pd.Series(c.seq_t1).groupby(host).transform("max").values
    life = c.seq_t1 - c.seq_t0
    server = (fan >= K) & (life >= daemon_frac * np.maximum(t1h - t0h, 1))
    root = np.arange(S)
    for i in range(S):
        j, hops = i, 0
        while parent[j] >= 0 and not server[parent[j]] and hops < 64:
            j = parent[j]; hops += 1
        root[i] = j
    return root


@dataclass
class Identity:
    comm: np.ndarray
    pcomm: np.ndarray
    uid: np.ndarray
    host: np.ndarray


def identities(c: Corpus) -> Identity:
    S = len(c.seq_names)
    pc = np.full(S, NONE, np.int64)
    pc[c.seq_index] = c.ctx
    return Identity(_per_seq_first(c, V3_FIELDS.index("comm")), pc, _per_seq_first(c, V3_FIELDS.index("uid")), c.seq_host.astype(np.int64))


class NoveltyBook:
    """Memoria delle identità viste: globale (training) e per host (burn-in)."""

    def __init__(self, ident: Identity, seqs: np.ndarray | None = None):
        idx = np.arange(len(ident.comm)) if seqs is None else seqs
        self.g = self._tuples(ident, idx)
        self.h: dict[int, set] = {}
        for i in idx:
            self.h.setdefault(int(ident.host[i]), set()).update(self._row(ident, i))

    @staticmethod
    def _row(ident: Identity, i: int):
        return {("c", int(ident.comm[i])), ("pc", int(ident.pcomm[i]), int(ident.comm[i])), ("cu", int(ident.comm[i]), int(ident.uid[i]))}

    def _tuples(self, ident: Identity, idx) -> set:
        out: set = set()
        for i in idx:
            out |= self._row(ident, int(i))
        return out

    def count(self, ident: Identity, host_aware: bool) -> np.ndarray:
        n = np.zeros(len(ident.comm))
        for i in range(len(ident.comm)):
            ref = self.h.get(int(ident.host[i]), set()) if host_aware else self.g
            n[i] = sum(t not in ref for t in self._row(ident, i))
        return n


def proc_stats(ev: EventTable, nseq: int, ref: CalibRef, field_refs: list[CalibRef]) -> pd.DataFrame:
    p = ref.pvalues(ev.x, ev.etype, ev.host)
    n = np.bincount(ev.seq, minlength=nseq)
    minp = np.ones(nseq)
    np.minimum.at(minp, ev.seq, p)
    df = pd.DataFrame({"n": n})
    df["e_cusum"] = cusum_by_seq(log_e_mix(p), ev.seq, nseq)
    df["neg_log_minp_bonf"] = -np.log(np.minimum(1.0, minp * np.maximum(n, 1)))
    best = np.zeros(nseq)
    for j, fr in enumerate(field_refs):
        pf = fr.pvalues(ev.xf[:, j], ev.etype, ev.host)
        best = np.maximum(best, cusum_by_seq(log_e_mix(pf), ev.seq, nseq))
    df["fieldwise_cusum"] = best
    evil = np.zeros(nseq, bool)
    evil[ev.seq[ev.evil == 1]] = True
    df["evil"] = evil
    return df


@dataclass
class ScorerV3:
    ref: CalibRef
    field_refs: list
    book: NoveltyBook
    cal_stats: pd.DataFrame
    parts: tuple = ("neg_log_minp_bonf", "e_cusum", "fieldwise_cusum", "nov_g", "nov_h")

    @classmethod
    def fit(cls, cal: Corpus, cal_ev: EventTable, train_ident: Identity, weights: dict | None = None) -> "ScorerV3":
        """Calibra su processi benigni. I p-value di calibrazione sono *cross-fit per host*: la referenza
        con cui si valuta l'host h non contiene h (altrimenti le soglie sono troppo ottimistiche)."""
        S = len(cal.seq_names)
        ref = CalibRef(cal_ev.x, cal_ev.etype, cal_ev.host)
        frefs = [CalibRef(cal_ev.xf[:, j], cal_ev.etype, cal_ev.host) for j in range(cal_ev.xf.shape[1])]
        book = NoveltyBook(train_ident)
        st = cls._crossfit_stats(cal, cal_ev, S)
        ident = identities(cal)
        st["nov_g"] = book.count(ident, host_aware=False)
        st["nov_h"] = 0.0
        return cls(ref, frefs, book, st)

    @staticmethod
    def _crossfit_stats(cal: Corpus, ev: EventTable, S: int) -> pd.DataFrame:
        out = []
        hosts = np.unique(ev.host)
        if len(hosts) < 2:
            ref = CalibRef(ev.x, ev.etype, ev.host)
            frefs = [CalibRef(ev.xf[:, j], ev.etype, ev.host) for j in range(ev.xf.shape[1])]
            return proc_stats(ev, S, ref, frefs)
        rows = np.zeros(S, bool)
        frames = []
        for h in hosts:
            mh = ev.host == h
            sub = EventTable(ev.seq[mh], ev.host[mh], ev.etype[mh], ev.x[mh], ev.xf[mh], ev.s2[mh], ev.evil[mh], ev.sus[mh])
            ref = CalibRef(ev.x[~mh], ev.etype[~mh], ev.host[~mh])
            frefs = [CalibRef(ev.xf[~mh, j], ev.etype[~mh], ev.host[~mh]) for j in range(ev.xf.shape[1])]
            st = proc_stats(sub, S, ref, frefs)
            seqs = np.unique(sub.seq)
            frames.append(st.iloc[seqs])
        return pd.concat(frames).sort_index()

    def score(self, test: Corpus, test_ev: EventTable, burnin_seqs: np.ndarray | None = None,
              burnin_ev: EventTable | None = None) -> pd.DataFrame:
        """Punteggio per processo e per sessione.

        ``burnin_seqs`` / ``burnin_ev``: processi (ed eventi) benigni che l'host ha già prodotto, usati come
        storia: abilitano la referenza per (host, tipo) e la novità per host. Senza, si usa solo il pool.
        """
        S = len(test.seq_names)
        ref, frefs = self.ref, self.field_refs
        if burnin_ev is not None and len(burnin_ev.x):
            ref = ref.with_host_burnin(burnin_ev.x, burnin_ev.etype, burnin_ev.host)
            frefs = [fr.with_host_burnin(burnin_ev.xf[:, j], burnin_ev.etype, burnin_ev.host) for j, fr in enumerate(frefs)]
        st = proc_stats(test_ev, S, ref, frefs)
        ident = identities(test)
        st["nov_g"] = self.book.count(ident, host_aware=False)
        if burnin_seqs is not None and len(burnin_seqs):
            hb = NoveltyBook(ident, burnin_seqs)
            st["nov_h"] = hb.count(ident, host_aware=True)
        else:
            st["nov_h"] = 0.0
        st["host"] = test.seq_host
        st["session"] = session_ids(test)
        st["seq"] = np.arange(S)
        pm = np.zeros((S, len(self.parts)))
        for j, c in enumerate(self.parts):
            ref = np.sort(self.cal_stats[c].values) if c in self.cal_stats else np.zeros(1)
            pm[:, j] = upper_tail_p(st[c].values, ref)
        st["acat"] = acat(pm)
        st["acat_sess"] = st.groupby("session")["acat"].transform("max").values
        for c in self.parts:
            st[c + "_sess"] = st.groupby("session")[c].transform("max").values
        return st


# ------------------------------------------------------------------------------------------- controlli
def host_controls(score: np.ndarray, y: np.ndarray, host: np.ndarray, alpha: float = 0.01) -> dict:
    """Quanto del punteggio è informazione sull'host?

    * ``auroc_global``: AUROC su tutti i processi.
    * ``auroc_within_host``: media (pesata per coppie pos/neg) degli AUROC dentro host con entrambe le classi:
      le coppie confrontano processi dello STESSO host, quindi non possono usare l'identità dell'host.
    * ``auroc_host_only``: AUROC di un punteggio che conosce solo l'host (frazione di positivi dell'host,
      leave-one-out). È un controllo oracolo: se è vicino a ``auroc_global`` il punteggio non prova nulla.
    * ``tpr_at_fpr_per_host``: TPR alla soglia che dà FPR = alpha SUL PROPRIO host (calibrazione per host).
    """
    s = np.asarray(score, np.float64); y = np.asarray(y).astype(bool); h = np.asarray(host)
    out = {"auroc_global": auroc(s, y), "n_pos": int(y.sum()), "n_neg": int((~y).sum())}
    num = den = 0.0
    per = {}
    for hh in np.unique(h):
        m = h == hh
        a = auroc(s[m], y[m])
        if a is None:
            continue
        w = float(y[m].sum() * (~y[m]).sum())
        num += a * w; den += w
        thr = np.sort(s[m][~y[m]])
        k = int(np.floor(alpha * len(thr)))
        t = thr[len(thr) - 1 - k] if k < len(thr) else -np.inf
        per[str(hh)] = {"auroc": a, "n_pos": int(y[m].sum()), "n_neg": int((~y[m]).sum()),
                        "tpr_at_host_fpr": float((s[m][y[m]] > t).mean())}
    out["auroc_within_host"] = num / den if den else None
    # controllo host-only (leave-one-out sulla frazione di positivi dell'host)
    pos = pd.Series(y.astype(float)).groupby(h).transform("sum").values
    cnt = pd.Series(np.ones(len(y))).groupby(h).transform("sum").values
    prior = np.where(cnt > 1, (pos - y) / np.maximum(cnt - 1, 1), 0.0)
    out["auroc_host_only"] = auroc(prior, y)
    out["per_host"] = per
    return out
