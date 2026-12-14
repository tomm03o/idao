"""Rilevamento per processo e per sessione con evidenza sequenziale calibrata.

Notazione. Un processo p è la sequenza di eventi x_1..x_n (chiave host|pid). Il modello dello stadio A
dà per ogni evento la sorpresa S_t = sum_f w_f (-log p(x_t,f | x_<t)), la sua attesa mu_t = sum_f w_f H_f
e la varianza sigma2_t = sum_f w_f^2 V_f (teste fattorizzate per campo).

Perché il massimo di S_t fallisce (diagnosi da verificare coi numeri):
  (a) S_t mescola incertezza aleatoria e novità: un evento ad alta entropia (es. dt, path temporanei)
      è "sorprendente" anche quando è normale. La sorpresa in eccesso S_t - mu_t toglie la parte attesa.
  (b) il massimo su n eventi cresce con n (statistica d'ordine): i processi lunghi e benigni (sshd sotto
      brute-force) vincono per pura lunghezza.
  (c) l'unità "processo" spezza l'attacco: metà dei processi evil di BETH sono il login dell'attaccante,
      identici a login benigni; il segnale sta nella sessione (albero di processi), non nel processo.

Statistiche (tutte calcolate senza etichette):
  max_S, mean_S, top5_S, sum_S       baseline sul punteggio grezzo
  max_excess                         max_t (S_t - mu_t)
  zscore                             sum_t (S_t - mu_t) / sqrt(sum_t sigma2_t)  [CLT per martingale]
  e_cusum                            CUSUM di Page sul log-e-processo con p-value conformal per tipo
                                     di evento (Mondrian) e calibratore misto di Vovk-Wang:
                                     e(p) = int_0^1 k p^(k-1) dk = (1 - p + p ln p) / (p (ln p)^2)
                                     stat = max_b [ L_b - min_{a<=b} L_a ],  L_b = sum_{t<=b} ln e(p_t)
  *_sess                             stessa statistica propagata sull'albero dei processi:
                                     punteggio(p) = max(propria, max sui processi della sua sessione)
Garanzia: la soglia di allarme è il quantile conformal (split) della statistica sui processi di host
benigni MAI visti né dal training né dalla referenza degli eventi (cross-fit per host). Se i processi
benigni del test sono scambiabili con quelli di calibrazione, P(falso allarme) <= alpha. Lo verifichiamo
misurando l'FPR realizzato sul test.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from stpu.metrics import auroc, average_precision, tpr_at_fpr

MIN_TYPE = 30  # eventi di calibrazione minimi per usare la referenza del tipo (Mondrian)


# ------------------------------------------------------------------ eventi -> array piatti
def flatten(z, split: str):
    m = z[f"{split}_mask"]
    w = z["weights"].astype(np.float32)
    nll = z[f"{split}_nll"].astype(np.float32)
    H = z[f"{split}_H"].astype(np.float32)
    V = np.maximum(z[f"{split}_V"].astype(np.float32), 0)
    S = (nll * w).sum(-1)
    mu = (H * w).sum(-1)
    s2 = (V * w * w).sum(-1)
    seq = np.repeat(z[f"{split}_seq_index"][:, None], m.shape[1], 1)
    names = list(z[f"{split}_seq_names"])
    ev = pd.DataFrame({"seq": seq[m], "S": S[m], "mu": mu[m], "s2": s2[m],
                       "etype": z[f"{split}_event_tok"][m], "evil": z[f"{split}_evil"][m],
                       "sus": z[f"{split}_sus"][m]})
    ev["name"] = np.array(names, dtype=object)[ev.seq.values]
    ev["host"] = ev.name.str.split("|").str[0]
    ev["excess"] = ev.S - ev.mu
    for i, f in enumerate(z["fields"]):
        ev[f"x_{f}"] = (nll[..., i] - H[..., i])[m]  # sorpresa in eccesso per campo (non pesata)
    return ev  # l'ordine delle righe è temporale dentro ogni sequenza (finestre consecutive)


# ------------------------------------------------------------------ conformal per tipo di evento
class MondrianRef:
    def __init__(self, x: np.ndarray, etype: np.ndarray):
        self.pool = np.sort(x)
        self.by = {}
        for e in np.unique(etype):
            v = np.sort(x[etype == e])
            if len(v) >= MIN_TYPE:
                self.by[int(e)] = v

    def pvalues(self, x: np.ndarray, etype: np.ndarray) -> np.ndarray:
        p = np.empty(len(x))
        done = np.zeros(len(x), bool)
        for e, ref in self.by.items():
            m = etype == e
            if m.any():
                p[m] = (1 + len(ref) - np.searchsorted(ref, x[m], side="left")) / (len(ref) + 1)
                done |= m
        r = ~done  # tipi rari o mai visti in calibrazione: referenza globale
        if r.any():
            p[r] = (1 + len(self.pool) - np.searchsorted(self.pool, x[r], side="left")) / (len(self.pool) + 1)
            # un tipo di evento mai visto nei dati di calibrazione è di per sé evidenza: p minimo
        return p


def log_e_mix(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-9)
    lp = np.log(p)
    return np.log((1 - p + p * lp) / (p * lp * lp))


# ------------------------------------------------------------------ statistiche per processo
def cusum(le: np.ndarray, seq: np.ndarray) -> dict:
    out = {}
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])
    ends = np.r_[starts[1:], len(seq)]
    for a, b in zip(starts, ends):
        L = np.concatenate([[0.0], np.cumsum(le[a:b])])
        out[seq[a]] = float((L - np.minimum.accumulate(L)).max())
    return out


def proc_stats(ev: pd.DataFrame, pvals: np.ndarray) -> pd.DataFrame:
    g = ev.groupby("seq", sort=False)
    P = pd.DataFrame({
        "name": g.name.first(), "host": g.host.first(), "n": g.size(),
        "evil": g.evil.max() > 0, "sus": g.sus.max() > 0,
        "max_S": g.S.max(), "mean_S": g.S.mean(), "sum_S": g.S.sum(),
        "top5_S": g.S.apply(lambda v: np.sort(v.values)[-5:].mean()),
        "max_excess": g.excess.max(),
        "zscore": g.excess.sum() / np.sqrt(g.s2.sum() + 1e-6),
    })
    le = log_e_mix(pvals)
    P["e_cusum"] = pd.Series(cusum(le, ev.seq.values))
    P["min_p"] = pd.Series(pvals, index=ev.index).groupby(ev.seq.values).min()
    P["neg_log_minp_bonf"] = -np.log(np.minimum(1, P.min_p * P.n))  # Bonferroni sul processo
    P["seq"] = P.index
    return P


# ------------------------------------------------------------------ provenienza
def attach_tree(P: pd.DataFrame, canon: pd.DataFrame, K: int = 8, daemon_frac: float = 0.5) -> pd.DataFrame:
    meta = canon.groupby(["host", "pid"]).agg(ppid=("ppid", "first"), uid=("uid", "first"),
                                              comm=("comm", "first"), t0=("ts_ns", "min"),
                                              t1=("ts_ns", "max")).reset_index()
    meta["name"] = meta.host.astype(str) + "|" + meta.pid.astype("string")
    P = P.merge(meta[["name", "ppid", "uid", "comm", "t0", "t1"]], on="name", how="left")
    # Sessione = componente dell'albero dei processi dopo aver tagliato gli archi che partono da un
    # "server": nodo con fan-out >= K figli E vita >= daemon_frac della traccia del suo host (init,
    # sshd demone, cron, agenti). Un processo di sessione (sshd per connessione, shell) può avere
    # molti figli ma vive poco, quindi non spezza la sessione. Nessun nome di programma hard-coded.
    key = {n: i for i, n in enumerate(P.name)}
    parent = np.array([key.get(f"{h}|{pp}", -1) for h, pp in zip(P.host, P.ppid.astype("string"))])
    fan = np.bincount(parent[parent >= 0], minlength=len(P))
    span = P.groupby("host").t1.transform("max") - P.groupby("host").t0.transform("min")
    life = (P.t1 - P.t0).values
    server = (fan >= K) & (life >= daemon_frac * span.values)
    root = np.arange(len(P))
    for i in range(len(P)):
        j, hops = i, 0
        while parent[j] >= 0 and not server[parent[j]] and hops < 64:
            j = parent[j]; hops += 1
        root[i] = j
    P["session"] = P.host + "#" + pd.Series(root).astype(str)
    P["fanout"], P["server"] = fan, server
    return P


def propagate(P: pd.DataFrame, col: str) -> np.ndarray:
    return np.maximum(P[col].values, P.groupby("session")[col].transform("max").values)


# ------------------------------------------------------------------ prevalenza nella flotta
def fleet_prevalence(canon_dir: Path) -> pd.DataFrame:
    """Per ogni processo: su quanti ALTRI host compare lo stesso comportamento (insieme di event@comm).

    Senza etichette e transduttivo: usa tutti gli host disponibili (train, val, test), come farebbe un
    agente in produzione con la telemetria della flotta. Il comportamento ricorrente su molti host
    (apt, motd, agenti di gestione) è manutenzione di configurazione; un attacco interattivo è raro.
    """
    parts = []
    for s in ("train", "val", "test"):
        d = pd.read_parquet(canon_dir / f"{s}.parquet", columns=["host", "pid", "event_name", "comm"])
        d["name"] = d.host.astype(str) + "|" + d.pid.astype("string")
        d["k"] = d.event_name.astype(object).fillna("?").astype(str) + "@" + d.comm.astype(object).fillna("?").astype(str)
        g = d.groupby("name").agg(host=("host", "first"), sig=("k", lambda x: "|".join(sorted(set(x)))))
        parts.append(g)
    G = pd.concat(parts)
    hosts_per_sig = G.groupby("sig").host.nunique()
    G["prev"] = G.sig.map(hosts_per_sig) - 1  # altri host oltre al proprio
    return G.groupby(level=0)[["prev"]].max()  # stesso processo in più split (split temporale)


def first_seen(canon_dir: Path, P: pd.DataFrame) -> np.ndarray:
    """Novità d'identità rispetto al training (nessuna etichetta): quante di queste cose il processo fa
    per la prima volta: comando mai visto, coppia padre->figlio mai vista, comando con classe di uid mai
    vista. È il segnale di "prevalenza/first seen" degli EDR, che la loss del modello quasi ignora
    (peso di uid 0,1, comm 0,25)."""
    tr = pd.read_parquet(canon_dir / "train.parquet", columns=["host", "pid", "ppid", "uid", "comm"])
    m = tr.groupby(["host", "pid"]).agg(ppid=("ppid", "first"), uid=("uid", "first"), comm=("comm", "first")).reset_index()
    cm = dict(zip(zip(m.host, m.pid), m.comm))
    m["pcomm"] = [cm.get((h, pp), "?") for h, pp in zip(m.host, m.ppid)]
    ucls = lambda u: "na" if pd.isna(u) else ("root" if u == 0 else ("sys" if u < 1000 else "user"))
    seen_c = set(m.comm.astype(str))
    seen_pc = set(zip(m.pcomm.astype(str), m.comm.astype(str)))
    seen_cu = set(zip(m.comm.astype(str), m.uid.map(ucls)))
    cmP = dict(zip(zip(P.host, P.name.str.split("|").str[1]), P.comm.astype(str)))
    pcomm = [cmP.get((h, str(pp)), "?") for h, pp in zip(P.host, P.ppid)]
    c = P.comm.astype(str).values
    nov = (np.array([x not in seen_c for x in c], int)
           + np.array([(a, b) not in seen_pc for a, b in zip(pcomm, c)], int)
           + np.array([(x, ucls(u)) not in seen_cu for x, u in zip(c, P.uid)], int))
    return nov.astype(float)


def conformal_p(stat: np.ndarray, cal: np.ndarray, larger_is_anomalous: bool = True) -> np.ndarray:
    """p-value conformal con coda esponenziale oltre il massimo di calibrazione.

    Dentro il supporto: (1 + #{cal >= s}) / (n + 1). Oltre il massimo il rango satura e tutti i
    punteggi estremi diventerebbero pari merito: si estrapola con una coda esponenziale (peaks over
    threshold) stimata sul 10% superiore della calibrazione. La garanzia di FPR non dipende da
    questa scelta: la soglia finale è sempre il quantile conformal della statistica fusa.
    """
    c = np.sort(cal if larger_is_anomalous else -cal)
    x = stat if larger_is_anomalous else -stat
    n = len(c)
    k = n - np.searchsorted(c, x, side="left")
    p = (1 + k) / (n + 1)
    top = c[int(0.9 * n):]
    scale = max(float((top - top[0]).mean()), 1e-6)
    over = x > c[-1]
    p[over] = np.exp(-(x[over] - c[-1]) / scale) / (n + 1)
    return p


def conformal_neglogp(stat, cal, larger_is_anomalous: bool = True) -> np.ndarray:
    """-log del p-value di ``conformal_p`` calcolato in scala logaritmica (niente underflow a +inf)."""
    c = np.sort(cal if larger_is_anomalous else -cal)
    x = stat if larger_is_anomalous else -stat
    n = len(c)
    out = -np.log(conformal_p(stat, cal, larger_is_anomalous))
    top = c[int(0.9 * n):]
    scale = max(float((top - top[0]).mean()), 1e-6)
    over = x > c[-1]
    out[over] = (x[over] - c[-1]) / scale + np.log(n + 1)
    return out


def folds(hosts: pd.Series, names: pd.Series) -> np.ndarray:
    """Gruppi di cross-fit: l'host se ce ne sono almeno 2, altrimenti 2 fold per processo (dataset a host unico)."""
    if hosts.nunique() >= 2:
        return hosts.astype(str).values
    return np.array([f"f{zlib.crc32(str(n).encode()) % 2}" for n in names])


def crossfit_p(Pc: pd.DataFrame, col: str, larger: bool) -> np.ndarray:
    out = np.empty(len(Pc))
    g = folds(Pc.host, Pc.name)
    for h in np.unique(g):
        m = g == h
        out[m] = conformal_p(Pc[col].values[m], Pc[col].values[~m], larger)
    return out


# ------------------------------------------------------------------ metriche
def conformal_threshold(cal: np.ndarray, alpha: float) -> float:
    s = np.sort(cal)
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return np.inf if k > len(s) else float(s[k - 1])


def evaluate(score_te, y, score_cal, alphas=(0.01, 0.05)):
    r = {"auroc": auroc(score_te, y), "ap": average_precision(score_te, y),
         "tpr@1%fpr_oracle": tpr_at_fpr(score_te, y, 0.01)}
    for a in alphas:
        thr = conformal_threshold(score_cal, a)
        r[f"conf{a}_fpr_test"] = float((score_te[~y] > thr).mean())
        r[f"conf{a}_tpr_test"] = float((score_te[y] > thr).mean())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--canon", required=True, help="data/beth_canonical del run")
    ap.add_argument("--audit", default=None, help="test_processes.parquet dell'audit (gemelli)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.scores, allow_pickle=True)
    cal_ev, te_ev = flatten(z, "val"), flatten(z, "test")

    # p-value conformal: test contro tutta la calibrazione; calibrazione cross-fit per host
    ref_all = MondrianRef(cal_ev.excess.values, cal_ev.etype.values)
    p_te = ref_all.pvalues(te_ev.excess.values, te_ev.etype.values)
    p_cal = np.empty(len(cal_ev))
    cal_fold = folds(cal_ev.host, cal_ev.name)
    for h in np.unique(cal_fold):
        m = cal_fold == h
        ref = MondrianRef(cal_ev.excess.values[~m], cal_ev.etype.values[~m])
        p_cal[m] = ref.pvalues(cal_ev.excess.values[m], cal_ev.etype.values[m])

    canon_val = pd.read_parquet(Path(a.canon) / "val.parquet", columns=["host", "pid", "ppid", "uid", "comm", "ts_ns"])
    canon_te = pd.read_parquet(Path(a.canon) / "test.parquet", columns=["host", "pid", "ppid", "uid", "comm", "ts_ns"])
    Pc = attach_tree(proc_stats(cal_ev, p_cal), canon_val)
    Pt = attach_tree(proc_stats(te_ev, p_te), canon_te)
    prev = fleet_prevalence(Path(a.canon))
    Pc["prev"] = Pc.name.map(prev.prev).fillna(0).values
    Pt["prev"] = Pt.name.map(prev.prev).fillna(0).values
    # fusione di Fisher di due p-value conformal (novità del modello, rarità nella flotta), nessun peso da tarare
    for base in ("max_S", "top5_S", "e_cusum", "zscore"):
        Pt[base + "+fleet"] = (conformal_neglogp(Pt[base].values, Pc[base].values, True)
                               + conformal_neglogp(Pt.prev.values, Pc.prev.values, False))
        Pc[base + "+fleet"] = -np.log(crossfit_p(Pc, base, True)) - np.log(crossfit_p(Pc, "prev", False))
    Pt["fleet_only"], Pc["fleet_only"] = -Pt.prev.values, -Pc.prev.values
    # evidenza per campo: un e-process CUSUM per ogni campo con p-value Mondrian del campo, poi il massimo
    # sui campi (Bonferroni: + log 11, costante). Ogni campo pesa come evidenza, non come nats: i campi
    # rumorosi (dt, path) non coprono più quelli rari ma decisivi (uid, comm, tipo di evento).
    fields = [str(f) for f in z["fields"]]
    for Pd, evd, which in ((Pt, te_ev, "test"), (Pc, cal_ev, "cal")):
        best = None
        for f in fields:
            col = f"x_{f}"
            if which == "test":
                pv = MondrianRef(cal_ev[col].values, cal_ev.etype.values).pvalues(evd[col].values, evd.etype.values)
            else:
                pv = np.empty(len(evd))
                for h in np.unique(cal_fold):
                    mh = cal_fold == h
                    pv[mh] = MondrianRef(evd[col].values[~mh], evd.etype.values[~mh]).pvalues(evd[col].values[mh], evd.etype.values[mh])
            cs = pd.Series(cusum(log_e_mix(pv), evd.seq.values))
            Pd[f"cusum_{f}"] = Pd["seq"].map(cs).values
            best = Pd[f"cusum_{f}"].values if best is None else np.maximum(best, Pd[f"cusum_{f}"].values)
        Pd["fieldwise_cusum"] = best
    # Combinazione di Cauchy (ACAT, Liu & Xie 2020) dei p-value conformal di statistiche complementari:
    # T = mean_k tan((0.5 - p_k) pi) ha coda Cauchy standard sotto H0 per QUALSIASI dipendenza fra i p_k
    # (asintoticamente nella coda). Dichiarata a priori come punteggio finale, nessun peso tarato.
    Pt["first_seen"] = first_seen(Path(a.canon), Pt)
    Pc["first_seen"] = first_seen(Path(a.canon), Pc)
    acat_parts = ["neg_log_minp_bonf", "e_cusum", "fieldwise_cusum", "prev"]
    def acat(Pd, Pref, crossfit):
        T = 0.0
        for c in acat_parts:
            larger = c != "prev"
            pv = crossfit_p(Pref, c, larger) if crossfit else conformal_p(Pd[c].values, Pref[c].values, larger)
            pv = np.clip(pv, 1e-15, 1 - 1e-15)
            T = T + np.tan((0.5 - pv) * np.pi)
        return T / len(acat_parts)
    Pt["acat"], Pc["acat"] = acat(Pt, Pc, False), acat(Pc, Pc, True)
    acat_parts.append("first_seen")
    Pt["acat+id"], Pc["acat+id"] = acat(Pt, Pc, False), acat(Pc, Pc, True)
    cols = ["max_S", "mean_S", "top5_S", "sum_S", "max_excess", "zscore", "neg_log_minp_bonf", "e_cusum",
            "fieldwise_cusum", "acat", "first_seen", "acat+id",
            "fleet_only", "max_S+fleet", "top5_S+fleet", "e_cusum+fleet", "zscore+fleet"]
    for c in list(cols):
        Pc[c + "_sess"], Pt[c + "_sess"] = propagate(Pc, c), propagate(Pt, c)
        cols.append(c + "_sess")

    y = Pt.evil.values
    rep = {"n_cal_proc": len(Pc), "cal_hosts": sorted(Pc.host.unique()), "n_test_proc": len(Pt),
           "test_evil_proc": int(y.sum()), "test_sessions": int(Pt.session.nunique()),
           "evil_sessions": int(Pt[y].session.nunique()), "methods": {}}
    subsets = {"all": np.ones(len(Pt), bool), "no217": (Pt.host != "ip-10-100-1-217").values}
    if a.audit:
        A = pd.read_parquet(a.audit)
        twin = set((A.host.astype(str) + "|" + A.pid.astype("string"))[A.twin_benign_test | A.twin_train])
        Pt["twin"] = Pt.name.isin(twin)
    for c in cols:
        r = {}
        for sn, m in subsets.items():
            r[sn] = evaluate(Pt[c].values[m], y[m], Pc[c].values)
        if "twin" in Pt:
            thr = conformal_threshold(Pc[c].values, 0.01)
            r["recall@conf1%_payload"] = float((Pt[c][y & ~Pt.twin] > thr).mean())
            r["recall@conf1%_boilerplate_twin"] = float((Pt[c][y & Pt.twin] > thr).mean())
        # campagne d'attacco indipendenti = host d'attacco: ogni host con i suoi evil contro tutti i benigni
        r["per_campaign"] = {}
        for h in sorted(Pt.host[y].unique()):
            m = (~y) | (Pt.host == h).values
            r["per_campaign"][h] = {"n_evil": int((y & (Pt.host == h).values).sum()),
                                    "auroc": auroc(Pt[c].values[m], y[m]),
                                    "tpr@1%fpr": tpr_at_fpr(Pt[c].values[m], y[m], 0.01)}
        # unità sessione: positiva se contiene almeno un processo evil
        S_te = Pt.groupby("session").agg(s=(c, "max"), y=("evil", "max"))
        S_cal = Pc.groupby("session")[c].max()
        r["session"] = evaluate(S_te.s.values, S_te.y.values.astype(bool), S_cal.values)
        rep["methods"][c] = r
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "detect.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    Pt.to_parquet(out / "test_proc_scores.parquet", index=False)
    Pc.to_parquet(out / "cal_proc_scores.parquet", index=False)
    hdr = f"{'metodo':26s} {'AUROC':>6s} {'AP':>6s} {'TPR@1%':>7s} | conf α=1%: {'FPR':>6s} {'TPR':>6s} | no217 AUROC TPR@1% | sess AUROC TPR@1%"
    print(hdr)
    for c, r in rep["methods"].items():
        A_, N_, S_ = r["all"], r["no217"], r["session"]
        print(f"{c:26s} {A_['auroc']:.3f} {A_['ap']:.3f} {A_['tpr@1%fpr_oracle']:7.3f} | "
              f"{A_['conf0.01_fpr_test']:.4f} {A_['conf0.01_tpr_test']:.3f} | {N_['auroc']:.3f} {N_['tpr@1%fpr_oracle']:.3f} | "
              f"{S_['auroc']:.3f} {S_['tpr@1%fpr_oracle']:.3f}")


if __name__ == "__main__":
    main()
