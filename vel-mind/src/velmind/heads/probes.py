"""Sonde per il canale di campo, solo numpy, senza giudizio di LLM.

* ``kmeans`` (k-means++, più restart), ``silhouette``, ``davies_bouldin``,
  ``choose_k``: esiste una vera struttura a cluster nei frame emessi?
* ``mutual_information`` (plug-in e Miller–Madow, in nat) e
  ``mi_permutation_test``: quanta informazione sul mondo portano i cluster.
* ``topographic_similarity``: correlazione di Spearman tra distanze nello
  spazio dei significati e dei segnali, con test di permutazione.
* ``linear_probe``: ridge (regressione) o logistica multinomiale (classificazione)
  con split train/test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "flatten_frames",
    "kmeans",
    "KMeansResult",
    "silhouette",
    "davies_bouldin",
    "choose_k",
    "entropy",
    "mutual_information",
    "mi_permutation_test",
    "spearman",
    "topographic_similarity",
    "linear_probe",
]


def flatten_frames(frames: np.ndarray) -> np.ndarray:
    """[N,...] → [N,D] float64."""
    a = np.asarray(frames, dtype=np.float64)
    return a.reshape(a.shape[0], -1)


# ----------------------------------------------------------------------------
# k-means
# ----------------------------------------------------------------------------
@dataclass
class KMeansResult:
    labels: np.ndarray
    centers: np.ndarray
    inertia: float
    n_iter: int


def _sqdist(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    d = (X**2).sum(1)[:, None] - 2.0 * X @ C.T + (C**2).sum(1)[None, :]
    return np.maximum(d, 0.0)


def _kmeanspp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]))
    centers[0] = X[rng.integers(n)]
    d2 = _sqdist(X, centers[:1])[:, 0]
    for i in range(1, k):
        tot = d2.sum()
        if tot <= 0:  # punti tutti coincidenti con i centri: scegli a caso
            centers[i] = X[rng.integers(n)]
        else:
            centers[i] = X[rng.choice(n, p=d2 / tot)]
        d2 = np.minimum(d2, _sqdist(X, centers[i : i + 1])[:, 0])
    return centers


def kmeans(X: np.ndarray, k: int, n_init: int = 8, max_iter: int = 100, tol: float = 1e-6, seed: int = 0) -> KMeansResult:
    """Lloyd con inizializzazione k-means++ e ``n_init`` restart; vince l'inerzia minore."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if not 1 <= k <= n:
        raise ValueError("k deve essere in [1, n]")
    rng = np.random.default_rng(seed)
    best: KMeansResult | None = None
    for _ in range(n_init):
        C = _kmeanspp(X, k, rng)
        labels = np.zeros(n, dtype=np.int64)
        it = 0
        for it in range(1, max_iter + 1):
            D = _sqdist(X, C)
            labels = D.argmin(1)
            newC = C.copy()
            for j in range(k):
                m = labels == j
                if m.any():
                    newC[j] = X[m].mean(0)
                else:  # cluster vuoto: riparti dal punto più lontano dal suo centro
                    newC[j] = X[D.min(1).argmax()]
            shift = float(((newC - C) ** 2).sum())
            C = newC
            if shift <= tol:
                break
        D = _sqdist(X, C)
        labels = D.argmin(1)
        inertia = float(D[np.arange(n), labels].sum())
        if best is None or inertia < best.inertia:
            best = KMeansResult(labels=labels, centers=C, inertia=inertia, n_iter=it)
    assert best is not None
    return best


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette media (Rousseeuw). Cluster singoli contano 0. O(n²) in memoria."""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    ks = np.unique(labels)
    if len(ks) < 2:
        return 0.0
    D = np.sqrt(_sqdist(X, X))
    np.fill_diagonal(D, 0.0)  # la forma espansa di _sqdist lascia ~1e-16 sulla diagonale: sqrt → ~1e-8
    n = X.shape[0]
    a = np.zeros(n)
    b = np.full(n, np.inf)
    for k in ks:
        m = labels == k
        cnt = m.sum()
        sums = D[:, m].sum(1)
        own = labels == k
        a[own] = np.where(cnt > 1, sums[own] / max(cnt - 1, 1), 0.0)
        other = ~own
        b[other] = np.minimum(b[other], sums[other] / cnt)
    denom = np.maximum(a, b)
    s = np.where(denom > 0, (b - a) / np.where(denom > 0, denom, 1.0), 0.0)
    counts = {k: int((labels == k).sum()) for k in ks}
    size = np.array([counts[l] for l in labels])
    s = np.where(size > 1, s, 0.0)
    return float(s.mean())


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Indice di Davies–Bouldin (minore = meglio)."""
    X = np.asarray(X, dtype=np.float64)
    ks = np.unique(labels)
    if len(ks) < 2:
        return 0.0
    cents = np.stack([X[labels == k].mean(0) for k in ks])
    scat = np.array([np.sqrt(((X[labels == k] - cents[i]) ** 2).sum(1)).mean() for i, k in enumerate(ks)])
    M = np.sqrt(_sqdist(cents, cents))
    np.fill_diagonal(M, np.inf)
    R = (scat[:, None] + scat[None, :]) / M
    np.fill_diagonal(R, -np.inf)
    return float(R.max(1).mean())


def choose_k(X: np.ndarray, ks=range(2, 11), n_init: int = 6, seed: int = 0) -> dict:
    """Prova ogni k; sceglie quello con silhouette massima. Restituisce dict con
    ``best_k``, ``scores`` {k: (silhouette, davies_bouldin)} e il ``result`` migliore."""
    scores: dict[int, tuple[float, float]] = {}
    results: dict[int, KMeansResult] = {}
    for k in ks:
        if k >= len(X):
            break
        r = kmeans(X, k, n_init=n_init, seed=seed)
        scores[k] = (silhouette(X, r.labels), davies_bouldin(X, r.labels))
        results[k] = r
    best = max(scores, key=lambda k: scores[k][0])
    return {"best_k": best, "scores": scores, "result": results[best]}


# ----------------------------------------------------------------------------
# Informazione mutua
# ----------------------------------------------------------------------------
def _codes(a: np.ndarray) -> tuple[np.ndarray, int]:
    u, inv = np.unique(np.asarray(a).reshape(len(a), -1), axis=0, return_inverse=True)
    return inv.reshape(-1), len(u)


def entropy(a: np.ndarray, miller_madow: bool = False) -> float:
    """Entropia in nat di una variabile discreta (``a`` 1-D o righe come tuple)."""
    c, m = _codes(a)
    n = len(c)
    p = np.bincount(c, minlength=m) / n
    p = p[p > 0]
    h = float(-(p * np.log(p)).sum())
    if miller_madow:
        h += (len(p) - 1) / (2.0 * n)
    return h


def mutual_information(a: np.ndarray, b: np.ndarray, miller_madow: bool = True) -> float:
    """I(a;b) in nat: H(a)+H(b)-H(a,b) con correzione di Miller–Madow su ciascun termine."""
    a = np.asarray(a).reshape(len(a), -1)
    b = np.asarray(b).reshape(len(b), -1)
    ab = np.concatenate([a, b], axis=1)
    return entropy(a, miller_madow) + entropy(b, miller_madow) - entropy(ab, miller_madow)


def mi_permutation_test(a: np.ndarray, b: np.ndarray, n_perm: int = 200, seed: int = 0, miller_madow: bool = True) -> dict:
    """MI osservata contro il null ottenuto mescolando ``b``. p = (1 + #{null >= obs}) / (1 + n_perm)."""
    rng = np.random.default_rng(seed)
    obs = mutual_information(a, b, miller_madow)
    b = np.asarray(b)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = mutual_information(a, b[rng.permutation(len(b))], miller_madow)
    p = (1 + int((null >= obs).sum())) / (1 + n_perm)
    return {"mi": obs, "null_mean": float(null.mean()), "null_std": float(null.std()), "p_value": p, "null": null}


# ----------------------------------------------------------------------------
# Somiglianza topografica
# ----------------------------------------------------------------------------
def _rankdata(x: np.ndarray) -> np.ndarray:
    """Rank medi (1-based), gestione dei pari merito."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _rankdata(x), _rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / den) if den > 0 else 0.0


def topographic_similarity(meanings: np.ndarray, signals: np.ndarray, n_perm: int = 200, seed: int = 0, max_pairs: int = 20000) -> dict:
    """Spearman tra distanze di Hamming dei significati [N,F] e distanze
    euclidee dei segnali [N,D] sulle coppie di episodi (sottocampionate a
    ``max_pairs``). Test di permutazione mescolando i segnali rispetto ai
    significati."""
    meanings = np.asarray(meanings)
    signals = flatten_frames(signals)
    n = len(meanings)
    iu, ju = np.triu_indices(n, k=1)
    rng = np.random.default_rng(seed)
    if len(iu) > max_pairs:
        sel = rng.choice(len(iu), max_pairs, replace=False)
        iu, ju = iu[sel], ju[sel]
    dm = (meanings[iu] != meanings[ju]).sum(1).astype(np.float64)
    ds = np.sqrt(((signals[iu] - signals[ju]) ** 2).sum(1))
    rho = spearman(dm, ds)
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(n)
        ds_p = np.sqrt(((signals[perm][iu] - signals[perm][ju]) ** 2).sum(1))
        null[i] = spearman(dm, ds_p)
    p = (1 + int((np.abs(null) >= abs(rho)).sum())) / (1 + n_perm)
    return {"rho": rho, "null_mean": float(null.mean()), "null_std": float(null.std()), "p_value": p}


# ----------------------------------------------------------------------------
# Sonda lineare
# ----------------------------------------------------------------------------
def linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "classification",
    test_frac: float = 0.3,
    l2: float = 1e-2,
    seed: int = 0,
    n_iter: int = 300,
) -> dict:
    """Sonda lineare con split train/test casuale.

    ``classification``: regressione logistica multinomiale (L-BFGS-like via
    gradiente accelerato di Nesterov con passo da costante di Lipschitz),
    metrica = accuratezza di test e baseline della classe maggioritaria.
    ``regression``: ridge in forma chiusa, metrica = R² di test.
    X viene standardizzato con le statistiche del train.
    """
    X = flatten_frames(X)
    y = np.asarray(y)
    n = len(X)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = max(1, int(round(n * test_frac)))
    te, tr = perm[:n_test], perm[n_test:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
    Xtr1 = np.concatenate([Xtr, np.ones((len(tr), 1))], 1)
    Xte1 = np.concatenate([Xte, np.ones((len(te), 1))], 1)
    D = Xtr1.shape[1]
    reg = np.eye(D) * l2 * len(tr)
    reg[-1, -1] = 0.0
    if task == "regression":
        yt = y[tr].astype(np.float64)
        W = np.linalg.solve(Xtr1.T @ Xtr1 + reg, Xtr1.T @ yt)
        pred = Xte1 @ W
        ss_res = float(((y[te] - pred) ** 2).sum())
        ss_tot = float(((y[te] - y[tr].mean()) ** 2).sum())
        return {"r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0, "n_train": len(tr), "n_test": len(te)}
    if task != "classification":
        raise ValueError(task)
    classes, yi = np.unique(y, return_inverse=True)
    C = len(classes)
    ytr, yte = yi[tr], yi[te]
    Y = np.eye(C)[ytr]
    W = np.zeros((D, C))
    V = W.copy()
    L = 0.5 * np.linalg.norm(Xtr1, 2) ** 2 / len(tr) + l2  # costante di Lipschitz (softmax ≤ 0.5)
    lr = 1.0 / L
    t_prev = 1.0
    for _ in range(n_iter):
        Z = Xtr1 @ V
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        G = Xtr1.T @ (P - Y) / len(tr) + reg @ V / len(tr)
        Wn = V - lr * G
        t = 0.5 * (1 + np.sqrt(1 + 4 * t_prev**2))
        V = Wn + (t_prev - 1) / t * (Wn - W)
        W, t_prev = Wn, t
    acc = float(((Xte1 @ W).argmax(1) == yte).mean())
    base = float((np.bincount(ytr, minlength=C).argmax() == yte).mean())
    return {"accuracy": acc, "baseline": base, "n_train": len(tr), "n_test": len(te)}
