"""Infrastruttura di sonde lineari con split per gruppo, controllo di selettivita' e null.

Una *sonda* e' un predittore lineare addestrato su vettori di attivazione X per
recuperare una variabile vera del mondo y (fase di marea, causa della malattia,
...). Dove una sonda legge y, la rappresentazione la contiene in forma
linearmente accessibile: e' una misura CORRELAZIONALE (Li et al. 2210.13382;
Nanda 2309.00941) e dice quanto e' leggibile, non che la mente la USI.

Definizioni esatte (tutte in `linear_probe`)
--------------------------------------------
* Modello: ridge. Regressione: ridge su y centrata. Classificazione: ridge su
  indicatori one-hot centrati, classe = argmax (e' una sonda lineare; permette di
  ricalcolare null e controlli con un'unica decomposizione SVD per fold, che e'
  cio' che rende praticabili 200 permutazioni + 20 controlli). X e' standardizzata
  DENTRO ogni fold (media/sd del solo train). L'intensita' alpha e' scelta per
  fold con una CV interna per gruppi (3 split) minimizzando l'errore quadratico
  di validazione (a parita' vince alpha piu' grande). X a rango deficiente:
  la SVD scarta i valori singolari < 1e-10 * max, quindi la soluzione e' quella
  di minima norma, mai un'eccezione.
* Split per GRUPPO (di norma l'agente): un gruppo sta interamente nel train o
  nella validazione, quindi non c'e' fuga di identita' dell'agente tra i due.
  La stessa assegnazione gruppi->fold e' usata per dati reali, permutazioni e
  controlli (e' indipendente da y: la permutazione resta esatta).
* score: classificazione = accuratezza bilanciata (media dei recall per classe)
  sulle predizioni fuori-fold aggregate; regressione = R^2 fuori-fold rispetto
  al predittore "media del train del fold" (1 - SSE / SS0, aggregato sui fold).
* baseline: classificazione = accuratezza bilanciata del predittore a classe
  maggioritaria (= 1/K); regressione = 0 (R^2 del predittore media).
* p: permutazione delle etichette TRA GRUPPI (blocchi). Ogni gruppo riceve il
  vettore di etichette di un altro gruppo (ciclato/troncato alla sua lunghezza):
  se y e' costante per gruppo (genotipo dell'agente) resta costante per gruppo
  e il null conserva la correlazione interna al gruppo; con gruppi di uguale
  dimensione e' una permutazione esatta dei blocchi. p = (1 + #{null >= score}) /
  (n_perm + 1). null_mean/null_sd/z dalle stesse permutazioni.
* control_score e selectivity (Hewitt & Liang 1909.03368, adattamento). L'originale
  assegna un'etichetta casuale fissa a ogni TIPO DI PAROLA (input), cosi' un
  probe che memorizza i tipi ha successo anche senza leggere nulla. Qui il tipo
  e' il cluster non supervisionato (k-means su X standardizzata, ridotta con PCA,
  calcolato SENZA etichette) a cui appartiene il vettore; a ogni tipo si assegna
  un'etichetta casuale fissa (estratta dalla distribuzione empirica di y; per la
  regressione un valore di y estratto a caso). Il controllo e' ripetuto
  `n_control` volte con la stessa sonda, stessi fold, stessa scelta di alpha.
  control_score = media dei punteggi; selectivity = score - control_score:
  quanto la sonda legge y oltre a quanto sa riadattarsi a qualunque partizione
  arbitraria dello spazio. NOTA DI PROGETTO: assegnare l'etichetta casuale per
  VALORE DI y (come suggerito in prima battuta) darebbe un controllo
  decodificabile quanto y stessa (il valore casuale e' una funzione lineare del
  one-hot di y): selettivita' ~ 0 anche per variabili davvero codificate. Verificato
  su dati sintetici: accuratezza bilanciata 0.97 (y) contro 0.95-0.96 (mappa
  casuale di y) contro 0.45 (tipi da cluster).

Failure mode noti e cosa NON dimostra
--------------------------------------
* Il controllo NON e' al livello del caso: i tipi sono cluster di X e le etichette casuali per
  tipo sono in parte leggibili da X fuori-gruppo (control_score > baseline con X strutturata).
  Per questo selectivity puo' essere negativa sotto il null: e' una misura di effetto, il test
  e' p (permutazione), non il segno della selettivita'.
* Le classi oltre `max_classes` rendono il compito degenere (si e' chiesta una classificazione
  su etichette quasi tutte distinte).
* Sonda troppo espressiva (n < d, alpha minuscolo): in sample vince sempre; fuori
  gruppo no. Per questo il punteggio e' solo fuori-fold e c'e' il controllo.
* Una sonda alta non dice che l'agente usi quell'informazione (serve l'intervento
  causale: spostare la direzione e vedere il comportamento) ne' che la
  rappresentazione sia "propria" della mente invece che ereditata dal modello base.
* Con pochi gruppi (< ~10) p ha poca risoluzione (numero di permutazioni di blocchi
  limitato) e le stime sono molto rumorose: va letta insieme a n_groups.
* Classi presenti in meno di 2 gruppi non possono stare sia nel train sia nella
  validazione: sono scartate (elencate in `note`).
* La sonda e' l'attaccante piu' forte e NON rientra mai nel mondo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

DEFAULT_ALPHAS: tuple[float, ...] = tuple(float(a) for a in np.logspace(-2, 6, 9))
_SV_RTOL = 1e-10
_INNER_SPLITS = 3
MIN_GROUPS = 4
MIN_ROWS = 12
MAX_CLASSES = 50


@dataclass
class ProbeResult:
    """Esito di `linear_probe`. Valori finiti o None; `status` e' 'ok' o 'degenerate'."""

    score: float | None
    baseline: float | None
    control_score: float | None
    selectivity: float | None
    p: float | None
    n: int
    task: str
    n_groups: int = 0
    n_classes: int = 0
    control_sd: float | None = None
    null_mean: float | None = None
    null_sd: float | None = None
    z: float | None = None
    alpha: float | None = None          # mediana degli alpha scelti nei fold
    status: str = "ok"
    note: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _degenerate(task: str, note: str, n: int, n_groups: int = 0, **meta: Any) -> ProbeResult:
    return ProbeResult(
        score=None, baseline=None, control_score=None, selectivity=None, p=None, n=n,
        task=task, n_groups=n_groups, status="degenerate", note=note, meta=dict(meta),
    )


# ---------------------------------------------------------------- etichette
def infer_task(y: np.ndarray) -> str:
    """'classification' per bool/stringhe/interi con pochi valori, altrimenti 'regression'."""
    y = np.asarray(y)
    if y.dtype.kind in "OUSb":
        return "classification"
    if y.dtype.kind in "iu":
        return "classification" if np.unique(y).size <= max(20, int(np.sqrt(y.size))) else "regression"
    yf = y.astype(float)
    yf = yf[np.isfinite(yf)]
    if yf.size and np.all(yf == np.round(yf)) and np.unique(yf).size <= 10:
        return "classification"
    return "regression"


def _clean_inputs(
    X: Any, y: Any, groups: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Allinea X, y, gruppi; scarta righe con X non finito o y mancante. Ritorna anche n scartati."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"X deve essere 2D, ricevuta forma {X.shape}")
    y_arr = np.asarray(list(y) if not isinstance(y, np.ndarray) else y, dtype=object)
    g_arr = np.asarray(list(groups) if not isinstance(groups, np.ndarray) else groups)
    if not (len(y_arr) == len(g_arr) == X.shape[0]):
        raise ValueError(f"lunghezze incompatibili: X={X.shape[0]} y={len(y_arr)} groups={len(g_arr)}")
    keep = np.isfinite(X).all(axis=1)
    for i, v in enumerate(y_arr):
        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
            keep[i] = False
    dropped = int((~keep).sum())
    return X[keep], y_arr[keep], g_arr[keep], dropped


def _as_native(y_obj: np.ndarray) -> np.ndarray:
    """Array di oggetti -> dtype nativo (float/int/bool/str) se omogeneo."""
    lst = list(y_obj)
    if all(isinstance(v, (bool, np.bool_)) for v in lst):
        return np.asarray(lst, dtype=bool)
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in lst):
        return np.asarray(lst, dtype=np.int64)
    if all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in lst):
        return np.asarray(lst, dtype=float)
    return np.asarray([str(v) for v in lst], dtype=str)


# ---------------------------------------------------------------- piano dei fold
@dataclass
class _Split:
    """Decomposizione di un split train/val (dipende solo da X, mai da y)."""

    tr: np.ndarray
    va: np.ndarray
    s: np.ndarray        # valori singolari (r,)
    ut: np.ndarray       # U^T (r, n_tr)
    a_va: np.ndarray     # Xva_std @ V  (n_va, r)


@dataclass
class _Fold:
    outer: _Split
    inner: list[_Split]


def _make_split(X: np.ndarray, tr: np.ndarray, va: np.ndarray) -> _Split:
    xt = X[tr]
    mu = xt.mean(axis=0)
    sd = xt.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    zt = (xt - mu) / sd
    zv = (X[va] - mu) / sd
    u, s, vt = np.linalg.svd(zt, full_matrices=False)
    keep = s > (s[0] * _SV_RTOL if s.size and s[0] > 0 else 0.0)
    if not keep.any():          # X senza varianza nel train: sonda = predittore media
        return _Split(tr, va, np.zeros(0), np.zeros((0, tr.size)), np.zeros((va.size, 0)))
    s, u, vt = s[keep], u[:, keep], vt[keep]
    return _Split(tr, va, s, u.T.copy(), zv @ vt.T)


def _assign_folds(group_codes: np.ndarray, n_groups: int, n_splits: int, rng: np.random.Generator) -> np.ndarray:
    """Gruppi -> fold, bilanciando il numero di righe (greedy, ordine casuale a parita')."""
    sizes = np.bincount(group_codes, minlength=n_groups)
    order = np.lexsort((rng.random(n_groups), -sizes))
    load = np.zeros(n_splits)
    fold_of = np.empty(n_groups, dtype=int)
    for g in order:
        # il fold meno carico; a parita' il primo (l'ordine dei gruppi e' gia' casuale)
        k = int(np.argmin(load))
        fold_of[g] = k
        load[k] += sizes[g]
    return fold_of


def _subfolds(rows: np.ndarray, group_codes: np.ndarray, n_groups_total: int, k: int,
              rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    gs = np.unique(group_codes[rows])
    k = min(k, gs.size)
    if k < 2:
        return []
    sub_codes = np.searchsorted(gs, group_codes[rows])
    fold_of = _assign_folds(sub_codes, gs.size, k, rng)
    out = []
    for f in range(k):
        va_m = fold_of[sub_codes] == f
        if va_m.all() or not va_m.any():
            continue
        out.append((rows[~va_m], rows[va_m]))
    return out


def _build_plan(X: np.ndarray, group_codes: np.ndarray, n_groups: int, n_splits: int,
                rng: np.random.Generator) -> list[_Fold]:
    fold_of = _assign_folds(group_codes, n_groups, n_splits, rng)
    rows_fold = fold_of[group_codes]
    plan = []
    for f in range(n_splits):
        va = np.flatnonzero(rows_fold == f)
        tr = np.flatnonzero(rows_fold != f)
        if va.size == 0 or tr.size == 0:
            continue
        inner = [_make_split(X, a, b) for a, b in _subfolds(tr, group_codes, n_groups, _INNER_SPLITS, rng)]
        plan.append(_Fold(_make_split(X, tr, va), inner))
    return plan


# ---------------------------------------------------------------- adattamento
def _predict(sp: _Split, y_enc: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Predizioni di validazione per ogni alpha: (n_alpha, n_va, k)."""
    ytr = y_enc[sp.tr]
    ybar = ytr.mean(axis=0)
    if sp.s.size == 0:
        return np.broadcast_to(ybar, (alphas.size, sp.va.size, ytr.shape[1])).copy()
    b = sp.ut @ (ytr - ybar)                      # (r, k)
    out = np.empty((alphas.size, sp.va.size, ytr.shape[1]))
    for i, a in enumerate(alphas):
        f = sp.s / (sp.s**2 + a)
        out[i] = sp.a_va @ (f[:, None] * b) + ybar
    return out


def _select_alpha(fold: _Fold, y_enc: np.ndarray, alphas: np.ndarray) -> int:
    if not fold.inner:
        return int(np.argmin(np.abs(np.log10(alphas) - np.median(np.log10(alphas)))))
    sse = np.zeros(alphas.size)
    for sp in fold.inner:
        pr = _predict(sp, y_enc, alphas)
        sse += ((pr - y_enc[sp.va][None]) ** 2).sum(axis=(1, 2))
    best = sse.min()
    cand = np.flatnonzero(sse <= best * (1 + 1e-9) + 1e-12)
    return int(cand.max())                         # a parita' alpha piu' grande


def _oof(plan: list[_Fold], y_enc: np.ndarray, alphas: np.ndarray, n: int,
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predizioni fuori-fold (n, k), valore di riferimento fuori-fold (n, k), alpha scelti."""
    k = y_enc.shape[1]
    pred = np.full((n, k), np.nan)
    ref = np.full((n, k), np.nan)
    chosen = []
    for fold in plan:
        j = _select_alpha(fold, y_enc, alphas)
        chosen.append(alphas[j])
        sp = fold.outer
        pred[sp.va] = _predict(sp, y_enc, alphas[j:j + 1])[0]
        ref[sp.va] = y_enc[sp.tr].mean(axis=0)
    return pred, ref, np.asarray(chosen)


def _score(task: str, pred: np.ndarray, ref: np.ndarray, y_enc: np.ndarray, labels: np.ndarray | None) -> float:
    m = np.isfinite(pred).all(axis=1)
    if task == "regression":
        sse = float(((pred[m] - y_enc[m]) ** 2).sum())
        ss0 = float(((ref[m] - y_enc[m]) ** 2).sum())
        if ss0 <= 1e-300:
            return float("nan")
        return 1.0 - sse / ss0
    truth = labels[m]
    guess = pred[m].argmax(axis=1)
    classes = np.unique(truth)
    rec = [float(np.mean(guess[truth == c] == c)) for c in classes]
    return float(np.mean(rec))


def _encode(task: str, y: np.ndarray, k: int | None) -> tuple[np.ndarray, np.ndarray | None]:
    if task == "regression":
        yf = np.asarray(y, dtype=float)
        return yf[:, None], None
    onehot = np.zeros((y.size, int(k)))
    onehot[np.arange(y.size), y] = 1.0
    return onehot, y


def _run_one(task: str, plan: list[_Fold], y: np.ndarray, k: int | None, alphas: np.ndarray,
             ) -> tuple[float, np.ndarray]:
    y_enc, lab = _encode(task, y, k)
    pred, ref, chosen = _oof(plan, y_enc, alphas, y.size)
    return _score(task, pred, ref, y_enc, lab), chosen


# ---------------------------------------------------------------- null e controlli
def _block_permute(y: np.ndarray, rows_by_group: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(len(rows_by_group))
    out = np.empty_like(y)
    for g, rows in enumerate(rows_by_group):
        src = y[rows_by_group[perm[g]]]
        out[rows] = src[np.arange(rows.size) % src.size]
    return out


def _types(X: np.ndarray, n_types: int, rng: np.random.Generator) -> np.ndarray:
    """Cluster non supervisionati di X (tipi di input) per il controllo di selettivita'."""
    from sklearn.cluster import KMeans

    mu, sd = X.mean(axis=0), X.std(axis=0)
    z = (X - mu) / np.where(sd < 1e-12, 1.0, sd)
    nc = int(min(10, z.shape[1], z.shape[0] - 1))
    if nc >= 1:
        u, s, _ = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)
        z = u[:, :nc] * s[:nc]
    n_types = int(max(2, min(n_types, z.shape[0] - 1)))
    km = KMeans(n_clusters=n_types, n_init=2, random_state=int(rng.integers(0, 2**31 - 1)))
    return km.fit_predict(z)


def _control_labels(y: np.ndarray, types: np.ndarray, task: str, rng: np.random.Generator) -> np.ndarray:
    """Un'etichetta casuale fissa per tipo, dalla distribuzione empirica di y.

    In classificazione ogni classe di y compare almeno in un tipo: il livello del caso
    del controllo (1/K) coincide con la baseline della sonda reale."""
    t = int(types.max()) + 1
    draw = y[rng.integers(0, y.size, size=t)]
    if task == "classification":
        missing = np.setdiff1d(np.unique(y), np.unique(draw))
        if missing.size and missing.size <= t:
            slots = rng.choice(t, size=missing.size, replace=False)
            draw[slots] = missing
    return draw[types]


# ---------------------------------------------------------------- API
def linear_probe(
    X: np.ndarray,
    y: Sequence[Any] | np.ndarray,
    groups: Sequence[Any] | np.ndarray,
    rng: np.random.Generator,
    task: str = "auto",
    n_splits: int = 5,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    n_perm: int = 200,
    n_control: int = 20,
    max_rows: int = 4000,
    min_class_groups: int = 2,
    max_classes: int = MAX_CLASSES,
) -> ProbeResult:
    """Addestra e valuta una sonda lineare con split per gruppo; vedi il docstring del modulo.

    Parametri
      X          (n, d) attivazioni.
      y          (n,) etichette vere (str/bool/int per classificazione, float per regressione).
      groups     (n,) identificativo del gruppo (agente): mai diviso tra train e validazione.
      rng        Generator numpy (determinismo: stessi dati + stesso rng = stesso risultato).
      task       'auto' | 'classification' | 'regression'.
      n_splits   fold esterni per gruppo (ridotti al numero di gruppi se piu' grande).
      alphas     griglia ridge (su X standardizzata); scelta per fold con CV interna.
      n_perm     permutazioni di blocchi di gruppi per il p (0 = nessun p).
      n_control  ripetizioni del controllo di selettivita' (0 = nessun controllo).
      max_rows   se n > max_rows, sottocampiona righe a caso (dichiarato in `note`).
      min_class_groups  una classe vive in meno gruppi di cosi' viene scartata.
      max_classes  oltre questo numero di classi (dopo lo scarto) il compito e' degenere: con
                 etichette quasi tutte distinte si e' chiesta una classificazione al posto di
                 una regressione.

    Non solleva eccezioni per dati insufficienti: ritorna status='degenerate' con il motivo.
    """
    if task not in ("auto", "classification", "regression"):
        raise ValueError(f"task sconosciuto: {task}")
    X, y_obj, g_raw, dropped = _clean_inputs(X, y, groups)
    notes: list[str] = []
    if dropped:
        notes.append(f"{dropped} righe scartate (X non finito o etichetta mancante)")
    n0 = X.shape[0]
    if n0 < MIN_ROWS:
        return _degenerate(task if task != "auto" else "unknown", f"n={n0} < {MIN_ROWS} righe", n0)
    y_nat = _as_native(y_obj)
    the_task = infer_task(y_nat) if task == "auto" else task
    if the_task == "regression":
        try:
            y_nat = y_nat.astype(float)
        except (TypeError, ValueError):
            return _degenerate(the_task, "etichette non numeriche per una regressione", n0)

    # gruppi -> codici
    _, g_code = np.unique(g_raw.astype(str), return_inverse=True)
    if X.shape[0] > max_rows:
        sel = np.sort(rng.choice(X.shape[0], size=int(max_rows), replace=False))
        X, y_nat, g_code = X[sel], y_nat[sel], g_code[sel]
        notes.append(f"sottocampionate {max_rows} righe su {n0}")

    n_classes = 0
    k: int | None = None
    if the_task == "classification":
        classes, inv = np.unique(y_nat, return_inverse=True)
        # una classe deve stare in >= min_class_groups gruppi per poter essere appresa e testata
        keep_cls = []
        for c in range(classes.size):
            n_g = np.unique(g_code[inv == c]).size
            keep_cls.append(n_g >= min_class_groups)
        keep_cls = np.asarray(keep_cls)
        if not keep_cls.all():
            gone = [str(c) for c in classes[~keep_cls]]
            notes.append(f"classi rare scartate (< {min_class_groups} gruppi): {', '.join(gone)}")
            row_ok = keep_cls[inv]
            X, g_code, inv = X[row_ok], g_code[row_ok], inv[row_ok]
            classes = classes[keep_cls]
            _, inv = np.unique(inv, return_inverse=True)
        n_classes = int(classes.size)
        if n_classes > max_classes:
            return _degenerate(the_task, f"{n_classes} classi (> {max_classes}): usare la regressione o "
                               "raggruppare le etichette; " + "; ".join(notes), X.shape[0])
        if n_classes < 2:
            return _degenerate(the_task, "meno di 2 classi apprendibili; " + "; ".join(notes), X.shape[0])
        y_use = inv.astype(np.int64)
        k = n_classes
    else:
        y_use = y_nat.astype(float)
        if np.ptp(y_use) <= 1e-12:
            return _degenerate(the_task, "y costante", X.shape[0])

    n = int(X.shape[0])
    _, g_code = np.unique(g_code, return_inverse=True)
    n_groups = int(g_code.max()) + 1 if n else 0
    if n < MIN_ROWS or n_groups < MIN_GROUPS:
        return _degenerate(the_task, f"n={n}, gruppi={n_groups} (servono >= {MIN_ROWS} righe e >= {MIN_GROUPS} gruppi); "
                           + "; ".join(notes), n, n_groups)
    if X.std(axis=0).max() <= 1e-12:
        return _degenerate(the_task, "X senza varianza", n, n_groups)

    alph = np.asarray(sorted(float(a) for a in alphas), dtype=float)
    if alph.size == 0 or np.any(alph <= 0):
        raise ValueError("alphas deve contenere valori > 0")
    splits = int(max(2, min(n_splits, n_groups)))
    plan = _build_plan(X, g_code, n_groups, splits, rng)
    if not plan:
        return _degenerate(the_task, "nessun fold valido", n, n_groups)

    score, chosen = _run_one(the_task, plan, y_use, k, alph)
    if not np.isfinite(score):
        return _degenerate(the_task, "punteggio non definito (varianza di validazione nulla)", n, n_groups)
    baseline = 1.0 / n_classes if the_task == "classification" else 0.0

    rows_by_group = [np.flatnonzero(g_code == g) for g in range(n_groups)]
    # --- permutazione tra gruppi
    p = null_mean = null_sd = z = None
    if n_perm > 0:
        null = np.empty(int(n_perm))
        for i in range(int(n_perm)):
            null[i], _ = _run_one(the_task, plan, _block_permute(y_use, rows_by_group, rng), k, alph)
        null = null[np.isfinite(null)]
        if null.size:
            p = float((1 + np.sum(null >= score)) / (null.size + 1))
            null_mean = float(null.mean())
            null_sd = float(null.std(ddof=1)) if null.size > 1 else None
            z = float((score - null_mean) / null_sd) if null_sd and null_sd > 1e-12 else None
    # --- controllo di selettivita'
    control = control_sd = selectivity = None
    if n_control > 0:
        types = _types(X, max(8, n // 4), rng)
        cs = []
        for _ in range(int(n_control)):
            yc = _control_labels(y_use, types, the_task, rng)
            if the_task == "classification":
                present, yc_codes = np.unique(yc, return_inverse=True)
                if present.size < 2:
                    continue
                s_c, _ = _run_one(the_task, plan, yc_codes.astype(np.int64), int(present.size), alph)
            else:
                if np.ptp(yc) <= 1e-12:
                    continue
                s_c, _ = _run_one(the_task, plan, yc, None, alph)
            if np.isfinite(s_c):
                cs.append(s_c)
        if cs:
            control = float(np.mean(cs))
            control_sd = float(np.std(cs, ddof=1)) if len(cs) > 1 else None
            selectivity = float(score - control)
        else:
            notes.append("controllo non calcolabile (etichette di controllo degeneri)")

    return ProbeResult(
        score=float(score), baseline=float(baseline), control_score=control,
        selectivity=selectivity, p=p, n=n, task=the_task, n_groups=n_groups,
        n_classes=n_classes, control_sd=control_sd, null_mean=null_mean, null_sd=null_sd, z=z,
        alpha=float(np.median(chosen)) if chosen.size else None, status="ok",
        note="; ".join(notes),
        meta={"n_splits": len(plan), "n_perm": int(n_perm), "n_control": int(n_control), "d": int(X.shape[1])},
    )
