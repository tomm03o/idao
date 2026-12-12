"""Test delle sonde (velmind.heads.probes): cluster, informazione mutua, somiglianza topografica, sonda lineare."""
import math

import numpy as np
import pytest

from velmind.heads import probes as pr

# le sonde sono solo numpy: nessun marker torch


def _blobs(k=3, n_per=60, dim=8, sep=12.0, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((k, dim)) * sep
    X = np.concatenate([centers[i] + noise * rng.standard_normal((n_per, dim)) for i in range(k)])
    y = np.repeat(np.arange(k), n_per)
    return X, y


def _purity(labels, truth):
    tot = 0
    for c in np.unique(labels):
        tot += np.bincount(truth[labels == c]).max()
    return tot / len(truth)


# ---------------------------------------------------------------------------
# k-means, silhouette, Davies-Bouldin
# ---------------------------------------------------------------------------
def test_silhouette_and_db_hand_computed():
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    lab = np.array([0, 0, 1, 1])
    # punti 0 e 11: a=1, b=10.5 -> 0.904762 ; punti 1 e 10: a=1, b=9.5 -> 0.894737
    expect = (2 * (9.5 / 10.5) + 2 * (8.5 / 9.5)) / 4
    assert pr.silhouette(X, lab) == pytest.approx(expect, rel=1e-12)
    # DB: scatter 0.5 per cluster, distanza tra centri 10 -> R = 1/10
    assert pr.davies_bouldin(X, lab) == pytest.approx(0.1, rel=1e-12)
    assert pr.silhouette(X, np.zeros(4, dtype=int)) == 0.0 and pr.davies_bouldin(X, np.zeros(4, dtype=int)) == 0.0


def test_silhouette_matches_brute_force():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((40, 3))
    lab = rng.integers(0, 3, 40)
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    s = []
    for i in range(40):
        own = lab == lab[i]
        if own.sum() == 1:
            s.append(0.0)
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, lab == c].mean() for c in np.unique(lab) if c != lab[i])
        s.append((b - a) / max(a, b))
    assert pr.silhouette(X, lab) == pytest.approx(float(np.mean(s)), rel=1e-10)


def test_kmeans_recovers_blobs_and_restarts_help():
    X, y = _blobs(k=4, n_per=50, sep=6.0, noise=1.0, seed=1)
    r = pr.kmeans(X, 4, n_init=8, seed=0)
    assert r.labels.shape == (200,) and r.centers.shape == (4, 8)
    assert _purity(r.labels, y) == 1.0
    assert r.inertia == pytest.approx(float(((X - r.centers[r.labels]) ** 2).sum()), rel=1e-9)
    assert pr.kmeans(X, 4, n_init=8, seed=0).inertia == r.inertia  # deterministico a seed fisso
    # più restart: l'inerzia migliore non peggiora mai (stessi primi restart: stesso seed)
    singles = [pr.kmeans(X, 4, n_init=1, seed=s).inertia for s in range(12)]
    assert r.inertia <= min(singles) + 1e-9 or r.inertia <= np.median(singles)
    assert min(pr.kmeans(X, 4, n_init=10, seed=0).inertia, r.inertia) <= singles[0] + 1e-9
    # cluster vuoti non esplodono e k=1, k=n sono ammessi
    assert pr.kmeans(X, 1).inertia == pytest.approx(float(((X - X.mean(0)) ** 2).sum()), rel=1e-9)
    with pytest.raises(ValueError):
        pr.kmeans(X, 0)
    with pytest.raises(ValueError):
        pr.kmeans(X, 201)
    dup = np.ones((10, 2))
    assert pr.kmeans(dup, 3).inertia == 0.0  # punti coincidenti (tot=0 in k-means++)


def test_cluster_quality_metrics_separate_structure_from_noise():
    X, y = _blobs(k=3, n_per=60, sep=12.0, noise=0.5, seed=2)
    sil_true, db_true = pr.silhouette(X, y), pr.davies_bouldin(X, y)
    rng = np.random.default_rng(0)
    rand = rng.integers(0, 3, len(y))
    sil_rand, db_rand = pr.silhouette(X, rand), pr.davies_bouldin(X, rand)
    assert sil_true > 0.9 and db_true < 0.2
    assert abs(sil_rand) < 0.1 and db_rand > 5 * db_true
    # struttura assente: gaussiana isotropa, silhouette di k-means bassa
    G = rng.standard_normal((300, 8))
    assert pr.silhouette(G, pr.kmeans(G, 3, seed=0).labels) < 0.2


def test_choose_k_finds_true_number_of_clusters():
    X, y = _blobs(k=4, n_per=40, dim=6, sep=10.0, noise=0.5, seed=4)
    out = pr.choose_k(X, ks=range(2, 9), n_init=4, seed=0)
    assert out["best_k"] == 4
    assert set(out["scores"]) == set(range(2, 9))
    sil, db = out["scores"][4]
    assert sil > 0.8 and db < 0.3
    assert _purity(out["result"].labels, y) == 1.0
    assert db <= out["scores"][2][1]  # DB sta meglio a k=4 che a k=2


# ---------------------------------------------------------------------------
# informazione mutua
# ---------------------------------------------------------------------------
def test_entropy_known_values():
    a = np.array([0, 0, 1, 1])
    assert pr.entropy(a) == pytest.approx(math.log(2))
    assert pr.entropy(a, miller_madow=True) == pytest.approx(math.log(2) + 1 / 8)
    assert pr.entropy(np.zeros(5, dtype=int)) == 0.0
    rows = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    assert pr.entropy(rows) == pytest.approx(math.log(4))  # tuple


@pytest.mark.parametrize("K", [2, 6, 12])
def test_mi_miller_madow_perfect_clusters_equals_log_K(K):
    n = 6000
    content = np.random.default_rng(K).integers(0, K, n)
    labels = 100 + np.random.default_rng(99).permutation(K)[content]  # codifica perfetta (biiezione con etichette arbitrarie)
    mi_mm = pr.mutual_information(content, labels)
    mi_plug = pr.mutual_information(content, labels, miller_madow=False)
    h = pr.entropy(content)
    assert mi_plug == pytest.approx(h, abs=1e-12)  # MI = H(contenuto)
    assert abs(mi_mm - math.log(K)) < 0.01
    assert mi_mm == pytest.approx(h + (K - 1) / (2 * n), abs=1e-12)  # correzione MM esatta per biiezione


def test_mi_miller_madow_is_unbiased_under_permutation():
    n, K = 600, 8
    rng = np.random.default_rng(0)
    content = rng.integers(0, K, n)
    clusters = rng.integers(0, 10, n)  # indipendenti
    plug, mm = [], []
    for i in range(80):
        p = rng.permutation(n)
        plug.append(pr.mutual_information(content, clusters[p], miller_madow=False))
        mm.append(pr.mutual_information(content, clusters[p], miller_madow=True))
    bias_expected = (K - 1) * (10 - 1) / (2 * n)  # ≈ 0.0525
    assert np.mean(plug) == pytest.approx(bias_expected, rel=0.15)  # il plug-in è distorto verso l'alto
    assert abs(np.mean(mm)) < 0.005  # Miller–Madow lo toglie: ≈ 0
    assert np.mean(mm) < np.mean(plug)


def test_mi_permutation_test():
    n, K = 800, 5
    rng = np.random.default_rng(1)
    content = rng.integers(0, K, n)
    perfect = pr.mi_permutation_test(content, content.copy(), n_perm=100, seed=0)
    assert perfect["mi"] == pytest.approx(math.log(K), abs=0.02)
    assert perfect["p_value"] == pytest.approx(1 / 101)
    assert abs(perfect["null_mean"]) < 0.01 and perfect["null"].shape == (100,)
    indep = pr.mi_permutation_test(content, rng.integers(0, K, n), n_perm=100, seed=0)
    assert abs(indep["mi"]) < 0.02 and indep["p_value"] > 0.05
    # cluster rumorosi (30% sbagliati): informazione parziale, significativa, tra 0 e log K
    noisy = np.where(rng.random(n) < 0.3, rng.integers(0, K, n), content)
    part = pr.mi_permutation_test(content, noisy, n_perm=100, seed=0)
    assert 0.3 * math.log(K) < part["mi"] < 0.95 * math.log(K) and part["p_value"] < 0.02
    # variabili multi-colonna (contenuto strutturato come tupla)
    tup = np.stack([content % 2, content // 2], axis=1)
    assert pr.mutual_information(tup, content) == pytest.approx(math.log(K), abs=0.02)


# ---------------------------------------------------------------------------
# somiglianza topografica
# ---------------------------------------------------------------------------
def test_spearman_known_values():
    assert pr.spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    assert pr.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert pr.spearman([1, 1, 1], [1, 2, 3]) == 0.0  # varianza nulla
    assert pr.spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)  # pari merito con rank medi
    try:
        from scipy.stats import spearmanr
    except Exception:  # pragma: no cover
        return
    r = np.random.default_rng(0)
    x, y = r.integers(0, 5, 50), r.standard_normal(50)
    assert pr.spearman(x, y) == pytest.approx(float(spearmanr(x, y)[0]), abs=1e-10)


def _meanings(n=120, F=3, card=4, seed=0):
    return np.random.default_rng(seed).integers(0, card, (n, F))


def test_topographic_similarity_compositional_map_is_one():
    m = _meanings()
    # segnale compositivo: concatenazione di un codice per attributo (one-hot x frame di 8x4) -> d² ∝ Hamming
    onehot = np.concatenate([np.eye(4)[m[:, f]] for f in range(3)], axis=1)  # [N,12]
    sig = np.zeros((len(m), 8, 4))
    sig.reshape(len(m), -1)[:, :12] = onehot
    r = pr.topographic_similarity(m, sig, n_perm=100, seed=0)
    assert r["rho"] > 0.99  # distanza euclidea = sqrt(2·Hamming): monotona nell'Hamming
    assert r["p_value"] == pytest.approx(1 / 101)
    assert abs(r["null_mean"]) < 0.02


def test_topographic_similarity_random_map_is_zero():
    m = _meanings()
    rng = np.random.default_rng(5)
    # mappa olistica: un segnale casuale per ogni significato distinto (nessuna struttura condivisa)
    # (tutti i significati distinti: se due episodi con lo stesso significato hanno lo stesso segnale la correlazione
    # è legittimamente > 0, perché Hamming=0 ↔ distanza=0)
    m = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    codes = rng.standard_normal((len(m), 32))
    r = pr.topographic_similarity(m, codes.reshape(-1, 8, 4), n_perm=100, seed=0)
    assert abs(r["rho"]) < 0.1
    assert r["p_value"] > 0.05
    # segnali del tutto indipendenti dai significati: idem
    r2 = pr.topographic_similarity(m, rng.standard_normal((len(m), 8, 4)), n_perm=100, seed=1)
    assert abs(r2["rho"]) < 0.1 and r2["p_value"] > 0.05
    # la correlazione cresce monotona con quanto è compositiva la mappa
    onehot = np.concatenate([np.eye(4)[m[:, f]] for f in range(3)], axis=1)
    rhos = [pr.topographic_similarity(m, onehot + s * rng.standard_normal(onehot.shape), n_perm=10, seed=0)["rho"] for s in (0.0, 0.5, 1.5)]
    assert rhos[0] > rhos[1] > rhos[2] > 0


# ---------------------------------------------------------------------------
# sonda lineare
# ---------------------------------------------------------------------------
def test_linear_probe_ridge_regression_split_and_r2():
    rng = np.random.default_rng(0)
    n, d = 400, 20
    X = rng.standard_normal((n, d)) * rng.uniform(0.5, 5, d) + rng.uniform(-3, 3, d)
    w = rng.standard_normal(d)
    y = X @ w + 0.5 * rng.standard_normal(n)
    r = pr.linear_probe(X, y, task="regression", test_frac=0.3, l2=1e-3, seed=0)
    assert r["n_test"] == 120 and r["n_train"] == 280 and r["n_test"] + r["n_train"] == n
    assert r["r2"] > 0.95
    # y senza relazione con X: R² di test ≤ ~0 (nessuna perdita di dati dal train al test)
    r0 = pr.linear_probe(X, rng.standard_normal(n), task="regression", seed=0)
    assert r0["r2"] < 0.05
    # più feature che campioni di train, y puro rumore: il ridge interpola il train ma il test resta ≤ 0
    Xw = rng.standard_normal((100, 150))
    rw = pr.linear_probe(Xw, rng.standard_normal(100), task="regression", seed=1)
    assert rw["r2"] < 0.05
    assert pr.linear_probe(X, y, task="regression", seed=0) == pr.linear_probe(X, y, task="regression", seed=0)
    # frame [N,8,4] vengono appiattiti
    F = rng.standard_normal((200, 8, 4))
    yf = F[:, 2, 1] * 2.0 - F[:, 5, 3]
    assert pr.linear_probe(F, yf, task="regression", seed=0)["r2"] > 0.95


def test_linear_probe_classification_accuracy_vs_baseline():
    rng = np.random.default_rng(1)
    n, C = 600, 4
    y = rng.integers(0, C, n)
    mu = rng.standard_normal((C, 12)) * 3
    X = mu[y] + rng.standard_normal((n, 12))
    r = pr.linear_probe(X, y, task="classification", seed=0)
    assert r["accuracy"] > 0.95 and r["baseline"] < 0.4
    # etichette casuali: accuratezza ≈ caso, non oltre
    rr = pr.linear_probe(X, rng.integers(0, C, n), task="classification", seed=0)
    assert rr["accuracy"] < 0.4
    with pytest.raises(ValueError):
        pr.linear_probe(X, y, task="boh")
