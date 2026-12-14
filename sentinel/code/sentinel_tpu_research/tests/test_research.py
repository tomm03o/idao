"""Verifiche numeriche delle proprietà matematiche usate in research/detect.py."""
import numpy as np
from scipy import integrate

from research.detect import MondrianRef, conformal_p, conformal_threshold, cusum, log_e_mix


def test_mixture_calibrator_is_e_value():
    # E_U[e(p)] = int_0^1 e(p) dp = 1 (calibratore p->e di Vovk-Wang). La massa vicino a p=0 decade
    # come 1/|ln p|: si integra in u = -ln p fino a p = 1e-12 e si aggiunge la coda analitica 1/u_max.
    umax = -np.log(1e-12)
    f = lambda u: np.exp(log_e_mix(np.array([np.exp(-u)]))[0] - u)
    val, _ = integrate.quad(f, 0, umax, limit=500)
    assert abs(val + 1.0 / umax - 1.0) < 2e-3


def test_conformal_p_is_superuniform():
    # validità marginale: media su molti insiemi di calibrazione (condizionata a uno solo oscilla)
    rng = np.random.default_rng(0)
    rates = {a: [] for a in (0.01, 0.05, 0.2)}
    for _ in range(400):
        cal, te = rng.normal(size=199), rng.normal(size=2000)
        p = conformal_p(te, cal)
        for a in rates:
            rates[a].append((p <= a).mean())
    for a, r in rates.items():
        assert np.mean(r) <= a + 0.003


def test_conformal_threshold_controls_fpr():
    rng = np.random.default_rng(1)
    fprs = []
    for _ in range(300):
        cal, te = rng.exponential(size=500), rng.exponential(size=2000)
        fprs.append((te > conformal_threshold(cal, 0.01)).mean())
    assert np.mean(fprs) <= 0.0105


def test_mondrian_pvalues_by_type():
    x = np.r_[np.zeros(100), np.ones(100) * 10]
    t = np.r_[np.zeros(100, int), np.ones(100, int)]
    ref = MondrianRef(x, t)
    # 10 è normale per il tipo 1 ma estremo per il tipo 0
    p = ref.pvalues(np.array([10.0, 10.0]), np.array([0, 1]))
    assert p[0] < 0.02 and p[1] > 0.9


def test_cusum_finds_burst():
    le = np.r_[-np.ones(50), np.ones(5) * 3, -np.ones(50)]
    seq = np.zeros(len(le), int)
    assert abs(cusum(le, seq)[0] - 15.0) < 1e-9
