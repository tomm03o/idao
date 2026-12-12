"""Test delle metriche del linguaggio emergente (lang.*) con log sintetici PIANTATI e NULL.

Ogni test costruisce con RunWriter un log in cui il fenomeno c'e' (struttura a cluster legata al
referent, ascoltatore che dipende dal messaggio, collasso della diversita', ...) e un log null con
le stesse marginali ma senza il fenomeno, e verifica che la metrica li distingua e che il tasso di
falsi positivi sul null sia basso (>= 20 seed). I parametri dei null (n_boot, n_perm, ...) sono
ridotti per stare sotto i 90 s per file; le soglie sono scelte con seed fissi (nessun flakiness).
"""
from __future__ import annotations

import numpy as np
import pytest

from emergence.metrics import METRICS, run_family, run_metrics
from emergence.metrics import language as L
from emergence.runlog import RunReader, RunWriter

D = 32
N_ACT = 4


# ----------------------------------------------------------------------------------------
# costruzione di log sintetici
# ----------------------------------------------------------------------------------------
def write_run(path, utts=(), trials=(), births=(), manifest=None):
    """utts: dict(gen, speaker, frames (T,32), referent|None, mode|None);
    trials: dict dei campi di listen_trial (+ gen); births: dict(agent, parents, lineage, group, gen)."""
    with RunWriter(path, {"seed": 0, "action_vocab": [f"a{i}" for i in range(N_ACT)], **(manifest or {})}) as w:
        t = 0
        for b in births:
            kw = {k: b[k] for k in ("lineage", "group") if k in b}
            w.emit("birth", t=0, gen=b.get("gen", 0), agent=b["agent"], parents=b.get("parents", []), **kw)
        for i, u in enumerate(utts):
            ref = w.add_array("frames", np.asarray(u["frames"], float))
            kw = dict(id=i, speaker=u["speaker"], listeners=[0], frames=ref, cost=0.1)
            if u.get("referent") is not None:
                kw["referent"] = u["referent"]
            if u.get("mode"):
                kw["mode"] = u["mode"]
            w.emit("utterance", t=t, gen=u["gen"], **kw)
            t += 1
        for tr in trials:
            tr = dict(tr)
            w.emit("listen_trial", t=t, gen=tr.pop("gen", 0), **tr)
            t += 1
    return RunReader(path)


def get(res, name):
    for m in res:
        if m.name == name:
            return m
    raise AssertionError(f"{name} assente in {[m.name for m in res]}")


# ---- utterance: struttura piantata (4 cluster x 2 posizioni) e null gaussiano -------------
def planted_utts(rng, n=400, sigma=0.25, permute=False, gen=0, n_spk=10):
    """Frame 0 codifica l'attributo `a`, frame 1 l'attributo `b` (4 cluster gaussiani separati
    ciascuno). permute=True: referent permutati tra utterance (stesse marginali, nessun legame)."""
    cent = rng.normal(0, 3, size=(2, 4, D))
    a = rng.integers(0, 4, n)
    b = rng.integers(0, 4, n)
    fr = np.stack([cent[0, a], cent[1, b]], axis=1) + sigma * rng.normal(size=(n, 2, D))
    ra, rb = (rng.permutation(a), rng.permutation(b)) if permute else (a, b)
    return [dict(gen=gen, speaker=int(rng.integers(0, n_spk)), frames=fr[i],
                 referent={"a": int(ra[i]), "b": int(rb[i])}) for i in range(n)]


def gaussian_utts(rng, n=400, anisotropy=0.6, T=2):
    """Una sola gaussiana anisotropa e obliqua (matrice di mescolamento casuale con spettro
    decrescente) in 32 dimensioni; referent casuali indipendenti dai frame."""
    mix = rng.normal(size=(D, D)) * (anisotropy ** np.arange(D))[None, :]
    mu = rng.normal(0, 1, D)
    fr = rng.normal(size=(n, T, D)) @ mix.T + mu
    return [dict(gen=0, speaker=int(rng.integers(0, 10)), frames=fr[i],
                 referent={"a": int(rng.integers(0, 4)), "b": int(rng.integers(0, 4))}) for i in range(n)]


# ---- listen_trial: ascoltatore dipendente / indipendente dal messaggio ---------------------
def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def listen_trials(rng, dependent, n_ctx=30, n_listeners=3, n_msg=3, reward=True, row_noise=1e-3):
    """Per ogni contesto: riga fattuale, `n_msg` righe mescolate, una azzerata, con reward.
    Dipendente: logits = contesto + effetto del messaggio (e reward alto solo col messaggio vero).
    Indipendente: logits = contesto (+ rumore numerico `row_noise`), reward indipendente dalla condizione.
    Il contesto domina in entrambi i casi (logits di contesto con sd 2)."""
    out = []
    for c in range(n_ctx):
        lis = c % n_listeners
        ctx_logit = rng.normal(0, 2.0, N_ACT)
        emb = rng.normal(0, 2.0, size=(n_msg + 1, N_ACT))
        base = dict(context=c, listener=lis)

        def row(msg):
            lg = ctx_logit + (emb[msg] if dependent else 0.0) + row_noise * rng.normal(size=N_ACT)
            return [float(x) for x in _softmax(lg)]

        def rw(good):
            if not reward:
                return {}
            return {"reward": float(1.0 + 0.1 * rng.normal() - (0.0 if good or not dependent else 0.7))}

        out.append(dict(**base, utterance=1000 + c, condition="factual", p_action=row(0), **rw(True)))
        for m in range(1, n_msg + 1):
            out.append(dict(**base, utterance=1000 + c, condition="shuffled", p_action=row(m),
                            substitute=2000 + m, **rw(False)))
        zl = ctx_logit + row_noise * rng.normal(size=N_ACT)
        out.append(dict(**base, utterance=1000 + c, condition="zeroed", p_action=[float(x) for x in _softmax(zl)], **rw(False)))
    return out


# ---- dinamiche: generazioni, parlanti, parentela -------------------------------------------
def gen_utts(rng, n_gens=4, per_gen=400, n_cl_per_gen=None, shift=None, n_spk=20, sigma=0.4,
             new_cluster_from=None, new_cluster_speakers=None):
    """Campo a cluster per generazione. n_cl_per_gen[g] = n. di cluster usati (collasso se cala);
    shift[lineage] = offset di dialetto (parlanti 0-9 lineage 0, 10-19 lineage 1);
    new_cluster_from = prima generazione in cui compare un 6o cluster nuovo (usato da
    new_cluster_speakers, default tutti)."""
    base = rng.normal(0, 2, size=(6, D))
    n_cl_per_gen = n_cl_per_gen or [5] * n_gens
    out = []
    for g in range(n_gens):
        for _ in range(per_gen):
            sp = int(rng.integers(0, n_spk))
            c = int(rng.integers(0, n_cl_per_gen[g]))
            if new_cluster_from is not None and g >= new_cluster_from and rng.random() < 1 / 6:
                c = 5
                if new_cluster_speakers is not None:
                    sp = int(rng.choice(new_cluster_speakers))
            off = 0.0 if shift is None else shift[sp // (n_spk // 2)]
            fr = np.stack([base[c] + off + sigma * rng.normal(size=D) for _ in range(2)])
            out.append(dict(gen=g, speaker=sp, frames=fr, referent={"a": c}))
    return out


def lineage_births(n_spk=20):
    return [dict(agent=s, parents=[], lineage=0 if s < n_spk // 2 else 1, group=0 if s < n_spk // 2 else 1)
            for s in range(n_spk)]


# ----------------------------------------------------------------------------------------
# registro
# ----------------------------------------------------------------------------------------
def test_families_registered():
    for fam in ("lang.channel", "lang.structure", "lang.info", "lang.dynamics"):
        assert fam in METRICS
    assert METRICS["lang.channel"].requires == ("listen_trial",)
    assert METRICS["lang.structure"].requires == ("utterance",)


def test_skipped_without_events(tmp_path):
    r = write_run(tmp_path / "r", utts=planted_utts(np.random.default_rng(0), n=40))
    res = run_family(r, "lang.channel", {}, seed=1)
    assert res[0].status == "skipped" and "listen_trial" in res[0].note


# ----------------------------------------------------------------------------------------
# lang.channel
# ----------------------------------------------------------------------------------------
def test_channel_dependent_listener_detected(tmp_path):
    rng = np.random.default_rng(1)
    r = write_run(tmp_path / "r", trials=listen_trials(rng, dependent=True))
    res = run_family(r, "lang.channel", {"n_perm": 300}, seed=3, fail_fast=True)
    cic = get(res, "lang.cic")
    assert cic.status == "ok" and cic.value > 0.2 and cic.p < 0.01 and cic.z > 3
    assert cic.null_mean == pytest.approx(0.01, abs=0.01)
    assert get(res, "lang.msg_shift_kl").p < 0.01
    assert get(res, "lang.msg_shift_zeroed").p < 0.01
    rd = get(res, "lang.reward_drop")
    assert rd.value == pytest.approx(0.7, abs=0.15) and rd.p < 0.01
    used = get(res, "lang.channel_used")
    assert used.value == 1.0 and used.meta["cic_ok"] and used.meta["reward_drop_ok"]


def test_channel_independent_listener_not_detected(tmp_path):
    rng = np.random.default_rng(2)
    r = write_run(tmp_path / "r", trials=listen_trials(rng, dependent=False))
    res = run_family(r, "lang.channel", {"n_perm": 300}, seed=3, fail_fast=True)
    cic = get(res, "lang.cic")
    assert cic.value < 0.01 and cic.p > 0.5
    # il contesto domina: scambiare le righe tra contesti dello stesso ascoltatore darebbe un CIC
    # grande anche senza uso del messaggio -> e' per questo che non e' usato come null
    assert cic.meta["cic_cross_context"] > 0.2
    assert get(res, "lang.reward_drop").p > 0.05
    used = get(res, "lang.channel_used")
    assert used.value == 0.0


def test_channel_false_positive_rate(tmp_path):
    fp = 0
    seeds = range(20)
    for s in seeds:
        rng = np.random.default_rng(100 + s)
        r = write_run(tmp_path / f"r{s}", trials=listen_trials(rng, dependent=False, n_ctx=20))
        res = run_family(r, "lang.channel", {"n_perm": 200}, seed=s, fail_fast=True)
        fp += int(get(res, "lang.channel_used").value == 1.0)
    assert fp <= 3, f"falsi positivi: {fp}/20"


def test_channel_power_over_seeds(tmp_path):
    hit = 0
    for s in range(20):
        rng = np.random.default_rng(200 + s)
        r = write_run(tmp_path / f"r{s}", trials=listen_trials(rng, dependent=True, n_ctx=20))
        res = run_family(r, "lang.channel", {"n_perm": 200}, seed=s, fail_fast=True)
        hit += int(get(res, "lang.channel_used").value == 1.0)
    assert hit >= 18, f"potenza: {hit}/20"


def test_channel_cic_matches_manual_value(tmp_path):
    # un solo ascoltatore, due azioni, messaggio fattuale -> a0, mescolato -> a1: I(M;A) = 1 bit
    trials = []
    for c in range(10):
        b = dict(context=c, listener=0, utterance=1)
        trials.append(dict(**b, condition="factual", p_action=[1.0, 0.0, 0.0, 0.0]))
        trials.append(dict(**b, condition="shuffled", p_action=[0.0, 1.0, 0.0, 0.0]))
    r = write_run(tmp_path / "r", trials=trials)
    cic = get(run_family(r, "lang.channel", {"n_perm": 100}, seed=0, fail_fast=True), "lang.cic")
    assert cic.value == pytest.approx(1.0, abs=1e-9)
    assert cic.p < 0.05


def test_channel_without_reward_is_degenerate_but_reports_cic(tmp_path):
    rng = np.random.default_rng(5)
    r = write_run(tmp_path / "r", trials=listen_trials(rng, dependent=True, reward=False))
    res = run_family(r, "lang.channel", {"n_perm": 100}, seed=0, fail_fast=True)
    assert get(res, "lang.cic").status == "ok" and get(res, "lang.cic").value > 0.2
    assert get(res, "lang.reward_drop").status == "degenerate"
    used = get(res, "lang.channel_used")
    assert used.status == "degenerate" and used.value is None and used.meta["cic_ok"] is True


def test_channel_too_few_contexts_degenerate(tmp_path):
    rng = np.random.default_rng(6)
    r = write_run(tmp_path / "r", trials=listen_trials(rng, dependent=True, n_ctx=3))
    res = run_family(r, "lang.channel", {}, seed=0, fail_fast=True)
    assert all(m.status == "degenerate" and m.value is None for m in res)


def test_channel_contexts_without_replacement_rows_skipped(tmp_path):
    trials = [dict(context=c, listener=0, utterance=1, condition="factual", p_action=[0.5, 0.5, 0.0, 0.0])
              for c in range(20)]
    r = write_run(tmp_path / "r", trials=trials)
    res = run_family(r, "lang.channel", {}, seed=0, fail_fast=True)
    assert all(m.status == "degenerate" for m in res)


def test_channel_substituted_condition_used_when_no_shuffled(tmp_path):
    trials = []
    for c in range(12):
        b = dict(context=c, listener=0, utterance=1)
        trials.append(dict(**b, condition="factual", p_action=[0.7, 0.1, 0.1, 0.1]))
        trials.append(dict(**b, condition="substituted", substitute=9, p_action=[0.1, 0.7, 0.1, 0.1]))
    r = write_run(tmp_path / "r", trials=trials)
    res = run_family(r, "lang.channel", {"n_perm": 100}, seed=0, fail_fast=True)
    assert get(res, "lang.cic").value > 0.1
    assert get(res, "lang.msg_shift_kl").value > 0.5


# ----------------------------------------------------------------------------------------
# lang.structure
# ----------------------------------------------------------------------------------------
STRUCT_KW = dict(n_boot=30, n_perm=100, n_splits=2, max_points=1000)


def test_structure_planted_detected(tmp_path):
    r = write_run(tmp_path / "r", utts=planted_utts(np.random.default_rng(0), n=300))
    res = run_family(r, "lang.structure", STRUCT_KW, seed=1, fail_fast=True)
    gain = get(res, "lang.cluster.bic_gain")
    assert gain.status == "ok" and gain.value > 1000 and gain.p < 0.05 and gain.z > 3
    ari = get(res, "lang.cluster.split_half_ari")
    assert ari.value > 0.8 and ari.p < 0.05
    assert get(res, "lang.cluster.k_hat").value >= 4
    for a in ("a", "b"):
        f = get(res, f"lang.cluster.semantic_F.{a}")
        assert f.value > 20 and f.p < 0.02 and f.meta["p_holm"] < 0.05
    assert get(res, "lang.cluster.structure_declared").value == 1.0


def test_structure_clusters_unrelated_to_referent_not_declared(tmp_path):
    # i cluster ci sono (multimodale) ma il referent e' permutato: struttura non semantica
    r = write_run(tmp_path / "r", utts=planted_utts(np.random.default_rng(1), n=300, permute=True))
    res = run_family(r, "lang.structure", STRUCT_KW, seed=1, fail_fast=True)
    assert get(res, "lang.cluster.bic_gain").p < 0.05          # multimodalita' riconosciuta
    for a in ("a", "b"):
        assert get(res, f"lang.cluster.semantic_F.{a}").p > 0.05
    decl = get(res, "lang.cluster.structure_declared")
    assert decl.value == 0.0 and "semantica" in decl.note


def test_structure_single_anisotropic_gaussian_false_positive_rate(tmp_path):
    n_seed, decl, bic_hit, ari_hit = 20, 0, 0, 0
    for s in range(n_seed):
        r = write_run(tmp_path / f"r{s}", utts=gaussian_utts(np.random.default_rng(1000 + s), n=200))
        res = run_family(r, "lang.structure", STRUCT_KW, seed=s, fail_fast=True)
        decl += int(get(res, "lang.cluster.structure_declared").value == 1.0)
        bic_hit += int(get(res, "lang.cluster.bic_gain").p < 0.05)
        ari_hit += int(get(res, "lang.cluster.split_half_ari").p < 0.05)
    assert decl / n_seed <= 0.15, f"dichiarata struttura in {decl}/{n_seed} gaussiane singole"
    assert bic_hit / n_seed <= 0.2 and ari_hit / n_seed <= 0.2, (bic_hit, ari_hit)


def test_structure_degenerate_cases(tmp_path):
    rng = np.random.default_rng(0)
    # pochi frame
    r = write_run(tmp_path / "a", utts=planted_utts(rng, n=10))
    res = run_family(r, "lang.structure", STRUCT_KW, seed=0, fail_fast=True)
    assert all(m.status == "degenerate" and m.value is None for m in res)
    # frame tutti silenziosi
    sil = [dict(gen=0, speaker=0, frames=np.zeros((2, D)), referent={"a": 1}) for _ in range(200)]
    res = run_family(write_run(tmp_path / "b", utts=sil), "lang.structure", STRUCT_KW, seed=0, fail_fast=True)
    assert all(m.status == "degenerate" for m in res)
    # frame costanti non nulli (varianza nulla)
    const = [dict(gen=0, speaker=0, frames=np.ones((2, D)), referent={"a": i % 3}) for i in range(200)]
    res = run_family(write_run(tmp_path / "c", utts=const), "lang.structure", STRUCT_KW, seed=0, fail_fast=True)
    assert all(m.status == "degenerate" and m.value is None for m in res)


def test_structure_without_referent_cannot_declare(tmp_path):
    utts = planted_utts(np.random.default_rng(2), n=300)
    for u in utts:
        u["referent"] = None
    res = run_family(write_run(tmp_path / "r", utts=utts), "lang.structure", STRUCT_KW, seed=0, fail_fast=True)
    assert get(res, "lang.cluster.bic_gain").status == "ok"
    decl = get(res, "lang.cluster.structure_declared")
    assert decl.status == "degenerate" and decl.value is None


def test_structure_trace_mode_excluded_by_default(tmp_path):
    utts = planted_utts(np.random.default_rng(3), n=300)
    for u in utts:
        u["mode"] = "trace"
    r = write_run(tmp_path / "r", utts=utts)
    assert get(run_family(r, "lang.structure", STRUCT_KW, seed=0), "lang.cluster.bic_gain").status == "degenerate"
    res = run_family(r, "lang.structure", {**STRUCT_KW, "mode": "any"}, seed=0)
    assert get(res, "lang.cluster.bic_gain").status == "ok"


def test_structure_deterministic(tmp_path):
    r = write_run(tmp_path / "r", utts=planted_utts(np.random.default_rng(4), n=250))
    kw = dict(n_boot=30, n_perm=50, n_splits=2, max_points=400)
    a = [m.to_dict() for m in run_family(r, "lang.structure", kw, seed=7, fail_fast=True)]
    b = [m.to_dict() for m in run_family(r, "lang.structure", kw, seed=7, fail_fast=True)]
    assert a == b


# ----------------------------------------------------------------------------------------
# lang.info
# ----------------------------------------------------------------------------------------
INFO_KW = dict(n_perm=80, n_perm_topsim=80, max_utterances_topsim=150, k=8)


def test_info_planted_compositional_language(tmp_path):
    r = write_run(tmp_path / "r", utts=planted_utts(np.random.default_rng(0), n=400))
    res = run_family(r, "lang.info", INFO_KW, seed=1, fail_fast=True)
    for a in ("a", "b"):
        mi = get(res, f"lang.mi.{a}")
        assert mi.value > 0.4 and mi.p < 0.02 and mi.null_mean == 0.0
    assert get(res, "lang.mi.joint").value > 0.6
    pos = get(res, "lang.posdis")
    assert pos.value > 0.8 and pos.p < 0.02 and pos.null_mean < 0.3
    assert get(res, "lang.bosdis").value > 0.8
    top = get(res, "lang.topsim")
    assert top.value > 0.5 and top.p < 0.02 and top.z > 3
    # 16 messaggi possibili su 400 utterance, distribuzione piatta
    ur = get(res, "lang.unique_ratio")
    assert ur.value < 0.1
    assert get(res, "lang.message_entropy").value == pytest.approx(4.0, abs=0.3)


def test_info_permuted_referent_null_false_positive_rate(tmp_path):
    n_seed = 20
    hits = {k: 0 for k in ("lang.mi.joint", "lang.mi.a", "lang.posdis", "lang.bosdis", "lang.topsim")}
    for s in range(n_seed):
        utts = planted_utts(np.random.default_rng(300 + s), n=250, permute=True)
        r = write_run(tmp_path / f"r{s}", utts=utts)
        res = run_family(r, "lang.info", {**INFO_KW, "n_perm": 60, "n_perm_topsim": 60,
                                          "max_utterances_topsim": 100}, seed=s, fail_fast=True)
        for k in hits:
            m = get(res, k)
            hits[k] += int(m.status == "ok" and m.p < 0.05)
    for k, v in hits.items():
        assert v / n_seed <= 0.15, f"{k}: {v}/{n_seed} falsi positivi"


def test_info_holistic_language_has_mi_but_zero_posdis_edge(tmp_path):
    # linguaggio olistico: ogni referente (a,b) ha UN messaggio di 2 frame in cui ciascun frame
    # dipende da entrambi gli attributi -> MI congiunta alta, posdis basso
    rng = np.random.default_rng(8)
    cent = rng.normal(0, 3, size=(4, 4, 2, D))
    utts = []
    for _ in range(400):
        a, b = int(rng.integers(0, 4)), int(rng.integers(0, 4))
        fr = cent[a, b] + 0.25 * rng.normal(size=(2, D))
        utts.append(dict(gen=0, speaker=0, frames=fr, referent={"a": a, "b": b}))
    res = run_family(write_run(tmp_path / "r", utts=utts), "lang.info", {**INFO_KW, "k": 16}, seed=0, fail_fast=True)
    assert get(res, "lang.mi.joint").value > 0.5
    assert get(res, "lang.posdis").value < 0.5


def test_info_zipf_abbreviation_detected_and_saturation_guard(tmp_path):
    rng = np.random.default_rng(9)
    cent = rng.normal(0, 3, size=(6, 8, D))        # 6 referenti, fino a 8 frame
    freq = np.array([200, 120, 60, 30, 15, 8])
    lens = np.array([1, 2, 3, 4, 6, 8])             # frequenti = brevi
    utts = []
    for r_i, (f, l) in enumerate(zip(freq, lens)):
        for _ in range(f):
            utts.append(dict(gen=0, speaker=0, frames=cent[r_i, :l] + 0.2 * rng.normal(size=(l, D)),
                             referent={"r": r_i}))
    res = run_family(write_run(tmp_path / "z", utts=utts), "lang.info", INFO_KW, seed=0, fail_fast=True)
    z = get(res, "lang.zipf")
    assert z.status == "ok" and z.value < -0.5 and z.p < 0.02
    # stessi referenti e frequenze ma lunghezze tutte massime: Zipf non valutabile (saturazione)
    utts2 = [dict(gen=0, speaker=0, frames=cent[u["referent"]["r"]] + 0.2 * rng.normal(size=(8, D)),
                  referent=u["referent"]) for u in utts]
    z2 = get(run_family(write_run(tmp_path / "z2", utts=utts2), "lang.info", INFO_KW, seed=0, fail_fast=True), "lang.zipf")
    assert z2.status == "degenerate" and "saturat" in z2.note
    # anti-efficienza (frequenti = lunghi): tau > 0, la legge di abbreviazione non e' dichiarata
    utts3 = []
    for r_i, (f, l) in enumerate(zip(freq, lens[::-1])):
        for _ in range(f):
            utts3.append(dict(gen=0, speaker=0, frames=cent[r_i, :l] + 0.2 * rng.normal(size=(l, D)),
                              referent={"r": r_i}))
    z3 = get(run_family(write_run(tmp_path / "z3", utts=utts3), "lang.info", INFO_KW, seed=0, fail_fast=True), "lang.zipf")
    assert z3.value > 0.3 and z3.p > 0.5


def test_info_degenerate_cases(tmp_path):
    rng = np.random.default_rng(0)
    # troppe poche utterance
    r = write_run(tmp_path / "a", utts=planted_utts(rng, n=8))
    assert all(m.status == "degenerate" for m in run_family(r, "lang.info", INFO_KW, seed=0, fail_fast=True))
    # senza referent: restano unique_ratio/message_entropy, le altre degenerate
    utts = planted_utts(rng, n=100)
    for u in utts:
        u["referent"] = None
    res = run_family(write_run(tmp_path / "b", utts=utts), "lang.info", INFO_KW, seed=0, fail_fast=True)
    assert get(res, "lang.unique_ratio").status == "ok"
    for k in ("lang.mi.joint", "lang.posdis", "lang.bosdis", "lang.topsim", "lang.zipf"):
        assert get(res, k).status == "degenerate" and get(res, k).value is None
    # referent costante: nessuna MI/posdis, nessun valore non finito
    utts = planted_utts(rng, n=100)
    for u in utts:
        u["referent"] = {"a": 1}
    res = run_family(write_run(tmp_path / "c", utts=utts), "lang.info", INFO_KW, seed=0, fail_fast=True)
    for k in ("lang.mi.a", "lang.mi.joint", "lang.posdis", "lang.bosdis"):
        assert get(res, k).status == "degenerate"
    # messaggi tutti identici -> topsim non definita
    same = [dict(gen=0, speaker=0, frames=np.ones((2, D)), referent={"a": i % 3}) for i in range(60)]
    res = run_family(write_run(tmp_path / "d", utts=same), "lang.info", INFO_KW, seed=0, fail_fast=True)
    assert get(res, "lang.topsim").status == "degenerate"
    for m in res:
        assert m.value is None or np.isfinite(m.value)


def test_info_deterministic(tmp_path):
    r = write_run(tmp_path / "r", utts=planted_utts(np.random.default_rng(5), n=200))
    kw = {**INFO_KW, "n_perm": 40, "n_perm_topsim": 40}
    a = [m.to_dict() for m in run_family(r, "lang.info", kw, seed=11, fail_fast=True)]
    b = [m.to_dict() for m in run_family(r, "lang.info", kw, seed=11, fail_fast=True)]
    assert a == b


def test_info_bic_discretization_when_k_not_given(tmp_path):
    r = write_run(tmp_path / "r", utts=planted_utts(np.random.default_rng(6), n=300))
    res = run_family(r, "lang.info", {"n_perm": 40, "n_perm_topsim": 40, "max_utterances_topsim": 80}, seed=0,
                     fail_fast=True)
    mi = get(res, "lang.mi.a")
    assert mi.meta["k_source"] == "bic" and mi.meta["k_clusters"] >= 2 and mi.value > 0.3


# ----------------------------------------------------------------------------------------
# lang.dynamics
# ----------------------------------------------------------------------------------------
DYN_KW = dict(n_perm=40, n_perm_novel=20, n_perm_decod=60, n_perm_dialect=200, n_boot_div=20)


def test_dynamics_diversity_collapse_detected(tmp_path):
    rng = np.random.default_rng(0)
    r = write_run(tmp_path / "r", utts=gen_utts(rng, n_cl_per_gen=[5, 5, 1, 1]))
    res = run_family(r, "lang.dynamics", DYN_KW, seed=1, fail_fast=True)
    vd = get(res, "lang.field_diversity.vendi")
    assert vd.meta["collapse_alarm"] is True and 2 in vd.meta["collapse_gens"]
    assert vd.series[0] > 2.0 * vd.series[2] and vd.series[1] > 2.0 * vd.series[3]
    assert set(vd.series) == {0, 1, 2, 3}
    ds = get(res, "lang.field_diversity.dispersion")
    assert ds.meta["collapse_alarm"] is True and ds.series[2] < 0.3 * ds.series[0]
    # il PR e' invariante di scala: un campo che collassa su un punto con rumore isotropo NON lo fa calare
    pr = get(res, "lang.field_diversity.pr")
    assert pr.series[2] > pr.series[0]


def test_dynamics_stable_diversity_no_collapse_alarm_rate(tmp_path):
    alarms = 0
    n_seed = 20
    for s in range(n_seed):
        r = write_run(tmp_path / f"r{s}", utts=gen_utts(np.random.default_rng(50 + s), per_gen=150))
        res = run_family(r, "lang.dynamics", {**DYN_KW, "n_perm": 2, "n_perm_novel": 2, "n_perm_decod": 5,
                                              "n_perm_dialect": 20, "n_boot_div": 12}, seed=s, fail_fast=True)
        alarms += int(any(get(res, nm).meta["collapse_alarm"] for nm in L.DIV_NAMES))
    assert alarms / n_seed <= 0.15, f"falsi allarmi di collasso: {alarms}/{n_seed}"


def test_dynamics_diversity_null_not_significant_when_stable(tmp_path):
    r = write_run(tmp_path / "r", utts=gen_utts(np.random.default_rng(1)))
    res = run_family(r, "lang.dynamics", DYN_KW, seed=1, fail_fast=True)
    for nm in L.DIV_NAMES:
        assert get(res, nm).p > 0.05, nm


def test_dynamics_novel_stable_cluster_detected_with_persistence_filter(tmp_path):
    rng = np.random.default_rng(0)
    # un 6o cluster compare alla gen 2 ed e' usato da tutti i parlanti
    r = write_run(tmp_path / "r", utts=gen_utts(rng, new_cluster_from=2, per_gen=400))
    res = run_family(r, "lang.dynamics", DYN_KW, seed=1, fail_fast=True)
    nv = get(res, "lang.novel_stable_clusters")
    assert nv.status == "ok" and nv.series[2] >= 1 and nv.series[1] == 0 and nv.p <= 0.05
    assert nv.meta["persist_next_frac"].get(2) == 1.0   # ancora presente alla generazione 3
    # stesso cluster ma emesso da UN solo parlante (noisy-TV / idiosincrasia): filtrato
    rng = np.random.default_rng(0)
    r1 = write_run(tmp_path / "r1", utts=gen_utts(rng, new_cluster_from=2, per_gen=400, new_cluster_speakers=[0]))
    nv1 = get(run_family(r1, "lang.dynamics", DYN_KW, seed=1, fail_fast=True), "lang.novel_stable_clusters")
    assert nv1.series[2] == 0 and nv1.value == 0.0


def test_dynamics_novel_clusters_null_world(tmp_path):
    hits = 0
    n_seed = 8
    for s in range(n_seed):
        r = write_run(tmp_path / f"r{s}", utts=gen_utts(np.random.default_rng(70 + s), per_gen=250))
        nv = get(run_family(r, "lang.dynamics", {**DYN_KW, "n_perm_novel": 2, "n_perm_decod": 5, "n_perm_dialect": 20},
                            seed=s, fail_fast=True), "lang.novel_stable_clusters")
        hits += int(nv.value is not None and nv.value > 0.5)
    assert hits <= 1, f"cluster 'nuovi' in un mondo senza novita': {hits}/{n_seed}"


def test_dynamics_decodability_transmission_vs_null(tmp_path):
    rng = np.random.default_rng(2)
    r = write_run(tmp_path / "r", utts=gen_utts(rng))
    dec = get(run_family(r, "lang.dynamics", DYN_KW, seed=1, fail_fast=True), "lang.decodability")
    assert dec.value > 0.5 and dec.p < 0.05 and set(dec.series) == {1, 2, 3}
    # referent permutato tra utterance della stessa generazione: nessuna trasmissione
    rng = np.random.default_rng(2)
    utts = gen_utts(rng)
    ref = [u["referent"] for u in utts]
    for g in range(4):
        ii = [i for i, u in enumerate(utts) if u["gen"] == g]
        pr = rng.permutation(len(ii))
        for k, j in zip(ii, pr):
            utts[k]["referent"] = ref[ii[j]]
    r2 = write_run(tmp_path / "r2", utts=utts)
    dec2 = get(run_family(r2, "lang.dynamics", DYN_KW, seed=1, fail_fast=True), "lang.decodability")
    assert abs(dec2.value) < 0.1 and dec2.p > 0.05


def test_dynamics_dialect_planted_vs_null(tmp_path):
    rng = np.random.default_rng(3)
    shift = [rng.normal(0, 1.0, D), rng.normal(0, 1.0, D)]
    r = write_run(tmp_path / "r", utts=gen_utts(rng, shift=shift), births=lineage_births())
    res = run_family(r, "lang.dynamics", DYN_KW, seed=1, fail_fast=True)
    dia = get(res, "lang.dialect")
    assert dia.status == "ok" and dia.value > 0.5 and dia.p < 0.02 and dia.meta["kin_source"] == "lineage"
    wb = get(res, "lang.dialect.within_between")
    assert wb.value > 2.0 and wb.p < 0.02
    # null: nessuno scostamento tra lignaggi
    hits = 0
    n_seed = 20
    for s in range(n_seed):
        r0 = write_run(tmp_path / f"n{s}", utts=gen_utts(np.random.default_rng(900 + s), n_gens=2, per_gen=100),
                       births=lineage_births())
        res0 = run_family(r0, "lang.dynamics", {**DYN_KW, "n_perm": 5, "n_perm_novel": 2, "n_perm_decod": 5,
                                                "n_perm_dialect": 100, "n_boot_div": 5, "min_frames_speaker": 20},
                          seed=s, fail_fast=True)
        for nm in ("lang.dialect", "lang.dialect.within_between"):
            m = get(res0, nm)
            hits += int(m.status == "ok" and m.p < 0.05)
    assert hits / (2 * n_seed) <= 0.15, f"dialetti falsi: {hits}/{2 * n_seed}"


def test_dynamics_dialect_pedigree_kinship(tmp_path):
    # parentela genitore-figlio: 20 parlanti = 4 famiglie di 5 fratelli (genitore comune non parlante)
    rng = np.random.default_rng(4)
    births = []
    for s in range(20):
        births.append(dict(agent=s, parents=[100 + s // 5]))
    fam_shift = rng.normal(0, 1.0, size=(4, D))
    base = rng.normal(0, 2, size=(5, D))
    utts = []
    for g in range(2):
        for _ in range(300):
            sp = int(rng.integers(0, 20))
            c = int(rng.integers(0, 5))
            fr = np.stack([base[c] + fam_shift[sp // 5] + 0.4 * rng.normal(size=D) for _ in range(2)])
            utts.append(dict(gen=g, speaker=sp, frames=fr, referent={"a": c}))
    res = run_family(write_run(tmp_path / "r", utts=utts, births=births), "lang.dynamics", DYN_KW, seed=0,
                     fail_fast=True)
    dia = get(res, "lang.dialect")
    assert dia.meta["kin_source"] == "pedigree" and dia.value > 0.3 and dia.p < 0.05


def test_dynamics_degenerate_cases(tmp_path):
    rng = np.random.default_rng(0)
    # una sola generazione: diversita' ok, il resto degenerate
    r = write_run(tmp_path / "a", utts=gen_utts(rng, n_gens=1, per_gen=200))
    res = run_family(r, "lang.dynamics", DYN_KW, seed=0, fail_fast=True)
    assert get(res, "lang.novel_stable_clusters").status == "degenerate"
    assert get(res, "lang.decodability").status == "degenerate"
    assert get(res, "lang.dialect").status == "degenerate"       # nessuna parentela / nessun birth
    assert get(res, "lang.field_diversity.pr").status == "ok"
    # frame quasi assenti
    r2 = write_run(tmp_path / "b", utts=gen_utts(rng, n_gens=2, per_gen=10)[:5])
    res2 = run_family(r2, "lang.dynamics", DYN_KW, seed=0, fail_fast=True)
    assert all(m.status == "degenerate" and m.value is None for m in res2)
    # frame identici: covarianza nulla
    const = [dict(gen=g % 2, speaker=0, frames=np.ones((2, D)), referent={"a": 0}) for g in range(200)]
    res3 = run_family(write_run(tmp_path / "c", utts=const), "lang.dynamics", DYN_KW, seed=0, fail_fast=True)
    assert get(res3, "lang.field_diversity.pr").status == "degenerate"
    for m in res3:
        assert m.value is None or np.isfinite(m.value)


def test_dynamics_deterministic_and_sampling_cap(tmp_path):
    r = write_run(tmp_path / "r", utts=gen_utts(np.random.default_rng(5), per_gen=250), births=lineage_births())
    kw = {**DYN_KW, "max_utterances_per_gen": 120, "max_points_per_gen": 150}
    a = [m.to_dict() for m in run_family(r, "lang.dynamics", kw, seed=3, fail_fast=True)]
    b = [m.to_dict() for m in run_family(r, "lang.dynamics", kw, seed=3, fail_fast=True)]
    assert a == b
    assert get(run_family(r, "lang.dynamics", kw, seed=3), "lang.field_diversity.pr").n <= 150 * 4


# ----------------------------------------------------------------------------------------
# integrazione
# ----------------------------------------------------------------------------------------
def test_run_metrics_end_to_end_json_safe(tmp_path):
    rng = np.random.default_rng(0)
    utts = planted_utts(rng, n=200)
    r = write_run(tmp_path / "r", utts=utts, trials=listen_trials(rng, dependent=True, n_ctx=12))
    out = run_metrics(
        r, ["lang.channel", "lang.structure", "lang.info", "lang.dynamics"],
        params={"lang.channel": {"n_perm": 50}, "lang.structure": {"n_boot": 30, "n_perm": 30, "n_splits": 2,
                                                                  "max_points": 300},
                "lang.info": {"n_perm": 30, "n_perm_topsim": 30, "max_utterances_topsim": 80, "k": 8},
                "lang.dynamics": {"n_perm": 5, "n_perm_novel": 2, "n_perm_decod": 5, "n_perm_dialect": 20,
                                  "n_boot_div": 5}},
        seed=2,
    )
    assert out["lang.cic"].status == "ok" and out["lang.posdis"].status == "ok"
    r.write_metrics({k: v.to_dict() for k, v in out.items()})        # allow_nan=False: niente NaN
    assert r.read_metrics() is not None
    assert not [k for k, v in out.items() if v.status == "error"]


def test_private_helpers():
    # sign-flip: media sotto il floor non e' mai significativa; effetto netto si'
    rng = np.random.default_rng(0)
    low = L._signflip(np.full(12, 0.001), rng, floor=0.01, n_perm=200)
    assert low["p"] > 0.5
    high = L._signflip(np.full(12, 0.5) + 0.01 * rng.normal(size=12), rng, floor=0.01, n_perm=300)
    assert high["p"] < 0.01
    # BIC con arresto anticipato: un cluster gaussiano singolo ferma la curva presto
    x = rng.normal(size=(600, 4))
    curve = L._bic_curve(x, 6, rng, 1)
    assert 1 <= curve.size <= 6 and int(np.argmin(curve)) == 0
    gain, k_hat = L._bic_gain(curve)
    assert k_hat == 1 and gain < 0
