"""Test delle metriche di cultura/strumenti con log sintetici (RunWriter) PIANTATI e NULL."""
from __future__ import annotations

import numpy as np
import pytest

from emergence.metrics import METRICS, run_family, run_metrics
from emergence.metrics import culture as C
from emergence.runlog import RunReader, RunWriter

D = 8


# ----------------------------------------------------------------------------------------
# costruzione di log sintetici
# ----------------------------------------------------------------------------------------
def write_run(path, items=(), uses=(), births=(), deaths=(), evals=(), extra_t=None):
    """items: dict(id,t,gen,kind,creator,parents,vec|None); uses: dict(t,gen,item,agent,use,rd);
    births: (agent,t,gen); deaths: (agent,t,gen); evals: (item,t,gen,score)."""
    ev = []
    for it in items:
        ev.append((it["t"], "item", it))
    for u in uses:
        ev.append((u["t"], "item_use", u))
    for a, t, g in births:
        ev.append((t, "birth", dict(t=t, gen=g, agent=a, parents=[])))
    for a, t, g in deaths:
        ev.append((t, "death", dict(t=t, gen=g, agent=a, cause="age", age_ticks=10)))
    for i, t, g, s in evals:
        ev.append((t, "item_eval", dict(t=t, gen=g, item=i, score=s)))
    ev.sort(key=lambda x: x[0])
    with RunWriter(path, {"seed": 0}) as w:
        for t, ty, p in ev:
            if ty == "item":
                kw = dict(id=p["id"], kind=p.get("kind", "artifact"), creator=p.get("creator", 0),
                          parents=list(p.get("parents", [])))
                if p.get("vec") is not None:
                    kw["vec"] = w.add_array("item_vec", np.asarray(p["vec"], float)[None, :])
                w.emit("item", t=t, gen=p["gen"], **kw)
            elif ty == "item_use":
                kw = dict(item=p["item"], agent=p["agent"], use=p.get("use", "read"))
                if p.get("rd") is not None:
                    kw["reward_delta"] = p["rd"]
                w.emit("item_use", t=t, gen=p["gen"], **kw)
            elif ty == "birth":
                w.emit("birth", t=t, gen=p["gen"], agent=p["agent"], parents=[])
            elif ty == "death":
                w.emit("death", t=t, gen=p["gen"], agent=p["agent"], cause="age", age_ticks=10)
            else:
                w.emit("item_eval", t=t, gen=p["gen"], item=p["item"], score=p["score"])
        if extra_t is not None:
            w.emit("census", t=extra_t, gen=max([i["gen"] for i in items] or [0]), n_alive=1)
    return RunReader(path)


def lineage_items(rng, n_gens, per_gen, planted, d=D, kind="artifact", step=0.3, noise=0.35):
    """Cultura cumulativa piantata: genitore = item della gen precedente, vec = vec genitore +
    passo nella stessa direzione + rumore. Null: genitori scelti a caso tra tutti gli item
    precedenti e vec indipendenti (stesso numero di genitori)."""
    direction = np.ones(d) / np.sqrt(d)
    items, vecs = [], []
    iid = 0
    for g in range(n_gens):
        for j in range(per_gen):
            if g == 0:
                parents = []
                v = rng.normal(size=d) * 1.5
            elif planted:
                p = rng.choice(np.flatnonzero(np.array([x["gen"] for x in items]) == g - 1))
                parents = [items[p]["id"]]
                v = vecs[p] + step * direction + rng.normal(size=d) * noise
            else:
                p = rng.integers(0, len(items))
                parents = [items[p]["id"]]
                v = rng.normal(size=d) * 1.5
            items.append(dict(id=iid, t=g * 100 + j, gen=g, kind=kind, creator=iid % 5, parents=parents, vec=v))
            vecs.append(v)
            iid += 1
    return items


def get(vals, name):
    for v in vals:
        if v.name == name:
            return v
    raise KeyError(name)


# ----------------------------------------------------------------------------------------
# registro
# ----------------------------------------------------------------------------------------
def test_families_registered():
    for f in ("cult.provenance", "cult.retention", "cult.fidelity", "cult.novelty", "cult.ratchet", "tool.use"):
        assert f in METRICS
    assert METRICS["cult.ratchet"].requires == ("item", "item_eval")


# ----------------------------------------------------------------------------------------
# provenienza
# ----------------------------------------------------------------------------------------
def test_provenance_planted_vs_random(tmp_path):
    rng = np.random.default_rng(0)
    run = write_run(tmp_path / "p", lineage_items(rng, 30, 4, planted=True))
    vals = C.cult_provenance(run, np.random.default_rng(1), n_null=200)
    d = get(vals, "cult.depth_max")
    assert d.value == 29 and d.status == "ok"
    assert d.p < 0.02 and d.z > 3
    assert get(vals, "cult.depth_vs_random").value > 3
    assert get(vals, "cult.n_items").value == 120
    assert get(vals, "cult.root_fraction").value == pytest.approx(4 / 120)
    assert d.series[29] == 29 and d.series[0] == 0
    assert get(vals, "cult.depth_mean").series[10] == pytest.approx(10.0)
    assert get(vals, "cult.branching").value > 1


def test_provenance_null_false_positive_rate(tmp_path):
    fp = 0
    for s in range(20):
        rng = np.random.default_rng(100 + s)
        run = write_run(tmp_path / f"n{s}", lineage_items(rng, 30, 4, planted=False))
        d = get(C.cult_provenance(run, np.random.default_rng(s), n_null=100), "cult.depth_max")
        fp += d.p < 0.05
    assert fp <= 3


def test_provenance_dangling_and_degenerate(tmp_path):
    items = [dict(id=i, t=i, gen=0, creator=0, parents=[]) for i in range(12)]
    items[3]["parents"] = [2, 99, 7]           # 99 assente, 7 creato dopo
    items[5]["parents"] = [5, 4, 4]            # se stesso + duplicato
    run = write_run(tmp_path / "d", items)
    vals = C.cult_provenance(run, np.random.default_rng(0), n_null=30)
    d = get(vals, "cult.depth_max")
    assert d.meta["dangling_missing"] == 1 and d.meta["dangling_later"] == 2 and d.meta["self_ref"] == 1
    assert d.value == 1
    # ricombinazione = item con >= 2 genitori VALIDI: item 3 ne ha 1 valido (2; 99 assente, 7 posteriore),
    # item 5 ne ha 1 valido (4, duplicato contato una volta; 5 e' se stesso) => nessuno
    assert get(vals, "cult.recombination").value == 0.0
    items[8]["parents"] = [6, 7]                # due genitori validi e distinti
    v8 = C.cult_provenance(write_run(tmp_path / "d2", items), np.random.default_rng(0), n_null=30)
    assert get(v8, "cult.recombination").value == pytest.approx(1 / 12)
    assert get(v8, "cult.recombination.independent").value == 1.0   # 6 e 7 sono radici: non discendenti
    few = write_run(tmp_path / "few", items[:4])
    v2 = C.cult_provenance(few, np.random.default_rng(0))
    assert all(v.status == "degenerate" for v in v2 if v.name != "cult.n_items")


def test_recombination_and_by_kind(tmp_path):
    rng = np.random.default_rng(3)
    items = []
    for i in range(80):
        kind = "tool" if i % 2 else "artifact"
        par = []
        if i >= 6:
            par = [i - 2]                                     # catena nello stesso kind
            if i % 4 == 0:
                par.append(int(rng.integers(0, i - 1)))       # ricombinazione
        items.append(dict(id=i, t=i, gen=i // 10, kind=kind, creator=0, parents=par))
    run = write_run(tmp_path / "r", items)
    vals = C.cult_provenance(run, np.random.default_rng(0), n_null=100, by_kind=True)
    rec = get(vals, "cult.recombination")
    assert 0.1 < rec.value < 0.4
    assert rec.null_mean is None and rec.p is None            # descrittiva: il null a k fissi e' invariante
    assert get(vals, "cult.recombination.independent").value is not None
    dt = get(vals, "cult.depth_max.tool")
    assert dt.value >= 20 and dt.meta["n_items"] == 40
    assert get(vals, "cult.n_items.artifact").value == 40


def test_provenance_and_fidelity_planted_vs_shuffled_parents(tmp_path):
    # stessi item, stesse vec, stessi tempi: cambia SOLO a chi punta `parents`
    rng = np.random.default_rng(11)
    planted = lineage_items(rng, 20, 5, planted=True)
    shuffled = [dict(it) for it in planted]
    r2 = np.random.default_rng(12)
    for i, it in enumerate(shuffled):
        if it["parents"]:
            it["parents"] = [shuffled[int(r2.integers(0, i))]["id"]]
    vp = C.cult_provenance(write_run(tmp_path / "p", planted), np.random.default_rng(0), n_null=150)
    vs = C.cult_provenance(write_run(tmp_path / "s", shuffled), np.random.default_rng(0), n_null=150)
    assert get(vp, "cult.depth_max").p < 0.02 and get(vp, "cult.depth_vs_random").value > 3
    assert get(vs, "cult.depth_vs_random").value < 3 and get(vs, "cult.depth_max").p > 0.01
    fp = C.cult_fidelity(write_run(tmp_path / "pf", planted), np.random.default_rng(0), n_null=100)
    fs = C.cult_fidelity(write_run(tmp_path / "sf", shuffled), np.random.default_rng(0), n_null=100)
    assert get(fp, "cult.fidelity.mean").p < 0.02 and get(fp, "cult.fidelity.mean").value > 0.5
    assert get(fs, "cult.fidelity.mean").value < get(fp, "cult.fidelity.mean").value - 0.3


def test_recombination_counts_only_valid_parents(tmp_path):
    # 10 item su 100 con due genitori validi distinti (i-1 e i-3): frazione esatta 0.10
    items = []
    for i in range(100):
        par = [i - 1] if i else []
        if i >= 50 and i % 5 == 0:
            par.append(i - 3)
        items.append(dict(id=i, t=i, gen=i // 10, creator=0, parents=par))
    vals = C.cult_provenance(write_run(tmp_path / "rc", items), np.random.default_rng(0), n_null=200)
    rec = get(vals, "cult.recombination")
    assert rec.value == pytest.approx(10 / 100) and rec.n == 100
    assert get(vals, "cult.branching").value > 1.0


def test_provenance_independent_parents_detects_related(tmp_path):
    # ogni item multi-genitore ha come genitori un item e il SUO genitore => mai indipendenti
    items = [dict(id=0, t=0, gen=0, creator=0, parents=[]), dict(id=1, t=1, gen=0, creator=0, parents=[0])]
    for i in range(2, 60):
        par = [i - 1, i - 2] if i > 2 else [1]
        items.append(dict(id=i, t=i, gen=i // 10, creator=0, parents=par))
    run = write_run(tmp_path / "rel", items)
    v = get(C.cult_provenance(run, np.random.default_rng(0), n_null=60), "cult.recombination.independent")
    assert v.value == 0.0
    assert v.null_mean > 0.5 and v.p < 0.05


def test_provenance_determinism(tmp_path):
    run = write_run(tmp_path / "x", lineage_items(np.random.default_rng(0), 15, 4, True))
    a = [v.to_dict() for v in C.cult_provenance(run, np.random.default_rng(5), n_null=50)]
    b = [v.to_dict() for v in C.cult_provenance(run, np.random.default_rng(5), n_null=50)]
    assert a == b


# ----------------------------------------------------------------------------------------
# retention
# ----------------------------------------------------------------------------------------
def demography(rng, n_agents=200, spacing=10, life=300, t_max=2000, n_gen=4):
    births = [(a, a * spacing, min(a * spacing * n_gen // t_max, n_gen - 1)) for a in range(n_agents)]
    deaths = [(a, a * spacing + life, min((a * spacing + life) * n_gen // t_max, n_gen - 1)) for a in range(n_agents)]
    return births, deaths


def overlapping_retention_run(path, seed, planted, n_items=400, n_uses=3000):
    rng = np.random.default_rng(seed)
    n_agents, spacing, life, t_max, n_gen = 200, 10, 300, 2000, 4
    births, deaths = demography(rng, n_agents, spacing, life, t_max, n_gen)
    b = np.array([x[1] for x in births]); d = np.array([x[1] for x in deaths])
    gen_of = lambda t: min(int(t) * n_gen // t_max, n_gen - 1)  # noqa: E731
    items = []
    for i in range(n_items):
        t = int(rng.integers(0, 1500))
        alive = np.flatnonzero((b <= t) & (d > t))
        c = int(rng.choice(alive))
        items.append(dict(id=i, t=t, gen=gen_of(t), creator=c, parents=[]))
    uses = []
    ct = np.array([it["t"] for it in items])
    while len(uses) < n_uses:
        t = int(rng.integers(0, t_max))
        avail = np.flatnonzero(ct <= t)
        if avail.size == 0:
            continue
        alive = np.flatnonzero((b <= t) & (d > t))
        if alive.size == 0:
            continue
        if planted:
            dead_c = [i for i in avail if d[items[i]["creator"]] < t]
            if dead_c and rng.random() < 0.7:
                i = int(rng.choice(dead_c))
                young = alive[b[alive] > d[items[i]["creator"]]]
                a = int(rng.choice(young if young.size and rng.random() < 0.9 else alive))
            else:
                i, a = int(rng.choice(avail)), int(rng.choice(alive))
        else:
            i, a = int(rng.choice(avail)), int(rng.choice(alive))
        uses.append(dict(t=t, gen=gen_of(t), item=i, agent=a, use="read"))
    return write_run(path, items, uses, births, deaths)


def test_post_mortem_planted_vs_null(tmp_path):
    rp = overlapping_retention_run(tmp_path / "pl", 1, True)
    vp = get(C.cult_retention(rp, np.random.default_rng(0), n_null=100), "cult.post_mortem_use")
    assert vp.status == "ok" and vp.p < 0.02 and vp.z > 3 and vp.value > vp.null_mean + 0.05
    assert vp.meta["value_among_dead_creators"] > vp.value
    rn = overlapping_retention_run(tmp_path / "nu", 1, False)
    vn = get(C.cult_retention(rn, np.random.default_rng(0), n_null=100), "cult.post_mortem_use")
    assert vn.value < vp.value - 0.1


def test_post_mortem_false_positive_rate(tmp_path):
    fp = 0
    for s in range(20):
        r = overlapping_retention_run(tmp_path / f"f{s}", 50 + s, False, n_items=150, n_uses=800)
        v = get(C.cult_retention(r, np.random.default_rng(s), n_null=60), "cult.post_mortem_use")
        fp += v.p < 0.05
    assert fp <= 3


def test_post_mortem_cohorts_exact_values(tmp_path):
    # coorti disgiunte: gen g nasce a 100g e muore a 100g+90; gli item sono letti dalla gen successiva
    births, deaths, items, uses_p, uses_n = [], [], [], [], []
    for g in range(5):
        for k in range(6):
            a = g * 6 + k
            births.append((a, 100 * g, g)); deaths.append((a, 100 * g + 90, g))
            items.append(dict(id=a, t=100 * g + 5, gen=g, creator=a, parents=[]))
    for g in range(4):
        for k in range(6):
            a = g * 6 + k
            for j in range(3):
                reader = (g + 1) * 6 + (k + j) % 6
                uses_p.append(dict(t=100 * (g + 1) + 10 + j, gen=g + 1, item=a, agent=reader))
                uses_n.append(dict(t=100 * g + 20 + j, gen=g, item=a, agent=g * 6 + (k + j + 1) % 6))
    vp = C.cult_retention(write_run(tmp_path / "a", items, uses_p, births, deaths), np.random.default_rng(0), n_null=30)
    vn = C.cult_retention(write_run(tmp_path / "b", items, uses_n, births, deaths), np.random.default_rng(0), n_null=30)
    assert get(vp, "cult.post_mortem_use").value == 1.0
    assert get(vn, "cult.post_mortem_use").value == 0.0
    assert get(vp, "cult.post_mortem_use.any").value == 1.0
    # item della gen g usati in g+1 e non in g+2
    cg = get(vp, "cult.cross_gen_use")
    assert cg.value == 0.0
    cn = C.cult_retention(write_run(tmp_path / "c", items, uses_p, births, deaths), np.random.default_rng(0), n_null=30, lag=1)
    assert get(cn, "cult.cross_gen_use").value == 1.0


def test_post_mortem_degenerate_without_death(tmp_path):
    items = [dict(id=i, t=i, gen=0, creator=0, parents=[]) for i in range(5)]
    uses = [dict(t=10 + i, gen=0, item=i % 5, agent=1) for i in range(30)]
    run = write_run(tmp_path / "nd", items, uses, births=[(0, 0, 0), (1, 0, 0)])
    vals = C.cult_retention(run, np.random.default_rng(0), n_null=20)
    assert get(vals, "cult.post_mortem_use").status == "degenerate"


def test_kaplan_meier_known():
    rng = np.random.default_rng(0)
    n, lam, cens = 4000, 1 / 50.0, 120.0
    x = rng.exponential(1 / lam, n)
    dur = np.minimum(x, cens)
    obs = x <= cens
    med = C._km_median(dur, obs)
    assert med == pytest.approx(np.log(2) / lam, rel=0.07)
    # nessuna censura = mediana empirica
    d2 = rng.exponential(30, 500)
    assert C._km_median(d2, np.ones(500, bool)) == pytest.approx(np.median(d2), rel=0.02)
    # mediana non raggiunta
    assert C._km_median(np.array([5.0, 6.0, 9.0, 10.0]), np.array([1, 0, 0, 0], bool)) is None
    t, s = C._kaplan_meier(np.array([1.0, 2.0, 3.0]), np.array([1, 1, 1], bool))
    np.testing.assert_allclose(s, [2 / 3, 1 / 3, 0.0])


def test_half_life_recovers_and_censoring(tmp_path):
    rng = np.random.default_rng(2)
    n, T = 500, 1000
    items, uses = [], []
    for i in range(n):
        tc = int(rng.integers(0, 600))
        items.append(dict(id=i, t=tc, gen=0, creator=0, parents=[]))
        life = rng.exponential(50.0 / np.log(2))        # mediana 50 (esponenziale)
        uses.append(dict(t=min(tc + int(life), T - 1), gen=0, item=i, agent=1))
        uses.append(dict(t=tc + 1, gen=0, item=i, agent=2))
    run = write_run(tmp_path / "hl", items, uses, extra_t=T)
    hl = get(C.cult_retention(run, np.random.default_rng(0), n_null=30), "cult.half_life")
    assert hl.status == "ok"
    assert 35 < hl.value < 65
    assert hl.null_mean is not None and hl.p < 0.05    # il null (uso uniforme) ha vita molto piu' lunga
    assert hl.meta["n_censored"] >= 0


def test_cross_gen_use_planted_vs_null(tmp_path):
    rng = np.random.default_rng(4)
    n_gen, per = 6, 20
    items = [dict(id=g * per + k, t=g * 100 + k, gen=g, creator=0, parents=[]) for g in range(n_gen) for k in range(per)]
    stub = [dict(id=10000 + g, t=g * 100 + 90, gen=g, creator=0, parents=[]) for g in range(n_gen)]

    def uses_for(planted):
        out = []
        for it in items:
            g = it["gen"]
            tgt = g + 2 if planted else g
            if tgt < n_gen and rng.random() < 0.7:
                out.append(dict(t=tgt * 100 + 50, gen=tgt, item=it["id"], agent=1))
        for g in range(n_gen):  # ogni gen ha qualche uso (cosi' g+2 e' osservata)
            out.append(dict(t=g * 100 + 60, gen=g, item=10000 + g, agent=2))
        return out

    rp = write_run(tmp_path / "p", items + stub, uses_for(True))
    rn = write_run(tmp_path / "n", items + stub, uses_for(False))
    vp = get(C.cult_retention(rp, np.random.default_rng(0), n_null=100), "cult.cross_gen_use")
    vn = get(C.cult_retention(rn, np.random.default_rng(0), n_null=100), "cult.cross_gen_use")
    assert vp.value > 0.5 and vp.p < 0.02
    assert vn.value < 0.15
    assert set(vp.series) == {0, 1, 2, 3}


def test_cross_gen_use_false_positive_rate_without_transmission(tmp_path):
    # mondo senza trasmissione: ogni uso sceglie un item a caso tra quelli GIA' creati (vincolo di
    # creazione). Permutare le etichette di generazione darebbe ~60-70% di falsi positivi.
    fp = 0
    for s in range(20):
        rng = np.random.default_rng(s)
        n_gen, per = 6, 20
        items = [dict(id=g * per + k, t=g * 100 + k * 4, gen=g, creator=0, parents=[])
                 for g in range(n_gen) for k in range(per)]
        ct = np.array([i["t"] for i in items])
        uses = []
        while len(uses) < 500:
            t = int(rng.integers(0, 600))
            avail = np.flatnonzero(ct <= t)
            if avail.size:
                uses.append(dict(t=t, gen=t // 100, item=int(rng.choice(avail)), agent=1))
        v = get(C.cult_retention(write_run(tmp_path / f"cg{s}", items, uses), np.random.default_rng(s), n_null=100),
                "cult.cross_gen_use")
        fp += v.p < 0.05
    assert fp <= 3


# ----------------------------------------------------------------------------------------
# fedelta'
# ----------------------------------------------------------------------------------------
def test_fidelity_planted_vs_null(tmp_path):
    rng = np.random.default_rng(0)
    rp = write_run(tmp_path / "p", lineage_items(rng, 12, 25, True))
    vals = C.cult_fidelity(rp, np.random.default_rng(1), n_null=100)
    f = get(vals, "cult.fidelity.mean")
    assert f.status == "ok" and f.p < 0.02 and f.value > f.null_mean + 0.1
    assert get(vals, "cult.innovation_rate").value < 0.05     # copia fedele: quasi nessuna innovazione
    assert f.series is not None and set(f.series) == set(range(1, 12))
    # null: parenti scelti a caso, vec indipendenti
    fp = 0
    for s in range(20):
        r = write_run(tmp_path / f"n{s}", lineage_items(np.random.default_rng(10 + s), 8, 20, False))
        fp += get(C.cult_fidelity(r, np.random.default_rng(s), n_null=60), "cult.fidelity.mean").p < 0.05
    assert fp <= 3


def test_fidelity_innovation_detected(tmp_path):
    # meta' dei figli copia il vec REALE del genitore, meta' e' un vec indipendente => innovazione ~0.5
    rng = np.random.default_rng(5)
    items, iid = [], 0
    for g in range(10):
        prev = [it for it in items if it["gen"] == g - 1]
        for j in range(30):
            if g == 0:
                par, v = [], rng.normal(size=D) * 3.0
            else:
                p = prev[int(rng.integers(0, len(prev)))]
                par = [p["id"]]
                v = p["vec"] + rng.normal(size=D) * 0.3 if rng.random() < 0.5 else rng.normal(size=D) * 3.0
            items.append(dict(id=iid, t=g * 100 + j, gen=g, creator=0, parents=par, vec=v))
            iid += 1
    vals = C.cult_fidelity(write_run(tmp_path / "i", items), np.random.default_rng(0), n_null=100)
    r = get(vals, "cult.innovation_rate")
    assert 0.35 < r.value < 0.65
    assert r.null_mean is not None and r.null_mean > 0.9      # sotto il null nessuna copia rilevabile
    assert r.p < 0.02
    assert get(vals, "cult.fidelity.mean").p < 0.02


def test_fidelity_degenerate_and_scope(tmp_path):
    rng = np.random.default_rng(0)
    r = write_run(tmp_path / "few", lineage_items(rng, 2, 3, True))
    assert all(v.status == "degenerate" for v in C.cult_fidelity(r, np.random.default_rng(0)))
    items = [dict(id=i, t=i, gen=0, creator=0, parents=[i - 1] if i else []) for i in range(30)]
    nov = write_run(tmp_path / "novec", items)
    assert all(v.status == "degenerate" for v in C.cult_fidelity(nov, np.random.default_rng(0)))
    r2 = write_run(tmp_path / "earlier", lineage_items(rng, 10, 20, True))
    v = get(C.cult_fidelity(r2, np.random.default_rng(0), n_null=50, null_scope="earlier"), "cult.fidelity.mean")
    assert v.p < 0.05
    with pytest.raises(ValueError):
        C.cult_fidelity(r2, np.random.default_rng(0), null_scope="x")


# ----------------------------------------------------------------------------------------
# novelty / learnability: i quattro scenari
# ----------------------------------------------------------------------------------------
N_GEN, PER = 8, 60


def gen_items(vecs_by_gen, shuffle_labels=None):
    items, iid = [], 0
    for g, V in enumerate(vecs_by_gen):
        for v in V:
            gg = g if shuffle_labels is None else shuffle_labels[iid]
            items.append(dict(id=iid, t=g * 100 + (iid % 90), gen=int(gg), creator=0, parents=[], vec=v))
            iid += 1
    return items


def scen_drift(rng):
    """(a) deriva con supporto crescente: media e ampiezza crescono con la generazione."""
    e = np.ones(D) / np.sqrt(D)
    out = []
    for g in range(N_GEN):
        sd = 0.5 + 0.25 * g
        out.append(rng.normal(size=(PER, D)) * sd + 2.0 * g * e)
    return out


def scen_noise(rng):
    """(b) rumore stazionario ad alta varianza."""
    return [rng.normal(size=(PER, D)) * 5.0 for _ in range(N_GEN)]


def scen_repeat(rng):
    """(c) gli stessi item (poche prototipi, rumore minimo) a ogni generazione."""
    protos = rng.normal(size=(6, D)) * 3.0
    return [protos[rng.integers(0, 6, PER)] + rng.normal(size=(PER, D)) * 0.05 for _ in range(N_GEN)]


def run_novelty(tmp_path, name, vecs, seed=0, **kw):
    run = write_run(tmp_path / name, gen_items(vecs))
    return C.cult_novelty(run, np.random.default_rng(seed), n_perm=kw.pop("n_perm", 80), **kw)


def test_novelty_a_drift_with_growing_support_is_open_ended(tmp_path):
    vals = run_novelty(tmp_path, "a", scen_drift(np.random.default_rng(0)))
    for o in ("gauss", "knn"):
        n, l = get(vals, f"cult.novelty.{o}"), get(vals, f"cult.learnability.{o}")
        assert n.value > 0.3 and n.p < 0.05, (o, n.value, n.p)
        assert l.value > 0.3 and l.p < 0.05, (o, l.value, l.p)
    oe = get(vals, "cult.open_ended")
    assert oe.value == 1.0
    assert oe.meta["per_observer"] == {"gauss": True, "knn": True}
    assert len(get(vals, "cult.novelty.gauss").meta["L"]) == N_GEN


def test_novelty_b_stationary_noise_is_not_open_ended(tmp_path):
    vals = run_novelty(tmp_path, "b", scen_noise(np.random.default_rng(1)))
    for o in ("gauss", "knn"):
        n = get(vals, f"cult.novelty.{o}")
        assert abs(n.value) < 0.5 and n.p > 0.05, (o, n.value, n.p)   # "noisy TV" senza novelty
    assert get(vals, "cult.open_ended").value == 0.0


def test_novelty_c_repeated_items(tmp_path):
    vals = run_novelty(tmp_path, "c", scen_repeat(np.random.default_rng(2)))
    for o in ("gauss", "knn"):
        n = get(vals, f"cult.novelty.{o}")
        assert n.p > 0.05, (o, n.value, n.p)                          # nessuna novelty
    assert get(vals, "cult.learnability.knn").value > 0.2            # ma piu' storia aiuta
    assert get(vals, "cult.open_ended").value == 0.0


def permuted_drift_run(tmp_path, name, seed):
    """Dati con deriva vera, ma etichette di generazione permutate a caso."""
    rng = np.random.default_rng(seed)
    vecs = scen_drift(rng)
    labels = rng.permutation(np.repeat(np.arange(N_GEN), PER))
    return write_run(tmp_path / name, gen_items(vecs, shuffle_labels=labels))


def test_novelty_d_permuted_generation_labels(tmp_path):
    # etichette permutate => nessuna dichiarazione; i singoli p sono uniformi sotto il null, quindi si
    # controlla il tasso su >= 20 seed (non un singolo p > 0.05, che fallirebbe per caso nel 5% dei casi)
    fp_nov, fp_lea, oe = 0, 0, 0.0
    for s in range(20):
        run = permuted_drift_run(tmp_path, f"d{s}", 300 + s)
        vals = C.cult_novelty(run, np.random.default_rng(s), n_perm=60)
        fp_nov += min(get(vals, f"cult.novelty.{o}").p for o in ("gauss", "knn")) < 0.05
        fp_lea += min(get(vals, f"cult.learnability.{o}").p for o in ("gauss", "knn")) < 0.05
        oe += get(vals, "cult.open_ended").value
    assert oe == 0.0
    assert fp_nov <= 5 and fp_lea <= 5          # 2 osservatori x p<0.05: atteso ~10% => <= 25% con margine
    # contro-prova: le stesse vec con le etichette VERE sono dichiarate open-ended
    true_run = write_run(tmp_path / "true", gen_items(scen_drift(np.random.default_rng(300))))
    assert get(C.cult_novelty(true_run, np.random.default_rng(0), n_perm=60), "cult.open_ended").value == 1.0


def test_novelty_e_growing_variance_noise_filtered_by_two_observers(tmp_path):
    # "noisy TV" non stazionaria: media 0, varianza crescente. Ha novelty; l'osservatore gaussiano la
    # impara (varianza recente), il k-NN no: con require='all' (default) non e' open-ended
    vecs = [np.random.default_rng(10 + g).normal(size=(PER, D)) * (0.5 + 0.5 * g) for g in range(N_GEN)]
    vals = run_novelty(tmp_path, "e", vecs)
    assert get(vals, "cult.novelty.knn").value > 0.5 and get(vals, "cult.novelty.knn").p < 0.05
    assert get(vals, "cult.learnability.knn").value < 0.2 and get(vals, "cult.learnability.knn").p > 0.05
    assert get(vals, "cult.open_ended").value == 0.0


def test_novelty_matrix_matches_definition(tmp_path):
    # L[g,G] e' la perdita su G con osservatore addestrato su <= g: triangolare superiore, NaN altrove,
    # e novelty/learnability sono medie di Spearman di righe/colonne
    vals = run_novelty(tmp_path, "m", scen_drift(np.random.default_rng(0)))
    n = get(vals, "cult.novelty.gauss")
    L = np.array(n.meta["L"], dtype=float)
    assert L.shape == (N_GEN, N_GEN)
    assert np.isnan(L[np.tril_indices(N_GEN)]).all() and np.isfinite(L[np.triu_indices(N_GEN, 1)]).all()
    from scipy.stats import spearmanr
    rows = [spearmanr(np.arange(g + 1, N_GEN), L[g, g + 1:])[0] for g in range(N_GEN - 2)]
    assert n.value == pytest.approx(np.mean(rows), abs=1e-9)
    cols = [-spearmanr(np.arange(G), L[:G, G])[0] for G in range(2, N_GEN)]
    assert get(vals, "cult.learnability.gauss").value == pytest.approx(np.mean(cols), abs=1e-9)


def test_novelty_false_positive_rate_on_noise(tmp_path):
    fp = {"gauss": 0, "knn": 0}
    oe = 0.0
    for s in range(20):
        vals = run_novelty(tmp_path, f"fp{s}", [np.random.default_rng(900 + s * 10 + g).normal(size=(30, D))
                                                 for g in range(5)], seed=s, n_perm=40, min_items=20)
        for o in fp:
            fp[o] += get(vals, f"cult.novelty.{o}").p < 0.05
        oe += get(vals, "cult.open_ended").value
    assert fp["gauss"] <= 3 and fp["knn"] <= 3
    assert oe == 0.0


def test_novelty_c_repeated_items_false_positive_rate(tmp_path):
    fp = 0
    for s in range(20):
        vals = run_novelty(tmp_path, f"rp{s}", scen_repeat(np.random.default_rng(500 + s)), seed=s, n_perm=40)
        fp += min(get(vals, f"cult.novelty.{o}").p for o in ("gauss", "knn")) < 0.05
        assert get(vals, "cult.open_ended").value == 0.0
    assert fp <= 5


def test_novelty_degenerate_cases(tmp_path):
    rng = np.random.default_rng(0)
    two = run_novelty(tmp_path, "two", [rng.normal(size=(PER, D)) for _ in range(2)])
    assert all(v.status == "degenerate" for v in two)
    few = run_novelty(tmp_path, "few", [rng.normal(size=(5, D)) for _ in range(6)])
    assert all(v.status == "degenerate" for v in few)
    same = run_novelty(tmp_path, "same", [np.ones((PER, D)) for _ in range(5)])
    assert all(v.status == "degenerate" for v in same)
    items = [dict(id=i, t=i, gen=i // 30, creator=0, parents=[]) for i in range(120)]
    nov = C.cult_novelty(write_run(tmp_path / "nv", items), np.random.default_rng(0))
    assert all(v.status == "degenerate" for v in nov)
    with pytest.raises(ValueError):
        C.cult_novelty(write_run(tmp_path / "bad", gen_items(scen_noise(rng))), np.random.default_rng(0), observers=("lstm",))


def test_novelty_determinism_and_subsampling(tmp_path):
    vecs = scen_drift(np.random.default_rng(0))
    run = write_run(tmp_path / "det", gen_items(vecs))
    a = [v.to_dict() for v in C.cult_novelty(run, np.random.default_rng(4), n_perm=20, max_items_per_gen=30)]
    b = [v.to_dict() for v in C.cult_novelty(run, np.random.default_rng(4), n_perm=20, max_items_per_gen=30)]
    assert a == b


# ----------------------------------------------------------------------------------------
# ratchet
# ----------------------------------------------------------------------------------------
def ratchet_run(path, rng, planted, n_gens=10, per_gen=lambda g: 12):
    items, evals = [], []
    iid = 0
    for g in range(n_gens):
        for j in range(per_gen(g)):
            items.append(dict(id=iid, t=g * 100 + j, gen=g, creator=0, parents=[]))
            score = (0.6 * g if planted else 0.0) + rng.normal()
            evals.append((iid, g * 100 + 99, g, float(score)))
            iid += 1
    return write_run(path, items, evals=evals)


def test_ratchet_planted_vs_null(tmp_path):
    vals = C.cult_ratchet(ratchet_run(tmp_path / "p", np.random.default_rng(0), True), np.random.default_rng(1))
    s = get(vals, "cult.ratchet.max_slope")
    assert s.value > 0.3 and s.p < 0.02 and s.meta["tau"] > 0.5 and s.meta["mk_p"] < 0.05
    assert get(vals, "cult.ratchet.monotone_gens").value >= 3
    assert get(vals, "cult.ratchet.max").value > 3
    assert len(s.series) == 10 and len(get(vals, "cult.ratchet.median").series) == 10
    fp = 0
    for k in range(20):
        # popolazione che cresce: il massimo cresce per puro effetto di campionamento
        r = ratchet_run(tmp_path / f"n{k}", np.random.default_rng(200 + k), False, per_gen=lambda g: 4 + 5 * g)
        fp += get(C.cult_ratchet(r, np.random.default_rng(k), n_perm=200), "cult.ratchet.max_slope").p < 0.05
    assert fp <= 3


def test_ratchet_growing_population_not_fooled(tmp_path):
    r = ratchet_run(tmp_path / "g", np.random.default_rng(7), False, per_gen=lambda g: 3 + 6 * g)
    s = get(C.cult_ratchet(r, np.random.default_rng(0), n_perm=300), "cult.ratchet.max_slope")
    assert s.null_mean > 0          # il null cattura la crescita del massimo dovuta alla dimensione


def test_ratchet_degenerate_and_join(tmp_path):
    items = [dict(id=i, t=i, gen=i % 2, creator=0, parents=[]) for i in range(10)]
    r = write_run(tmp_path / "two", items, evals=[(i, 50, i % 2, float(i)) for i in range(10)])
    assert all(v.status == "degenerate" for v in C.cult_ratchet(r, np.random.default_rng(0)))
    # item_eval su item ignoto: ignorato
    r2 = write_run(tmp_path / "unk", items, evals=[(999, 50, 0, 1.0)])
    assert all(v.status == "degenerate" for v in C.cult_ratchet(r2, np.random.default_rng(0)))
    # la gen dell'eval non conta: vale quella di creazione dell'item
    items3 = [dict(id=i, t=i * 10, gen=i // 4, creator=0, parents=[]) for i in range(16)]
    r3 = write_run(tmp_path / "join", items3, evals=[(i, 999, 0, float(i // 4)) for i in range(16)])
    v = get(C.cult_ratchet(r3, np.random.default_rng(0)), "cult.ratchet.max")
    assert v.series == {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0}
    assert v.value == 3.0
    ev = C.cult_ratchet(r3, np.random.default_rng(0), evaluator="nessuno")
    assert all(x.status == "degenerate" for x in ev)


# ----------------------------------------------------------------------------------------
# strumenti
# ----------------------------------------------------------------------------------------
def tool_run(path, rng, gain, n_gens=6):
    births = [(a, 100 * (a // 5), a // 5) for a in range(5 * n_gens)]
    items = []
    for i in range(36):
        g = i // 6
        items.append(dict(id=i, t=100 * g + i % 6, gen=g, kind="tool" if i % 3 else "artifact", creator=0,
                          parents=[i - 3] if i >= 3 else []))
    uses = []
    for k in range(400):
        i = int(rng.choice([x["id"] for x in items if x["kind"] == "tool"]))
        g = int(rng.integers(0, n_gens))
        t = 100 * g + 20 + k % 50
        uses.append(dict(t=t, gen=g, item=i, agent=int(rng.integers(5 * g, 5 * g + 5)), use="tool",
                         rd=float(gain + rng.normal(0, 1.0))))
    return write_run(path, items, uses, births, extra_t=100 * n_gens)


def test_tool_use_planted_vs_null(tmp_path):
    vp = C.tool_use(tool_run(tmp_path / "p", np.random.default_rng(0), 0.5), np.random.default_rng(1))
    g = get(vp, "tool.reward_gain")
    lo, hi = g.meta["ci"]
    assert g.value == pytest.approx(0.5, abs=0.15) and lo > 0 and g.p < 0.02 and lo < g.value < hi
    assert g.meta["resample_unit"] == "agent"
    assert get(vp, "tool.use_rate").value > 100
    assert get(vp, "tool.adoption").value == 1.0
    cd = get(vp, "tool.chain_depth")
    assert cd.status == "ok" and cd.value >= 6
    fp = 0
    for s in range(20):
        v = get(C.tool_use(tool_run(tmp_path / f"n{s}", np.random.default_rng(30 + s), 0.0), np.random.default_rng(s),
                           n_null=200, n_boot=200), "tool.reward_gain")
        fp += v.p < 0.05
    assert fp <= 4


def test_tool_use_non_cluster_and_degenerate(tmp_path):
    rp = tool_run(tmp_path / "p", np.random.default_rng(0), 0.5)
    v = get(C.tool_use(rp, np.random.default_rng(0), cluster=False), "tool.reward_gain")
    assert v.meta["resample_unit"] == "use"
    items = [dict(id=i, t=i, gen=0, kind="artifact", creator=0, parents=[]) for i in range(5)]
    uses = [dict(t=10, gen=0, item=0, agent=1)]
    r = write_run(tmp_path / "none", items, uses)
    vals = C.tool_use(r, np.random.default_rng(0))
    assert all(x.status == "degenerate" for x in vals)
    # uso 'tool' su item non-tool senza reward_delta: rate ok, gain degenere, adozione senza birth degenere
    uses2 = [dict(t=10 + i, gen=0, item=0, agent=1, use="tool") for i in range(6)]
    vals2 = C.tool_use(write_run(tmp_path / "t2", items, uses2), np.random.default_rng(0))
    assert get(vals2, "tool.use_rate").status == "ok"
    assert get(vals2, "tool.reward_gain").status == "degenerate"
    assert get(vals2, "tool.adoption").status == "degenerate"


def test_tool_adoption_concentrated_vs_null(tmp_path):
    births = [(a, 0, 0) for a in range(40)]
    items = [dict(id=0, t=0, gen=0, kind="tool", creator=0, parents=[])]
    uses = [dict(t=10 + k, gen=0, item=0, agent=k % 3, use="tool") for k in range(120)]
    v = get(C.tool_use(write_run(tmp_path / "c", items, uses, births), np.random.default_rng(0)), "tool.adoption")
    assert v.value == pytest.approx(3 / 40)
    assert v.null_mean > 0.6 and v.p < 0.05          # adozione concentrata su pochi agenti


def test_tool_reward_gain_clustering_by_agent(tmp_path):
    # tutto il guadagno viene da UN agente: con il bootstrap/segno per agente non e' un effetto
    # generale; trattando gli usi come indipendenti lo sembrerebbe (pseudo-replicazione)
    rng = np.random.default_rng(0)
    items = [dict(id=0, t=0, gen=0, kind="tool", creator=0, parents=[])]
    births = [(a, 0, 0) for a in range(10)]
    uses = []
    for k in range(400):
        a = 0 if k < 200 else 1 + k % 9
        uses.append(dict(t=10 + k, gen=0, item=0, agent=a, use="tool",
                         rd=float(rng.normal(3.0 if a == 0 else 0.0, 0.5))))
    run = write_run(tmp_path / "cl", items, uses, births)
    vc = get(C.tool_use(run, np.random.default_rng(1), n_null=500, n_boot=500), "tool.reward_gain")
    vu = get(C.tool_use(run, np.random.default_rng(1), n_null=500, n_boot=500, cluster=False), "tool.reward_gain")
    assert vc.value == pytest.approx(vu.value)
    assert vu.meta["ci"][0] > 0 and vu.p < 0.01                      # pseudo-replicazione: sembra robusto
    assert vc.meta["ci"][0] <= 0.05 or vc.p > 0.05                   # per agente: effetto di un solo agente
    assert vc.meta["ci"][1] - vc.meta["ci"][0] > vu.meta["ci"][1] - vu.meta["ci"][0]


def test_tool_reward_gain_negative_and_series(tmp_path):
    # uno strumento DANNOSO ha reward_gain negativo significativo, per generazione in serie
    vn = C.tool_use(tool_run(tmp_path / "neg", np.random.default_rng(3), -0.6), np.random.default_rng(0))
    g = get(vn, "tool.reward_gain")
    assert g.value < -0.3 and g.meta["ci"][1] < 0 and g.p < 0.02
    assert set(g.series) == set(range(6)) and all(v < 0 for v in g.series.values())


def test_determinism_other_families(tmp_path):
    runs = {
        "cult.fidelity": write_run(tmp_path / "f", lineage_items(np.random.default_rng(0), 8, 12, True)),
        "cult.retention": overlapping_retention_run(tmp_path / "r", 1, True, n_items=100, n_uses=600),
        "cult.ratchet": ratchet_run(tmp_path / "ra", np.random.default_rng(0), True),
        "tool.use": tool_run(tmp_path / "t", np.random.default_rng(0), 0.5),
    }
    for fam, run in runs.items():
        a = [v.to_dict() for v in run_family(run, fam, {}, seed=7)]
        b = [v.to_dict() for v in run_family(run, fam, {}, seed=7)]
        assert a == b, fam


# ----------------------------------------------------------------------------------------
# integrazione col registro
# ----------------------------------------------------------------------------------------
def test_run_metrics_integration_and_skip(tmp_path):
    run = write_run(tmp_path / "i", lineage_items(np.random.default_rng(0), 8, 12, True))
    res = run_metrics(run, ["cult.provenance", "cult.fidelity", "cult.ratchet", "cult.retention", "tool.use"],
                      params={"cult.provenance": {"n_null": 30}, "cult.fidelity": {"n_null": 30}}, seed=3)
    assert res["cult.depth_max"].status == "ok" and res["cult.fidelity.mean"].status == "ok"
    assert res["cult.ratchet"].status == "skipped" and res["cult.retention"].status == "skipped"
    assert res["tool.use"].status == "skipped"
    again = run_family(run, "cult.provenance", {"n_null": 30}, seed=3)
    assert [v.to_dict() for v in again] == [v.to_dict() for k, v in res.items() if k.startswith("cult.") and
                                            v.name in {a.name for a in again}]
