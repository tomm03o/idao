"""Test del ciclo di fine generazione (``velmind.learning.generation``).

Dati sintetici deterministici; l'end-to-end degli adapter usa un modello
Llama minuscolo con adapter LoRA realmente addestrati da ``SleepTrainer``.
"""
from __future__ import annotations

import json
import math
import shutil

import numpy as np
import pytest
import torch

from test_learning_common import make_tokenizer, rec, tiny_llama
from velmind.learning.corpus import AccumulatingCorpus, EpisodeRecord
from velmind.learning.generation import (
    AdapterStore,
    GenerationManager,
    Ledger,
    Mating,
    digest_records,
    episode_success,
    teaching_dataset,
    verify_ledger,
)
from velmind.learning.grounding import GroundingFilter
from velmind.learning.lora_merge import adapter_from_peft_model, attach_adapter, load_adapter
from velmind.learning.sleep import KIND_POLICY, ExampleConfig, LoraSpec, SleepTrainer, build_examples
from velmind.schema import GroundTruth

# --------------------------------------------------------------------------
# dati sintetici
# --------------------------------------------------------------------------


def agent_rec(agent, gen, n_words=6, t0=0, t1=3, **kw):
    """Record agente con ``n_words`` token (conteggio a parole) e parole uniche."""
    words = " ".join(f"a{gen}x{agent}x{k}" for k in range(n_words))
    return rec(agent=agent, lineage=agent, gen=gen, t0=t0, t1=t1, lines=[words], source="agent", **kw)


def world_rec(agent, gen, n_words=6, t0=0, t1=3):
    words = " ".join(f"w{gen}x{agent}x{k}" for k in range(n_words))
    return rec(agent=agent, lineage=agent, gen=gen, t0=t0, t1=t1, lines=[words], source="world")


def episodes_of(gen, agents, n_each=2, n_words=6):
    out = []
    for a in agents:
        for j in range(n_each):
            out.append(agent_rec(a, gen, n_words, t0=10 * j, t1=10 * j + 3))
            out.append(world_rec(a, gen, n_words, t0=10 * j, t1=10 * j + 3))
    return out


def fitness_of(agents, gen):
    # fitness distinte e deterministiche
    return {a: float((a * 7 + gen * 3) % 11) + a / 100.0 for a in agents}


def new_manager(tmp_path, name="m", seed=0, **kw):
    corpus_kw = kw.pop("corpus_kw", {})
    corpus = AccumulatingCorpus(tmp_path / name / "corpus", shard_max_records=5, **corpus_kw)
    return GenerationManager(tmp_path / name / "work", corpus, seed=seed, **kw)


def all_digests(corpus):
    return [r.digest() for r in corpus.iter_records()]


# --------------------------------------------------------------------------
# 1) accumulo
# --------------------------------------------------------------------------


def test_accumulation_never_loses_anything_across_generations(tmp_path):
    gm = new_manager(tmp_path)
    agents = list(range(8))
    seen_digests: list[str] = []
    shard_hashes: dict[str, str] = {}
    prev_tokens = 0
    for g in range(5):
        eps = episodes_of(g, agents)
        fit = fitness_of(agents, g)
        s = gm.close_generation(g, eps, fit, n_survivors=3)
        assert len(s.survivors) == 3
        digests = all_digests(gm.corpus)
        # tutto ciò che c'era prima c'è ancora, nello stesso ordine
        assert digests[: len(seen_digests)] == seen_digests
        seen_digests = digests
        # i file di shard delle generazioni passate non cambiano mai (byte-identici)
        for info in gm.corpus.shards():
            if info.file in shard_hashes:
                assert info.sha256 == shard_hashes[info.file]
            shard_hashes[info.file] = info.sha256
        gm.corpus.verify()
        tot = gm.corpus.stats()["n_tokens"]
        assert tot > prev_tokens and s.corpus_tokens_total == tot
        prev_tokens = tot
    assert gm.corpus.generations() == [0, 1, 2, 3, 4]
    # ogni generazione contribuisce sia testo del mondo (di tutti, 8 agenti x 2) sia degli agenti sopravvissuti (3 x 2)
    st = gm.corpus.stats()["generations"]
    for g in range(5):
        assert st[g]["world_tokens"] == 8 * 2 * 6
        assert st[g]["agent_tokens"] == 3 * 2 * 6
    assert verify_ledger(gm.ledger.path)


def test_close_generation_only_survivors_agent_text_and_anchor_from_all(tmp_path):
    gm = new_manager(tmp_path)
    agents = list(range(6))
    fit = {a: float(a) for a in agents}  # il migliore è 5
    s = gm.close_generation(0, episodes_of(0, agents), fit, n_survivors=2)
    assert s.survivors == [5, 4]
    ag = {r.agent_id for r in gm.corpus.iter_records(0, "agent")}
    wo = {r.agent_id for r in gm.corpus.iter_records(0, "world")}
    assert ag == {4, 5} and wo == set(agents)
    # con anchor_from_all=False anche il mondo è ristretto ai sopravvissuti
    gm2 = new_manager(tmp_path, "m2")
    gm2.close_generation(0, episodes_of(0, agents), fit, n_survivors=2, anchor_from_all=False)
    assert {r.agent_id for r in gm2.corpus.iter_records(0, "world")} == {4, 5}


def test_close_generation_applies_grounding_and_budget_priority_follows_fitness(tmp_path):
    gf = GroundingFilter(closed_relations={"at"})
    gf.add(GroundTruth(tick=0, facts=[("food", "at", "c1")]))
    gf.add(GroundTruth(tick=1, facts=[("food", "at", "c1")]))
    good = agent_rec(1, 0, t0=0, t1=1, claims=[("food", "at", "c1")], claim_ticks=[0])
    lie = rec(agent=2, lineage=2, gen=0, t0=0, t1=1, lines=["l"], decisions=[(0, "x y z")],
              claims=[("food", "at", "c9")], claim_ticks=[0])
    gm = new_manager(tmp_path, grounding=gf)
    s = gm.close_generation(0, [good, lie], {1: 1.0, 2: 2.0}, n_survivors=2)
    kept = {r.agent_id: r for r in gm.corpus.iter_records(0, "agent")}
    assert kept[1].claims == [("food", "at", "c1")]
    # la claim falsa (relazione chiusa) fa cadere la decisione al suo tick; la riga di osservazione resta, senza claim
    assert kept[2].decisions == [] and kept[2].claims == [] and kept[2].lines == ["l"]
    assert s.n_records_dropped_grounding == 0
    assert s.grounding["n_contradicted"] == 1 and s.grounding["n_grounded"] == 1
    # un record che il filtro non può tenere (frazione di claim vere sotto soglia) non entra nel corpus
    strict = GroundingFilter(closed_relations={"at"}, min_grounded_fraction=0.5)
    strict.extend([GroundTruth(tick=0, facts=[("food", "at", "c1")])])
    gm_s = new_manager(tmp_path, "ms", grounding=strict)
    s2 = gm_s.close_generation(0, [good, lie], {1: 1.0, 2: 2.0}, n_survivors=2)
    assert s2.n_records_dropped_grounding == 1 and [r.agent_id for r in gm_s.corpus.iter_records(0)] == [1]
    # budget per generazione: entrano prima i record dei più adatti
    gm_b = new_manager(tmp_path, "mb", corpus_kw={"token_budget_per_generation": 12})
    eps = [agent_rec(a, 0) for a in (1, 2, 3, 4)]
    fit = {1: 0.0, 2: 3.0, 3: 1.0, 4: 2.0}
    s = gm_b.close_generation(0, eps, fit, n_survivors=4)
    assert s.n_records_added == 2 and s.n_records_dropped_budget == 2
    assert [r.agent_id for r in gm_b.corpus.iter_records(0)] == [2, 4]


# --------------------------------------------------------------------------
# 2) mixture
# --------------------------------------------------------------------------


@pytest.fixture()
def populated(tmp_path):
    gm = new_manager(tmp_path, "pop")
    agents = list(range(8))
    for g in range(5):
        gm.close_generation(g, episodes_of(g, agents, n_each=6), fitness_of(agents, g), n_survivors=4)
    return gm


def realized_by_gen(sample, pool):
    """Token realizzati per generazione leggendo i record (non il report)."""
    out: dict[int, int] = {}
    for r in sample.records:
        if r.source == pool:
            out[r.generation] = out.get(r.generation, 0) + len(r.text().split())
    return out


@pytest.mark.parametrize("anchor_frac", [0.0, 0.3, 0.6, 1.0])
def test_mixture_respects_anchor_fraction(populated, anchor_frac):
    s = populated.build_pretraining_set(5, 6000, anchor_frac=anchor_frac)
    world = sum(realized_by_gen(s, "world").values())
    agent = sum(realized_by_gen(s, "agent").values())
    assert world + agent == s.report.n_tokens_realized
    assert abs(world / (world + agent) - anchor_frac) < 0.02
    assert s.report.anchor_frac_realized == pytest.approx(world / (world + agent))
    assert abs(s.report.n_tokens_realized - 6000) <= 5 * 2 * 6 * 2  # al più un record per cella di scarto


def test_mixture_respects_floor_for_old_generations_and_recency_weight(populated):
    n = 20000
    floor = 0.05
    # w_recent alto + decay forte: senza pavimento le vecchie quote sarebbero minuscole
    s = populated.build_pretraining_set(5, n, w_recent=0.9, floor_old=floor, anchor_frac=0.3, decay=0.1)
    for pool, frac in (("world", 0.3), ("agent", 0.7)):
        got = realized_by_gen(s, pool)
        assert set(got) == {0, 1, 2, 3, 4}  # nessuna generazione sparisce
        for g in (0, 1, 2, 3):
            assert got[g] >= floor * frac * n - 12, (pool, g, got)
        assert got[4] == max(got.values())
        # le quote realizzate seguono quelle dichiarate (water filling), a meno di un record per cella
        for g in range(5):
            assert got[g] / (frac * n) == pytest.approx(s.report.shares[g], abs=0.005)
    # water filling: le generazioni 0-2 (quota grezza < pavimento) stanno al pavimento; 3 e 4 si dividono
    # il resto 0.85 in proporzione alle quote grezze 0.09 : 0.9 (decay 0.1)
    assert [s.report.shares[g] for g in (0, 1, 2)] == pytest.approx([floor] * 3)
    assert s.report.shares[4] == pytest.approx(0.85 * 0.9 / (0.9 + 0.1 / (1 + 0.1 + 0.01 + 0.001)))
    assert s.report.shares[3] == pytest.approx(0.85 * (0.1 / 1.111) / (0.9 + 0.1 / 1.111))
    assert sum(s.report.shares.values()) == pytest.approx(1.0)
    assert min(s.report.shares[g] for g in range(4)) >= floor - 1e-12
    # senza pavimento e con decay forte le generazioni più vecchie vengono quasi azzerate:
    s0 = populated.build_pretraining_set(5, n, w_recent=0.9, floor_old=0.0, anchor_frac=0.3, decay=0.1)
    assert realized_by_gen(s0, "agent").get(0, 0) < floor * 0.7 * n / 4
    # pavimenti incompatibili: errore esplicito
    with pytest.raises(ValueError):
        populated.build_pretraining_set(5, 100, floor_old=0.3)


def test_mixture_is_deterministic_per_seed_and_generation(tmp_path):
    def run(seed, gen=5):
        gm = new_manager(tmp_path, f"s{seed}_{gen}_{len(list(tmp_path.iterdir()))}", seed=seed)
        for g in range(3):
            gm.close_generation(g, episodes_of(g, range(6), n_each=4), fitness_of(range(6), g), n_survivors=3)
        return digest_records(gm.build_pretraining_set(gen, 3000).records)

    assert run(1) == run(1)
    assert run(1) != run(2)
    assert run(1, 5) != run(1, 6)  # l'rng dipende anche dalla generazione


# --------------------------------------------------------------------------
# 3) selezione
# --------------------------------------------------------------------------


def test_truncation_selects_best_by_fitness_with_stable_ties(tmp_path):
    gm = new_manager(tmp_path)
    fit = {0: 1.0, 1: 5.0, 2: 3.0, 3: 5.0, 4: -2.0, 5: 4.0}
    assert gm.select_survivors(0, fit, n=3) == [1, 3, 5]  # parità: id minore prima
    assert gm.select_survivors(0, fit) == [1, 3, 5]  # frazione 0.5 di 6
    assert gm.select_survivors(0, fit, fraction=0.01) == [1]  # almeno uno
    assert gm.select_survivors(0, fit, n=100) == [1, 3, 5, 2, 0, 4]  # n oltre la popolazione
    assert gm.select_survivors(0, fit, n=5, min_fitness=3.5) == [1, 3, 5]  # soglia
    assert gm.select_survivors(0, fit, n=5, min_fitness=99.0) == [1]  # resta sempre il migliore
    assert gm.select_survivors(0, {7: 2.0}) == [7]
    with pytest.raises(ValueError):
        gm.select_survivors(0, {})
    with pytest.raises(ValueError):
        gm.select_survivors(0, fit, method="roulette")
    # il ledger registra la fitness dei sopravvissuti
    e = [x for x in gm.ledger.read() if x["kind"] == "select_survivors"][0]
    assert e["payload"]["survivors"] == [1, 3, 5] and e["payload"]["fitness"] == {"1": 5.0, "3": 5.0, "5": 4.0}


def test_softmax_selection_is_fitness_weighted_and_robust(tmp_path):
    gm = new_manager(tmp_path)
    fit = {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0}
    counts = {i: 0 for i in fit}
    trials = 600
    for g in range(trials):
        for i in gm.select_survivors(g, fit, n=1, method="softmax", temperature=1.0):
            counts[i] += 1
    p = np.exp(np.array([0, 1, 2, 3.0]))
    p /= p.sum()
    for i in fit:
        sd = math.sqrt(trials * p[i] * (1 - p[i]))
        assert abs(counts[i] - trials * p[i]) < 4 * sd + 1
    assert counts[3] > counts[2] > counts[1] > counts[0]
    # senza reinserimento: i sopravvissuti sono distinti e ordinati per fitness
    sel = gm.select_survivors(1, fit, n=3, method="softmax", temperature=1.0)
    assert len(set(sel)) == 3 and sel == sorted(sel, key=lambda i: (-fit[i], i))
    # stessa (seed, generazione): stessa scelta
    assert gm.select_survivors(9, fit, n=2, method="softmax") == gm.select_survivors(9, fit, n=2, method="softmax")
    # temperatura molto bassa o fitness molto distanti: la probabilità degli altri sottoflussa a 0
    # ma il numero richiesto di sopravvissuti deve essere comunque restituito
    wide = {0: 0.0, 1: 1e4, 2: 2e4, 3: 3e4, 4: 4e4}
    got = gm.select_survivors(3, wide, n=3, method="softmax", temperature=1.0)
    assert len(got) == 3 and got[0] == 4
    got = gm.select_survivors(4, fit, n=4, method="softmax", temperature=1e-6)
    assert sorted(got) == [0, 1, 2, 3]


# --------------------------------------------------------------------------
# 4) accoppiamenti
# --------------------------------------------------------------------------


def inclusion_probs(p):
    """P(individuo i tra i 2 genitori) con estrazione senza reinserimento pesata."""
    n = len(p)
    out = np.zeros(n)
    for i in range(n):
        out[i] = p[i] + sum(p[j] * p[i] / (1 - p[j]) for j in range(n) if j != i)
    return out


def test_plan_matings_weighted_by_fitness_rank(tmp_path):
    gm = new_manager(tmp_path)
    surv = [10, 11, 12, 13]
    fit = {10: 9.0, 11: 7.0, 12: 3.0, 13: 1.0}
    lin = {10: 100, 11: 101, 12: 102, 13: 103}
    N = 4000
    ms = gm.plan_matings(2, surv, fit, lin, N, first_child_lineage=500)
    assert [m.child_lineage for m in ms] == list(range(500, 500 + N))
    assert all(m.parent_a != m.parent_b for m in ms)
    assert all(m.parent_a in lin.values() and m.parent_b in lin.values() for m in ms)
    # pesi lineari sul rango: 4,3,2,1 -> p = .4,.3,.2,.1
    p = np.array([4, 3, 2, 1.0]) / 10
    pi = inclusion_probs(p)
    freq = {l: 0 for l in lin.values()}
    for m in ms:
        freq[m.parent_a] += 1
        freq[m.parent_b] += 1
    for k, l in enumerate(sorted(lin.values())):
        sd = math.sqrt(N * pi[k] * (1 - pi[k]))
        assert abs(freq[l] - N * pi[k]) < 5 * sd
    assert freq[100] > freq[101] > freq[102] > freq[103]
    # alpha = w_a/(w_a+w_b): con il rango, il genitore migliore pesa di più
    rank_w = {100: 4.0, 101: 3.0, 102: 2.0, 103: 1.0}
    for m in ms[:200]:
        assert m.alpha == pytest.approx(rank_w[m.parent_a] / (rank_w[m.parent_a] + rank_w[m.parent_b]))


def test_plan_matings_softmax_alpha_modes_and_edge_cases(tmp_path):
    gm = new_manager(tmp_path)
    fit = {1: 3.0, 2: 0.0, 3: -3.0}
    lin = {1: 11, 2: 12, 3: 13}
    ms = gm.plan_matings(0, [1, 2, 3], fit, lin, 3000, 0, method="softmax", temperature=1.0)
    w = np.exp(np.array([3.0, 0.0, -3.0]) - 3.0)
    p = w / w.sum()
    pi = inclusion_probs(p)
    freq = {11: 0, 12: 0, 13: 0}
    for m in ms:
        freq[m.parent_a] += 1
        freq[m.parent_b] += 1
    for k, l in enumerate((11, 12, 13)):
        sd = math.sqrt(3000 * pi[k] * (1 - pi[k]))
        assert abs(freq[l] - 3000 * pi[k]) < 5 * sd
    wl = {11: w[0], 12: w[1], 13: w[2]}
    assert all(m.alpha == pytest.approx(wl[m.parent_a] / (wl[m.parent_a] + wl[m.parent_b])) for m in ms[:100])
    # fitness molto distanti: p sottoflussa a 0 per tutti tranne il migliore, ma servono comunque due genitori distinti
    wide = {1: 0.0, 2: 5e3, 3: 1e4}
    wm = gm.plan_matings(0, [1, 2, 3], wide, lin, 10, 0, method="softmax", temperature=1.0)
    assert all(m.parent_a == 13 and m.parent_b == 12 and m.alpha == 1.0 for m in wm)  # il secondo è il migliore tra gli altri
    half = gm.plan_matings(0, [1, 2, 3], fit, lin, 20, 0, alpha_mode="half")
    assert {m.alpha for m in half} == {0.5}
    beta = gm.plan_matings(0, [1, 2, 3], fit, lin, 400, 0, alpha_mode="beta")
    al = np.array([m.alpha for m in beta])
    assert 0 < al.min() and al.max() < 1 and abs(al.mean() - 0.5) < 0.06 and al.std() > 0.15  # Beta(2,2): sd ~ 0.224
    # un solo sopravvissuto: cloni dello stesso lignaggio, alpha=1, lignaggi consecutivi
    one = gm.plan_matings(0, [2], fit, lin, 3, 40)
    assert one == [Mating(40, 12, 12, 1.0), Mating(41, 12, 12, 1.0), Mating(42, 12, 12, 1.0)]
    assert gm.plan_matings(0, [1, 2], fit, lin, 0, 0) == []
    # due sopravvissuti: i due genitori sono sempre loro
    two = gm.plan_matings(0, [1, 2], fit, lin, 50, 0)
    assert all({m.parent_a, m.parent_b} == {11, 12} for m in two)
    # la fitness non è usata: ordine dei sopravvissuti in ingresso irrilevante
    assert gm.plan_matings(5, [3, 1, 2], fit, lin, 30, 0) == gm.plan_matings(5, [1, 2, 3], fit, lin, 30, 0)
    with pytest.raises(ValueError):
        gm.plan_matings(0, [], fit, lin, 1, 0)
    with pytest.raises(ValueError):
        gm.plan_matings(0, [1], fit, lin, -1, 0)
    with pytest.raises(ValueError):
        gm.plan_matings(0, [1, 2], fit, lin, 1, 0, method="boh")
    with pytest.raises(ValueError):
        gm.plan_matings(0, [1, 2], fit, lin, 1, 0, alpha_mode="boh")


# --------------------------------------------------------------------------
# 5) adapter dei figli: end-to-end su modello tiny
# --------------------------------------------------------------------------

WORDS = ["ctx", "left", "right", "up", "down", ">", "o0", "o1"] + [f"a{g}x{a}x{k}" for g in range(6) for a in range(8) for k in range(6)]
TARGETS = ("q_proj", "v_proj", "down_proj")
RANK = 4


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer(WORDS)


def preference_records(good, bad, lineage, n=16):
    return [
        rec(agent=i, lineage=lineage, lines=["ctx"], decisions=[(0, good if i % 2 == 0 else bad)],
            rewards=[1.0 if i % 2 == 0 else -1.0], t0=0, t1=0)
        for i in range(n)
    ]


@pytest.fixture(scope="module")
def parent_dir(tok, tmp_path_factory):
    """Tre adapter genitori REALI addestrati per pochi passi con preferenze diverse."""
    root = tmp_path_factory.mktemp("parents")
    store = AdapterStore(root)
    model = tiny_llama(len(tok), seed=0, layers=2, hidden=48)
    tr = SleepTrainer(model, LoraSpec(r=RANK, alpha=2 * RANK, target_modules=TARGETS), lr=3e-3, seed=5)
    cfg = ExampleConfig(seq_len=16, decision_prefix="> ", pad_id=tok.pad_token_id, pack=False)
    prefs = {0: ("left", "right"), 1: ("right", "left"), 2: ("up", "down")}
    for lin, (g, b) in prefs.items():
        tr.ensure_adapter(f"l{lin}")
        ex = build_examples(preference_records(g, b, lin), tok, cfg)
        hist = tr.train(ex, steps=8, batch_size=8, seed=100 + lin)
        assert all(np.isfinite(h.loss) for h in hist)
        tr.save_adapter(f"l{lin}", store.path(0, lin))
    return root


def copy_parents(parent_dir, dst):
    shutil.copytree(parent_dir, dst / "adapters")
    return AdapterStore(dst / "adapters")


def delta_close(child, a, b, alpha, tol=1e-4):
    for m in a.modules():
        want = alpha * a.delta(m) + (1 - alpha) * b.delta(m)
        got = child.delta(m)
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < tol, m


def test_trained_parents_are_nontrivial(parent_dir):
    st = AdapterStore(parent_dir)
    a0, a1 = st.get(0, 0), st.get(0, 1)
    assert all(np.linalg.norm(a0.delta(m)) > 1e-3 for m in a0.modules())
    assert any(np.linalg.norm(a0.delta(m) - a1.delta(m)) > 1e-3 for m in a0.modules())


def test_bred_children_follow_the_indicated_parents(parent_dir, tok, tmp_path):
    store = copy_parents(parent_dir, tmp_path)
    corpus = AccumulatingCorpus(tmp_path / "corpus")
    gm = GenerationManager(tmp_path / "work", corpus, adapters=store, seed=3, lora_rank=2 * RANK)
    p0, p1, p2 = store.get(0, 0), store.get(0, 1), store.get(0, 2)
    ms = [Mating(10, 0, 2, 0.7), Mating(11, 2, 0, 0.3), Mating(12, 1, 1, 0.5), Mating(13, 1, 0, 1.0)]
    out = gm.breed_adapters(0, ms)
    assert [b.child_lineage for b in out] == [10, 11, 12, 13]
    for b in out:
        assert store.has(1, b.child_lineage) and b.path == str(store.path(1, b.child_lineage))
        assert b.weights_sha256 == store.weights_sha256(1, b.child_lineage)
        assert b.max_truncation_err < 1e-5  # rango 2r: la combinazione è esatta
    c10, c11, c12, c13 = (store.get(1, l) for l in (10, 11, 12, 13))
    delta_close(c10, p0, p2, 0.7)
    delta_close(c11, p2, p0, 0.3)  # (2, 0, .3) = (0, 2, .7): stesso ΔW
    delta_close(c10, p0, p2, 0.7)
    for m in p0.modules():
        assert np.linalg.norm(c10.delta(m) - c11.delta(m)) / np.linalg.norm(c10.delta(m)) < 1e-4
    delta_close(c12, p1, p1, 0.5)  # clone: ΔW identico al genitore
    delta_close(c13, p1, p0, 1.0)  # alpha=1: solo il primo genitore
    # un figlio di (0,2) NON è un figlio di (0,1)
    wrong = np.mean([np.linalg.norm(c10.delta(m) - (0.7 * p0.delta(m) + 0.3 * p1.delta(m))) for m in p0.modules()])
    assert wrong > 1e-3
    # i genitori non sono stati toccati
    for lin, ad in ((0, p0), (1, p1), (2, p2)):
        again = store.get(0, lin)
        for k in ad.tensors:
            np.testing.assert_array_equal(ad.tensors[k], again.tensors[k])
    # il ledger riporta gli stessi genitori, alpha e hash dei pesi dei file
    ev = [e for e in gm.ledger.read() if e["kind"] == "breed_adapters"][0]["payload"]["children"]
    assert [(c["child_lineage"], c["parent_a"], c["parent_b"], c["alpha"]) for c in ev] == [
        (10, 0, 2, 0.7), (11, 2, 0, 0.3), (12, 1, 1, 0.5), (13, 1, 0, 1.0)
    ]
    assert [c["weights_sha256"] for c in ev] == [b.weights_sha256 for b in out]


def test_bred_adapter_works_in_the_tiny_model_and_sits_between_parents(parent_dir, tok, tmp_path):
    store = copy_parents(parent_dir, tmp_path)
    gm = GenerationManager(tmp_path / "work", AccumulatingCorpus(tmp_path / "c"), adapters=store, lora_rank=2 * RANK)
    gm.breed_adapters(0, [Mating(10, 0, 1, 0.5)])
    ids = torch.randint(8, len(tok), (3, 10), generator=torch.Generator().manual_seed(0))

    def logits(lin, gen):
        m = attach_adapter(tiny_llama(len(tok), seed=0, layers=2, hidden=48), store.get(gen, lin), "x")
        m.eval()
        with torch.no_grad():
            return m(input_ids=ids).logits.double()

    la, lb, lc = logits(0, 0), logits(1, 0), logits(10, 1)
    dab = (la - lb).norm()
    assert dab > 1e-3 and (lc - la).norm() < dab and (lc - lb).norm() < dab
    # il formato su disco è PEFT standard
    from peft import PeftModel

    pm = PeftModel.from_pretrained(tiny_llama(len(tok), seed=0, layers=2, hidden=48), str(store.path(1, 10)))
    pm.eval()
    with torch.no_grad():
        assert torch.allclose(pm(input_ids=ids).logits.double(), lc, atol=1e-5)


def test_breeding_missing_parent_and_default_rank(parent_dir, tmp_path):
    store = copy_parents(parent_dir, tmp_path)
    gm = GenerationManager(tmp_path / "work", AccumulatingCorpus(tmp_path / "c"), adapters=store)
    with pytest.raises(FileNotFoundError):
        gm.breed_adapters(0, [Mating(10, 0, 77, 0.5)])
    (b,) = gm.breed_adapters(0, [Mating(10, 0, 1, 0.5)])
    assert store.get(1, 10).config["r"] == RANK  # rango dei genitori se non indicato
    # troncatura 2r -> r: errore dichiarato > 0 e coerente con il report
    assert b.max_truncation_err >= 0 and b.mean_truncation_err <= b.max_truncation_err + 1e-12
    # se ``generation`` non ha genitori: errore, non figli vuoti
    with pytest.raises(FileNotFoundError):
        gm.breed_adapters(3, [Mating(1, 0, 1, 0.5)])


def test_mutation_is_deterministic_and_independent_of_mating_order(parent_dir, tmp_path):
    ms = [Mating(10, 0, 1, 0.5), Mating(11, 1, 2, 0.4), Mating(12, 0, 2, 0.6)]

    def run(name, order, seed=7, sigma=0.05):
        d = tmp_path / name
        store = copy_parents(parent_dir, d)
        gm = GenerationManager(d / "work", AccumulatingCorpus(d / "c"), adapters=store, seed=seed, mutation_sigma=sigma)
        gm.breed_adapters(0, [ms[i] for i in order])
        return {l: store.weights_sha256(1, l) for l in (10, 11, 12)}

    a = run("a", [0, 1, 2])
    assert a == run("b", [2, 0, 1])  # l'ordine degli accoppiamenti non conta
    assert a != run("c", [0, 1, 2], seed=8)  # seed diverso, mutazioni diverse
    assert a != run("d", [0, 1, 2], sigma=0.0)  # la mutazione cambia davvero i pesi
    assert len(set(a.values())) == 3  # figli diversi tra loro (rng per lignaggio)


# --------------------------------------------------------------------------
# 6) ledger
# --------------------------------------------------------------------------


def full_cycle(parent_dir, root, seed):
    """Due generazioni complete: accumulo, mix, selezione, accoppiamenti, adapter."""
    store = copy_parents(parent_dir, root)
    gf = GroundingFilter(closed_relations={"at"})
    for t in range(4):
        gf.add(GroundTruth(tick=t, facts=[("food", "at", f"c{t}")]))
    corpus = AccumulatingCorpus(root / "corpus", shard_max_records=4)
    gm = GenerationManager(root / "work", corpus, grounding=gf, adapters=store, seed=seed, mutation_sigma=0.02, lora_rank=RANK)
    agents = [0, 1, 2]
    lin = {a: a for a in agents}  # generazione 0: lignaggio = id individuo
    next_lin = 3
    for g in range(2):
        eps = episodes_of(g, agents, n_each=3)
        fit = fitness_of(agents, g)
        s = gm.close_generation(g, eps, fit, n_survivors=2, method="softmax", temperature=2.0)
        gm.build_pretraining_set(g + 1, 400)
        ms = gm.plan_matings(g, s.survivors, fit, lin, 3, next_lin)
        gm.breed_adapters(g, ms)
        lin = {a: next_lin + a for a in agents}  # i figli (stessi id) ereditano i nuovi lignaggi
        next_lin += 3
    return gm


def test_ledger_is_byte_identical_for_same_seed_and_differs_otherwise(parent_dir, tmp_path):
    g1 = full_cycle(parent_dir, tmp_path / "r1", seed=42)
    g2 = full_cycle(parent_dir, tmp_path / "r2", seed=42)
    g3 = full_cycle(parent_dir, tmp_path / "r3", seed=43)
    b1, b2, b3 = (g.ledger.path.read_bytes() for g in (g1, g2, g3))
    assert b1 == b2 and len(b1) > 0
    assert b1 != b3
    kinds = [e["kind"] for e in g1.ledger.read()]
    assert kinds == ["select_survivors", "close_generation", "pretraining_mixture", "plan_matings", "breed_adapters"] * 2
    # nessun percorso assoluto né timestamp: il ledger non dipende da dove gira
    assert str(tmp_path).encode() not in b1
    # anche i pesi dei figli e il corpus sono identici
    for g, l in [(1, 3), (1, 4), (1, 5), (2, 6), (2, 7), (2, 8)]:
        assert g1.adapters.weights_sha256(g, l) == g2.adapters.weights_sha256(g, l)
    assert [s.sha256 for s in g1.corpus.shards()] == [s.sha256 for s in g2.corpus.shards()]
    # JSON canonico: ogni riga è già nella forma canonica
    for line in b1.decode().splitlines():
        d = json.loads(line)
        assert json.dumps(d, sort_keys=True, ensure_ascii=False, separators=(",", ":")) == line


def test_ledger_chain_detects_tampering_and_resumes(tmp_path):
    p = tmp_path / "l" / "ledger.jsonl"
    L = Ledger(p)
    for i in range(4):
        L.append("k", {"i": i, "x": np.float32(0.5), "ids": {3, 1, 2}, "a": np.arange(2)})
    assert L.verify() and verify_ledger(p)
    es = L.read()
    assert [e["seq"] for e in es] == [0, 1, 2, 3] and es[0]["prev"] == "0" * 64 and es[1]["prev"] == es[0]["hash"]
    assert es[0]["payload"]["ids"] == [1, 2, 3] and es[0]["payload"]["a"] == [0, 1]
    # riaprire continua la catena
    L2 = Ledger(p)
    e = L2.append("k", {"i": 4})
    assert e["seq"] == 4 and e["prev"] == es[3]["hash"] and verify_ledger(p)
    # alterazione del payload, cancellazione di una riga, riordino
    lines = p.read_text().splitlines()
    orig = p.read_text()
    p.write_text(orig.replace('"i":1', '"i":9'))
    assert not verify_ledger(p)
    p.write_text("\n".join(lines[:1] + lines[2:]) + "\n")
    assert not verify_ledger(p)
    p.write_text("\n".join([lines[1], lines[0]] + lines[2:]) + "\n")
    assert not verify_ledger(p)
    p.write_text(orig)
    assert verify_ledger(p)
    with pytest.raises(TypeError):
        L2.append("k", {"bad": object()})
    assert verify_ledger(p)  # un append fallito non corrompe il registro


# --------------------------------------------------------------------------
# 7) insegnamento alle larve
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tok_teach():
    words = ["o0", "o1", "say", "hello", "move", "left", "right"] + [f"d{i}" for i in range(20)] + [f"s{i}" for i in range(20)]
    return make_tokenizer(words)


def adult(agent, mean_reward, n_ticks=4, say=True, n_say=1, source="agent"):
    """Adulto con dialoghi (``say d<agent>``) e un'azione (``move s<agent>``); reward medio per tick dato."""
    decisions = [(t, f"say d{agent}") for t in range(n_say)] if say else []
    decisions.append((n_ticks - 1, f"move s{agent}"))
    return rec(
        agent=agent, lineage=agent, t0=0, t1=n_ticks - 1, lines=["o0"], decisions=decisions,
        rewards=[mean_reward] * n_ticks, source=source,
    )


def ids_words(tok, ex):
    inv = {v: k for k, v in tok.get_vocab().items()}
    return [[inv[i] for i in e.input_ids[: e.length].tolist()] for e in ex]


def policy_words(tok, ex):
    inv = {v: k for k, v in tok.get_vocab().items()}
    out = []
    for e in ex:
        out += [inv[int(i)] for i, k in zip(e.input_ids[: e.length], e.kind[: e.length]) if k == KIND_POLICY]
    return out


def test_teaching_picks_dialogues_of_highest_reward_adults(tok_teach):
    tok = tok_teach
    means = {a: m for a, m in zip(range(8), [0.1, 0.9, -0.5, 0.4, 2.0, 0.3, 1.5, 0.0])}
    adults = [adult(a, m) for a, m in means.items()]
    ex = teaching_dataset(adults, tok, top_frac=0.25, decision_filter=lambda s: s.startswith("say"))
    words = policy_words(tok, ex)
    # il quarto migliore: agenti 4 (2.0) e 6 (1.5)
    assert sorted(w for w in words if w.startswith("d")) == ["d4", "d6"]
    assert not any(w.startswith("s") and w[1:].isdigit() for w in words)  # le azioni non sono dialoghi: filtrate
    assert "say" in words  # il testo "say dN" è tutto policy
    # senza filtro entrano anche le azioni, sempre degli stessi due
    ex2 = teaching_dataset(adults, tok, top_frac=0.25)
    assert sorted(w for w in policy_words(tok, ex2) if w[0] in "ds" and w[1:].isdigit()) == ["d4", "d6", "s4", "s6"]
    # ``top_frac`` più grande: più adulti, sempre i migliori per primi
    ex3 = teaching_dataset(adults, tok, top_frac=0.5, decision_filter=lambda s: s.startswith("say"))
    assert sorted(w for w in policy_words(tok, ex3) if w.startswith("d")) == ["d1", "d4", "d6"][:0] + ["d1", "d3", "d4", "d6"]
    # almeno un episodio anche con top_frac minuscolo
    ex4 = teaching_dataset(adults, tok, top_frac=1e-6, decision_filter=lambda s: s.startswith("say"))
    assert [w for w in policy_words(tok, ex4) if w.startswith("d")] == ["d4"]
    # pesi di default uniformi (imitazione pura)
    for e in ex:
        w = e.weight[: e.length][e.kind[: e.length] == KIND_POLICY]
        assert (w == 1.0).all()


def test_teaching_success_is_reward_per_tick_and_ignores_world_and_short_dialogues(tok_teach):
    tok = tok_teach
    long_ep = adult(1, 1.0, n_ticks=10)  # totale 10, 1.0/tick
    short_ep = adult(2, 1.5, n_ticks=2)  # totale 3, 1.5/tick: vince per ricompensa media
    assert episode_success(short_ep) == 1.5 and episode_success(long_ep) == 1.0
    world = adult(3, 99.0, source="world")  # il testo del mondo non è un adulto che insegna
    mute = adult(4, 50.0, say=False)  # nessun dialogo: escluso dal filtro dei dialoghi
    flt = lambda s: s.startswith("say")  # noqa: E731
    ex = teaching_dataset([long_ep, short_ep, world, mute], tok, top_frac=0.5, decision_filter=flt)
    assert sorted(w for w in policy_words(tok, ex) if w[0] == "d") == ["d2"]
    # min_decisions: chi ha meno di 2 dialoghi non entra
    many = adult(5, 0.2, n_say=3, n_ticks=4)
    ex = teaching_dataset([long_ep, short_ep, many], tok, top_frac=1.0, min_decisions=2, decision_filter=flt)
    assert [w for w in policy_words(tok, ex) if w[0] == "d"] == ["d5"] * 3
    # nessun candidato: lista vuota; parametri non validi: errore
    assert teaching_dataset([world], tok) == []
    assert teaching_dataset([], tok) == []
    with pytest.raises(ValueError):
        teaching_dataset([long_ep], tok, top_frac=0.0)
    with pytest.raises(ValueError):
        teaching_dataset([long_ep], tok, top_frac=1.5)
    # parità di successo: ordine per agent_id (deterministico)
    tie = [adult(a, 1.0) for a in (7, 3, 5)]
    ex = teaching_dataset(tie, tok, top_frac=0.3, decision_filter=flt)
    assert sorted(w for w in policy_words(tok, ex) if w[0] == "d" and w[1:].isdigit()) == ["d3"]


def test_teaching_does_not_mutate_inputs_and_manager_logs_it(tok_teach, tmp_path):
    tok = tok_teach
    adults = [adult(a, float(a)) for a in range(4)]
    before = [a.digest() for a in adults]
    gm = new_manager(tmp_path)
    ex = gm.teaching_dataset(3, adults, tok, top_frac=0.5, decision_filter=lambda s: s.startswith("say"))
    assert [a.digest() for a in adults] == before  # i record originali non sono toccati dal filtro
    assert len(adults[3].decisions) == 2
    e = gm.ledger.read()[-1]
    assert e["kind"] == "teaching_dataset" and e["payload"]["n_examples"] == len(ex)
    assert e["payload"]["n_policy_tokens"] == sum(x.n_policy() for x in ex) > 0
    # il dataset è riproducibile bit a bit (stessa impronta nel ledger)
    gm2 = new_manager(tmp_path, "m2")
    gm2.teaching_dataset(3, adults, tok, top_frac=0.5, decision_filter=lambda s: s.startswith("say"))
    assert gm2.ledger.read()[-1]["payload"]["examples_sha256"] == e["payload"]["examples_sha256"]
    # ordina i candidati per il successo anche con cfg personalizzata (AWR consentito)
    ex_awr = gm.teaching_dataset(3, adults, tok, ExampleConfig(weighting="awr", seq_len=64, pad_id=0, pack=False), top_frac=1.0)
    assert len(ex_awr) == 4
