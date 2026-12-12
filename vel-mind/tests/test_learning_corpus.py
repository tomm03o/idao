import gzip
import json

import numpy as np
import pytest

from test_learning_common import rec
from velmind.learning.corpus import (
    AccumulatingCorpus,
    CorpusWriter,
    EpisodeRecord,
    collapse_report,
    generation_shares,
    kl_divergence,
    read_manifest,
    tail_mass,
    tail_preservation,
    tail_types,
    type_token_retention,
    unigram_counts,
)


def mk(gen, i, source="agent", n_words=6, vocab="w"):
    words = " ".join(f"{vocab}{gen}_{i}_{k}" for k in range(n_words))
    return rec(agent=i, gen=gen, t0=0, t1=1, lines=[words], source=source)


def test_record_roundtrip_and_defaults():
    r = rec(t0=5, t1=8, lines=["a", "b", "c"], decisions=[(6, "x"), (5, "y")], rewards=[0.1, 0.2], claims=[("s", "r", "o")])
    assert r.line_ticks == [5, 6, 7]
    r2 = EpisodeRecord.from_json(json.loads(json.dumps(r.to_json())))
    assert r2 == r and r2.digest() == r.digest()
    # timeline: osservazioni prima delle decisioni a pari tick, ordine per tick
    tl = r.timeline()
    assert [(t, k) for t, k, _ in tl] == [(5, "obs"), (5, "act"), (6, "obs"), (6, "act"), (7, "obs")]
    assert r.reward_at(6) == 0.2 and r.reward_at(99) == 0.0
    with pytest.raises(ValueError):
        rec(source="boh")
    with pytest.raises(ValueError):
        rec(t0=3, t1=1)


def test_writer_shards_manifest_and_stale_part_recovery(tmp_path):
    root = tmp_path / "c"
    root.mkdir()
    (root / "shard-g0000-00000.jsonl.gz.part").write_bytes(b"junk")  # crollo simulato
    with CorpusWriter(root, shard_max_records=3) as w:
        for i in range(7):
            w.write(mk(0, i))
    assert not list(root.glob("*.part"))
    sh = read_manifest(root)
    assert [s.n_records for s in sh] == [3, 3, 1]
    assert sum(sum(s.tokens) for s in sh) == sum(s.n_tokens for s in sh) == 7 * 6
    # append: nuovo writer continua l'indice degli shard senza toccare i vecchi
    with CorpusWriter(root, shard_max_records=3) as w:
        w.write(mk(0, 99))
    sh2 = read_manifest(root)
    assert [s.file for s in sh2[:3]] == [s.file for s in sh] and len(sh2) == 4
    corp = AccumulatingCorpus(root)
    corp.verify()
    got = list(corp.iter_records(0))
    assert len(got) == 8 and got[-1].agent_id == 99


def test_gzip_is_byte_reproducible(tmp_path):
    for d in ("a", "b"):
        with CorpusWriter(tmp_path / d, shard_max_records=10) as w:
            for i in range(5):
                w.write(mk(1, i))
    fa = (tmp_path / "a" / "shard-g0001-00000.jsonl.gz").read_bytes()
    fb = (tmp_path / "b" / "shard-g0001-00000.jsonl.gz").read_bytes()
    assert fa == fb


def test_accumulation_never_loses_and_budget(tmp_path):
    corp = AccumulatingCorpus(tmp_path / "c", shard_max_records=4, token_budget_per_generation=30)
    r0 = corp.add_generation(0, [mk(0, i) for i in range(10)])
    assert r0.tokens_added == 30 and r0.n_added == 5 and r0.n_dropped_budget == 5
    before = list(corp.iter_records(0))
    corp.add_generation(1, [mk(1, i) for i in range(3)])
    corp.add_generation(2, [mk(2, i) for i in range(3)])
    assert corp.generations() == [0, 1, 2]
    assert list(corp.iter_records(0)) == before  # generazione 0 intatta
    # il budget è cumulativo per generazione, anche su chiamate successive
    r = corp.add_generation(0, [mk(0, 50)])
    assert r.n_added == 0 and r.n_dropped_budget == 1
    st = corp.stats()
    assert st["generations"][0]["n_tokens"] == 30
    assert st["n_records"] == 5 + 3 + 3


def test_generation_shares_floor_and_normalization():
    s = generation_shares([0, 1, 2, 3], w_recent=0.7, floor_old=0.1)
    assert abs(sum(s.values()) - 1) < 1e-12
    assert all(s[g] >= 0.1 - 1e-12 for g in (0, 1, 2))
    assert s[3] > s[2] > s[1] >= s[0]
    s2 = generation_shares([0, 1, 2, 3], w_recent=1.0, floor_old=0.05)  # le vecchie vengono alzate al pavimento
    assert all(abs(s2[g] - 0.05) < 1e-12 for g in (0, 1, 2)) and abs(s2[3] - 0.85) < 1e-12
    assert generation_shares([7], 0.3, 0.1) == {7: 1.0}
    with pytest.raises(ValueError):
        generation_shares([0, 1, 2], 0.5, 0.6)


def _filled(tmp_path, gens=4, per=40):
    corp = AccumulatingCorpus(tmp_path / "c", shard_max_records=16)
    for g in range(gens):
        recs = [mk(g, i, "agent") for i in range(per)] + [mk(g, 1000 + i, "world") for i in range(per)]
        corp.add_generation(g, recs)
    return corp


def test_mixture_respects_floors_anchor_and_old_generations(tmp_path):
    corp = _filled(tmp_path)
    rng = np.random.default_rng(0)
    out = corp.sample_mixture(rng, n_tokens=4000, w_recent=0.6, floor_old=0.1, anchor_frac=0.25)
    rep = out.report
    assert abs(rep.n_tokens_realized - 4000) < 4 * 6 * 2  # sfora al più di un record per cella
    # ogni generazione passata è presente e sopra il pavimento in ciascun pool
    for pool in ("world", "agent"):
        tot = sum(rep.realized[pool].values())
        for g in range(4):
            assert rep.realized[pool].get(g, 0) / tot >= 0.1 - 0.02, (pool, g)
    assert abs(rep.anchor_frac_realized - 0.25) < 0.02
    gens_seen = {r.generation for r in out.records}
    assert gens_seen == {0, 1, 2, 3}
    # la più recente pesa di più
    assert rep.realized["agent"][3] > rep.realized["agent"][0]


def test_mixture_deterministic_and_cycles_without_duplicates_first(tmp_path):
    corp = _filled(tmp_path, gens=2, per=10)
    a = corp.sample_mixture(np.random.default_rng(5), 200, 0.5, 0.2, 0.5)
    b = corp.sample_mixture(np.random.default_rng(5), 200, 0.5, 0.2, 0.5)
    assert [r.digest() for r in a.records] == [r.digest() for r in b.records]
    # richiesta molto più grande del corpus: nessun errore, duplicazione >1 riportata
    big = corp.sample_mixture(np.random.default_rng(1), 5000, 0.5, 0.2, 0.5)
    assert big.report.duplication["agent"] > 1.0 and big.report.n_tokens_realized >= 5000


def test_mixture_with_single_pool(tmp_path):
    corp = AccumulatingCorpus(tmp_path / "c")
    corp.add_generation(0, [mk(0, i, "agent") for i in range(5)])
    corp.add_generation(1, [mk(1, i, "agent") for i in range(5)])
    out = corp.sample_mixture(np.random.default_rng(0), 100, 0.5, 0.2, anchor_frac=0.5)
    assert out.report.anchor_frac_realized == 0.0 and out.report.n_tokens_realized >= 100
    assert all(r.source == "agent" for r in out.records)


def test_empty_corpus_errors(tmp_path):
    with pytest.raises(ValueError):
        AccumulatingCorpus(tmp_path / "c").sample_mixture(np.random.default_rng(0), 10)


# ---- metriche di collasso ------------------------------------------------------
def zipf_records(n_types, n_tokens, seed, prefix="t"):
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, n_types + 1)
    p /= p.sum()
    toks = rng.choice(n_types, size=n_tokens, p=p)
    recs = []
    for k in range(0, n_tokens, 20):
        recs.append(rec(lines=[" ".join(f"{prefix}{t}" for t in toks[k : k + 20])]))
    return recs


def test_tail_functions_exact():
    counts = {"a": 100, "b": 50, "c": 1, "d": 1}
    assert tail_types(counts, 0.5) == ["c", "d"]
    assert abs(tail_mass(counts, 0.5) - 2 / 152) < 1e-12
    assert tail_preservation(counts, counts, 0.5) == pytest.approx(1.0)
    new = {"a": 100, "b": 50}
    assert tail_preservation(counts, new, 0.5) == 0.0
    assert type_token_retention(counts, new) == 0.5
    assert kl_divergence(counts, counts) == pytest.approx(0.0, abs=1e-12)
    assert kl_divergence(counts, new) > 0.0


def test_collapse_report_detects_tail_loss_but_not_fresh_sample():
    a = zipf_records(300, 20000, seed=0)
    same = zipf_records(300, 20000, seed=1)  # nuovo campione dalla stessa distribuzione
    # simulazione di collasso: la generazione B riscrive A "troncando" la coda (top-60 tipi)
    ua = unigram_counts(a)
    keep = {t for t, _ in ua.most_common(60)}
    collapsed = [rec(lines=[" ".join(w for w in r.lines[0].split() if w in keep)]) for r in zipf_records(300, 20000, seed=2)]
    ok = collapse_report(a, same, q=0.5)
    bad = collapse_report(a, collapsed, q=0.5)
    assert bad["tail_preservation_uni"] < 0.2 < ok["tail_preservation_uni"]
    assert bad["type_retention_uni"] < ok["type_retention_uni"]
    assert bad["kl_ab_uni"] > 5 * ok["kl_ab_uni"]
    assert bad["entropy_b_uni"] < ok["entropy_b_uni"]
    assert bad["tail_preservation_bi"] < ok["tail_preservation_bi"]
