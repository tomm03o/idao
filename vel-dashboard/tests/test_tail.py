import gzip
import json

from helpers import ev, gz_bytes
from veldash.tail import EventStream, tail_text


def events(n, base=0):
    return [ev("state", base + i, 0, agent=i % 3, energy=0.5, integrity=1, pain=0, pleasure=0, reward=0) for i in range(n)]


def test_truncated_gz_is_read_incrementally_without_errors(tmp_path):
    raw = gz_bytes(events(5000))
    (tmp_path / "events").mkdir()
    f = tmp_path / "events" / "000000.jsonl.gz"
    st = EventStream(tmp_path)
    got = []
    for frac in (0.1, 0.35, 0.7, 1.0):
        f.write_bytes(raw[: int(len(raw) * frac)])
        got += list(st.poll())
        assert not st.errors
    ts = [e["t"] for e in got]
    assert ts == list(range(5000)), "nessun evento perso ne' duplicato"
    assert st.bad_lines == 0
    assert list(st.poll()) == []


def test_plain_jsonl_partial_last_line(tmp_path):
    f = tmp_path / "events.jsonl"
    lines = [json.dumps(e) for e in events(10)]
    f.write_text("\n".join(lines[:5]) + "\n" + lines[5][:20])
    st = EventStream(tmp_path)
    assert len(list(st.poll())) == 5
    f.write_text("\n".join(lines) + "\n")
    assert [e["t"] for e in st.poll()] == [5, 6, 7, 8, 9]


def test_rewritten_run_requests_reset(tmp_path):
    (tmp_path / "events").mkdir()
    f = tmp_path / "events" / "000000.jsonl.gz"
    f.write_bytes(gz_bytes(events(200)))
    st = EventStream(tmp_path)
    assert len(list(st.poll())) == 200
    assert not st.reset_needed()
    f.write_bytes(gz_bytes(events(20)))  # run rilanciato nella stessa cartella
    assert st.reset_needed()


def test_multi_member_gzip_and_bad_lines(tmp_path):
    (tmp_path / "events").mkdir()
    f = tmp_path / "events" / "000000.jsonl.gz"
    f.write_bytes(gz_bytes(events(3)) + gz_bytes(events(2, base=100)) + gzip.compress(b"not json\n[1,2]\n"))
    st = EventStream(tmp_path)
    assert [e["t"] for e in st.poll()] == [0, 1, 2, 100, 101]
    assert st.bad_lines == 2


def test_tail_text(tmp_path):
    p = tmp_path / "a.log"
    p.write_text("\n".join(f"riga {i}" for i in range(5000)))
    txt, size, trunc = tail_text(p, 1000)
    assert trunc and txt.endswith("riga 4999") and txt.startswith("riga ")
