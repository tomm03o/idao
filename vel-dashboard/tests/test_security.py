import json
import os
import threading
import urllib.error
import urllib.request

import pytest

from helpers import small_world, write_run
from veldash.app import App
from veldash.cli import main as cli_main
from veldash.config import Settings
from veldash.files import FileError, Files
from veldash.server import serve
from veldash.util import scrub


def settings(tmp_path, **kw):
    return Settings(roots=[tmp_path / "runs"], cache_dir=tmp_path / "cache", kaggle=False, port=0, **kw)


def test_scrub_removes_credentials():
    t = "boom KGAT_abcdef1234567890 and Authorization: Bearer abcdef123456 api_key=sk-abcdefghijklmnop1234 ghp_" + "a" * 30
    out = scrub(t)
    assert "KGAT_abcdef" not in out and "abcdef123456" not in out and "sk-abcdef" not in out and "ghp_a" not in out


def test_scrub_removes_env_secret_values(monkeypatch):
    monkeypatch.setenv("KAGGLE_KEY", "supersecretvalue123")
    assert "supersecretvalue123" not in scrub("errore con supersecretvalue123 dentro")


def test_files_confined_and_secrets_hidden(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    (root / "ok.log").write_text("ciao")
    (root / "access_token").write_text("KGAT_" + "x" * 30)
    (root / ".kaggle").mkdir()
    (root / ".kaggle" / "kaggle.json").write_text("{}")
    (tmp_path / "outside.txt").write_text("fuori")
    os.symlink(tmp_path / "outside.txt", root / "link.txt")
    f = Files(settings(tmp_path))
    sid = next(iter(f.sources))
    assert f.read(sid, "ok.log")["text"] == "ciao"
    for bad in ("../outside.txt", "access_token", ".kaggle/kaggle.json", "link.txt", "..\\outside.txt"):
        with pytest.raises(FileError):
            f.read(sid, bad)
    names = [e["name"] for e in f.list_dir(sid, "")["entries"]]
    assert "access_token" not in names and ".kaggle" not in [n for n in names if n == ".kaggle/kaggle.json"]


def test_log_text_is_scrubbed(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    (root / "a.log").write_text("token KGAT_" + "z" * 20 + " fine")
    f = Files(settings(tmp_path))
    sid = next(iter(f.sources))
    assert "KGAT_" not in f.read(sid, "a.log")["text"]


@pytest.fixture
def live_server(tmp_path):
    write_run(tmp_path / "runs" / "exp" / "core" / "seed_000", small_world(ticks=100))
    s = settings(tmp_path)
    app = App(s)
    app.reg.scan()
    for h in app.reg.runs():
        h.advance(10, None)
    srv = serve(app, s)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}", port
    srv.shutdown()
    srv.server_close()
    app.close()


def get(url, headers=None, method="GET"):
    req = urllib.request.Request(url, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_server_serves_ui_and_api_read_only(live_server):
    base, port = live_server
    st, hd, body = get(base + "/")
    assert st == 200 and b"Vel" in body and "default-src 'self'" in hd["Content-Security-Policy"]
    for p in ("/app.js", "/charts.js", "/style.css"):
        assert get(base + p)[0] == 200
    st, _, body = get(base + "/api/overview")
    d = json.loads(body)
    assert st == 200 and d["counters"]["n_runs"] == 1
    assert get(base + "/api/runs", method="POST")[0] == 405
    assert get(base + "/api/nope")[0] == 404
    assert get(base + "/../../etc/passwd")[0] == 404
    assert get(base + "/api/files/read?s=s0&p=..%2F..%2Fetc%2Fpasswd")[0] == 403


def test_server_rejects_foreign_host_header(live_server):
    base, port = live_server
    assert get(base + "/api/meta", headers={"Host": "evil.example.com"})[0] == 403
    assert get(base + "/api/meta", headers={"Host": f"localhost:{port}"})[0] == 200


def test_run_endpoint_returns_snapshot_and_unknown_run_404(live_server):
    base, _ = live_server
    rid = json.loads(get(base + "/api/runs")[2])["runs"][0]["id"]
    d = json.loads(get(base + f"/api/runs/{rid}")[2])
    assert d["snapshot"]["population"]["births"] == 6 and d["summary"]["status"] == "complete"
    assert get(base + "/api/runs/zzzz")[0] == 404


def test_cli_refuses_non_loopback_without_flag(capsys):
    assert cli_main(["--host", "0.0.0.0", "--no-kaggle"]) == 2


def test_jsonl_reader_tolerates_truncated_gz(tmp_path):
    from helpers import gz_bytes, ev

    root = tmp_path / "runs"
    root.mkdir()
    raw = gz_bytes([ev("x", i, 0, loss=1.0 / (i + 1)) for i in range(3000)])
    (root / "curve.jsonl.gz").write_bytes(raw[: len(raw) // 2])
    f = Files(settings(tmp_path))
    sid = next(iter(f.sources))
    d = f.read(sid, "curve.jsonl.gz")
    assert d["jsonl"] and d["n_rows"] > 100 and "loss" in d["columns"]
