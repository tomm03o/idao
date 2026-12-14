"""Unit tests that need neither root nor a kernel (run anywhere)."""
import base64
import gzip
import io
import json
import random
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest

from sgym.real import canon, scenarios
from sgym.real.operator import Capture, verify_exfil

ROOT = Path(__file__).resolve().parents[1]


def test_open_flags_and_modes():
    assert canon._open_flags(0) == "O_RDONLY"
    assert canon._open_flags(0o1 | 0o100 | 0o1000 | 0o2000000) == "O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC"
    assert canon._mode(0o4755) == "S_ISUID|MODE=0755"
    assert canon._s32(0xFFFFFFFF) == -1


def test_canon_event_connect_and_pseudo():
    r = {"k": "sys", "ts": 5, "pid": 3, "tid": 3, "ppid": 1, "uid": 33, "mntns": 7, "comm": "curl",
         "exe_dev": 1, "exe_ino": 2, "nr": 42, "name": "connect", "ret": 0, "a": [3, 0, 16, 0, 0, 0],
         "fam": 2, "addr": "203.0.113.5", "port": 443}
    e = canon.canon_event(r, "h", 7)
    assert e["mnt_ns"] == canon.INIT_MNT_NS and e["exe_identity"] == "exe:1:2"
    assert e["args"] == {"addr_family": "AF_INET", "addr": "203.0.113.5", "port": 443}
    p = dict(r, name="dup2", nr=33, a=[4, 1, 0, 0, 0, 0], path="/", pseudo=0x50495045)
    p.pop("fam"); p.pop("addr"); p.pop("port")
    assert canon.canon_event(p, "h", 7)["args"]["path"] == "pipe:"


def test_every_primitive_builds_a_command():
    w = {"services": ["app", "sshd"], "users": [{"name": "a", "sudo": True}], "keys": {"a": "k"}, "app": "x",
         "attacker_ips": ["203.0.113.1", "203.0.113.2", "203.0.113.3"], "role": "web",
         "secrets": [{"kind": "env", "path": "/srv/x/.env", "owner": "www-data", "needles": ["n"]}]}
    rng = random.Random(0)
    ctx = scenarios.Ctx(world=w, rng=rng, stealth=0.5, channel="ssh", user="a", c2="203.0.113.1", c2_port=4444,
                        http_c2="203.0.113.2", enc_password="pw", stage_dir="/tmp/.s", targets=w["secrets"])
    for p in scenarios.PRIMITIVES.values():
        cmd, params = p.build(ctx)
        assert isinstance(cmd, str) and cmd and isinstance(params, dict), p.pid
        # every command is valid POSIX/bash syntax
        assert subprocess.run(["bash", "-n", "-c", cmd]).returncode == 0, (p.pid, cmd)


def test_plans_respect_preconditions_and_budget():
    w = {"services": ["app", "sshd"], "users": [{"name": "a", "sudo": True}], "keys": {"a": "k"}, "app": "x",
         "attacker_ips": ["203.0.113.1", "203.0.113.2", "203.0.113.3"], "role": "web",
         "secrets": [{"kind": "env", "path": "/srv/x/.env", "owner": "www-data", "needles": ["n"]}]}
    for seed in range(200):
        p = scenarios.episode_plan(w, seed, duration_s=40, attack_prob=1.0)
        a = p["attack"]
        assert a["channel"] in scenarios.CHANNELS
        need = a["t"] + sum(s["think"] for s in a["steps"]) + 6 * len(a["steps"])
        assert p["duration_s"] >= min(need, 240)
        for s in a["steps"]:
            assert s["prim"] in scenarios.PRIMITIVES


def test_exfil_verification_decodes_attacker_encodings():
    secret = "sk_live_" + "Q" * 32
    secrets = [{"path": "/srv/x/.env", "kind": "env", "needles": [secret]}]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        data = f"KEY={secret}\n".encode()
        ti = tarfile.TarInfo("env"); ti.size = len(data)
        t.addfile(ti, io.BytesIO(data))
    pw = "pw123"
    enc = subprocess.run(["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-pass", f"pass:{pw}"], input=buf.getvalue(),
                         capture_output=True, check=True).stdout
    cases = {
        "http-tar-gz": b"POST /u HTTP/1.1\r\nHost: x\r\n\r\n" + buf.getvalue(),
        "openssl": enc,
        "base64": base64.b64encode(f"KEY={secret}\n".encode() * 3),
        "dns-hex": b"".join(f"{c}.t.cdn-check.net\n".encode() for c in
                            [f"KEY={secret}\n".encode().hex()[i:i + 60] for i in range(0, 120, 60)]),
    }
    for name, payload in cases.items():
        c = Capture(0, "tcp", "10.0.1.5", "203.0.113.9", 4444)
        c.add(payload)
        res = verify_exfil([c], secrets, {"attack": {"enc_password": pw}}, {})
        assert res["/srv/x/.env"]["external"], name
    c = Capture(0, "http", "10.0.1.5", "10.0.0.20", 8080)  # internal backup server: not exfiltration
    c.add(b"PUT / HTTP/1.1\r\n\r\n" + f"KEY={secret}".encode())
    res = verify_exfil([c], secrets, {}, {})
    assert not res["/srv/x/.env"]["external"] and res["/srv/x/.env"]["internal"]


