from __future__ import annotations

import gzip
import json
import stat
import sys
from pathlib import Path
from typing import Any


def ev(typ: str, t: int, gen: int = 0, **kw: Any) -> dict:
    return {"type": typ, "t": t, "gen": gen, **kw}


def gz_bytes(events: list[dict]) -> bytes:
    import io

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
        for e in events:
            g.write((json.dumps(e) + "\n").encode())
    return buf.getvalue()


def write_run(d: Path, events: list[dict], status: str = "complete", truncate: float = 1.0, shard: str = "000000.jsonl.gz",
              manifest: dict | None = None) -> Path:
    (d / "events").mkdir(parents=True, exist_ok=True)
    raw = gz_bytes(events)
    (d / "events" / shard).write_bytes(raw[: int(len(raw) * truncate)] if truncate < 1.0 else raw)
    m = {"schema_version": "1.0", "status": status, "created_unix": 1.0e9, "experiment": "exp", "condition": "core",
         "seed_index": 0, "seed": 1}
    m.update(manifest or {})
    (d / "manifest.json").write_text(json.dumps(m))
    return d


def small_world(n_agents: int = 6, ticks: int = 400) -> list[dict]:
    out = []
    for a in range(n_agents):
        out.append(ev("birth", 0, 0, agent=a, parents=[], lineage=a % 2, pos=[10 + a, 20 + a]))
    for t in range(1, ticks + 1):
        if t % 64 == 0:
            out.append(ev("census", t, 0, n_alive=n_agents - (1 if t > 200 else 0)))
        if t % 8 == 0:
            for a in range(n_agents):
                out.append(ev("state", t, 0, agent=a, energy=1.0 - t / 1000, integrity=1.0, pain=0.1 * (a % 3), pleasure=0.2,
                              reward=0.0, pos=[10 + a, 20 + a]))
    out.append(ev("death", 201, 0, agent=0, cause="starvation", age_ticks=201))
    out.append(ev("interaction", 5, 0, kind="gift", src=1, dst=2))
    out.append(ev("interaction", 6, 0, kind="attack", src=1, dst=2))
    return out


def fake_kaggle(bin_dir: Path, list_csv: str, statuses: dict[str, str], fail: str | None = None, output_log: Path | None = None) -> Path:
    """Crea un eseguibile `kaggle` finto (python) che risponde a list/status/output e registra le chiamate."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "kaggle"
    log = output_log or (bin_dir / "calls.log")
    script.write_text(f"""#!{sys.executable}
import sys, json, os
args = sys.argv[1:]
open({str(log)!r}, "a").write(" ".join(args) + "\\n")
FAIL = {fail!r}
if FAIL:
    sys.stderr.write(FAIL + "\\n"); sys.exit(1)
if args[:2] == ["kernels", "list"]:
    sys.stdout.write({list_csv!r})
elif args[:2] == ["kernels", "status"]:
    ref = args[2]
    st = {statuses!r}.get(ref, "complete")
    sys.stdout.write(f'{{ref}} has status "KernelWorkerStatus.{{st.upper()}}"\\n')
elif args[:2] == ["kernels", "output"]:
    out = args[args.index("-p") + 1]
    os.makedirs(out + "/vel_results", exist_ok=True)
    open(out + "/vel_results/summary.json", "w").write(json.dumps({{"selfcheck": {{"ok": True}}}}))
else:
    sys.exit(2)
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script
