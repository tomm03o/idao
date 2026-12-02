"""Reproducible run registry: every experiment gets a folder with its config, code version, metrics and
artifacts, and one line in results/runs/index.jsonl.

    with Run("rl_r16_kg", config=vars(args)) as run:
        ...
        run.log(step=10, reward=1.2)      # appended to metrics.jsonl
        run.summary(test_reward=2.9)      # final metrics (summary.json)
        run.artifact("adapter.pt")        # path inside the run folder
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

from cg.paths import MODEL_DIR, RESULTS

RUNS = RESULTS / "runs"


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).parent, timeout=10).stdout.strip()
    except Exception:
        return ""


def _model_fingerprint() -> str:
    idx = MODEL_DIR / "model.safetensors.index.json"
    if not idx.exists():
        return "missing"
    import hashlib

    return hashlib.sha256(idx.read_bytes()).hexdigest()[:16]


class Run:
    def __init__(self, name: str, config: dict | None = None):
        self.name = name
        self.id = time.strftime("%Y%m%d-%H%M%S") + "_" + name
        self.dir = RUNS / self.id
        self.config = config or {}
        self._summary: dict = {}
        self.t0 = time.time()

    def __enter__(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {"id": self.id, "name": self.name, "config": self.config,
                "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
                "model_index_sha": _model_fingerprint(), "python": platform.python_version(),
                "host": platform.node(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (self.dir / "config.json").write_text(json.dumps(meta, indent=1, default=str))
        self._metrics = open(self.dir / "metrics.jsonl", "a")
        return self

    def log(self, **kv):
        kv.setdefault("t", round(time.time() - self.t0, 2))
        self._metrics.write(json.dumps(kv, default=float) + "\n")
        self._metrics.flush()

    def summary(self, **kv):
        self._summary.update(kv)

    def artifact(self, rel: str) -> Path:
        return self.dir / rel

    def __exit__(self, exc_type, exc, tb):
        self._metrics.close()
        status = "ok" if exc is None else f"error: {exc_type.__name__}: {exc}"
        self._summary.update(status=status, seconds=round(time.time() - self.t0, 1))
        (self.dir / "summary.json").write_text(json.dumps(self._summary, indent=1, default=float))
        with open(RUNS / "index.jsonl", "a") as f:
            f.write(json.dumps({"id": self.id, "name": self.name, **self._summary}, default=float) + "\n")
        return False


def list_runs(limit: int = 30) -> list[dict]:
    f = RUNS / "index.jsonl"
    if not f.exists():
        return []
    return [json.loads(x) for x in f.read_text().splitlines()[-limit:]]
