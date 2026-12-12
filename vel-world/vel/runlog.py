"""Scrittura degli eventi del simulatore (schema eventi v1.0 del thread esperimenti).

Un evento è un dict JSON con `type`, `t`, `gen` più i campi del tipo. Il writer
produce `events.jsonl` e un `manifest.json` con seed e configurazione completa,
così lo stesso seed riproduce lo stesso mondo tra condizioni (disegno appaiato).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class JsonlWriter:
    def __init__(self, run_dir: str | os.PathLike, manifest: dict[str, Any]):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        self._f = open(self.dir / "events.jsonl", "w", buffering=1 << 20)
        self.count = 0

    def __call__(self, event: dict[str, Any]) -> None:
        self._f.write(json.dumps(event, separators=(",", ":")) + "\n")
        self.count += 1

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
