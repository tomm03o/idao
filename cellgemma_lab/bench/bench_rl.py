"""Benchmark RL adapters against CellGemma on the RL TEST split only (perturbations never used in training).

Runs B1-B7 of bench/suite.py for: CellGemma dense read-out, each adapter in results/rl/*/adapter_best.pt,
and the shuffled-perturbation negative control. Writes results/bench/leaderboard_rl_test.{json,md}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.suite import BenchData, CachedReadoutSystem, ShuffledSystem, run_system, to_markdown  # noqa: E402
from cg.paths import RESULTS  # noqa: E402
from rl.adapter_system import AdapterSystem  # noqa: E402
from rl.train_continuous import split_of  # noqa: E402


def main():
    base = CachedReadoutSystem("k562")
    test = [p for p in base.perts() if split_of(p) == "test"]
    data = BenchData("k562", perts=test)
    systems = [base]
    for ck in sorted((RESULTS / "rl").glob("*/adapter_best.pt")):
        systems.append(AdapterSystem(ck, name=f"rl_{ck.parent.name}"))
    systems.append(ShuffledSystem(base, test))
    board = {"n_perturbations": len(test), "split": "rl_test", "systems": {}, "static": {}}
    for s in systems:
        board["systems"][s.name] = run_system(s, data)
        print(s.name, "done", flush=True)
    out = RESULTS / "bench"
    out.mkdir(exist_ok=True)
    (out / "leaderboard_rl_test.json").write_text(json.dumps(board, indent=1))
    md = to_markdown(board).replace("# CellGemma benchmark leaderboard", "# RL adapters vs CellGemma — held-out test perturbations")
    (out / "leaderboard_rl_test.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
