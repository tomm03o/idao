"""cgx -- command line for the CellGemma lab.

  cgx info                                  model/config/memory/data summary
  cgx predict MYC [--k 20] [--system PATH]  ranked up/down genes (dense read-out or RL adapter)
  cgx measured MYC                          ground truth (Replogle K562)
  cgx compare MYC                           prediction vs measurement, with scores
  cgx generate MYC [--max-new-tokens 300]   released autoregressive pipeline
  cgx collect --n 100                       cache dense read-outs for more knockdowns
  cgx bench                                 run the benchmark suite -> results/bench/leaderboard.md
  cgx rl --steps 2000 --kg                  continuous RL of the gene-choice head (logged as a run)
  cgx agent-eval --n 120                    reference policies in the agent environment
  cgx tools                                 list agent tools (JSON schema)
  cgx call predict_response '{"gene":"MYC"}'
  cgx runs                                  experiment registry
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _py(script: str, *args: str) -> int:
    return subprocess.call([sys.executable, str(ROOT / script), *args], cwd=ROOT)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cgx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    for name in ("predict", "measured", "compare", "generate", "similar"):
        p = sub.add_parser(name)
        p.add_argument("gene")
        p.add_argument("--k", type=int, default=20)
        p.add_argument("--system", default="readout")
        p.add_argument("--dataset", default="k562")
        p.add_argument("--max-new-tokens", type=int, default=300)
    p = sub.add_parser("collect")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("bench")
    p = sub.add_parser("rl")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("agent-eval")
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--split", default="test")
    sub.add_parser("tools")
    p = sub.add_parser("call")
    p.add_argument("tool")
    p.add_argument("args", nargs="?", default="{}")
    p = sub.add_parser("runs")
    p.add_argument("--limit", type=int, default=30)
    a = ap.parse_args(argv)

    if a.cmd == "info":
        from cg.paths import MODEL_DIR, RESULTS
        cfg = json.loads((MODEL_DIR / "config.json").read_text())
        idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
        n_cache = len(list((RESULTS / "readouts_k562").glob("*.npz")))
        print(json.dumps({"model_dir": str(MODEL_DIR), "arch": cfg["architectures"], "layers": cfg["num_hidden_layers"],
                          "hidden": cfg["hidden_size"], "vocab": cfg["vocab_size"], "kv_shared_layers": cfg["num_kv_shared_layers"],
                          "checkpoint_bytes": idx["metadata"]["total_size"], "cached_readouts_k562": n_cache,
                          "decoders": sorted(p.name for p in (MODEL_DIR / "decoders").iterdir())}, indent=1))
        return 0
    if a.cmd in ("predict", "measured", "compare", "generate", "similar"):
        from harness.lab import Lab
        lab = Lab(dataset=a.dataset, system=a.system)
        g = a.gene.upper()
        if a.cmd == "predict":
            r = lab.top_genes(g, k=a.k)
            print(json.dumps({k: [x for x, _ in v] for k, v in r.items()}, indent=1))
        elif a.cmd == "measured":
            print(json.dumps(lab.measured(g, k=a.k), indent=1))
        elif a.cmd == "compare":
            pred = lab.top_genes(g, k=a.k)
            print(json.dumps({"predicted": {k: [x for x, _ in v] for k, v in pred.items()},
                              "measured": lab.measured(g, k=a.k), "score": lab.score(g, pred)}, indent=1))
        elif a.cmd == "similar":
            print(json.dumps(lab.similar_perturbations(g, k=a.k), indent=1))
        else:
            r = lab.generate(g, max_new_tokens=a.max_new_tokens)
            print(r["text"][:2000])
        return 0
    if a.cmd == "collect":
        return _py("surgery/collect_readouts.py", *a.rest)
    if a.cmd == "bench":
        return _py("bench/suite.py")
    if a.cmd == "rl":
        return _py("rl/train_continuous.py", *a.rest)
    if a.cmd == "agent-eval":
        from harness.agent_env import cellgemma_only_policy, evaluate_policy, random_policy, scripted_policy
        for name, pol in (("scripted", scripted_policy), ("cellgemma_only", cellgemma_only_policy), ("random", random_policy)):
            print(name, json.dumps(evaluate_policy(pol, n=a.n, split=a.split)), flush=True)
        return 0
    if a.cmd == "tools":
        from harness.tools import TOOLS
        print(json.dumps(TOOLS, indent=1))
        return 0
    if a.cmd == "call":
        from harness.tools import run_cli_call
        print(run_cli_call(a.tool, a.args))
        return 0
    if a.cmd == "runs":
        from harness.registry import list_runs
        for r in list_runs(a.limit):
            print(json.dumps(r))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
