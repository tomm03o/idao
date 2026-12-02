"""Tool interface over the Lab, in the JSON-schema form LLM agents consume.

Every tool takes a JSON object and returns a JSON-serialisable dict. `hidden` lists perturbations whose
ground truth an agent must not see (the episode's question), so `measured_response` refuses them.
Costs are reported per call (wall seconds of model compute), so an environment can charge for them.
"""
from __future__ import annotations

import json
import time
from typing import Any

from harness.lab import Lab

TOOLS: list[dict[str, Any]] = [
    {"name": "list_perturbations", "description": "Measured CRISPRi knockdowns available in the dataset (gene symbols).",
     "input_schema": {"type": "object", "properties": {"prefix": {"type": "string"}, "limit": {"type": "integer"}}}},
    {"name": "predict_response", "description": "CellGemma's ranked up/down genes for knocking down `gene` in the current cell line.",
     "input_schema": {"type": "object", "properties": {"gene": {"type": "string"}, "k": {"type": "integer"}}, "required": ["gene"]}},
    {"name": "measured_response", "description": "Measured top up/down genes for a knockdown (not available for the question's own perturbation).",
     "input_schema": {"type": "object", "properties": {"gene": {"type": "string"}, "k": {"type": "integer"}}, "required": ["gene"]}},
    {"name": "kg_neighbors", "description": "Functional-interaction neighbours of a gene from CellGemma's knowledge graph.",
     "input_schema": {"type": "object", "properties": {"gene": {"type": "string"}, "k": {"type": "integer"}}, "required": ["gene"]}},
    {"name": "similar_perturbations", "description": "Knockdowns that CellGemma's internal state represents most similarly.",
     "input_schema": {"type": "object", "properties": {"gene": {"type": "string"}, "k": {"type": "integer"}}, "required": ["gene"]}},
    {"name": "score_prediction", "description": "Check a ranked prediction {up:[genes], down:[genes]} against a measured knockdown (not for hidden ones).",
     "input_schema": {"type": "object", "properties": {"gene": {"type": "string"}, "up": {"type": "array", "items": {"type": "string"}},
                                                         "down": {"type": "array", "items": {"type": "string"}}}, "required": ["gene"]}},
]


class ToolBox:
    def __init__(self, lab: Lab | None = None, hidden: set[str] | None = None):
        self.lab = lab or Lab()
        self.hidden = {h.upper() for h in (hidden or set())}
        self.calls: list[dict] = []

    def specs(self) -> list[dict]:
        return TOOLS

    def call(self, name: str, args: dict) -> dict:
        t, c0 = time.time(), self.lab.cost_seconds
        try:
            out = getattr(self, f"_{name}")(**args)
        except Exception as e:  # tools never crash an episode; the agent sees the error
            out = {"error": f"{type(e).__name__}: {e}"}
        rec = {"tool": name, "args": args, "wall_s": round(time.time() - t, 3),
               "model_s": round(self.lab.cost_seconds - c0, 3)}
        self.calls.append(rec)
        return out

    # ---- implementations
    def _list_perturbations(self, prefix: str = "", limit: int = 100):
        ps = [p for p in self.lab.perturbations() if p.startswith(prefix.upper())]
        return {"n": len(ps), "perturbations": ps[:limit]}

    def _predict_response(self, gene: str, k: int = 20):
        r = self.lab.top_genes(gene.upper(), k=k)
        return {"up": [g for g, _ in r["up"]], "down": [g for g, _ in r["down"]]}

    def _measured_response(self, gene: str, k: int = 20):
        if gene.upper() in self.hidden:
            return {"error": "ground truth for this perturbation is hidden in this episode"}
        m = self.lab.measured(gene.upper(), k=k)
        if m is None:
            return {"error": "not measured"}
        return {"up": [g for g, _ in m["up"]], "down": [g for g, _ in m["down"]], "n_de_3sd": m["n_de_3sd"]}

    def _kg_neighbors(self, gene: str, k: int = 50):
        return {"neighbors": self.lab.kg_neighbors(gene, k)}

    def _similar_perturbations(self, gene: str, k: int = 10):
        return {"similar": [p for p, _ in self.lab.similar_perturbations(gene.upper(), k)]}

    def _score_prediction(self, gene: str, up: list | None = None, down: list | None = None):
        if gene.upper() in self.hidden:
            return {"error": "ground truth for this perturbation is hidden in this episode"}
        return self.lab.score(gene.upper(), {"up": up or [], "down": down or []}) or {"error": "not measured"}


def run_cli_call(name: str, args_json: str) -> str:
    return json.dumps(ToolBox().call(name, json.loads(args_json or "{}")), indent=1)
