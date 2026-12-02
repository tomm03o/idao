"""Registry of the lab's gyms. Every gym exposes reset() -> obs, step(action) -> (obs, reward, done).

  prediction   PredictionGym: one held-out knockdown per episode; action = predicted LFC vector over the
               read-out genes; reward = objective (mean of top-20-DE Pearson and specific Pearson) on raw LFC.
  context      ContextTransferGym: same, but the observation also carries the gene's measured response in
               RPE1/HepG2/Jurkat (task T2): learn how cell identity changes a response.
  lab          LabGym (gyms/lab_gym.py): budgeted experiment selection, low-data or saturated regime.
  agent        CellGemmaAgentEnv (harness/agent_env.py): LLM agent with tool calls to CellGemma.
"""
from __future__ import annotations

import numpy as np

from cg import datasets as DS
from srl.benchmark import Task
from srl.metrics import evaluate


class PredictionGym:
    def __init__(self, split: str = "test", cross_context: bool = False, seed: int = 0):
        self.task = Task("K562Essential", split="gene")
        self.rows = list(self.task.idx[split])
        self.rng = np.random.default_rng(seed)
        self.cross = cross_context
        self.mean = self.task.Y[self.task.idx["train"]].mean(0)
        if cross_context:
            self.others = {n: DS.load(n) for n in ("RPE1Essential", "HepG2Essential", "JurkatEssential")}

    def reset(self) -> dict:
        self.row = int(self.rng.choice(self.rows))
        g = self.task.ps.perts[self.row]
        obs = {"gene": g, "readout_genes": self.task.genes_readout, "train_mean": self.mean}
        if self.cross:
            ctx = {}
            for n, ps in self.others.items():
                if g in ps._pi:
                    cols = [ps.gene_index(x) for x in self.task.genes_readout]
                    v = np.array([ps.shrunk[ps.index(g), c] if c is not None else 0.0 for c in cols], np.float32)
                    ctx[n] = np.nan_to_num(v)
            obs["other_contexts"] = ctx
        return obs

    def step(self, prediction: np.ndarray):
        r = evaluate(prediction[None], self.task.raw[[self.row]], self.task.se[[self.row]], self.mean)
        reward = (r["pearson_delta_de20"] + r["specific_de200"]) / 2
        return {"metrics": r}, float(reward), True


def make(name: str, **kw):
    if name == "prediction":
        return PredictionGym(**kw)
    if name == "context":
        return PredictionGym(cross_context=True, **kw)
    if name == "lab":
        from gyms.lab_gym import LabGym

        return LabGym(**kw)
    if name == "agent":
        from harness.agent_env import CellGemmaAgentEnv

        return CellGemmaAgentEnv(**kw)
    raise KeyError(name)
