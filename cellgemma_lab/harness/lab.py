"""Lab: one object that owns the model, the data and every way of querying CellGemma.

    lab = Lab()                              # nothing heavy is loaded until needed
    lab.predict("MYC")                       # dense read-out (cached if available, else runs the model ~15 s)
    lab.top_genes("MYC", k=20)               # ranked up/down lists from the read-out (or an RL adapter)
    lab.measured("MYC")                      # ground truth (Replogle K562) if measured
    lab.score("MYC", lab.top_genes("MYC"))   # how right a ranked list is
    lab.generate("MYC", max_new_tokens=300)  # the released autoregressive pipeline
    lab.similar_perturbations("MYC")         # perturbations CellGemma represents alike (cached states)

Systems: "readout" (CellGemma as released, dense), or a path to an RL adapter checkpoint (rl/).
"""
from __future__ import annotations

import time
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from cg import kg
from cg import replogle as RP
from cg import runtime as R
from cg.paths import RESULTS
from cg.readout import dense_readout, gene_id_range
from cg.vocab import gene_tokens


class Lab:
    def __init__(self, dataset: str = "k562", system: str = "readout", threads: int = 4):
        self.dataset = dataset
        self.system = system
        torch.set_num_threads(threads)
        self.cache_dir = RESULTS / f"readouts_{dataset}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cost_seconds = 0.0

    # ------------------------------------------------------------------ lazy resources
    @cached_property
    def data(self) -> RP.ReplogleK562:
        return RP.load(self.dataset)

    @cached_property
    def inputs(self):
        from surgery.collect_readouts import k562_inputs

        return k562_inputs(self.data, decoder=self.dataset)

    @cached_property
    def model(self):
        return R.load_model()

    @cached_property
    def vocab_genes(self) -> list[str]:
        g = gene_tokens()
        return sorted(g, key=g.get)

    @cached_property
    def adapter(self):
        if self.system == "readout":
            return None
        from rl.adapter_system import AdapterSystem

        return AdapterSystem(Path(self.system), dataset=self.dataset)

    # ------------------------------------------------------------------ core queries
    def perturbations(self, measured_only: bool = True) -> list[str]:
        return list(self.data.perts) if measured_only else sorted(kg.sentences())

    def prompt(self, pert: str) -> str:
        ctrl, baseline, _ = self.inputs
        return R.build_prompt(f"Gene knockdown: {R.kg_sentence(pert)}", self.data.genes, ctrl, baseline)

    def predict(self, pert: str) -> dict:
        """Dense read-out (lp_up, lp_down over all gene tokens). Cached to disk."""
        f = self.cache_dir / f"{pert}.npz"
        if self.adapter is not None and pert in self.adapter.pos:
            up, dn = self.adapter.scores(pert)
            return {"lp_up": up, "lp_down": dn, "source": "adapter"}
        if f.exists():
            z = np.load(f)
            return {"lp_up": z["lp_up"].astype(np.float32), "lp_down": z["lp_down"].astype(np.float32), "source": "cache"}
        t = time.time()
        ro = dense_readout(self.model, self.prompt(pert))
        self.cost_seconds += time.time() - t
        np.savez_compressed(f, lp_up=ro.lp_up.astype(np.float16), lp_down=ro.lp_down.astype(np.float16),
                            p_first_up=ro.p_first_up, h_prompt=ro.h_prompt.astype(np.float16),
                            h_up=ro.h_up.astype(np.float16), h_down=ro.h_down.astype(np.float16),
                            n_tokens=ro.n_prompt_tokens, seconds=time.time() - t)
        return {"lp_up": ro.lp_up, "lp_down": ro.lp_down, "source": "model"}

    def top_genes(self, pert: str, k: int = 20, measured_genes_only: bool = True) -> dict:
        pr = self.predict(pert)
        lo, _ = gene_id_range()
        names = self.vocab_genes
        allowed = None
        if measured_genes_only:
            gt = gene_tokens()
            allowed = np.array([gt[g] - lo for g in self.data.genes])
        out = {}
        for key, lab in (("lp_up", "up"), ("lp_down", "down")):
            s = pr[key]
            idx = allowed[np.argsort(-s[allowed])][:k] if allowed is not None else np.argsort(-s)[:k]
            out[lab] = [(names[i], float(s[i])) for i in idx]
        return out

    def measured(self, pert: str, k: int = 20) -> dict | None:
        d = self.data
        if pert not in d.perts:
            return None
        delta = d.X[d.perts.index(pert)] - d.ctrl
        o = np.argsort(delta)
        return {"up": [(d.genes[i], float(delta[i])) for i in o[::-1][:k]],
                "down": [(d.genes[i], float(delta[i])) for i in o[:k]],
                "n_de_3sd": int((np.abs(delta) > 3 * d.ctrl_sd).sum())}

    def score(self, pert: str, ranked: dict) -> dict | None:
        """Agreement of a predicted {'up': [...], 'down': [...]} list with the measured response."""
        d = self.data
        if pert not in d.perts:
            return None
        delta = d.X[d.perts.index(pert)] - d.ctrl
        spec = delta - (d.X - d.ctrl).mean(0)
        g2i = {g: i for i, g in enumerate(d.genes)}

        def genes(lst):
            return [g if isinstance(g, str) else g[0] for g in lst]

        up = [g2i[g] for g in genes(ranked.get("up", [])) if g in g2i]
        dn = [g2i[g] for g in genes(ranked.get("down", [])) if g in g2i]
        res = {"n_up_scored": len(up), "n_down_scored": len(dn)}
        if up:
            res["up_precision"] = float((spec[up] > 0).mean())
        if dn:
            res["down_precision"] = float((spec[dn] < 0).mean())
        if up or dn:
            res["effect"] = float((spec[up].sum() - spec[dn].sum()) / ((len(up) + len(dn)) * np.abs(spec).mean()))
        return res

    def generate(self, pert: str, max_new_tokens: int = 512, seed: int = 0) -> dict:
        t = time.time()
        text, new = R.generate(self.model, R.encode(self.prompt(pert)), max_new_tokens=max_new_tokens, seed=seed)
        self.cost_seconds += time.time() - t
        return {"text": text, "signed": R.parse_signed_genes(text, set(self.data.genes)), "n_tokens": int(len(new))}

    def kg_neighbors(self, gene: str, k: int = 50) -> list[str]:
        return sorted(kg.adjacency().get(gene.upper(), set()))[:k]

    def similar_perturbations(self, pert: str, k: int = 10) -> list[tuple[str, float]]:
        """Cosine similarity of CellGemma's last-prompt-token state across cached perturbations (layer 41)."""
        files = sorted(self.cache_dir.glob("*.npz"))
        if pert not in {f.stem for f in files}:
            self.predict(pert)
            files = sorted(self.cache_dir.glob("*.npz"))
        names = [f.stem for f in files]
        H = np.stack([np.load(f)["h_prompt"][41].astype(np.float32) for f in files])
        H = H - H.mean(0)
        H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-9
        s = H @ H[names.index(pert)]
        o = [i for i in np.argsort(-s) if names[i] != pert][:k]
        return [(names[i], float(s[i])) for i in o]
