"""Ricombinazione di adapter LoRA: la "genetica" delle menti.

Un adapter LoRA codifica, per ogni modulo bersaglio, un aggiornamento di rango
basso ``ΔW = s · B A`` con ``s = alpha / r`` (``alpha / sqrt(r)`` con rsLoRA).
Per far nascere la mente di un figlio da due genitori si mescolano gli
aggiornamenti *nello spazio dei ΔW* (mescolare A e B direttamente non ha senso:
la fattorizzazione non è unica) e si riproietta a rango ``r`` con la SVD
troncata, ottimale in norma di Frobenius (Eckart–Young):

    ΔW_figlio = Σ_p w_p ΔW_p  →  U_r S_r V_rᵀ,   A = √S_r Vᵀ_r,  B = U_r √S_r.

Poiché ``ΔW`` ha rango ≤ Σ r_p, non si forma mai la matrice densa: si fa la
QR delle due matrici concatenate e la SVD di un blocco ``K×K`` con ``K = Σ r_p``
(esatta e stabile, costo ``O((m+n)K² + K³)`` per modulo).

Il formato su disco è quello PEFT/vLLM: una cartella con
``adapter_model.safetensors`` (chiavi ``<modulo>.lora_A.weight`` e
``.lora_B.weight``, senza il nome dell'adapter) e ``adapter_config.json``.
Non supportati (errore esplicito): DoRA, adapter di embedding, ``alpha_pattern``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"
WEIGHTS_FILE = "adapter_model.safetensors"
CONFIG_FILE = "adapter_config.json"


class AdapterMismatch(ValueError):
    """Adapter non compatibili per la ricombinazione."""


@dataclass
class Adapter:
    """Adapter LoRA in memoria (tensori float32 numpy) con la sua config PEFT."""

    tensors: dict[str, np.ndarray]
    config: dict
    dtype: str = "float32"  # dtype di salvataggio originale

    def __post_init__(self) -> None:
        if self.config.get("use_dora"):
            raise AdapterMismatch("DoRA non supportato")
        if self.config.get("alpha_pattern"):
            raise AdapterMismatch("alpha_pattern non supportato: usa un alpha uniforme")
        for k in self.tensors:
            if not (k.endswith(A_SUFFIX) or k.endswith(B_SUFFIX)):
                raise AdapterMismatch(f"chiave non LoRA lineare: {k}")
        for p in self.modules():
            if p + A_SUFFIX not in self.tensors or p + B_SUFFIX not in self.tensors:
                raise AdapterMismatch(f"coppia lora_A/lora_B incompleta per {p}")
            A, B = self.tensors[p + A_SUFFIX], self.tensors[p + B_SUFFIX]
            if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1]:
                raise AdapterMismatch(f"forme incoerenti per {p}: A{A.shape} B{B.shape}")

    def modules(self) -> list[str]:
        return sorted(k[: -len(A_SUFFIX)] for k in self.tensors if k.endswith(A_SUFFIX))

    def rank(self, prefix: str) -> int:
        return int(self.tensors[prefix + A_SUFFIX].shape[0])

    def shape(self, prefix: str) -> tuple[int, int]:
        """(out, in) di ΔW."""
        return (int(self.tensors[prefix + B_SUFFIX].shape[0]), int(self.tensors[prefix + A_SUFFIX].shape[1]))

    def scale(self, prefix: str) -> float:
        alpha = float(self.config.get("lora_alpha", self.rank(prefix)))
        r = self.rank(prefix)
        return alpha / math.sqrt(r) if self.config.get("use_rslora") else alpha / r

    def delta(self, prefix: str) -> np.ndarray:
        """ΔW densa in float64 (solo per verifiche/modelli piccoli)."""
        A = self.tensors[prefix + A_SUFFIX].astype(np.float64)
        B = self.tensors[prefix + B_SUFFIX].astype(np.float64)
        return self.scale(prefix) * (B @ A)


def load_adapter(path: str | Path) -> Adapter:
    from safetensors.torch import load_file

    p = Path(path)
    cfg = json.loads((p / CONFIG_FILE).read_text(encoding="utf-8"))
    raw = load_file(str(p / WEIGHTS_FILE))
    dtype = "float32"
    tensors: dict[str, np.ndarray] = {}
    for k, v in raw.items():
        dtype = str(v.dtype).replace("torch.", "")
        tensors[k] = v.float().numpy().astype(np.float32, copy=True)
    return Adapter(tensors, cfg, dtype)


def save_adapter(adapter: Adapter, path: str | Path) -> None:
    import torch
    from safetensors.torch import save_file

    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    tdtype = getattr(torch, adapter.dtype)
    sd = {k: torch.from_numpy(np.ascontiguousarray(v)).to(tdtype).contiguous() for k, v in sorted(adapter.tensors.items())}
    save_file(sd, str(p / WEIGHTS_FILE), metadata={"format": "pt"})
    (p / CONFIG_FILE).write_text(json.dumps(adapter.config, indent=2, sort_keys=True), encoding="utf-8")


def validate_compatible(a: Adapter, b: Adapter, strict: bool = True) -> None:
    """Solleva ``AdapterMismatch`` se ``a`` e ``b`` non sono ricombinabili.

    Sempre richiesti: stessi moduli e stessa forma ``(out, in)`` di ΔW.
    Con ``strict=True`` anche stessa scala per modulo (``alpha/r``) e stesso
    rango; con ``strict=False`` ranghi e scale diversi sono ammessi, perché la
    miscela avviene in spazio ΔW che li incorpora già.
    """
    ma, mb = a.modules(), b.modules()
    if ma != mb:
        only_a = sorted(set(ma) - set(mb))[:3]
        only_b = sorted(set(mb) - set(ma))[:3]
        raise AdapterMismatch(f"moduli diversi (solo a: {only_a}, solo b: {only_b})")
    for m in ma:
        if a.shape(m) != b.shape(m):
            raise AdapterMismatch(f"forma ΔW diversa per {m}: {a.shape(m)} vs {b.shape(m)}")
        if strict:
            if a.rank(m) != b.rank(m):
                raise AdapterMismatch(f"rango diverso per {m}: {a.rank(m)} vs {b.rank(m)}")
            if not math.isclose(a.scale(m), b.scale(m), rel_tol=1e-9):
                raise AdapterMismatch(f"scala diversa per {m}: {a.scale(m)} vs {b.scale(m)}")


@dataclass
class ModuleReport:
    module: str
    rank_out: int
    merged_rank: int  # rango numerico della miscela (valori singolari > tol)
    truncation_rel_err: float  # ‖ΔW_miscela − ΔW_figlio‖_F / ‖ΔW_miscela‖_F (prima della mutazione)
    energy_kept: float  # frazione dell'energia (Σσ²) tenuta


@dataclass
class MergeReport:
    modules: list[ModuleReport] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    mutation_sigma: float = 0.0
    mutation_space: str = "factors"

    @property
    def max_truncation_err(self) -> float:
        return max((m.truncation_rel_err for m in self.modules), default=0.0)

    @property
    def mean_truncation_err(self) -> float:
        return float(np.mean([m.truncation_rel_err for m in self.modules])) if self.modules else 0.0


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def recombine(
    parents: Sequence[Adapter],
    weights: Sequence[float],
    rank: int | None = None,
    mutation_sigma: float = 0.0,
    mutation_space: str = "factors",
    rng: np.random.Generator | None = None,
    allow_unnormalized: bool = False,
    strict: bool = False,
) -> tuple[Adapter, MergeReport]:
    """Figlio come combinazione lineare dei ΔW dei genitori, a rango ``rank``.

    ``rank`` di default è il rango del primo genitore (per modulo). La scala
    del figlio è quella del primo genitore (``lora_alpha`` ricalcolato perché
    ``alpha/r`` resti uguale). ``mutation_sigma`` è *relativo*: rumore gaussiano
    con deviazione ``σ · rms(·)``, sui fattori (``"factors"``, economico, default)
    o su ΔW prima della SVD (``"delta"``, forma la matrice densa: solo modelli
    piccoli). Con ``σ=0`` non consuma numeri casuali. Deterministico dato ``rng``.
    """
    if not parents:
        raise ValueError("servono genitori")
    if len(parents) != len(weights):
        raise ValueError("pesi e genitori di lunghezza diversa")
    w = [float(x) for x in weights]
    if not allow_unnormalized and not math.isclose(sum(w), 1.0, abs_tol=1e-9):
        raise ValueError(f"i pesi devono sommare a 1 (somma={sum(w)}); usa allow_unnormalized=True per estrapolare")
    if mutation_space not in ("factors", "delta"):
        raise ValueError(mutation_space)
    if mutation_sigma < 0:
        raise ValueError("mutation_sigma >= 0")
    if mutation_sigma > 0 and rng is None:
        raise ValueError("serve rng per la mutazione")
    for p in parents[1:]:
        validate_compatible(parents[0], p, strict=strict)
    base = parents[0]
    cfg = json.loads(json.dumps(base.config))  # copia profonda
    use_rs = bool(cfg.get("use_rslora"))
    report = MergeReport(weights=w, mutation_sigma=mutation_sigma, mutation_space=mutation_space)
    out: dict[str, np.ndarray] = {}
    mods = base.modules()
    r_cfg = rank if rank is not None else int(cfg.get("r") or base.rank(mods[0]))
    if r_cfg <= 0:
        raise ValueError("rank > 0")
    # alpha del figlio: stessa scala del primo genitore, per modulo uniforme richiesta:
    scales = {base.scale(m) for m in mods}
    if len(scales) != 1 and not math.isclose(min(scales), max(scales), rel_tol=1e-9):
        raise AdapterMismatch("il primo genitore ha scale diverse per modulo: non supportato")
    s_child = float(next(iter(scales)))
    cfg["r"] = r_cfg
    cfg["lora_alpha"] = s_child * (math.sqrt(r_cfg) if use_rs else r_cfg)
    if float(cfg["lora_alpha"]).is_integer():
        cfg["lora_alpha"] = int(cfg["lora_alpha"])
    cfg["rank_pattern"] = {}
    cfg["alpha_pattern"] = {}

    for m in mods:
        Bcat = np.concatenate(
            [wp * p.scale(m) * p.tensors[m + B_SUFFIX].astype(np.float64) for wp, p in zip(w, parents)], axis=1
        )  # out × K
        Acat = np.concatenate([p.tensors[m + A_SUFFIX].astype(np.float64) for p in parents], axis=0)  # K × in
        out_dim, in_dim = Bcat.shape[0], Acat.shape[1]
        if mutation_sigma > 0 and mutation_space == "delta":
            dense = Bcat @ Acat
            dense = dense + mutation_sigma * _rms(dense) * rng.standard_normal(dense.shape)  # type: ignore[union-attr]
            U, S, Vt = np.linalg.svd(dense, full_matrices=False)
        else:
            Qb, Rb = np.linalg.qr(Bcat, mode="reduced")
            Qa, Ra = np.linalg.qr(Acat.T, mode="reduced")
            M = Rb @ Ra.T
            Um, S, Vtm = np.linalg.svd(M, full_matrices=False)
            U = Qb @ Um
            Vt = Vtm @ Qa.T
        total = float(np.sum(S**2))
        r_eff = min(r_cfg, len(S))
        kept = float(np.sum(S[:r_eff] ** 2))
        tol = (S[0] if len(S) else 0.0) * max(out_dim, in_dim) * np.finfo(np.float64).eps
        report.modules.append(
            ModuleReport(
                module=m,
                rank_out=r_cfg,
                merged_rank=int(np.sum(S > tol)),
                truncation_rel_err=math.sqrt(max(total - kept, 0.0) / total) if total > 0 else 0.0,
                energy_kept=kept / total if total > 0 else 1.0,
            )
        )
        sq = np.sqrt(S[:r_eff] / s_child)
        A_new = np.zeros((r_cfg, in_dim))
        B_new = np.zeros((out_dim, r_cfg))
        A_new[:r_eff] = sq[:, None] * Vt[:r_eff]
        B_new[:, :r_eff] = U[:, :r_eff] * sq[None, :]
        if mutation_sigma > 0 and mutation_space == "factors":
            A_new = A_new + mutation_sigma * _rms(A_new[:r_eff]) * rng.standard_normal(A_new.shape)  # type: ignore[union-attr]
            B_new = B_new + mutation_sigma * _rms(B_new[:, :r_eff]) * rng.standard_normal(B_new.shape)  # type: ignore[union-attr]
        out[m + A_SUFFIX] = A_new.astype(np.float32)
        out[m + B_SUFFIX] = B_new.astype(np.float32)
    return Adapter(out, cfg, base.dtype), report


def recombine_pair(
    a: Adapter,
    b: Adapter,
    alpha: float = 0.5,
    rank: int | None = None,
    mutation_sigma: float = 0.0,
    mutation_space: str = "factors",
    rng: np.random.Generator | None = None,
    strict: bool = False,
) -> tuple[Adapter, MergeReport]:
    """``ΔW = α ΔW_a + (1−α) ΔW_b`` (con ``α`` anche fuori da [0,1] si estrapola)."""
    return recombine(
        [a, b],
        [alpha, 1.0 - alpha],
        rank=rank,
        mutation_sigma=mutation_sigma,
        mutation_space=mutation_space,
        rng=rng,
        allow_unnormalized=True,
        strict=strict,
    )


# --------------------------------------------------------------------------
# Collegamento con modelli PEFT
# --------------------------------------------------------------------------
def adapter_from_peft_model(peft_model, adapter_name: str) -> Adapter:
    """Estrae un ``Adapter`` da un ``PeftModel`` (stesse chiavi del salvataggio PEFT)."""
    from peft import get_peft_model_state_dict

    sd = get_peft_model_state_dict(peft_model, adapter_name=adapter_name, save_embedding_layers=False)
    tensors: dict[str, np.ndarray] = {}
    dtype = "float32"
    for k, v in sd.items():
        dtype = str(v.dtype).replace("torch.", "")
        tensors[k] = v.detach().float().cpu().numpy().astype(np.float32, copy=True)
    cfg = peft_model.peft_config[adapter_name].to_dict()
    cfg = json.loads(json.dumps(cfg, default=_json_default))
    return Adapter(tensors, cfg, dtype)


def _json_default(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "value"):
        return o.value
    raise TypeError(type(o))


def attach_adapter(model, adapter: Adapter, adapter_name: str):
    """Carica ``adapter`` in ``model`` (base o già ``PeftModel``) col nome dato.

    Restituisce il ``PeftModel``. Se ``adapter_name`` esiste già, i pesi vengono
    sovrascritti.
    """
    import dataclasses

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict

    names = {f.name for f in dataclasses.fields(LoraConfig)}
    cfg = LoraConfig(**{k: v for k, v in adapter.config.items() if k in names})
    if isinstance(model, PeftModel):
        if adapter_name not in model.peft_config:
            model.add_adapter(adapter_name, cfg)
        pm = model
    else:
        pm = get_peft_model(model, cfg, adapter_name=adapter_name)
    param_dtype = next(p for n, p in pm.named_parameters() if "lora_A" in n).dtype
    sd = {k: torch.from_numpy(np.ascontiguousarray(v)).to(param_dtype) for k, v in adapter.tensors.items()}
    res = set_peft_model_state_dict(pm, sd, adapter_name=adapter_name)
    unexpected = getattr(res, "unexpected_keys", None)
    if unexpected:
        raise AdapterMismatch(f"chiavi non caricate: {list(unexpected)[:3]}")
    return pm
