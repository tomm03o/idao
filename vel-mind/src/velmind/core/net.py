"""Rete del nucleo (Sistema 1): encoder d'insieme, testa d'ascolto, GRU, teste
d'azione fattorizzate, testa di parola continua, critico, predizione di sé.

Architettura (per tick, per individuo)::

    percetti ─┐  token: tipo+senso+geometria+attributi
    ricordi  ─┤  token: mappa cognitiva (tipo, direzione, distanza, età, confidenza)
    ascoltati ┤  token: testa d'ascolto L(frame [T,32]) + potenza/direzione/via
    globale  ─┘  token: interocezione, dolore, cielo, cella, genoma, stadio, esito, consiglio
          └─► 1-2 strati di attenzione (maschere di padding) ─► x_t
    h_t = GRU(x_t, h_{t-1})
    teste:  π(intento | h)                       categorica mascherata
            π(argomento | h, intento)            choice / concetto / puntatore sui token-percetto
            π(parla | h), x ~ N(S(h), σ²)        testa di parola S: T frame da 32 (8 bande × 4)
            V(h)                                 critico (GAE)
            ŝ_{t+1} = f(h, intento)              predizione della propria interocezione (sé)

Scelte e motivi:

* **Puntatore** per i parametri ``percept``: l'argomento È un elemento
  dell'insieme percepito; un puntatore (Vinyals et al. 2015) generalizza a
  insiemi di lunghezza variabile, una testa a indici fissi no.
* **Fattorizzazione autoregressiva** intento → argomenti, condizionata
  dall'embedding dell'intento scelto: lo spazio d'azione combinatorio resta
  esatto (log-probabilità corrette per PPO) con poche migliaia di parametri.
* **Maschera d'azione**: un intento che richiede un bersaglio non è
  campionabile quando nessun percetto è indirizzabile (evita log(0)).
* **Testa di parola gaussiana con σ indipendente dallo stato**: l'informazione
  di un frame rispetto allo stato è allora ``0.5·Σ log(1+Var(μ)/σ²)`` (canale
  gaussiano), quindi il bias di "segnalazione positiva" di Eccles et al. (2019)
  ha una forma chiusa (``signalling_info``), senza stimatori di MI.
* Inizializzazione ortogonale, teste di policy a guadagno 0.01 e critico a 1
  (Andrychowicz et al. 2021, "What matters in on-policy RL").
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as e:  # pragma: no cover - dipendenza opzionale
    raise ImportError("velmind.core richiede torch: pip install -e '.[torch]'") from e

from ..schema import ActionSpace, FRAME_DIM
from .encoding import EncodedBatch, ObsEncoder

NEG = -1e9


@dataclass
class NetConfig:
    d_model: int = 64
    d_hidden: int = 128
    n_heads: int = 4
    n_layers: int = 1
    ff: int = 128
    say_frames: int = 2
    say_amp: float = 1.0
    say_log_std_init: float = math.log(0.3)
    say_log_std_min: float = math.log(0.05)
    say_log_std_max: float = math.log(1.0)
    speak: bool = True
    listen: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model deve essere multiplo di n_heads")
        if not (1 <= self.say_frames <= 8):
            raise ValueError("say_frames in [1, 8]")


@dataclass(frozen=True)
class ParamHead:
    key: str  # nome condiviso tra intenti con stesso parametro
    kind: str  # choice | percept | concept
    n: int
    options: tuple[str, ...] = ()


def build_param_heads(space: ActionSpace) -> tuple[list[ParamHead], np.ndarray, list[list[tuple[str, int]]]]:
    """Teste condivise per (nome, tipo, cardinalità); ``applies[i, j]`` = l'intento i usa la testa j;
    ``order[i]`` = lista (nome parametro, testa) nell'ordine dell'intento."""
    heads: list[ParamHead] = []
    index: dict[tuple, int] = {}
    order: list[list[tuple[str, int]]] = []
    for it in space.intents:
        row = []
        for p in it.params:
            sig = (p.name, p.kind, p.n if p.kind == "choice" else 0, p.options)
            if sig not in index:
                n = p.n if p.kind == "choice" else (len(p.options) if p.kind == "concept" else 0)
                index[sig] = len(heads)
                heads.append(ParamHead(f"{p.name}:{p.kind}:{len(heads)}", p.kind, n, p.options))
            row.append((p.name, index[sig]))
        order.append(row)
    applies = np.zeros((len(space.intents), len(heads)), dtype=bool)
    for i, row in enumerate(order):
        for _, j in row:
            applies[i, j] = True
    return heads, applies, order


def _ortho(m: nn.Module, gain: float = math.sqrt(2)) -> nn.Module:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain)
        nn.init.zeros_(m.bias)
    return m


class ListenHead(nn.Module):
    """Testa d'ascolto L: frame ricevuti [T,32] → vettore d (media e massimo mascherati)."""

    def __init__(self, d: int, max_frames: int):
        super().__init__()
        self.inp = _ortho(nn.Linear(FRAME_DIM, d))
        self.pos = nn.Parameter(torch.zeros(max_frames, d))
        self.mix = _ortho(nn.Linear(d, d))
        self.out = _ortho(nn.Linear(2 * d, d))

    def forward(self, frames: torch.Tensor, fmask: torch.Tensor) -> torch.Tensor:
        # frames [..., T, 32], fmask [..., T]
        T = frames.shape[-2]
        z = F.gelu(self.inp(frames) + self.pos[:T])
        z = F.gelu(self.mix(z))
        m = fmask.unsqueeze(-1).to(z.dtype)
        cnt = m.sum(-2).clamp_min(1.0)
        mean = (z * m).sum(-2) / cnt
        has = fmask.any(-1, keepdim=True).to(z.dtype)
        mx = torch.where(m > 0, z, torch.full_like(z, -1e4)).amax(-2) * has
        return self.out(torch.cat([mean, mx], -1))


class CoreNet(nn.Module):
    def __init__(self, enc: ObsEncoder, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = c = cfg or NetConfig()
        self.enc_cfg = enc.cfg
        self.n_intents = len(enc.intent_names)
        self.heads_spec, applies, self.param_order = build_param_heads(enc.space)
        self.register_buffer("applies", torch.as_tensor(applies))
        needs_target = np.array([any(self.heads_spec[j].kind == "percept" for _, j in row) for row in self.param_order])
        self.register_buffer("needs_target", torch.as_tensor(needs_target))
        d = c.d_model
        self.concept = nn.Embedding(enc.n_concepts, d, padding_idx=0)
        self.sense = nn.Embedding(16, d, padding_idx=0)
        self.typ = nn.Parameter(torch.zeros(4, d))
        self.p_lin = _ortho(nn.Linear(enc.n_pcont, d))
        self.m_lin = _ortho(nn.Linear(enc.N_MCONT, d))
        self.h_meta = _ortho(nn.Linear(enc.N_HMETA, d))
        self.listen = ListenHead(d, enc.cfg.max_frames)
        self.g_lin = _ortho(nn.Linear(enc.n_gcont, d))
        layer = nn.TransformerEncoderLayer(d, c.n_heads, c.ff, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.attn = nn.TransformerEncoder(layer, c.n_layers, enable_nested_tensor=False)
        self.pool = _ortho(nn.Linear(2 * d, d))
        self.gru = nn.GRU(d, c.d_hidden, batch_first=True)
        H = c.d_hidden
        self.trunk = nn.Sequential(_ortho(nn.Linear(H, d)), nn.GELU())
        self.intent_head = _ortho(nn.Linear(d, self.n_intents), 0.01)
        self.intent_emb = nn.Embedding(self.n_intents, d)
        self.arg_trunk = nn.Sequential(_ortho(nn.Linear(d, d)), nn.GELU())
        self.choice_heads = nn.ModuleDict()
        self.ptr_q = nn.ModuleDict()
        for j, hs in enumerate(self.heads_spec):
            if hs.kind in ("choice", "concept"):
                self.choice_heads[str(j)] = _ortho(nn.Linear(d, hs.n), 0.01)
            else:
                self.ptr_q[str(j)] = _ortho(nn.Linear(d, d), 0.01)
        self.ptr_k = _ortho(nn.Linear(d, d))
        self.value = nn.Sequential(_ortho(nn.Linear(H, d)), nn.GELU(), _ortho(nn.Linear(d, 1), 1.0))
        T = c.say_frames
        self.say_gate = _ortho(nn.Linear(d, 1), 0.01)
        self.say_mu = _ortho(nn.Linear(d, T * FRAME_DIM), 0.01)
        self.say_log_std = nn.Parameter(torch.full((T * FRAME_DIM,), float(c.say_log_std_init)))
        n_pred = enc.cfg.intero_slots + 2
        self.n_pred = n_pred
        self.pred = nn.Sequential(_ortho(nn.Linear(2 * d, d)), nn.GELU(), _ortho(nn.Linear(d, n_pred), 1.0))

    # ------------------------------------------------------------ tensori
    @staticmethod
    def to_tensors(b: EncodedBatch, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        return {f: torch.as_tensor(getattr(b, f), device=device) for f in EncodedBatch.FIELDS}

    # ------------------------------------------------------------- encoder
    def encode_set(self, t: dict[str, torch.Tensor], drop_heard: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Tensori [N, ...] → (x [N,d], token-percetto [N,P,d])."""
        typ = self.typ
        pt = (self.concept(t["p_kind"]) + self.sense(t["p_sense"]) + self.concept(t["p_attr_c"]).sum(-2)
              + self.p_lin(t["p_cont"]) + typ[1])
        mt = self.concept(t["m_kind"]) + self.m_lin(t["m_cont"]) + typ[2]
        g = self.g_lin(t["g_cont"]) + self.concept(t["g_bag"]).sum(-2) / max(1, t["g_bag"].shape[-1]) + typ[0]
        hmask = t["h_mask"]
        if self.cfg.listen and not drop_heard:
            ht = self.listen(t["h_frames"], t["h_fmask"]) + self.h_meta(t["h_meta"]) + typ[3]
        else:
            ht = torch.zeros(*hmask.shape, g.shape[-1], device=g.device, dtype=g.dtype)
            hmask = torch.zeros_like(hmask)
        tokens = torch.cat([g.unsqueeze(1), pt, mt, ht], 1)
        ones = torch.ones(g.shape[0], 1, dtype=torch.bool, device=g.device)
        valid = torch.cat([ones, t["p_mask"], t["m_mask"], hmask], 1)
        out = self.attn(tokens, src_key_padding_mask=~valid)
        rest = out[:, 1:]
        vm = valid[:, 1:].unsqueeze(-1).to(out.dtype)
        mean = (rest * vm).sum(1) / vm.sum(1).clamp_min(1.0)
        x = F.gelu(self.pool(torch.cat([out[:, 0], mean], -1)))
        P = t["p_mask"].shape[1]
        return x, out[:, 1 : 1 + P]

    # ---------------------------------------------------------------- core
    def forward_seq(self, t: dict[str, torch.Tensor], h0: torch.Tensor, N: int, L: int) -> dict[str, torch.Tensor]:
        """Tensori appiattiti [N*L, ...] (ordine: sequenza, poi tempo) e h0 [N,H] →
        uscite [N*L, ...] e ``h`` [N,L,H] (stato DOPO ogni passo)."""
        x, ptok = self.encode_set(t)
        hs, _ = self.gru(x.view(N, L, -1), h0.unsqueeze(0).contiguous())
        z = self.trunk(hs.reshape(N * L, -1))
        logits = self.intent_head(z)
        mask = self.intent_mask(t)
        logits = torch.where(mask, logits, torch.full_like(logits, NEG))
        return {"z": z, "ptok": ptok, "intent_logits": logits, "value": self.value(hs.reshape(N * L, -1)).squeeze(-1),
                "h": hs, "x": x}

    def intent_mask(self, t: dict[str, torch.Tensor]) -> torch.Tensor:
        has_t = t["target_mask"].any(-1, keepdim=True)
        return ~(self.needs_target.unsqueeze(0) & ~has_t)

    def arg_logits(self, z: torch.Tensor, ptok: torch.Tensor, target_mask: torch.Tensor, intent: torch.Tensor) -> list[torch.Tensor]:
        za = self.arg_trunk(z + self.intent_emb(intent))
        out: list[torch.Tensor] = []
        k = self.ptr_k(ptok)
        scale = 1.0 / math.sqrt(k.shape[-1])
        for j, hs in enumerate(self.heads_spec):
            if hs.kind in ("choice", "concept"):
                out.append(self.choice_heads[str(j)](za))
            else:
                q = self.ptr_q[str(j)](za)
                lg = torch.einsum("nd,npd->np", q, k) * scale
                lg = torch.where(target_mask, lg, torch.full_like(lg, NEG))
                # nessun bersaglio valido: logit piatti sul primo slot (l'intento è comunque mascherato)
                none = ~target_mask.any(-1)
                if none.any():
                    lg = lg.clone()
                    lg[none] = 0.0
                out.append(lg)
        return out

    def speech(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.cfg
        gate = self.say_gate(z).squeeze(-1)
        mu = c.say_amp * torch.tanh(self.say_mu(z))
        log_std = self.say_log_std.clamp(c.say_log_std_min, c.say_log_std_max)
        return gate, mu, log_std

    def predict_self(self, z: torch.Tensor, intent: torch.Tensor) -> torch.Tensor:
        return self.pred(torch.cat([z, self.intent_emb(intent)], -1))

    # ---------------------------------------------------- distribuzioni
    def log_prob_entropy(
        self, out: dict[str, torch.Tensor], t: dict[str, torch.Tensor], intent: torch.Tensor, params: torch.Tensor,
        speak: torch.Tensor, frames: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """log π(a|s) dell'azione composta e entropie (per PPO)."""
        lp_int = F.log_softmax(out["intent_logits"], -1)
        p_int = lp_int.exp()
        logp = lp_int.gather(-1, intent.unsqueeze(-1)).squeeze(-1)
        ent = -(p_int * lp_int).sum(-1)
        arg_lg = self.arg_logits(out["z"], out["ptok"], t["target_mask"], intent)
        act = self.applies[intent]  # [N, J]
        for j, lg in enumerate(arg_lg):
            lsm = F.log_softmax(lg, -1)
            a = params[:, j].clamp_min(0)
            lpj = lsm.gather(-1, a.unsqueeze(-1)).squeeze(-1)
            on = act[:, j].to(lpj.dtype)
            logp = logp + on * lpj
            pj = lsm.exp()
            ent = ent + on * (-(pj * torch.where(pj > 0, lsm, torch.zeros_like(lsm))).sum(-1))
        if self.cfg.speak:
            gate, mu, log_std = self.speech(out["z"])
            s = speak.to(gate.dtype)
            logp = logp + s * F.logsigmoid(gate) + (1 - s) * F.logsigmoid(-gate)
            std = log_std.exp()
            fl = frames.reshape(frames.shape[0], -1)
            gl = (-0.5 * ((fl - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
            logp = logp + s * gl
            pg = torch.sigmoid(gate)
            ent = ent - (pg * F.logsigmoid(gate) + (1 - pg) * F.logsigmoid(-gate))
        return {"logp": logp, "entropy": ent}

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def signalling_info(mu: torch.Tensor, log_std: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Informazione (nat) tra stato e frame per un canale gaussiano a σ fisso:
    ``0.5·Σ_d log(1 + Var_b(μ_d)/σ_d²)``, con varianza pesata sul batch (solo chi parla)."""
    if weight is None:
        weight = torch.ones(mu.shape[0], device=mu.device, dtype=mu.dtype)
    w = weight / weight.sum().clamp_min(1e-6)
    m = (w.unsqueeze(-1) * mu).sum(0)
    var = (w.unsqueeze(-1) * (mu - m) ** 2).sum(0)
    return 0.5 * torch.log1p(var / (2.0 * log_std).exp()).sum()


def gate_info(gate_logits: torch.Tensor) -> torch.Tensor:
    """I(parlare; stato) = H(p̄) − E[H(p)] per il cancello Bernoulli (Eccles et al. 2019)."""
    p = torch.sigmoid(gate_logits)

    def h(q: torch.Tensor) -> torch.Tensor:
        q = q.clamp(1e-6, 1 - 1e-6)
        return -(q * q.log() + (1 - q) * (1 - q).log())

    return h(p.mean()) - h(p).mean()


def state_dict_numpy(net: CoreNet) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}


def load_state_dict_numpy(net: CoreNet, sd: dict[str, Any]) -> None:
    net.load_state_dict({k: torch.as_tensor(np.asarray(v)) for k, v in sd.items()})
