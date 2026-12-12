"""Apprendimento iterato tra generazioni (collo di bottiglia di trasmissione).

Il problema (audit): con pesi condivisi per lignaggio ogni nuovo individuo nasce
già "fluente". Manca la pressione che, negli esseri umani e nei modelli di
Kirby, rende le lingue strutturate: ogni generazione impara il codice da un
campione LIMITATO dell'uso della generazione precedente, e sopravvivono le
mappe facili da imparare, cioè composizionali (Kirby et al. 2008; Ren et al.
2020, "Compositional languages emerge in a neural iterated learning model";
Li & Bowling 2019). Il documento di design chiede la stessa cosa ("le larve
imparano il canale imitando gli adulti").

Qui, ogni ``period`` sonni e per ogni lignaggio:

1. gli **organi della comunicazione** (testa di parola e testa d'ascolto) sono
   reinizializzati; il resto del corpo e della mente (percezione, GRU, politica
   motoria, critico) resta: la sopravvivenza non si re-impara a ogni
   generazione, la lingua sì;
2. il nuovo parlante imita il vecchio su un campione di ``n_samples`` stati
   recenti (MSE sulle medie dei frame, entropia incrociata sul cancello del
   parlare), per ``steps`` passi: è il collo di bottiglia, volutamente stretto;
3. il nuovo ascoltatore impara a reagire come il vecchio ai segnali ricevuti
   (KL tra le distribuzioni d'intento con il segnale), con il resto della rete
   congelato;
4. poi riprende l'apprendimento per rinforzo nel mondo.

Ablazione: ``CoreConfig.iterated = None``. La misura è la struttura del canale
(lang.info: somiglianza topografica contro il null, disentanglement) e la
sua trasmissibilità (lang.dynamics) nel tempo, a parità di sopravvivenza.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .encoding import EncodedBatch
from .net import CoreNet, ListenHead, _ortho
from .ppo import Rollout


@dataclass
class IteratedConfig:
    period: int = 20  # sonni tra due trasmissioni (con un sonno al giorno: 20 giorni)
    n_samples: int = 512  # stati recenti mostrati al nuovo apprendista (collo di bottiglia)
    steps: int = 150
    batch: int = 64
    lr: float = 3e-3
    listener: bool = True
    seed: int = 0


def _comm_modules(net: CoreNet) -> list[torch.nn.Module]:
    return [net.say_gate, net.say_mu, net.listen, net.h_meta]


def reset_comm(net: CoreNet, seed: int) -> None:
    """Reinizializza in place gli organi della comunicazione (parola, ascolto, metadati del
    segnale) con un seme esplicito, senza toccare lo stato globale di torch. Usato dalla
    trasmissione generazionale e dal priore di specie con ``prior_reset_comm``: il corpo
    eredita la sopravvivenza, la lingua riparte da zero. I parametri nuovi non sono
    nell'ottimizzatore: chi chiama deve ricostruirlo."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) & 0x7FFFFFFF)
        d = net.cfg.d_model
        net.say_gate = _ortho(torch.nn.Linear(d, 1), 0.01)
        net.say_mu = _ortho(torch.nn.Linear(d, net.cfg.say_frames * 32), 0.01)
        net.listen = ListenHead(d, net.enc_cfg.max_frames)
        net.h_meta = _ortho(torch.nn.Linear(net.h_meta.in_features, d))


def _sample(ro: Rollout, n: int, rng: np.random.Generator) -> tuple[EncodedBatch, np.ndarray] | None:
    keys = [(s, r) for s, st in enumerate(ro.steps) for r in range(len(st.obs))]
    if not keys:
        return None
    take = rng.choice(len(keys), size=min(n, len(keys)), replace=False)
    sel = [keys[int(i)] for i in take]
    obs = EncodedBatch.concat([ro.steps[s].obs.rows([r]) for s, r in sel])
    h = np.stack([ro.steps[s].h_prev[r] for s, r in sel]).astype(np.float32)
    return obs, h


def transmit(net: CoreNet, ro: Rollout, cfg: IteratedConfig, generation: int) -> dict[str, float]:
    """Una trasmissione generazionale sugli organi della comunicazione di ``net`` (in place)."""
    rng = np.random.default_rng(cfg.seed * 7_919 + generation)
    data = _sample(ro, cfg.n_samples, rng)
    if data is None:
        return {"nil_samples": 0.0}
    obs, h = data
    N = len(obs)
    t = net.to_tensors(obs)
    h0 = torch.as_tensor(h)
    with torch.no_grad():
        out = net.forward_seq(t, h0, N, 1)
        gate_t, mu_t, _ = net.speech(out["z"])
        p_gate_t = torch.sigmoid(gate_t)
        heard = t["h_mask"].any(-1)
        lp_int_t = F.log_softmax(out["intent_logits"], -1)
    # 1) nuovi organi (seme della generazione: inizializzazione riproducibile)
    reset_comm(net, (cfg.seed * 1_000_003 + 104_729 * (generation + 1)) & 0x7FFFFFFF)
    stats: dict[str, float] = {"nil_samples": float(N)}
    # 2) il parlante imita (solo le teste di parola si muovono)
    z = out["z"].detach()
    sp = list(net.say_gate.parameters()) + list(net.say_mu.parameters())
    opt = torch.optim.Adam(sp, lr=cfg.lr)
    for step in range(cfg.steps):
        idx = torch.as_tensor(rng.choice(N, size=min(cfg.batch, N), replace=False))
        g, mu, _ = net.speech(z[idx])
        loss = F.mse_loss(mu, mu_t[idx]) + F.binary_cross_entropy_with_logits(g, p_gate_t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    stats["nil_speaker_mse"] = float(F.mse_loss(net.speech(z)[1], mu_t).detach())
    # 3) l'ascoltatore impara a reagire come il vecchio (il resto della rete è congelato)
    if cfg.listener and heard.any():
        sel = heard.nonzero().squeeze(-1)
        sub = {k: v[sel] for k, v in t.items()}
        hs = h0[sel]
        lp = list(net.listen.parameters()) + list(net.h_meta.parameters())
        frozen = [p for p in net.parameters() if all(p is not q for q in lp)]
        req = [p.requires_grad for p in frozen]
        for p in frozen:
            p.requires_grad_(False)
        opt = torch.optim.Adam(lp, lr=cfg.lr)
        M = len(sel)
        try:
            for step in range(cfg.steps):
                ii = torch.as_tensor(rng.choice(M, size=min(cfg.batch, M), replace=False))
                o = net.forward_seq({k: v[ii] for k, v in sub.items()}, hs[ii], len(ii), 1)
                lp_s = F.log_softmax(o["intent_logits"], -1)
                pt = lp_int_t[sel][ii].exp()
                loss = (pt * (lp_int_t[sel][ii] - lp_s)).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            stats["nil_listener_kl"] = float(loss.detach())
        finally:
            for p, r in zip(frozen, req):
                p.requires_grad_(r)
    return stats
