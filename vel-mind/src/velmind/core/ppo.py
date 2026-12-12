"""Apprendimento nel sonno del nucleo: PPO ricorrente con critico e GAE.

Perché PPO+GAE e non la regressione pesata dal vantaggio del sonno LLM
---------------------------------------------------------------------
Audit del sonno attuale (``learning/sleep.py``): il vantaggio è
``G_t − media del lignaggio``. La baseline non dipende dallo stato, quindi il
vantaggio misura soprattutto *dove* l'individuo si trovava (vicino al cibo o
no), non *cosa* ha scelto; con poche centinaia di decisioni al giorno il
gradiente è quasi tutto rumore. In più il ritorno si tronca alla morte senza
valore terminale: con ricompensa ``piacere − dolore`` e dolore sempre ≥ 0,
**morire prima riduce la somma dei termini negativi**, cioè la morte appare
come un'azione buona. Qui:

* critico V(h) appreso, vantaggi GAE(γ, λ) (Schulman et al. 2016): varianza
  bassa, credito per stato;
* morte = stato assorbente con valore ``death_value`` (equivalente a dolore
  ``death_pain`` per sempre: ``−death_pain/(1−γ)``), MAI troncamento; la fine del
  run o della finestra è invece troncamento con bootstrap ``V(s_T)``;
* ricompensa scalata per la deviazione standard corrente del ritorno scontato
  (per lignaggio), vantaggi normalizzati per minibatch;
* BPTT troncato su spezzoni di ``seq_len`` tick con lo stato nascosto salvato
  al momento dell'azione (R2D2 "stored state");
* obiettivi ausiliari: predizione della propria interocezione al tick dopo
  (densa, autosupervisionata: è anche la misura ``self.model``), segnalazione
  positiva e ascolto positivo (Eccles et al. 2019), entrambi ablabili.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .encoding import EncodedBatch
from .net import CoreNet, gate_info, signalling_info


@dataclass
class PPOConfig:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    value_clip: float = 0.2
    epochs: int = 4
    seq_len: int = 32
    minibatch_steps: int = 1024
    lr: float = 3e-4
    adam_eps: float = 1e-5
    max_grad_norm: float = 0.5
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    pred_coef: float = 0.5
    signal_coef: float = 0.0  # segnalazione positiva (Eccles et al.): 0 = spento
    listen_coef: float = 0.0  # ascolto positivo (Eccles et al.): 0 = spento
    death_pain: float = 1.0  # valore della morte = −death_pain/(1−γ)
    reward_clip: float = 10.0
    target_kl: float | None = 0.03  # interrompe le epoche se la KL approssimata supera la soglia

    @property
    def death_value(self) -> float:
        return -self.death_pain / max(1e-6, 1.0 - self.gamma)


class RunningMeanStd:
    def __init__(self) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.size == 0:
            return
        bm, bv, bc = float(x.mean()), float(x.var()), x.size
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta * delta * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 1e-8))

    def state(self) -> dict[str, float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load(self, d: dict[str, float]) -> None:
        self.mean, self.var, self.count = float(d["mean"]), float(d["var"]), float(d["count"])


@dataclass
class StepRows:
    """Un tick di un lignaggio: osservazioni codificate più azione e stato del critico."""

    obs: EncodedBatch
    tick: int
    h_prev: np.ndarray  # [B,H]
    intent: np.ndarray  # [B]
    params: np.ndarray  # [B,J] (-1 se non applicabile)
    speak: np.ndarray  # [B]
    frames: np.ndarray  # [B, T*32]
    logp: np.ndarray  # [B]
    value: np.ndarray  # [B]


class Rollout:
    """Esperienza di un lignaggio nella finestra corrente (tra due sonni)."""

    def __init__(self) -> None:
        self.steps: list[StepRows] = []
        self.where: dict[int, list[tuple[int, int]]] = {}  # agente → [(passo, riga)]
        self.reward: dict[tuple[int, int], float] = {}
        self.done: dict[tuple[int, int], bool] = {}
        self.disc: dict[tuple[int, int], float] = {}

    def add(self, rows: StepRows) -> int:
        k = len(self.steps)
        self.steps.append(rows)
        for r, aid in enumerate(rows.obs.agent_ids):
            self.where.setdefault(int(aid), []).append((k, r))
        return k

    def set_outcome(self, aid: int, reward: float, done: bool, discount: float | None = None) -> None:
        """Esito dell'ultima decisione dell'agente: ritorno scontato accumulato fino alla
        decisione successiva, terminale (morte) e sconto ``γ^k`` verso la decisione
        successiva (SMDP: la decisione dura k tick). ``None`` = sconto di un tick."""
        lst = self.where.get(int(aid))
        if not lst:
            return
        key = lst[-1]
        if key in self.reward:
            return
        self.reward[key] = float(reward)
        self.done[key] = bool(done)
        if discount is not None:
            self.disc[key] = float(discount)

    def n_steps(self) -> int:
        return sum(len(v) for v in self.where.values())

    def clear(self) -> None:
        self.steps.clear()
        self.where.clear()
        self.reward.clear()
        self.done.clear()
        self.disc.clear()


def gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, bootstrap: float, gamma, lam: float) -> np.ndarray:
    """GAE su una traiettoria; ``dones[i]`` = lo stato dopo l'azione i è terminale (valore già in
    reward). ``gamma`` scalare o array per passo (sconto γ^k di decisioni lunghe k tick)."""
    n = len(rewards)
    gam = np.broadcast_to(np.asarray(gamma, dtype=np.float64), (n,))
    adv = np.zeros(n, dtype=np.float64)
    last = 0.0
    for i in range(n - 1, -1, -1):
        if dones[i]:
            nv, nonterm = 0.0, 0.0
        else:
            nv = bootstrap if i == n - 1 else values[i + 1]
            nonterm = 1.0
        delta = rewards[i] + gam[i] * nv - values[i]
        last = delta + gam[i] * lam * nonterm * last
        adv[i] = last
    return adv


@dataclass
class _Chunks:
    obs: dict[str, torch.Tensor]  # [N*L, ...]
    h0: torch.Tensor  # [N,H]
    valid: torch.Tensor  # [N*L] bool
    intent: torch.Tensor
    params: torch.Tensor
    speak: torch.Tensor
    frames: torch.Tensor
    logp: torch.Tensor
    value: torch.Tensor
    adv: torch.Tensor
    ret: torch.Tensor
    pred_target: torch.Tensor  # [N*L, n_pred]
    pred_valid: torch.Tensor  # [N*L] bool
    N: int
    L: int


class PPOTrainer:
    def __init__(self, cfg: PPOConfig | None = None, seed: int = 0):
        self.cfg = cfg or PPOConfig()
        self.ret_rms: dict[Any, RunningMeanStd] = {}
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------ dati
    def _prepare(self, net: CoreNet, ro: Rollout, bootstrap: dict[int, float], key: Any) -> _Chunks | None:
        c = self.cfg
        rms = self.ret_rms.setdefault(key, RunningMeanStd())
        trajs: list[tuple[int, list[tuple[int, int]], np.ndarray, np.ndarray, np.ndarray]] = []
        all_ret_raw: list[np.ndarray] = []
        for aid, lst in ro.where.items():
            lst = [k for k in lst if k in ro.reward]
            if not lst:
                continue
            r = np.array([ro.reward[k] for k in lst], dtype=np.float64)
            d = np.array([ro.done[k] for k in lst], dtype=bool)
            gm = np.array([ro.disc.get(k, c.gamma) for k in lst], dtype=np.float64)
            # alla morte il mondo non dà un'osservazione successiva: ``Rollout.set_outcome`` riceve
            # già ``γ·death_value`` come ricompensa dell'ultimo passo (stato assorbente)
            v = np.array([ro.steps[s].value[row] for s, row in lst], dtype=np.float64)
            # ritorno scontato grezzo per la statistica di scala (VecNormalize)
            g = np.zeros_like(r)
            acc = 0.0
            for i in range(len(r) - 1, -1, -1):
                acc = r[i] + gm[i] * acc * (0.0 if d[i] else 1.0)
                g[i] = acc
            all_ret_raw.append(g)
            trajs.append((aid, lst, r, d, v, gm))
        if not trajs:
            return None
        rms.update(np.concatenate(all_ret_raw))
        scale = rms.std
        L = c.seq_len
        rows_i: list[tuple[int, int]] = []
        chunk_rows: list[list[int]] = []
        adv_all: list[float] = []
        ret_all: list[float] = []
        nxt: list[int] = []  # indice della riga successiva nella stessa traiettoria (-1 se assente)
        for aid, lst, r, d, v, gm in trajs:
            rs = np.clip(r / scale, -c.reward_clip, c.reward_clip)
            vs = v  # il critico lavora già in unità scalate
            done_last = bool(d[-1])
            boot = 0.0 if done_last else float(bootstrap.get(aid, vs[-1]))
            a = gae(rs, vs, d, boot, gm, c.lam)
            base = len(rows_i)
            rows_i.extend(lst)
            adv_all.extend(a.tolist())
            ret_all.extend((a + vs).tolist())
            nxt.extend([base + i + 1 if i + 1 < len(lst) and not d[i] else -1 for i in range(len(lst))])
            for s in range(0, len(lst), L):
                chunk_rows.append(list(range(base + s, base + min(len(lst), s + L))))
        n_rows = len(rows_i)
        # raccolta delle osservazioni riga per riga
        by_step: dict[int, list[tuple[int, int]]] = {}
        for gi, (s, row) in enumerate(rows_i):
            by_step.setdefault(s, []).append((gi, row))
        parts, order = [], []
        for s, lst in by_step.items():
            parts.append(ro.steps[s].obs.rows([row for _, row in lst]))
            order.extend(gi for gi, _ in lst)
        flat = EncodedBatch.concat(parts)
        inv = np.empty(n_rows, dtype=np.int64)
        inv[np.asarray(order)] = np.arange(n_rows)
        flat = flat.rows(inv)  # ora la riga gi corrisponde a rows_i[gi]

        def col(name: str) -> np.ndarray:
            return np.stack([getattr(ro.steps[s], name)[row] for s, row in rows_i])

        h_prev, intent, params = col("h_prev"), col("intent"), col("params")
        speak, frames, logp, value = col("speak"), col("frames"), col("logp"), col("value")
        n_pred = net.n_pred
        isl = flat.g_cont[:, : n_pred - 2]
        pain_pl = flat.g_cont[:, net.enc_cfg.intero_slots : net.enc_cfg.intero_slots + 2]
        pred_now = np.concatenate([isl, pain_pl], 1)
        pred_t = np.zeros((n_rows, n_pred), np.float32)
        pred_v = np.zeros(n_rows, bool)
        for i, j in enumerate(nxt):
            if j >= 0:
                pred_t[i] = pred_now[j]
                pred_v[i] = True
        # spezzoni [N, L] con padding
        N = len(chunk_rows)
        idx = np.zeros((N, L), np.int64)
        valid = np.zeros((N, L), bool)
        for k, cr in enumerate(chunk_rows):
            idx[k, : len(cr)] = cr
            valid[k, : len(cr)] = True
        fi = idx.reshape(-1)
        obs_t = net.to_tensors(flat.rows(fi))
        T = torch.as_tensor
        return _Chunks(
            obs=obs_t,
            h0=T(h_prev[idx[:, 0]], dtype=torch.float32),
            valid=T(valid.reshape(-1)),
            intent=T(intent[fi], dtype=torch.long),
            params=T(params[fi], dtype=torch.long),
            speak=T(speak[fi], dtype=torch.float32),
            frames=T(frames[fi], dtype=torch.float32),
            logp=T(logp[fi], dtype=torch.float32),
            value=T(value[fi], dtype=torch.float32),
            adv=T(np.asarray(adv_all)[fi], dtype=torch.float32),
            ret=T(np.asarray(ret_all)[fi], dtype=torch.float32),
            pred_target=T(pred_t[fi]),
            pred_valid=T(pred_v[fi] & valid.reshape(-1)),
            N=N,
            L=L,
        )

    # ------------------------------------------------------------ update
    def update(self, net: CoreNet, opt: torch.optim.Optimizer, ro: Rollout, bootstrap: dict[int, float], key: Any = 0) -> dict[str, float]:
        c = self.cfg
        ch = self._prepare(net, ro, bootstrap, key)
        if ch is None:
            return {"steps": 0.0}
        N, L = ch.N, ch.L
        per_mb = max(1, c.minibatch_steps // L)
        stats: dict[str, list[float]] = {}
        stop = False
        net.train()
        for ep in range(c.epochs):
            perm = self.rng.permutation(N)
            for s in range(0, N, per_mb):
                ids = perm[s : s + per_mb]
                st = self._mb_loss(net, ch, ids)
                opt.zero_grad(set_to_none=True)
                st["loss_t"].backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), c.max_grad_norm)
                opt.step()
                for k, v in st.items():
                    if k != "loss_t":
                        stats.setdefault(k, []).append(float(v))
                if c.target_kl is not None and st["approx_kl"] > 1.5 * c.target_kl:
                    stop = True
                    break
            if stop:
                break
        net.eval()
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out["steps"] = float(ch.valid.sum())
        out["epochs_done"] = float(ep + 1)
        out["ret_scale"] = self.ret_rms[key].std
        return out

    def _mb_loss(self, net: CoreNet, ch: _Chunks, ids: np.ndarray) -> dict[str, Any]:
        c = self.cfg
        L = ch.L
        n = len(ids)
        fi = (torch.as_tensor(ids).unsqueeze(1) * L + torch.arange(L).unsqueeze(0)).reshape(-1)
        obs = {k: v[fi] for k, v in ch.obs.items()}
        out = net.forward_seq(obs, ch.h0[torch.as_tensor(ids)], n, L)
        valid = ch.valid[fi]
        vf = valid.to(torch.float32)
        cnt = vf.sum().clamp_min(1.0)
        intent, params = ch.intent[fi], ch.params[fi]
        lpe = net.log_prob_entropy(out, obs, intent, params, ch.speak[fi], ch.frames[fi])
        adv = ch.adv[fi]
        m = (adv * vf).sum() / cnt
        sd = torch.sqrt((((adv - m) ** 2) * vf).sum() / cnt).clamp_min(1e-6)
        adv = (adv - m) / sd
        ratio = torch.exp(lpe["logp"] - ch.logp[fi])
        pg = -torch.min(ratio * adv, ratio.clamp(1 - c.clip, 1 + c.clip) * adv)
        pg_loss = (pg * vf).sum() / cnt
        v = out["value"]
        v_old, ret = ch.value[fi], ch.ret[fi]
        v_cl = v_old + (v - v_old).clamp(-c.value_clip, c.value_clip)
        v_loss = 0.5 * (torch.max((v - ret) ** 2, (v_cl - ret) ** 2) * vf).sum() / cnt
        ent = (lpe["entropy"] * vf).sum() / cnt
        loss = pg_loss + c.vf_coef * v_loss - c.ent_coef * ent
        st: dict[str, Any] = {"pg_loss": pg_loss.item(), "v_loss": v_loss.item(), "entropy": ent.item()}
        with torch.no_grad():
            lr_ = lpe["logp"] - ch.logp[fi]
            st["approx_kl"] = float((((ratio - 1) - lr_) * vf).sum() / cnt)
            st["clip_frac"] = float((((ratio - 1).abs() > c.clip).to(torch.float32) * vf).sum() / cnt)
        if c.pred_coef > 0:
            pv = ch.pred_valid[fi].to(torch.float32)
            pred = net.predict_self(out["z"], intent)
            pl = (((pred - ch.pred_target[fi]) ** 2).mean(-1) * pv).sum() / pv.sum().clamp_min(1.0)
            loss = loss + c.pred_coef * pl
            st["pred_loss"] = pl.item()
        if net.cfg.speak and (c.signal_coef > 0):
            gate, mu, log_std = net.speech(out["z"])
            info = signalling_info(mu, log_std, vf) / mu.shape[-1] + gate_info(gate[valid])
            loss = loss - c.signal_coef * info
            st["signal_info"] = info.item()
        if net.cfg.listen and c.listen_coef > 0:
            heard = obs["h_mask"].any(-1) & valid
            if heard.any():
                hs = out["h"]  # [n,L,H] stato DOPO ogni passo
                h_prev = torch.cat([ch.h0[torch.as_tensor(ids)].unsqueeze(1), hs[:, :-1]], 1).reshape(n * L, -1)
                sel = heard.nonzero().squeeze(-1)
                sub = {k: v[sel] for k, v in obs.items()}
                x_cf, _ = net.encode_set(sub, drop_heard=True)
                h_cf, _ = net.gru(x_cf.unsqueeze(1), h_prev[sel].unsqueeze(0).contiguous())
                lg_cf = net.intent_head(net.trunk(h_cf.squeeze(1)))
                lg_cf = torch.where(net.intent_mask(sub), lg_cf, torch.full_like(lg_cf, -1e9))
                p_m = F.softmax(out["intent_logits"][sel], -1)
                p_0 = F.softmax(lg_cf, -1)
                pl1 = (p_m - p_0).abs().sum(-1).mean()
                loss = loss - c.listen_coef * pl1
                st["listen_l1"] = pl1.item()
        st["loss_t"] = loss
        return st
