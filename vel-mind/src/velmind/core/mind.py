"""Ciclo della popolazione guidata dal nucleo (Sistema 1), con campo e sonno.

Per tick::

    observe → campo: ricezione (controlli causali) → esito dell'azione precedente
      → mappa cognitiva → [sonno: PPO per lignaggio] → codifica → rete (batch per lignaggio)
      → azione + parola → campo: emissione (costo) → eventi → world.step → morti

Il nucleo agisce a ogni tick per ogni individuo vivo: una passata in batch di una
rete da ~10^5 parametri costa meno del mondo stesso. Le decisioni del Sistema 2
(LLM), se presente, entrano come *consiglio* nell'osservazione (``advisor``):
il nucleo impara con PPO quanto fidarsene, invece di subire un override.

Eventi (schema v1.0 di emergence_lab): ``utterance`` (mode ``field``, frame
emessi, ``referent`` dal ground truth se il mondo lo fornisce), ``listen_trial``
ESATTI (distribuzione della policy dell'ascoltatore, non campioni),
``self_prediction`` (testa di predizione di sé contro persistenza),
``activation_snapshot`` (stato nascosto, per le sonde nostre: non rientra mai).
"""
from __future__ import annotations

import copy
import io
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import torch

from ..events import EventSink, NullSink
from ..field import FieldChannel
from ..schema import (
    Action,
    AgentState,
    FRAME_DIM,
    HeardSignal,
    MindOutput,
    N_BANDS,
    N_COMP,
    Observation,
    StepResult,
    Utterance,
    World,
)
from .cogmap import CogMap, CogMapConfig
from .drives import DriveConfig, drive_reward
from .encoding import EncodedBatch, EncoderConfig, ObsEncoder
from .iterated import IteratedConfig, reset_comm, transmit
from .net import CoreNet, NetConfig, load_state_dict_numpy, state_dict_numpy
from .ppo import PPOConfig, PPOTrainer, Rollout, RunningMeanStd, StepRows

CHANNEL_CONTROLS = ("none", "silent", "random_speaker", "scrambled")
# Ablazioni del Sistema 2 (stesso costo di pensiero in tutte): "zeroed" = il nucleo non
# vede mai il consiglio; "permuted" = riceve il consiglio destinato a un altro individuo.
ADVICE_CONTROLS = ("none", "zeroed", "permuted")


class Advisor(Protocol):
    """Sistema 2: consiglio d'azione per individuo (ponte LLM e baseline in ``core.advisor``).

    ``advise`` restituisce i consigli *arrivati* in questo tick (la latenza del pensiero
    è dell'advisor); ``take_costs`` l'energia del pensiero da addebitare al mondo."""

    def advise(self, tick: int, obs: Mapping[int, Observation], states: Mapping[int, AgentState]) -> Mapping[int, Action]: ...

    def take_costs(self) -> Mapping[int, float]: ...


@dataclass
class CoreConfig:
    seed: int = 0
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    net: NetConfig = field(default_factory=NetConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    cogmap: bool = True
    cogmap_cfg: CogMapConfig = field(default_factory=CogMapConfig)
    share: str = "lineage"  # "lineage": una rete per lignaggio | "species": una sola rete
    learn: bool = True
    train_every: int = 64  # tick tra due sonni
    # Il nucleo decide ogni ``act_every`` tick (sfasato per individuo); in mezzo il corpo
    # prosegue l'intento. Motivo (misurato): con una decisione indipendente a ogni tick
    # l'esplorazione è un moto browniano e la politica collassa su "fermati" (riposare
    # allunga la vita); con la persistenza di 4 tick la ricerca copre spazio. È lo stesso
    # principio delle opzioni/action-repeat. Ricompensa e sconto sono quelli esatti del
    # semi-MDP: Σ_j γ^j r_{t+j} e γ^k verso la decisione successiva.
    act_every: int = 4
    min_train_steps: int = 64
    channel_control: str = "none"
    say_beta: float = 0.0
    advice: bool = False
    advice_control: str = "none"
    advice_horizon: int = 64  # tick dopo cui un consiglio vale "età 1"
    listen_trial_every: int = 0
    listen_trials_per_tick: int = 4
    listen_trial_reward: str = "none"  # "none" | "value" (stima del critico, dichiarata nel manifest)
    self_pred_every: int = 0
    self_pred_key: str = "energy"
    snapshot_every: int = 0
    log_utterances: bool = True
    torch_threads: int = 1
    iterated: IteratedConfig | None = None  # apprendimento iterato degli organi della comunicazione
    # Priore di specie (pre-addestramento filogenetico, ``velmind.phylo``): checkpoint con
    # UNA rete (share="species") da cui nasce ogni rete nuova, di qualunque lignaggio.
    # È l'analogo dell'evoluzione: la sopravvivenza si impara su molte generazioni e molti
    # mondi, non in una vita sola (misurato: in una vita il nucleo non batte i pesi congelati).
    # Pulsioni innate (core/drives.py): piacere di concepimento, nascita e cura letto
    # dall'interocezione. ``None`` = ablazione (solo omeostasi del mondo).
    drives: DriveConfig | None = None
    # Fitness inclusiva (Hamilton): alla ricompensa di ciascuno si somma ``kin_weight`` × la
    # ricompensa media degli altri vivi del suo lignaggio, e la morte di un consanguineo
    # costa ai vivi del lignaggio ``kin_weight`` × il valore della morte (diviso tra loro).
    # Misurato: con la sola ricompensa individuale il pre-addestramento impara a ferire i
    # conspecifici (morti per violenza 35 → 76 su 10 episodi contro 17 → 15 a pesi fermi)
    # perché il dolore della vittima non entra nella ricompensa di chi colpisce. È il
    # problema che in natura risolve la selezione di parentela; 0,5 = parentela tra fratelli.
    kin_weight: float = 0.0
    prior: str | None = None
    prior_reset_comm: bool = True  # la lingua non si eredita dal pre-addestramento: riparte da zero
    prior_optim: bool = False  # eredita anche i momenti di Adam del priore

    def __post_init__(self) -> None:
        if self.channel_control not in CHANNEL_CONTROLS:
            raise ValueError(f"channel_control deve essere uno di {CHANNEL_CONTROLS}")
        if self.share not in ("lineage", "species"):
            raise ValueError("share deve essere 'lineage' o 'species'")
        if self.advice_control not in ADVICE_CONTROLS:
            raise ValueError(f"advice_control deve essere uno di {ADVICE_CONTROLS}")
        if self.act_every < 1 or self.train_every % self.act_every:
            raise ValueError("act_every >= 1 e divisore di train_every")
        if self.listen_trial_reward not in ("none", "value"):
            raise ValueError("listen_trial_reward deve essere 'none' o 'value'")


@dataclass
class _RT:
    aid: int
    key: int
    born: int
    h: np.ndarray
    cmap: CogMap
    last_action: Action | None = None
    acted: bool = False
    advice: Action | None = None
    advice_tick: int = 0
    pred: tuple[int, float, float] | None = None  # (tick, predetto, attuale al momento della predizione)
    r_acc: float = 0.0  # ritorno scontato dalla decisione in corso
    r_k: int = 0  # tick trascorsi dalla decisione in corso
    heard: list = field(default_factory=list)  # ultimo segnale ascoltato tra due decisioni
    repro: float | None = None  # ultimo valore interocettivo di riproduzione (pulsioni)
    target_stage: str | None = None  # stadio dell'entità bersaglio dell'azione in corso
    lin: int = 0  # lignaggio (per la fitness inclusiva, indipendente da ``share``)


@dataclass
class CoreStats:
    ticks: int = 0
    agent_steps: int = 0
    utterances: int = 0
    advice: int = 0
    trains: int = 0
    forward_s: float = 0.0
    train_s: float = 0.0
    world_s: float = 0.0
    last_train: dict[str, float] = field(default_factory=dict)
    drives: dict[str, float] = field(default_factory=dict)  # eventi delle pulsioni innate (conteggi)

    def summary(self) -> dict[str, Any]:
        t = max(1, self.ticks)
        return {
            "ticks": self.ticks,
            "agent_steps": self.agent_steps,
            "utterances": self.utterances,
            "advice_delivered": self.advice,
            "trains": self.trains,
            "forward_ms_per_tick": 1e3 * self.forward_s / t,
            "train_s_total": self.train_s,
            "world_ms_per_tick": 1e3 * self.world_s / t,
            "last_train": dict(self.last_train),
            "drives": dict(self.drives),
        }


class CoreMind:
    def __init__(
        self,
        world: World,
        cfg: CoreConfig | None = None,
        field_channel: FieldChannel | None = None,
        sink: EventSink | None = None,
        advisor: Advisor | None = None,
        generation_of: Callable[[int], int] | None = None,
    ):
        self.world = world
        self.cfg = c = cfg or CoreConfig()
        torch.set_num_threads(max(1, c.torch_threads))
        self.space = world.action_space()
        self.enc = ObsEncoder(world.concepts(), self.space, c.encoder, advice=c.advice)
        self.channel = field_channel
        self.sink: EventSink = sink or NullSink()
        if advisor is not None and not c.advice:
            raise ValueError("un advisor richiede CoreConfig.advice=True (il consiglio entra nell'osservazione)")
        self.advisor = advisor
        self.generation_of = generation_of or (lambda aid: 0)
        self.trainer = PPOTrainer(c.ppo, seed=c.seed)
        self.nets: dict[int, CoreNet] = {}
        self.opts: dict[int, torch.optim.Optimizer] = {}
        self.rollouts: dict[int, Rollout] = {}
        self.rt: dict[int, _RT] = {}
        self.stats = CoreStats()
        self._rng = np.random.default_rng(c.seed ^ 0xC0DE)
        # generatore torch dedicato al campionamento delle azioni: riproducibile anche con
        # più menti nello stesso processo (non dipende dallo stato globale di torch)
        self._tg = torch.Generator().manual_seed((c.seed * 2_654_435_761 + 0x5A17) & 0x7FFFFFFFFFFF)
        self._utt_log: list[dict[str, Any]] = []
        self._utt_seq = 0
        self._nil_gen: dict[int, int] = {}
        self._ctx_seq = 0
        self._intent_names = self.space.names()
        self._prior: dict[str, Any] | None = None
        if c.prior:
            self._load_prior(c.prior)

    # ------------------------------------------------------------ reti
    def key_of(self, st: AgentState) -> int:
        return int(st.lineage) if self.cfg.share == "lineage" else 0

    def net(self, key: int) -> CoreNet:
        n = self.nets.get(key)
        if n is None:
            with torch.random.fork_rng(devices=[]):  # init deterministica senza toccare lo stato globale
                torch.manual_seed((self.cfg.seed * 1_000_003 + 7_919 * (key + 1)) & 0x7FFFFFFF)
                n = CoreNet(self.enc, self.cfg.net)
            pr = self._prior
            if pr is not None:
                load_state_dict_numpy(n, pr["net"])
                if self.cfg.prior_reset_comm:
                    reset_comm(n, (self.cfg.seed * 1_000_003 + 15_485_863 * (key + 1)) & 0x7FFFFFFF)
                if pr["rms"] is not None and key not in self.trainer.ret_rms:
                    r = RunningMeanStd()
                    r.load(pr["rms"])
                    self.trainer.ret_rms[key] = r
            n.eval()
            self.nets[key] = n
            self.opts[key] = torch.optim.Adam(n.parameters(), lr=self.cfg.ppo.lr, eps=self.cfg.ppo.adam_eps)
            if pr is not None and pr["opt"] is not None and self.cfg.prior_optim and not self.cfg.prior_reset_comm:
                self.opts[key].load_state_dict(pr["opt"])
            self.rollouts[key] = Rollout()
        return n

    def _load_prior(self, path: str) -> None:
        d = torch.load(path, weights_only=False)
        nets = d["nets"]
        if len(nets) != 1:
            raise ValueError(f"il priore deve avere una sola rete (share='species'), ne ha {len(nets)}: {path}")
        k = next(iter(nets))
        # il registro dei concetti decide quale slot vede quale concetto: deve essere quello del priore
        self.enc.load_state_dict(d["encoder"])
        self._prior = {"net": nets[k], "opt": d.get("opts", {}).get(k), "rms": d.get("ret_rms", {}).get(k)}

    def _kin_term(self, base: Mapping[int, float], alive: Mapping[int, AgentState]) -> dict[int, float]:
        """``kin_weight`` × media della ricompensa degli ALTRI vivi dello stesso lignaggio."""
        tot: dict[int, tuple[float, int]] = {}
        for i, v in base.items():
            L = int(alive[i].lineage)
            s_, n_ = tot.get(L, (0.0, 0))
            tot[L] = (s_ + v, n_ + 1)
        out: dict[int, float] = {}
        for i, v in base.items():
            s_, n_ = tot[int(alive[i].lineage)]
            if n_ > 1:
                out[i] = self.cfg.kin_weight * (s_ - v) / (n_ - 1)
        return out

    def _ensure(self, st: AgentState, tick: int) -> _RT:
        r = self.rt.get(st.agent_id)
        if r is None:
            r = _RT(st.agent_id, self.key_of(st), tick, np.zeros(self.cfg.net.d_hidden, np.float32), CogMap(self.cfg.cogmap_cfg),
                    lin=int(st.lineage))
            self.rt[st.agent_id] = r
            self.net(r.key)
        return r

    # ------------------------------------------------------------ campo
    def _hear(self, tick: int, states: Mapping[int, AgentState], obs: dict[int, Observation]) -> None:
        if self.channel is None or self.cfg.channel_control == "silent" or not self.cfg.net.listen:
            return
        heard = self.channel.receive(tick, states)
        if self.cfg.channel_control == "scrambled" and heard:
            ids = sorted(heard)
            perm = self._rng.permutation(len(ids))
            heard = {ids[k]: heard[ids[int(perm[k])]] for k in range(len(ids))}
        for i, hs in heard.items():
            if i in obs:
                obs[i].heard = list(hs)

    def _random_speaker(self, utts: Mapping[int, Utterance]) -> dict[int, Utterance]:
        out: dict[int, Utterance] = {}
        for i, u in utts.items():
            f = self._rng.standard_normal(u.frames.shape).astype(np.float32)
            f *= float(np.linalg.norm(u.frames)) / max(float(np.linalg.norm(f)), 1e-9)
            out[i] = Utterance(i, u.tick, frames=f, beta=u.beta, theta=u.theta, target=u.target)
        return out

    # ------------------------------------------------------------ tick
    def tick(self) -> StepResult:
        c = self.cfg
        t_all = time.perf_counter()
        w = self.world
        tick = int(w.tick)
        states = w.agent_states()
        obs = dict(w.observe())
        alive = {i: s for i, s in states.items() if s.alive and i in obs}
        self._hear(tick, states, obs)

        ids_all = sorted(alive)
        g = c.ppo.gamma
        sleeping = c.learn and tick > 0 and tick % c.train_every == 0
        ids: list[int] = []
        # ricompensa individuale del tick appena trascorso (omeostasi + pulsioni innate)
        base: dict[int, float] = {}
        for i in ids_all:
            r = self._ensure(alive[i], tick)
            o = obs[i]
            innate = 0.0
            if c.drives is not None:
                innate, r.repro, dev = drive_reward(c.drives, r.repro, o, r.target_stage)
                for k, v in dev.items():
                    self.stats.drives[k] = self.stats.drives.get(k, 0.0) + v
            base[i] = float(o.pleasure) - float(o.pain) + innate
        kin = self._kin_term(base, alive) if c.kin_weight else {}
        for i in ids_all:
            r = self.rt[i]
            o = obs[i]
            if r.acted:  # ricompensa del tick appena trascorso, nella decisione in corso
                r.r_acc += (g ** r.r_k) * (base[i] + kin.get(i, 0.0))
                r.r_k += 1
            if r.pred is not None:
                self._emit_self_pred(i, r, o)
            if c.cogmap:
                r.cmap.observe(o)
            if o.heard:
                r.heard = list(o.heard)
            if sleeping or r.last_action is None or (tick + i) % c.act_every == 0:
                if r.acted:
                    self.rollouts[r.key].set_outcome(i, r.r_acc, False, g ** r.r_k)
                r.r_acc, r.r_k, r.acted = 0.0, 0, False
                if not o.heard and r.heard:
                    o.heard = r.heard  # ciò che ha sentito mentre il corpo proseguiva
                r.heard = []
                ids.append(i)
        think_cost: dict[int, float] = {}
        if self.advisor is not None and ids_all:
            adv = {i: a for i, a in self.advisor.advise(tick, {i: obs[i] for i in ids_all}, alive).items() if i in self.rt and a is not None}
            think_cost = dict(self.advisor.take_costs())
            if c.advice_control == "permuted" and len(adv) > 1:
                keys = sorted(adv)
                perm = self._rng.permutation(len(keys))
                while len(keys) > 1 and np.any(perm == np.arange(len(keys))):  # nessuno riceve il proprio
                    perm = self._rng.permutation(len(keys))
                adv = {keys[k]: adv[keys[int(perm[k])]] for k in range(len(keys))}
            if c.advice_control != "zeroed":
                for i, a in adv.items():
                    self.rt[i].advice, self.rt[i].advice_tick = a, tick
                    self.stats.advice += 1

        outputs: dict[int, MindOutput] = {}
        utts: dict[int, Utterance] = {}
        if ids:
            batch = self.enc.encode(
                [obs[i] for i in ids],
                traits=[alive[i].traits for i in ids],
                stages=[alive[i].stage for i in ids],
                memory=[self.rt[i].cmap.tokens(tick) for i in ids] if c.cogmap else None,
                advice=[(self.rt[i].advice, (tick - self.rt[i].advice_tick) / max(1, c.advice_horizon)) for i in ids] if c.advice else None,
            )
            groups: dict[int, list[int]] = {}
            for row, i in enumerate(ids):
                groups.setdefault(self.rt[i].key, []).append(row)
            if sleeping:
                self._sleep(batch, groups, ids)
            t0 = time.perf_counter()
            for key, rows in sorted(groups.items()):
                self._act(key, batch.rows(rows), [ids[r] for r in rows], tick, alive, obs, outputs, utts)
            self.stats.forward_s += time.perf_counter() - t0
            self.stats.agent_steps += len(ids)

        cost: dict[int, float] = dict(think_cost)
        if utts and self.channel is not None and c.channel_control != "silent":
            send = self._random_speaker(utts) if c.channel_control == "random_speaker" else utts
            # La parola decisa al tick t parte all'inizio di t+1: con il timbro t il canale
            # consegnerebbe i segnali a ritardo 0 (aria entro ~v/2 celle, contatto) a un
            # receive(t) già avvenuto, e andrebbero persi (bug del ciclo Population, PR 11).
            spent = self.channel.emit(tick + 1, send, states)
            for i, e in spent.items():
                cost[i] = cost.get(i, 0.0) + float(e)
            self._log_utterances(tick, send, spent, alive)

        t0 = time.perf_counter()
        res = w.step(outputs, cost)
        self.stats.world_s += time.perf_counter() - t0
        for d in res.deaths:
            r = self.rt.pop(int(d), None)
            if r is not None and r.acted:
                self.rollouts[r.key].set_outcome(int(d), r.r_acc + (g ** (r.r_k + 1)) * c.ppo.death_value, True)
            if r is not None and c.kin_weight:
                # fitness inclusiva: la morte di un consanguineo pesa sui vivi del lignaggio
                kin_alive = [q for q in self.rt.values() if q.lin == r.lin]
                for q in kin_alive:
                    if q.acted:
                        q.r_acc += (g ** q.r_k) * c.kin_weight * c.ppo.death_value / len(kin_alive)
        self.stats.ticks += 1
        return res

    # ------------------------------------------------------------ azione
    @torch.no_grad()
    def _act(self, key, b: EncodedBatch, aids: list[int], tick: int, alive, obs, outputs, utts) -> None:
        c = self.cfg
        net = self.net(key)
        B = len(aids)
        t = net.to_tensors(b)
        h0 = torch.as_tensor(np.stack([self.rt[i].h for i in aids]))
        out = net.forward_seq(t, h0, B, 1)
        g = self._tg

        def cat(logits: torch.Tensor) -> torch.Tensor:
            return torch.multinomial(torch.softmax(logits, -1), 1, generator=g).squeeze(-1)

        intent = cat(out["intent_logits"])
        arg_lg = net.arg_logits(out["z"], out["ptok"], t["target_mask"], intent)
        J = len(arg_lg)
        params = torch.full((B, max(J, 1)), -1, dtype=torch.long)
        act = net.applies[intent]
        for j, lg in enumerate(arg_lg):
            smp = cat(lg)
            params[:, j] = torch.where(act[:, j], smp, torch.full_like(smp, -1))
        T = c.net.say_frames
        if c.net.speak:
            gate, mu, log_std = net.speech(out["z"])
            speak = torch.bernoulli(torch.sigmoid(gate), generator=g)
            eps = torch.randn(mu.shape, generator=g)
            frames = torch.where(speak.bool().unsqueeze(-1), mu + log_std.exp() * eps, torch.zeros_like(mu))
        else:
            speak = torch.zeros(B)
            frames = torch.zeros(B, T * FRAME_DIM)
        lpe = net.log_prob_entropy(out, t, intent, params[:, :J] if J else params[:, :0], speak, frames)
        h_new = out["h"][:, -1].numpy()
        value = out["value"].numpy()
        if c.learn:
            self.rollouts[key].add(StepRows(
                obs=b, tick=tick, h_prev=h0.numpy().copy(), intent=intent.numpy().copy(),
                params=params[:, :J].numpy().copy() if J else np.zeros((B, 0), np.int64),
                speak=speak.numpy().copy(), frames=frames.numpy().copy(), logp=lpe["logp"].numpy().copy(), value=value.copy(),
            ))
        names = self._intent_names
        pred = None
        if c.self_pred_every and tick % c.self_pred_every == 0:
            pred = net.predict_self(out["z"], intent).numpy()
        slot = self.enc.intero.map.get(c.self_pred_key)
        for r_, aid in enumerate(aids):
            rt = self.rt[aid]
            rt.h = h_new[r_].astype(np.float32)
            rt.acted = c.learn
            ii = int(intent[r_])
            args: dict[str, Any] = {}
            rt.target_stage = None
            for pname, j in net.param_order[ii]:
                hs = net.heads_spec[j]
                v = int(params[r_, j])
                args[pname] = hs.options[v] if hs.kind == "concept" else v
                if hs.kind == "percept":
                    ps = obs[aid].percepts
                    if 0 <= v < len(ps) and ps[v].attrs:
                        st_ = ps[v].attrs.get("stage")
                        rt.target_stage = str(st_) if st_ is not None else None
            a = Action(names[ii], args)
            rt.last_action = a
            if c.cogmap:
                rt.cmap.commanded(a)
            outputs[aid] = MindOutput(aid, tick, action=a)
            if c.net.speak and speak[r_] > 0.5:
                fr = frames[r_].numpy().reshape(T, N_BANDS, N_COMP)
                u = Utterance(aid, tick, frames=fr, beta=c.say_beta)
                outputs[aid].utterance = u
                utts[aid] = u
            if pred is not None and slot is not None and c.self_pred_key in obs[aid].intero:
                rt.pred = (tick, float(pred[r_, slot]) / 2.0 + 0.5, float(obs[aid].intero[c.self_pred_key]))
            if c.snapshot_every and tick % c.snapshot_every == 0:
                self._snapshot(aid, tick, rt.h)
        if c.listen_trial_every and tick % c.listen_trial_every == 0:
            self._listen_trials(net, b, t, h0, aids, tick)

    # ------------------------------------------------------------ sonno
    def _sleep(self, batch: EncodedBatch, groups: dict[int, list[int]], ids: list[int]) -> None:
        c = self.cfg
        t0 = time.perf_counter()
        boot: dict[int, dict[int, float]] = {}
        with torch.no_grad():
            for key, rows in groups.items():
                net = self.net(key)
                aids = [ids[r] for r in rows]
                tt = net.to_tensors(batch.rows(rows))
                h0 = torch.as_tensor(np.stack([self.rt[i].h for i in aids]))
                v = net.forward_seq(tt, h0, len(aids), 1)["value"].numpy()
                boot[key] = {a: float(v[k]) for k, a in enumerate(aids)}
        agg: dict[str, list[float]] = {}
        self.stats.trains += 1
        nil = c.iterated is not None and (c.net.speak or c.net.listen) and self.stats.trains % c.iterated.period == 0
        for key, ro in self.rollouts.items():
            # un lignaggio senza vivi ha solo esperienza terminale (la più informativa: le morti)
            if ro.n_steps() >= c.min_train_steps or (key not in groups and ro.n_steps() > 0):
                st = self.trainer.update(self.nets[key], self.opts[key], ro, boot.get(key, {}), key)
                for k, v in st.items():
                    agg.setdefault(k, []).append(v)
                if nil:
                    gen = self._nil_gen.get(key, 0) + 1
                    self._nil_gen[key] = gen
                    for k, v in transmit(self.nets[key], ro, c.iterated, gen).items():
                        agg.setdefault(k, []).append(v)
                    # i moduli nuovi non sono nell'ottimizzatore: lo si ricostruisce
                    self.opts[key] = torch.optim.Adam(self.nets[key].parameters(), lr=c.ppo.lr, eps=c.ppo.adam_eps)
                    self.nets[key].eval()
                ro.clear()
            # sotto la soglia l'esperienza NON si butta (bug misurato: con lignaggi piccoli
            # ogni finestra veniva scartata e l'apprendimento si fermava del tutto); resta
            # on-policy perché la rete non è cambiata, e la sequenza prosegue nella finestra dopo
        self.stats.train_s += time.perf_counter() - t0
        self.stats.last_train = {k: float(np.mean(v)) for k, v in agg.items()}

    # ------------------------------------------------------------ eventi
    def _log_utterances(self, tick: int, utts: Mapping[int, Utterance], spent: Mapping[int, float], alive: Mapping[int, AgentState]) -> None:
        if not self.cfg.log_utterances:
            return
        gt = self.world.ground_truth()
        radius = self.channel.cfg.radius if self.channel is not None else 0.0
        pos = {j: (s.x, s.y) for j, s in alive.items()}
        for i, u in utts.items():
            if i not in alive:
                continue
            sx, sy = pos[i]
            listeners = [j for j, (x, y) in pos.items() if j != i and (x - sx) ** 2 + (y - sy) ** 2 <= radius * radius]
            ref = self.sink.add_array("frames", u.frames.reshape(u.frames.shape[0], FRAME_DIM))
            uid = self._utt_seq
            self._utt_seq += 1
            ev: dict[str, Any] = dict(id=uid, speaker=int(i), listeners=[int(j) for j in listeners], frames=ref,
                                      cost=float(spent.get(i, 0.0)), mode="field")
            referent = referent_of(gt.per_agent.get(i, {}))
            if referent is not None:
                ev["referent"] = referent
            self.sink.emit("utterance", tick, self.generation_of(i), **ev)
            self.stats.utterances += 1
            self._utt_log.append({"id": uid, "tick": tick, "speaker": i, "listeners": set(listeners)})
        del self._utt_log[:-256]

    def _emit_self_pred(self, aid: int, r: _RT, o: Observation) -> None:
        t0, p, before = r.pred
        r.pred = None
        key = self.cfg.self_pred_key
        if key not in o.intero:
            return
        self.sink.emit("self_prediction", int(o.tick), self.generation_of(aid), agent=int(aid), target=key, horizon=int(o.tick) - t0,
                       predicted=float(p), actual=float(o.intero[key]), baseline=float(before))

    def _snapshot(self, aid: int, tick: int, h: np.ndarray) -> None:
        gt = self.world.ground_truth().per_agent.get(aid, {})
        labels = {k: v for k, v in gt.items() if isinstance(v, (int, float, str, bool))}
        ref = self.sink.add_array("act", h.reshape(1, -1))
        self.sink.emit("activation_snapshot", tick, self.generation_of(aid), agent=int(aid), kind="mind", vec=ref, labels=labels)

    @torch.no_grad()
    def _listen_trials(self, net: CoreNet, b: EncodedBatch, t: dict[str, torch.Tensor], h0: torch.Tensor, aids: list[int], tick: int) -> None:
        """Interventi ESATTI sul messaggio ricevuto (Lowe et al. 2019): stesso stato
        nascosto e stessa osservazione, segnale ascoltato fattuale / mescolato nel tempo /
        azzerato / sostituito con quello ricevuto da un altro ascoltatore."""
        c = self.cfg
        cand = [k for k, a in enumerate(aids) if b.h_mask[k].any()]
        if not cand:
            return
        self._rng.shuffle(cand)
        recent = [u for u in self._utt_log if tick - 3 <= u["tick"] <= tick]
        pool = [k for k in range(len(aids)) if b.h_mask[k].any()]

        def heard_by(aid: int) -> dict[str, Any] | None:
            hf = [u for u in recent if aid in u["listeners"]]
            return max(hf, key=lambda x: x["tick"]) if hf else None

        for k in cand[: c.listen_trials_per_tick]:
            j = aids[k]
            u = heard_by(j)
            if u is None:
                continue
            nf = int(b.h_fmask[k, 0].sum())
            if nf == 0:
                continue
            fr = b.h_frames[k, 0, :nf]
            conds: list[tuple[str, np.ndarray, int | None]] = [
                ("factual", fr, None),
                ("shuffled", fr[self._rng.permutation(nf)] if nf > 1 else fr[:, self._rng.permutation(FRAME_DIM)], None),
                ("zeroed", np.zeros_like(fr), None),
            ]
            others = [q for q in pool if q != k]
            if others:
                q = others[int(self._rng.integers(len(others)))]
                nq = int(b.h_fmask[q, 0].sum())
                uq = heard_by(aids[q])
                if nq and uq is not None and uq["id"] != u["id"]:
                    conds.append(("substituted", b.h_frames[q, 0, :nq], int(uq["id"])))
            rows = [b.with_heard(k, [f]) for _, f, _ in conds]
            bb = EncodedBatch.concat(rows)
            tt = net.to_tensors(bb)
            hh = h0[k].unsqueeze(0).repeat(len(rows), 1)
            o = net.forward_seq(tt, hh, len(rows), 1)
            p = torch.softmax(o["intent_logits"], -1).numpy().astype(np.float64)
            p /= p.sum(-1, keepdims=True)
            ctx = self._ctx_seq
            self._ctx_seq += 1
            for ci, (name, _, sub) in enumerate(conds):
                ev: dict[str, Any] = dict(context=ctx, listener=int(j), utterance=int(u["id"]), condition=name,
                                          p_action=[float(x) for x in p[ci]])
                if sub is not None:
                    ev["substitute"] = sub
                if c.listen_trial_reward == "value":
                    ev["reward"] = float(o["value"][ci])
                self.sink.emit("listen_trial", tick, self.generation_of(j), **ev)

    # ------------------------------------------------------------ stato
    def manifest_extra(self) -> dict[str, Any]:
        n0 = next(iter(self.nets.values())) if self.nets else None
        return {
            "action_vocab": list(self._intent_names),
            "mind": {
                "kind": "core",
                "config": _jsonable(asdict(self.cfg)),
                "params_per_net": n0.param_count() if n0 is not None else None,
                "n_nets": len(self.nets),
                "listen_trial_reward": self.cfg.listen_trial_reward,
                "throughput": self.stats.summary(),
            },
        }

    def flush_terminal(self) -> dict[str, float]:
        """Fine episodio per estinzione: addestra sull'esperienza rimasta, tutta terminale
        (nessun bootstrap serve). Con agenti ancora vivi (troncamento) non fa nulla: senza
        l'osservazione corrente il bootstrap non è calcolabile e la finestra si scarta."""
        if not self.cfg.learn or self.rt:
            return {}
        agg: dict[str, list[float]] = {}
        for key, ro in self.rollouts.items():
            if ro.n_steps() > 0:
                for k, v in self.trainer.update(self.nets[key], self.opts[key], ro, {}, key).items():
                    agg.setdefault(k, []).append(v)
                self.nets[key].eval()
            ro.clear()
        return {k: float(np.mean(v)) for k, v in agg.items()}

    def state_dict(self) -> dict[str, Any]:
        return {
            "cfg": _jsonable(asdict(self.cfg)),
            "encoder": self.enc.state_dict(),
            "nets": {k: state_dict_numpy(n) for k, n in self.nets.items()},
            "opts": {k: copy.deepcopy(o.state_dict()) for k, o in self.opts.items()},
            "ret_rms": {k: v.state() for k, v in self.trainer.ret_rms.items()},
        }

    def save(self, path: str) -> None:
        tmp = f"{path}.tmp"
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)

    def load(self, path: str | Mapping[str, Any], load_optim: bool = True) -> None:
        d = torch.load(path, weights_only=False) if isinstance(path, (str, os.PathLike)) else path
        self.enc.load_state_dict(d["encoder"])
        for k, sd in d["nets"].items():
            load_state_dict_numpy(self.net(int(k)), sd)
            if load_optim and k in d["opts"]:
                self.opts[int(k)].load_state_dict(d["opts"][k])
        for k, v in d.get("ret_rms", {}).items():
            r = RunningMeanStd()
            r.load(v)
            self.trainer.ret_rms[k] = r


def referent_of(per_agent: Mapping[str, Any]) -> dict[str, Any] | None:
    """Referente vero (ground truth) come dizionario di attributi categoriali per lang.*:
    ``kind`` = concetto; se il mondo dà lo spostamento (``referent_dy/dx``, vel-world) anche
    ``dir8`` (settore di 45°, riferimento del mondo) e ``dist`` (fasce 0-1, 2-3, 4-7, 8+)."""
    kind = per_agent.get("referent")
    if kind is None:
        return None
    out: dict[str, Any] = {"kind": str(kind)}
    dy, dx = per_agent.get("referent_dy"), per_agent.get("referent_dx")
    if isinstance(dy, (int, float)) and isinstance(dx, (int, float)):
        d = math.hypot(dx, dy)
        out["dir8"] = int(round(math.atan2(-dy, dx) / (math.pi / 4))) % 8 if d > 0 else -1
        out["dist"] = 0 if d < 2 else 1 if d < 4 else 2 if d < 8 else 3
    return out


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, float) and (math.isinf(o) or math.isnan(o)):
        return None
    return o
