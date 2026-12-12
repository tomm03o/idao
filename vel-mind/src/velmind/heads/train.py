"""Avvio delle teste di campo attraverso un canale simulato (passi 2–6 del documento).

Pipeline (identica per un modello tiny di test e per un CausalLM vero):

1. **Corpus di attivazioni** (:class:`ActivationCorpus`): per ogni episodio del
   gioco si passa il contesto di A nel modello e si cattura lo stato ``h`` allo
   strato ``L`` sulla posizione dell'evento (``EVT``). Salvabile in safetensors.
2. **Avvio delle teste** (:class:`ChannelTrainer`): ``S_φ`` (parola) e ``L_ψ``
   (ascolto) si addestrano insieme attraverso :class:`DifferentiableChannel`
   (attenuazione, direzione, interferenti, rumore riparametrizzato, costo
   energetico). B non vede testo: i frame ricevuti diventano token morbidi nel
   *suo* contesto e uno stato della sua mente (all'ultima posizione, token
   ``QRY``) alimenta :class:`Reader`, che ricostruisce il contenuto strutturato
   e, finché λ_t > 0, anche la frase-obiettivo nella lingua giocattolo.
3. **Distacco**: ``λ_t`` scende a zero (coseno o lineare) e vi resta.
4. **Dialogo ricorsivo**: ``mode="exchange"`` con 2–8 turni; a ogni turno chi
   parla rilegge il proprio contesto esteso coi token morbidi ascoltati; la
   backprop attraversa tutti i turni.

Loss:  L = L_contenuto + λ_t L_frase + α·E_parola + μ·L_predizione.

Mente: ``mind_mode`` ∈ {"frozen" (solo teste, default), "lora" (peft su q/v),
"full"}. A e B sono la stessa specie: stessi pesi di mente e stesse teste,
contesti diversi.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..schema import MAX_FRAMES
from . import hooks
from .channel_torch import ChannelParams, ChannelSampler, DifferentiableChannel
from .listen import ListenHead
from .referential import EVT, QRY, SLOT, GameBatch, ReferentialGame
from .speech import SpeechHead, effective_length, frame_power

__all__ = [
    "HeadsConfig",
    "TrainConfig",
    "Reader",
    "Heads",
    "Context",
    "ContextBuilder",
    "OffsetContextBuilder",
    "ActivationCorpus",
    "ChannelTrainer",
    "lambda_schedule",
    "save_heads",
    "load_heads",
]


# ----------------------------------------------------------------------------
# Configurazioni e moduli
# ----------------------------------------------------------------------------
@dataclass
class HeadsConfig:
    d_model: int
    cards: tuple[int, ...] = ()  # cardinalità dei campi del contenuto
    word_vocab: int = 0
    n_cell: int = 0
    n_frames: int = MAX_FRAMES
    speech_hidden: int = 256
    max_amp: float = 2.0
    shrink: float = 0.02
    listen_inner: Optional[int] = None
    listen_layers: int = 2
    listen_heads: int = 4
    sender_dim: int = 0
    reader_hidden: int = 256
    out_scale: float = 1.0


@dataclass
class TrainConfig:
    layer: Optional[int] = None  # indice in hidden_states; None = metà profondità
    mind_mode: str = "frozen"  # frozen | lora | full
    lora_r: int = 8
    lora_alpha: int = 16
    lora_targets: tuple[str, ...] = ("q_proj", "v_proj")
    token_offset: int = 4  # id modello = id gioco + offset
    lr: float = 2e-3
    mind_lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    batch_size: int = 64
    n_turns: int = 1
    alpha: float = 0.0  # peso dell'energia di parola
    mu: float = 0.1  # peso della predizione dell'osservazione
    lam0: float = 1.0
    lam_hold: float = 0.1  # frazione iniziale a λ costante
    lam_zero_at: float = 0.6  # frazione di training in cui λ raggiunge 0
    lam_kind: str = "cosine"  # cosine | linear
    sigma: Optional[float] = None  # None = campionato da sampler.sigma_range
    interferer_amp: float = 1.0
    n_senders: int = 8
    seed: int = 0


class Reader(nn.Module):
    """Teste di lettura sullo stato finale della mente di chi ascolta."""

    def __init__(self, d: int, cards: Sequence[int], word_vocab: int, n_cell: int, hidden: int = 256):
        super().__init__()
        self.n_fields = len(cards)
        self.word_vocab = word_vocab
        self.trunk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden))
        self.content = nn.ModuleList([nn.Linear(hidden, c) for c in cards])
        self.sentence = nn.Linear(hidden, self.n_fields * word_vocab) if word_vocab else None
        self.predict = nn.Linear(hidden, n_cell) if n_cell else None

    def forward(self, h: torch.Tensor):
        z = F.gelu(self.trunk(h), approximate="tanh")
        content = [lin(z) for lin in self.content]
        sent = self.sentence(z).view(h.shape[0], self.n_fields, self.word_vocab) if self.sentence is not None else None
        pred = self.predict(z) if self.predict is not None else None
        return content, sent, pred


class Heads(nn.Module):
    def __init__(self, cfg: HeadsConfig):
        super().__init__()
        self.cfg = cfg
        self.speech = SpeechHead(cfg.d_model, cfg.n_frames, cfg.speech_hidden, cfg.max_amp, cfg.shrink)
        self.listen = ListenHead(
            cfg.d_model,
            d_inner=cfg.listen_inner,
            n_layers=cfg.listen_layers,
            n_heads=cfg.listen_heads,
            max_frames=cfg.n_frames,
            out_scale=cfg.out_scale,
            sender_dim=cfg.sender_dim,
        )
        self.reader = Reader(cfg.d_model, cfg.cards, cfg.word_vocab, cfg.n_cell, cfg.reader_hidden)


def save_heads(heads: Heads, path: str | Path) -> None:
    """Checkpoint safetensors (pesi + configurazione in metadata)."""
    from safetensors.torch import save_file

    state = {k: v.detach().contiguous().cpu() for k, v in heads.state_dict().items()}
    meta = {"velmind_heads_config": json.dumps(asdict(heads.cfg))}
    save_file(state, str(path), metadata=meta)


def load_heads(path: str | Path) -> Heads:
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    raw = json.loads(meta["velmind_heads_config"])
    raw["cards"] = tuple(raw["cards"])
    heads = Heads(HeadsConfig(**raw))
    heads.load_state_dict(load_file(str(path)))
    return heads


# ----------------------------------------------------------------------------
# Costruzione dei contesti
# ----------------------------------------------------------------------------
@dataclass
class Context:
    input_ids: torch.Tensor  # [B,S]
    attention_mask: torch.Tensor  # [B,S]
    slot_positions: torch.Tensor  # [n_slots] o [B,n_slots]
    last_pos: torch.Tensor  # [B]


class ContextBuilder(Protocol):
    """Per un modello vero si fornisce un builder che renderizza il contesto con
    la lingua inventata; deve restituire ``n_slots`` posizioni di segnaposto."""

    def build(self, role: str, content: torch.Tensor, n_slots: int, tail: int) -> Context: ...


class OffsetContextBuilder:
    """[BOS, token dei campi noti, SLOT×n_slots, tail] con id = id gioco + offset."""

    def __init__(self, game: ReferentialGame, offset: int):
        self.game, self.offset = game, offset

    def build(self, role: str, content: torch.Tensor, n_slots: int, tail: int) -> Context:
        known = self.game.known_idx(role)
        ctx = self.game.context_tokens(content, known)  # [B, 1+len]
        B, n_ctx = ctx.shape
        slots = torch.full((B, n_slots), SLOT, dtype=torch.long)
        ids = torch.cat([ctx, slots, torch.full((B, 1), tail, dtype=torch.long)], dim=1) + self.offset
        mask = torch.ones_like(ids)
        pos = torch.arange(n_ctx, n_ctx + n_slots)
        return Context(ids, mask, pos, hooks.last_valid_position(mask))


# ----------------------------------------------------------------------------
# Corpus di attivazioni
# ----------------------------------------------------------------------------
@dataclass
class ActivationCorpus:
    h: torch.Tensor  # [N,d] stato di A allo strato L sulla posizione EVT
    content: torch.Tensor  # [N,F]
    words: torch.Tensor  # [N,F]
    obs_next: torch.Tensor  # [N]
    layer: int

    def __len__(self) -> int:
        return self.h.shape[0]

    def sample(self, batch: int, rng: np.random.Generator) -> tuple[GameBatch, torch.Tensor]:
        idx = torch.from_numpy(rng.integers(0, len(self), size=batch))
        return GameBatch(self.content[idx], self.words[idx], self.obs_next[idx]), self.h[idx].float()

    def save(self, path: str | Path) -> None:
        from safetensors.torch import save_file

        h16 = self.h.half().contiguous()
        if not torch.isfinite(h16).all():
            raise ValueError("stati fuori dal range fp16 (|h| > 65504): normalizzare o salvare in fp32")
        save_file(
            {"h": h16, "content": self.content, "words": self.words, "obs_next": self.obs_next},
            str(path),
            metadata={"layer": str(self.layer)},
        )

    @classmethod
    def load(cls, path: str | Path) -> "ActivationCorpus":
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(str(path), framework="pt") as f:
            layer = int((f.metadata() or {})["layer"])
        t = load_file(str(path))
        return cls(t["h"].float(), t["content"], t["words"], t["obs_next"], layer)


# ----------------------------------------------------------------------------
# Schedule di λ
# ----------------------------------------------------------------------------
def lambda_schedule(step: int, total: int, lam0: float = 1.0, hold: float = 0.1, zero_at: float = 0.6, kind: str = "cosine") -> float:
    """λ_t: ``lam0`` fino a ``hold``·total, poi scende a 0 in ``zero_at``·total e resta 0."""
    if not 0 <= hold < zero_at <= 1:
        raise ValueError("richiesto 0 <= hold < zero_at <= 1")
    t = step / max(total, 1)
    if t <= hold:
        return lam0
    if t >= zero_at:
        return 0.0
    u = (t - hold) / (zero_at - hold)
    if kind == "cosine":
        return lam0 * 0.5 * (1.0 + math.cos(math.pi * u))
    if kind == "linear":
        return lam0 * (1.0 - u)
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------
@dataclass
class DialogueOut:
    frames: list[torch.Tensor]  # x per turno [B,T,8,4]
    received: list[torch.Tensor]  # y per turno
    energy: torch.Tensor  # [B] somma sui turni
    logits: dict[str, tuple]  # ruolo → (content logits, sentence logits, pred logits)


class ChannelTrainer:
    def __init__(
        self,
        model,
        game: ReferentialGame,
        cfg: TrainConfig | None = None,
        heads_cfg: HeadsConfig | None = None,
        sampler: ChannelSampler | None = None,
        context_builder: ContextBuilder | None = None,
    ):
        self.cfg = cfg or TrainConfig()
        self.game = game
        game.check_turns(self.cfg.n_turns)
        torch.manual_seed(self.cfg.seed)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.gen = torch.Generator().manual_seed(self.cfg.seed)

        self.d = int(model.config.hidden_size)
        n_hidden = int(model.config.num_hidden_layers) + 1
        self.layer = self.cfg.layer if self.cfg.layer is not None else n_hidden // 2
        if not 0 <= self.layer < n_hidden:
            raise ValueError(f"layer {self.layer} fuori range [0,{n_hidden})")
        if model.get_input_embeddings().num_embeddings < game.vocab_size + self.cfg.token_offset and context_builder is None:
            raise ValueError("vocabolario del modello troppo piccolo per il gioco + offset")
        self.model = self._prepare_mind(model)
        self.builder = context_builder or OffsetContextBuilder(game, self.cfg.token_offset)

        hc = heads_cfg or HeadsConfig(d_model=self.d)
        hc = HeadsConfig(**{**asdict(hc), "d_model": self.d, "cards": tuple(int(c) for c in game.cards), "word_vocab": game.language.vocab, "n_cell": game.n_cell_types})
        if hc.out_scale == 1.0:
            hc.out_scale = hooks.embedding_rms(model)
        self.heads = Heads(hc)
        self.channel = DifferentiableChannel(r0=(sampler.r0 if sampler else 4.0), interferer_amp=self.cfg.interferer_amp)
        self.sampler = sampler or ChannelSampler()
        self.sender_table = torch.randn(self.cfg.n_senders, max(hc.sender_dim, 1), generator=torch.Generator().manual_seed(self.cfg.seed + 1))

        groups = [{"params": list(self.heads.parameters()), "lr": self.cfg.lr}]
        mind_params = [p for p in self.model.parameters() if p.requires_grad]
        if mind_params:
            groups.append({"params": mind_params, "lr": self.cfg.mind_lr})
        self.opt = torch.optim.AdamW(groups, weight_decay=self.cfg.weight_decay)
        self.step = 0
        self.history: list[dict] = []

    # -- mente ---------------------------------------------------------------
    def _prepare_mind(self, model):
        mode = self.cfg.mind_mode
        model.eval()  # niente dropout: gli stati sono deterministici
        if mode == "frozen":
            for p in model.parameters():
                p.requires_grad_(False)
            return model
        if mode == "full":
            for p in model.parameters():
                p.requires_grad_(True)
            return model
        if mode == "lora":
            from peft import LoraConfig, get_peft_model

            for p in model.parameters():
                p.requires_grad_(False)
            lc = LoraConfig(r=self.cfg.lora_r, lora_alpha=self.cfg.lora_alpha, target_modules=list(self.cfg.lora_targets), lora_dropout=0.0, bias="none")
            peft_model = get_peft_model(model, lc)
            peft_model.eval()
            return peft_model
        raise ValueError(f"mind_mode sconosciuto: {mode}")

    @property
    def mind_trainable(self) -> bool:
        return self.cfg.mind_mode != "frozen"

    def _states(self, role: str, content: torch.Tensor, heard: list[torch.Tensor], tail: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(h allo strato L, stato finale) all'ultima posizione del contesto di ``role``."""
        T = self.heads.cfg.n_frames
        n_slots = T * len(heard)
        ctx = self.builder.build(role, content, n_slots, tail)
        soft = torch.cat(heard, dim=1) if heard else None
        grad = bool(heard) or self.mind_trainable
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            st = hooks.run_mind(
                self.model,
                ctx.input_ids,
                ctx.attention_mask,
                soft=soft,
                soft_positions=ctx.slot_positions if soft is not None else None,
                capture=(self.layer, -1),
            )
        hL = hooks.gather_positions(st.layers[self.layer], ctx.last_pos)
        hF = hooks.gather_positions(st.layers[-1], ctx.last_pos)
        return hL, hF

    # -- corpus ---------------------------------------------------------------
    @torch.no_grad()
    def build_corpus(self, n: int, batch: int = 256) -> ActivationCorpus:
        """Passo 2: stato di A allo strato L sulla posizione dell'evento, per n episodi."""
        hs, cs, ws, os_ = [], [], [], []
        done = 0
        while done < n:
            b = min(batch, n - done)
            gb = self.game.sample(b, self.rng)
            hL, _ = self._states("A", gb.content, [], EVT)
            hs.append(hL.float())
            cs.append(gb.content)
            ws.append(gb.words)
            os_.append(gb.obs_next)
            done += b
        return ActivationCorpus(torch.cat(hs), torch.cat(cs), torch.cat(ws), torch.cat(os_), self.layer)

    # -- dialogo ---------------------------------------------------------------
    def dialogue(
        self,
        gb: GameBatch,
        sigma: float | None = None,
        generator: torch.Generator | None = None,
        cached_h0: torch.Tensor | None = None,
    ) -> DialogueOut:
        g = generator or self.gen
        B = gb.content.shape[0]
        sigma = sigma if sigma is not None else self.cfg.sigma
        heard: dict[str, list[torch.Tensor]] = {"A": [], "B": []}
        frames, received = [], []
        energy = torch.zeros(B)
        for k in range(self.cfg.n_turns):
            sp = self.game.turn_speaker(k)
            ls = "B" if sp == "A" else "A"
            if k == 0 and cached_h0 is not None:
                h = cached_h0
            else:
                h, _ = self._states(sp, gb.content, heard[sp], EVT)
            x = self.heads.speech(h)
            params = self.sampler.sample(B, g, sigma)
            y, en = self.channel(x, params, g)
            sender = None
            if self.heads.cfg.sender_dim > 0:
                ids = torch.randint(0, self.cfg.n_senders, (B,), generator=g)
                sender = self.sender_table[ids][:, : self.heads.cfg.sender_dim]
            e = self.heads.listen(y, sender)
            heard[ls].append(e)
            frames.append(x)
            received.append(y)
            energy = energy + en
        logits = {}
        for role in self.game.roles_reading():
            _, hF = self._states(role, gb.content, heard[role], QRY)
            logits[role] = self.heads.reader(hF)
        return DialogueOut(frames, received, energy, logits)

    # -- loss ------------------------------------------------------------------
    def _losses(self, out: DialogueOut, gb: GameBatch, lam: float) -> tuple[torch.Tensor, dict]:
        game, cfg = self.game, self.cfg
        lc, ls_, lp = [], [], []
        stats = {"acc": {}, "joint": []}
        slot_field = game.language.slot_field()
        for role, (clog, slog, plog) in out.logits.items():
            idx = game.reconstruct_idx(role)
            lc.append(torch.stack([F.cross_entropy(clog[f], gb.content[:, f]) for f in idx]).mean())
            if slog is not None:
                slots = [j for j in range(game.n_fields) if int(slot_field[j]) in idx]
                ls_.append(torch.stack([F.cross_entropy(slog[:, j], gb.words[:, j]) for j in slots]).mean())
            if plog is not None and game.predicts_obs(role):
                lp.append(F.cross_entropy(plog, gb.obs_next))
            ok = torch.ones(gb.content.shape[0], dtype=torch.bool)
            for f in idx:
                hit = clog[f].argmax(-1) == gb.content[:, f]
                stats["acc"].setdefault(game.fields[f].name, []).append(float(hit.float().mean()))
                ok &= hit
            stats["joint"].append(float(ok.float().mean()))
        L_content = torch.stack(lc).mean()
        L_sent = torch.stack(ls_).mean() if ls_ else torch.zeros(())
        L_pred = torch.stack(lp).mean() if lp else torch.zeros(())
        E = out.energy.mean()
        loss = L_content + lam * L_sent + cfg.alpha * E + cfg.mu * L_pred
        power = torch.stack([frame_power(x).sum(1) for x in out.frames]).mean().detach()
        metrics = {
            "loss": float(loss.detach()),
            "L_content": float(L_content.detach()),
            "L_sentence": float(L_sent.detach()),
            "L_pred": float(L_pred.detach()),
            "energy": float(E.detach()),
            "power_per_utt": float(power),
            "lam": lam,
            "acc": {k: float(np.mean(v)) for k, v in stats["acc"].items()},
            "acc_mean": float(np.mean([np.mean(v) for v in stats["acc"].values()])),
            "joint": float(np.mean(stats["joint"])),
        }
        return loss, metrics

    def train_step(self, total_steps: int, corpus: ActivationCorpus | None = None) -> dict:
        cfg = self.cfg
        lam = lambda_schedule(self.step, total_steps, cfg.lam0, cfg.lam_hold, cfg.lam_zero_at, cfg.lam_kind)
        cached = None
        if corpus is not None:
            if self.mind_trainable:
                raise ValueError("il corpus di attivazioni è valido solo con mente congelata")
            gb, cached = corpus.sample(cfg.batch_size, self.rng)
        else:
            gb = self.game.sample(cfg.batch_size, self.rng)
        self.heads.train()
        out = self.dialogue(gb, cached_h0=cached)
        loss, metrics = self._losses(out, gb, lam)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for grp in self.opt.param_groups for p in grp["params"]]
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        self.opt.step()
        self.step += 1
        metrics["step"] = self.step
        return metrics

    def fit(self, steps: int, corpus: ActivationCorpus | None = None, log_every: int = 0, callback: Callable[[dict], None] | None = None) -> list[dict]:
        """Esegue ``steps`` passi; il schedule di λ è calcolato su ``steps`` totali."""
        base = self.step
        self.step = 0
        log: list[dict] = []
        t0 = time.time()
        for _ in range(steps):
            m = self.train_step(steps, corpus)
            m["elapsed"] = time.time() - t0
            log.append(m)
            if callback:
                callback(m)
            if log_every and m["step"] % log_every == 0:
                print(f"[{m['step']:5d}] loss={m['loss']:.3f} acc={m['acc_mean']:.3f} joint={m['joint']:.3f} lam={m['lam']:.2f} P={m['power_per_utt']:.2f}")
        self.step = base + steps
        self.history.extend(log)
        return log

    @torch.no_grad()
    def evaluate(self, n: int = 512, sigma: float | None = 0.1, seed: int = 12345, batch: int = 256) -> dict:
        """Accuratezza di ricostruzione con rumore fisso ``sigma`` e seed fisso (λ non conta)."""
        self.heads.eval()
        g = torch.Generator().manual_seed(seed)
        rng = np.random.default_rng(seed)
        accs: dict[str, list[float]] = {}
        joints, powers, lens, ws = [], [], [], []
        done = 0
        while done < n:
            b = min(batch, n - done)
            gb = self.game.sample(b, rng)
            out = self.dialogue(gb, sigma=sigma, generator=g)
            _, m = self._losses(out, gb, 0.0)
            for k, v in m["acc"].items():
                accs.setdefault(k, []).append(v * b)
            joints.append(m["joint"] * b)
            powers.append(m["power_per_utt"] * b)
            lens.append(float(torch.stack([effective_length(x).float().mean() for x in out.frames]).mean()) * b)
            ws.append(b)
            done += b
        N = sum(ws)
        acc = {k: sum(v) / N for k, v in accs.items()}
        chance = {f.name: 1.0 / f.card for f in self.game.fields if f.name in acc}
        return {
            "acc": acc,
            "acc_mean": float(np.mean(list(acc.values()))),
            "chance_mean": float(np.mean(list(chance.values()))),
            "joint": sum(joints) / N,
            "chance_joint": float(np.prod(list(chance.values()))) if self.cfg.n_turns == 1 else float("nan"),
            "power_per_utt": sum(powers) / N,
            "mean_length": sum(lens) / N,
            "sigma": sigma,
        }

    # -- persistenza -----------------------------------------------------------
    def save(self, path: str | Path) -> None:
        save_heads(self.heads, path)

    def load(self, path: str | Path) -> None:
        h = load_heads(path)
        self.heads.load_state_dict(h.state_dict())

    def save_mind_adapter(self, directory: str | Path) -> None:
        if self.cfg.mind_mode != "lora":
            raise RuntimeError("nessun adapter LoRA da salvare")
        self.model.save_pretrained(str(directory))
