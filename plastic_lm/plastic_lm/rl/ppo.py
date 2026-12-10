"""PPO for a PlasticLM agent acting in text gyms - learning while acting.

The language model *is* the policy: pi(a|s) is the softmax of its next-token
logits restricted to the action words, after a chat prompt describing the
observation. A small value head reads the same final hidden state.

Two kinds of learning happen at the same time:

* slow - every ``rollout_steps`` the LoRA adapters (and the value head) are
  updated by PPO on the experience just collected, while the agent keeps
  playing. This is ordinary online RL on the language model weights.
* fast - after every step the agent commits a one-line description of the
  transition to its neural memory (a write-only forward pass whose inner
  gradient step rewrites the fast weights). Decisions read that memory, so the
  policy can improve *within* a task with frozen slow weights.

For PPO the memory state seen at decision time is stored with each sample
(states are immutable, so a reference is a snapshot) and treated as part of
the observation when the policy is re-evaluated.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..envs.text_envs import TextEnv
from ..model import PlasticLM


@dataclass
class PPOConfig:
    n_envs: int = 8
    rollout_steps: int = 32
    epochs: int = 2
    minibatch: int = 16
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    kl_coef: float = 0.0
    lr_lora: float = 1e-4
    lr_value: float = 1e-3
    lr_memory: float = 0.0
    max_grad_norm: float = 1.0
    use_memory: bool = True
    commit: bool = True
    memory_reset: str = "episode"  # "episode" | "never"
    train_layers_from: int = 0
    reward_scale: float = 1.0
    temperature: float = 1.0
    target_kl: float = 0.03  # stop the epoch loop when the policy moved this far (0 = off)


class ValueHead(nn.Module):
    def __init__(self, d_model: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h):
        return self.net(h.float()).squeeze(-1)


class LMPolicy(nn.Module):
    def __init__(self, model: PlasticLM, env: TextEnv, temperature: float = 1.0):
        super().__init__()
        self.model = model
        self.env_spec = env
        self.temperature = temperature
        tok = model.tokenizer
        ids = []
        for a in env.actions:
            t = tok(" " + a, add_special_tokens=False).input_ids
            if len(t) != 1:
                raise ValueError(f"action word {a!r} is not a single token ({t}); choose another word")
            ids.append(t[0])
        if len(set(ids)) != len(ids):
            raise ValueError("action tokens must be distinct")
        self.register_buffer("action_ids", torch.tensor(ids), persistent=False)
        self.value_head = ValueHead(model.base.config.hidden_size).to(model.device)
        self._cache: dict[str, list[int]] = {}

    def prompt_ids(self, obs: str) -> list[int]:
        ids = self._cache.get(obs)
        if ids is None:
            tok = self.model.tokenizer
            msgs = [{"role": "system", "content": self.env_spec.system_prompt},
                    {"role": "user", "content": self.env_spec.user_prompt(obs)}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            text += self.env_spec.action_prefix
            ids = tok(text, add_special_tokens=False).input_ids
            if len(self._cache) > 50000:
                self._cache.clear()
            self._cache[obs] = ids
        return ids

    def _left_pad(self, seqs: list[list[int]]):
        T = max(len(s) for s in seqs)
        pad = self.model.tokenizer.pad_token_id
        ids = torch.full((len(seqs), T), pad, dtype=torch.long)
        attn = torch.zeros(len(seqs), T, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, T - len(s):] = torch.tensor(s)
            attn[i, T - len(s):] = 1
        return ids.to(self.model.device), attn.to(self.model.device)

    def forward(self, seqs: list[list[int]], mem_state, use_memory: bool = True):
        """Returns (action logits (B,A), values (B,)). The memory is read, never written."""
        ids, attn = self._left_pad(seqs)
        zeros = torch.zeros_like(attn)
        if use_memory:
            _, _, hid = self.model(ids, attention_mask=attn, mem_state=mem_state, write_mask=zeros,
                                   logits_to_keep=1, return_hidden=True)
        else:
            with self.model.memory_off():
                _, _, hid = self.model(ids, attention_mask=attn, logits_to_keep=1, return_hidden=True)
        h = hid[:, -1]
        logits = self.model.base.lm_head(h)[:, self.action_ids].float() / self.temperature
        return logits, self.value_head(h)

    @torch.no_grad()
    def reference_logits(self, seqs: list[list[int]]):
        ids, attn = self._left_pad(seqs)
        with self.model.reference():
            _, _, hid = self.model(ids, attention_mask=attn, logits_to_keep=1, return_hidden=True)
        return self.model.base.lm_head(hid[:, -1])[:, self.action_ids].float() / self.temperature


def _reset_rows(model: PlasticLM, state, rows: list[int]):
    if not rows:
        return state
    B = next(iter(state.values())).batch_size
    fresh = model.init_memory(B)
    mask = torch.zeros(B, dtype=torch.bool)
    mask[rows] = True
    out = {}
    for k, s in state.items():
        f = fresh[k]
        out[k] = type(s)(**{n: torch.where(mask.view(-1, *([1] * (getattr(s, n).dim() - 1))), getattr(f, n), getattr(s, n))
                            if getattr(s, n).shape == getattr(f, n).shape else getattr(s, n)
                            for n in s.tensor_fields()})
    return out


@torch.no_grad()
def commit_transitions(model: PlasticLM, env_spec: TextEnv, texts: list[str | None], state):
    """Write one experience line per env into the fast memory (None = nothing to write)."""
    tok = model.tokenizer
    seqs, wms = [], []
    for t in texts:
        msgs = [{"role": "system", "content": env_spec.system_prompt}, {"role": "user", "content": t or ""}]
        ids, wm = model.encode_chat(msgs, add_generation_prompt=False)
        ids, wm = ids[0].tolist(), wm[0].tolist()
        if t is None:
            wm = [0] * len(wm)
        seqs.append(ids)
        wms.append(wm)
    T = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    B = len(seqs)
    ids = torch.full((B, T), pad, dtype=torch.long)
    attn = torch.zeros(B, T, dtype=torch.long)
    wmask = torch.zeros(B, T, dtype=torch.long)
    for i, (s, w) in enumerate(zip(seqs, wms)):
        ids[i, :len(s)] = torch.tensor(s)
        attn[i, :len(s)] = 1
        wmask[i, :len(s)] = torch.tensor(w)
    _, state, _ = model(ids.to(model.device), attention_mask=attn.to(model.device), mem_state=state,
                        write_mask=wmask.to(model.device), write_only=True)
    return model.detach_memory(model.flush_memory(state))


class PPOTrainer:
    def __init__(self, model: PlasticLM, envs: list[TextEnv], cfg: PPOConfig, seed: int = 0):
        self.model = model
        self.envs = envs
        self.cfg = cfg
        self.policy = LMPolicy(model, envs[0], temperature=cfg.temperature)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        # which parameters learn
        n_layers = len(model.layers)
        lora_params = []
        for name, m in model.lora.items():
            li = int(name.split(".")[0])
            train = li >= cfg.train_layers_from
            for p in (m.lora_A, m.lora_B):
                p.requires_grad_(train)
                if train:
                    lora_params.append(p)
        for p in model.memory_parameters():
            p.requires_grad_(cfg.lr_memory > 0)
        groups = [{"params": lora_params, "lr": cfg.lr_lora},
                  {"params": list(self.policy.value_head.parameters()), "lr": cfg.lr_value}]
        if cfg.lr_memory > 0:
            groups.append({"params": model.memory_parameters(), "lr": cfg.lr_memory})
        self.trainable = [p for g in groups for p in g["params"]]
        self.opt = torch.optim.AdamW(groups, weight_decay=0.0)
        self.obs = [e.reset() for e in envs]
        self.mem = model.init_memory(len(envs)) if cfg.use_memory else None
        self.ep_return = np.zeros(len(envs))
        self.ep_len = np.zeros(len(envs), dtype=int)
        self.round_idx = np.zeros(len(envs), dtype=int)
        self.finished: list[dict] = []
        self.round_rewards: dict[int, list[float]] = {}
        self.n_layers = n_layers
        self.iteration = 0
        self.total_steps = 0

    # ---------------------------------------------------------------- rollout
    @torch.no_grad()
    def rollout(self) -> dict:
        cfg = self.cfg
        E = len(self.envs)
        buf = {"seqs": [], "mem": [], "actions": [], "logp": [], "values": [], "rewards": [], "dones": [],
               "ref_logp": []}
        self.model.eval()
        for _ in range(cfg.rollout_steps):
            seqs = [self.policy.prompt_ids(o) for o in self.obs]
            logits, values = self.policy(seqs, self.mem, use_memory=cfg.use_memory)
            dist = torch.distributions.Categorical(logits=logits)
            acts = dist.sample()
            logp = dist.log_prob(acts)
            if cfg.kl_coef > 0:
                ref = torch.log_softmax(self.policy.reference_logits(seqs), -1)
                buf["ref_logp"].append(ref)
            buf["seqs"].append(seqs)
            buf["mem"].append(self.mem)
            buf["actions"].append(acts)
            buf["logp"].append(logp)
            buf["values"].append(values)
            rewards = np.zeros(E)
            dones = np.zeros(E)
            texts = []
            reset_rows = []
            for i, env in enumerate(self.envs):
                a = int(acts[i])
                nobs, r, term, trunc, info = env.step(a)
                done = term or trunc
                rewards[i] = r
                dones[i] = float(done)
                self.ep_return[i] += r
                self.ep_len[i] += 1
                self.round_rewards.setdefault(int(self.round_idx[i]), []).append(r)
                self.round_idx[i] += 1
                texts.append(env.transition_text(self.obs[i], a, r, nobs, done, info) if cfg.commit else None)
                if done:
                    self.finished.append({"return": float(self.ep_return[i]), "len": int(self.ep_len[i]),
                                          "success": bool(info.get("success", False))})
                    self.ep_return[i] = 0
                    self.ep_len[i] = 0
                    self.round_idx[i] = 0
                    nobs = env.reset()
                    if cfg.memory_reset == "episode":
                        reset_rows.append(i)
                self.obs[i] = nobs
            if cfg.use_memory and cfg.commit:
                self.mem = commit_transitions(self.model, self.envs[0], texts, self.mem)
            if cfg.use_memory and reset_rows:
                self.mem = _reset_rows(self.model, self.mem, reset_rows)
            buf["rewards"].append(torch.tensor(rewards * cfg.reward_scale, dtype=torch.float32))
            buf["dones"].append(torch.tensor(dones, dtype=torch.float32))
            self.total_steps += E
        seqs = [self.policy.prompt_ids(o) for o in self.obs]
        _, last_v = self.policy(seqs, self.mem, use_memory=cfg.use_memory)
        # GAE
        T = cfg.rollout_steps
        values = torch.stack(buf["values"])  # (T,E)
        rewards = torch.stack(buf["rewards"])
        dones = torch.stack(buf["dones"])
        adv = torch.zeros(T, E)
        gae = torch.zeros(E)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else values[t + 1]
            nonterm = 1.0 - dones[t]
            delta = rewards[t] + cfg.gamma * nv * nonterm - values[t]
            gae = delta + cfg.gamma * cfg.lam * nonterm * gae
            adv[t] = gae
        buf["adv"] = adv
        buf["returns"] = adv + values
        return buf

    # ----------------------------------------------------------------- update
    def update(self, buf) -> dict:
        cfg = self.cfg
        T, E = buf["adv"].shape
        N = T * E
        flat = [(t, e) for t in range(T) for e in range(E)]
        adv = buf["adv"].reshape(-1)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        old_logp = torch.stack(buf["logp"]).reshape(-1)
        returns = buf["returns"].reshape(-1)
        old_v = torch.stack(buf["values"]).reshape(-1)
        acts = torch.stack(buf["actions"]).reshape(-1)
        ref_logp = torch.stack(buf["ref_logp"]).reshape(N, -1) if buf["ref_logp"] else None
        self.model.train()
        stats = {"pg": [], "vf": [], "ent": [], "kl_old": [], "clipfrac": [], "kl_ref": []}
        for _epoch in range(cfg.epochs):
            if cfg.target_kl and stats["kl_old"] and np.mean(stats["kl_old"][-max(1, N // cfg.minibatch):]) > 1.5 * cfg.target_kl:
                break
            perm = self.rng.permutation(N)
            for s in range(0, N, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                seqs = [buf["seqs"][flat[i][0]][flat[i][1]] for i in idx]
                mem = None
                if cfg.use_memory:
                    mem = PlasticLM.cat_memory([PlasticLM.select_memory(buf["mem"][flat[i][0]],
                                                                        torch.tensor([flat[i][1]])) for i in idx])
                logits, v = self.policy(seqs, mem, use_memory=cfg.use_memory)
                it = torch.as_tensor(idx)
                lp_all = torch.log_softmax(logits, -1)
                lp = lp_all.gather(1, acts[it].unsqueeze(1)).squeeze(1)
                ratio = torch.exp(lp - old_logp[it])
                a = adv_n[it]
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
                v_clip = old_v[it] + torch.clamp(v - old_v[it], -cfg.clip * 10, cfg.clip * 10)
                vf = 0.5 * torch.max((v - returns[it]) ** 2, (v_clip - returns[it]) ** 2).mean()
                ent = -(lp_all.exp() * lp_all).sum(-1).mean()
                loss = pg + cfg.vf_coef * vf - cfg.ent_coef * ent
                if ref_logp is not None:
                    klr = (lp_all.exp() * (lp_all - ref_logp[it])).sum(-1).mean()
                    loss = loss + cfg.kl_coef * klr
                    stats["kl_ref"].append(float(klr))
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.trainable, cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["pg"].append(float(pg))
                    stats["vf"].append(float(vf))
                    stats["ent"].append(float(ent))
                    stats["kl_old"].append(float((old_logp[it] - lp).mean()))
                    stats["clipfrac"].append(float(((ratio - 1).abs() > cfg.clip).float().mean()))
        self.model.eval()
        return {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}

    def train_iteration(self) -> dict:
        t0 = time.time()
        n_fin = len(self.finished)
        self.round_rewards = {}
        buf = self.rollout()
        t1 = time.time()
        upd = self.update(buf)
        self.iteration += 1
        eps = self.finished[n_fin:]
        out = {"iter": self.iteration, "env_steps": self.total_steps, "episodes": len(eps),
               "return": float(np.mean([e["return"] for e in eps])) if eps else float("nan"),
               "success": float(np.mean([e["success"] for e in eps])) if eps else float("nan"),
               "ep_len": float(np.mean([e["len"] for e in eps])) if eps else float("nan"),
               "step_reward": float(torch.stack(buf["rewards"]).mean()) / self.cfg.reward_scale,
               "t_rollout": t1 - t0, "t_update": time.time() - t1,
               "per_round": {k: round(float(np.mean(v)), 3) for k, v in sorted(self.round_rewards.items())}}
        out.update(upd)
        return out

    def save(self, path: str):
        import os
        os.makedirs(path, exist_ok=True)
        self.model.save(path)
        torch.save({"value_head": self.policy.value_head.state_dict(), "cfg": asdict(self.cfg),
                    "iteration": self.iteration}, os.path.join(path, "rl_head.pt"))


@torch.no_grad()
def evaluate_policy(model: PlasticLM, env_factory, n_episodes: int, use_memory: bool = True, commit: bool = True,
                    greedy: bool = True, n_envs: int = 8, memory_reset: str = "episode", policy: LMPolicy | None = None,
                    seed: int = 10_000) -> dict:
    """Run complete episodes; returns mean return, success rate and per-round mean reward."""
    envs = [env_factory(seed + i) for i in range(n_envs)]
    policy = policy or LMPolicy(model, envs[0])
    model.eval()
    obs = [e.reset(seed=seed + 7919 * i) for i, e in enumerate(envs)]
    mem = model.init_memory(n_envs) if use_memory else None
    ret = np.zeros(n_envs)
    rnd = np.zeros(n_envs, dtype=int)
    done_eps = []
    per_round: dict[int, list[float]] = {}
    active = np.ones(n_envs, dtype=bool)
    started = n_envs
    while active.any():
        seqs = [policy.prompt_ids(o) for o in obs]
        logits, _ = policy(seqs, mem, use_memory=use_memory)
        acts = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        texts, reset_rows = [], []
        for i, env in enumerate(envs):
            if not active[i]:
                texts.append(None)
                continue
            a = int(acts[i])
            nobs, r, term, trunc, info = env.step(a)
            ret[i] += r
            per_round.setdefault(int(rnd[i]), []).append(r)
            rnd[i] += 1
            done = term or trunc
            texts.append(env.transition_text(obs[i], a, r, nobs, done, info) if commit else None)
            if done:
                done_eps.append({"return": float(ret[i]), "success": bool(info.get("success", False))})
                ret[i] = 0
                rnd[i] = 0
                if memory_reset == "episode":
                    reset_rows.append(i)
                if started < n_episodes:
                    nobs = env.reset(seed=seed + 7919 * started)
                    started += 1
                else:
                    active[i] = False
            obs[i] = nobs
        if use_memory and commit:
            mem = commit_transitions(model, envs[0], texts, mem)
        if use_memory and reset_rows:
            mem = _reset_rows(model, mem, reset_rows)
    return {"episodes": len(done_eps), "return": float(np.mean([e["return"] for e in done_eps])),
            "success": float(np.mean([e["success"] for e in done_eps])),
            "per_round": {k: float(np.mean(v)) for k, v in sorted(per_round.items())}}
