"""Environment wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np


@dataclass
class Transition:
    obs: np.ndarray
    action: np.ndarray
    reward: float
    next_obs: np.ndarray
    terminated: bool
    truncated: bool
    info: dict


@dataclass
class TransitionLog:
    transitions: list[Transition] = field(default_factory=list)

    def arrays(self) -> dict[str, np.ndarray]:
        t = self.transitions
        return {
            "obs": np.stack([x.obs for x in t]).astype(np.float32),
            "action": np.stack([x.action for x in t]).astype(np.float32),
            "reward": np.array([x.reward for x in t], dtype=np.float32),
            "next_obs": np.stack([x.next_obs for x in t]).astype(np.float32),
            "terminated": np.array([x.terminated for x in t], dtype=bool),
            "truncated": np.array([x.truncated for x in t], dtype=bool),
        }


class TransitionRecorder(gym.Wrapper):
    """Records every (s, a, r, s', done) passing through ``step``.

    Wrap an environment, run any controller that calls ``step`` (scripted
    skills, a human teleoperator, a policy) and the log becomes a
    demonstration dataset for behaviour cloning or replay-buffer seeding.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.log = TransitionLog()
        self._last_obs: np.ndarray | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        assert self._last_obs is not None, "reset() must be called before step()"
        self.log.transitions.append(
            Transition(self._last_obs, np.asarray(action, dtype=np.float32), float(r), obs, bool(term), bool(trunc), info)
        )
        self._last_obs = obs
        return obs, r, term, trunc, info

    # The skill executor reads environment internals; forward them.
    def __getattr__(self, name):
        return getattr(self.env, name)
