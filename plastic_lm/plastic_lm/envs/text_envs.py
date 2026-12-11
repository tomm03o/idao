"""Text interfaces to RL gyms.

Every environment exposes the same small protocol used by the LM policy:

* ``actions``           - list of action words; each must be a single token
                          (with a leading space) for the policy tokenizer, so
                          that pi(a|s) is read from one next-token distribution.
* ``system_prompt``     - task instructions (never written to memory).
* ``reset(seed)``       -> observation text
* ``step(a)``           -> (observation text, reward, terminated, truncated, info)
* ``transition_text``   - one-line description of what just happened; this is
                          what the agent commits to its fast memory.

The gymnasium toy-text environments are wrapped unchanged (same dynamics and
rewards); only observation rendering is added. ``TextBandit`` is a custom task
where the observation carries no history, so only memory can improve play.
"""

from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
from gymnasium.envs.toy_text.frozen_lake import generate_random_map


class TextEnv:
    name = "text-env"
    actions: list[str] = []
    system_prompt = ""
    action_prefix = "Move:"

    def reset(self, seed: int | None = None) -> str:
        raise NotImplementedError

    def step(self, a: int):
        raise NotImplementedError

    def transition_text(self, obs: str, a: int, reward: float, next_obs: str, done: bool, info: dict) -> str:
        return f"I chose {self.actions[a]} and got reward {reward:g}."

    def user_prompt(self, obs: str) -> str:
        return obs


# ------------------------------------------------------------------ grids
def _grid_text(desc: np.ndarray, pos: tuple[int, int]) -> str:
    rows = []
    for r, row in enumerate(desc):
        cells = []
        for c, ch in enumerate(row):
            ch = ch.decode() if isinstance(ch, bytes) else str(ch)
            cells.append("A" if (r, c) == pos else ch)
        rows.append(" ".join(cells))
    return "\n".join(rows)


class FrozenLakeText(TextEnv):
    """gymnasium FrozenLake-v1. Actions: 0 left, 1 down, 2 right, 3 up."""

    actions = ["left", "down", "right", "up"]
    system_prompt = ("You are an agent on a frozen lake grid. S is the start, F is safe ice, H is a hole "
                     "(falling in ends the episode), G is the goal, A is your position. Rows are numbered "
                     "from the top, columns from the left. Reach G without stepping on H.")

    def __init__(self, size: int = 4, slippery: bool = False, random_maps: bool = True, max_steps: int | None = None,
                 p_frozen: float = 0.8, fixed_map: list[str] | None = None, seed: int = 0):
        self.size = size
        self.slippery = slippery
        self.random_maps = random_maps
        self.p_frozen = p_frozen
        self.fixed_map = fixed_map
        self.max_steps = max_steps or (4 * size * size if slippery else 3 * size)
        self.rng = random.Random(seed)
        self.name = f"FrozenLake{size}x{size}{'-slip' if slippery else ''}{'-rand' if random_maps else ''}"
        self.env = None

    def _make(self):
        if self.random_maps:
            desc = generate_random_map(size=self.size, p=self.p_frozen, seed=self.rng.randrange(1 << 30))
        else:
            desc = self.fixed_map or (["SFFF", "FHFH", "FFFH", "HFFG"] if self.size == 4 else None)
        self.env = gym.make("FrozenLake-v1", desc=desc, is_slippery=self.slippery, max_episode_steps=self.max_steps)
        self.desc = self.env.unwrapped.desc
        self.goal = tuple(int(x) for x in np.argwhere(self.desc == b"G")[0])

    def _obs(self, s: int) -> str:
        r, c = divmod(int(s), self.size)
        self.pos = (r, c)
        return (f"{_grid_text(self.desc, (r, c))}\nYou are at row {r + 1}, column {c + 1}. "
                f"The goal is at row {self.goal[0] + 1}, column {self.goal[1] + 1}. "
                f"Possible moves: left, down, right, up.")

    def reset(self, seed=None):
        if self.env is None or self.random_maps:
            self._make()
        s, _ = self.env.reset(seed=seed if seed is not None else self.rng.randrange(1 << 30))
        self.t = 0
        return self._obs(s)

    def step(self, a):
        s, r, term, trunc, info = self.env.step(int(a))
        self.t += 1
        info = dict(info)
        info["success"] = bool(term and r > 0)
        return self._obs(s), float(r), bool(term), bool(trunc), info

    def transition_text(self, obs, a, reward, next_obs, done, info):
        r, c = self.pos
        if done and reward > 0:
            return f"I moved {self.actions[a]} and reached the goal."
        if done and not info.get("TimeLimit.truncated", False) and reward == 0:
            return f"I moved {self.actions[a]} and fell into a hole at row {r + 1}, column {c + 1}."
        return f"I moved {self.actions[a]} to row {r + 1}, column {c + 1}."


class CliffWalkingText(TextEnv):
    """gymnasium CliffWalking-v1 (4x12). Actions: 0 up, 1 right, 2 down, 3 left. -1 per step, -100 cliff."""

    actions = ["up", "right", "down", "left"]
    system_prompt = ("You walk on a 4x12 grid. S is the start (bottom left), G is the goal (bottom right), C cells "
                     "are a cliff: stepping on them costs 100 points and sends you back to S. Every move costs 1 "
                     "point. A is your position. Reach G with as few points lost as possible.")

    def __init__(self, max_steps: int = 60, seed: int = 0):
        self.env = gym.make("CliffWalking-v1", max_episode_steps=max_steps)
        self.rng = random.Random(seed)
        self.name = "CliffWalking"
        desc = [["."] * 12 for _ in range(4)]
        desc[3][0] = "S"
        desc[3][11] = "G"
        for c in range(1, 11):
            desc[3][c] = "C"
        self.desc = np.array(desc)

    def _obs(self, s):
        r, c = divmod(int(s), 12)
        self.pos = (r, c)
        return f"{_grid_text(self.desc, (r, c))}\nYou are at row {r + 1}, column {c + 1}. Moves: up, right, down, left."

    def reset(self, seed=None):
        s, _ = self.env.reset(seed=seed if seed is not None else self.rng.randrange(1 << 30))
        return self._obs(s)

    def step(self, a):
        s, r, term, trunc, info = self.env.step(int(a))
        info = dict(info)
        info["success"] = bool(term)
        return self._obs(s), float(r), bool(term), bool(trunc), info

    def transition_text(self, obs, a, reward, next_obs, done, info):
        if reward <= -100:
            return f"I moved {self.actions[a]} and fell off the cliff."
        r, c = self.pos
        return f"I moved {self.actions[a]} to row {r + 1}, column {c + 1}."


class TaxiText(TextEnv):
    """gymnasium Taxi-v4. Actions: 0 south, 1 north, 2 east, 3 west, 4 pickup, 5 dropoff."""

    actions = ["south", "north", "east", "west", "pickup", "drop"]
    system_prompt = ("You drive a taxi on a 5x5 map. Walls '|' block east/west moves. Letters R, G, Y, B are "
                     "stations. Pick up the passenger at their station and drop them at the destination. Each "
                     "move costs 1, wrong pickup/drop costs 10, a correct drop-off gives 20. 'drop' means drop off.")
    LOCS = ["R", "G", "Y", "B"]

    def __init__(self, max_steps: int = 60, seed: int = 0):
        self.env = gym.make("Taxi-v4", max_episode_steps=max_steps)
        self.rng = random.Random(seed)
        self.name = "Taxi"

    def _obs(self, s):
        row, col, pas, dest = self.env.unwrapped.decode(int(s))
        self.state = (row, col, pas, dest)
        lines = [ln.decode() if isinstance(ln, bytes) else "".join(c.decode() for c in ln)
                 for ln in self.env.unwrapped.desc]
        grid = [list(ln) for ln in lines]
        grid[1 + row][2 * col + 1] = "T"
        where = "in the taxi" if pas == 4 else f"waiting at {self.LOCS[pas]}"
        return ("\n".join("".join(g) for g in grid) +
                f"\nTaxi T at row {row + 1}, column {col + 1}. Passenger {where}. Destination {self.LOCS[dest]}. "
                f"Actions: south, north, east, west, pickup, drop.")

    def reset(self, seed=None):
        s, _ = self.env.reset(seed=seed if seed is not None else self.rng.randrange(1 << 30))
        return self._obs(s)

    def step(self, a):
        s, r, term, trunc, info = self.env.step(int(a))
        info = dict(info)
        info["success"] = bool(term and r > 0)
        return self._obs(s), float(r), bool(term), bool(trunc), info

    def transition_text(self, obs, a, reward, next_obs, done, info):
        row, col, pas, dest = self.state
        if reward == -10:
            return f"I tried {self.actions[a]} at row {row + 1}, column {col + 1} but it was not allowed."
        if reward == 20:
            return "I dropped the passenger at the destination."
        return f"I did {self.actions[a]} and I am now at row {row + 1}, column {col + 1}."


class BlackjackText(TextEnv):
    """gymnasium Blackjack-v1. Actions: 0 stand (stick), 1 hit."""

    actions = ["stand", "hit"]
    system_prompt = ("You play blackjack against the dealer. Get closer to 21 than the dealer without going over. "
                     "'hit' draws a card, 'stand' stops.")
    action_prefix = "Decision:"

    def __init__(self, seed: int = 0):
        self.env = gym.make("Blackjack-v1", natural=False, sab=True)
        self.rng = random.Random(seed)
        self.name = "Blackjack"

    def _obs(self, s):
        total, dealer, ace = s
        return (f"Your hand totals {total}{' with a usable ace' if ace else ''}. "
                f"The dealer shows {'an ace' if dealer == 1 else dealer}. Actions: stand, hit.")

    def reset(self, seed=None):
        s, _ = self.env.reset(seed=seed if seed is not None else self.rng.randrange(1 << 30))
        return self._obs(s)

    def step(self, a):
        s, r, term, trunc, info = self.env.step(int(a))
        info = dict(info)
        info["success"] = bool(term and r > 0)
        return self._obs(s), float(r), bool(term), bool(trunc), info

    def transition_text(self, obs, a, reward, next_obs, done, info):
        if done:
            res = "won" if reward > 0 else ("lost" if reward < 0 else "tied")
            return f"I chose {self.actions[a]} and {res} the hand."
        return f"I chose {self.actions[a]}."


class TextBandit(TextEnv):
    """A multi-armed bandit whose observation carries no history.

    A *task* lasts ``rounds`` pulls with fixed hidden payout probabilities: one
    good lever (``p_good``) and bad ones (``p_bad``). One pull is one env step;
    the episode (terminated=True) ends after the last round, and a new task
    with a new good lever starts on reset. A policy without memory cannot beat
    the average payout; a policy that learns *at inference time* can.

    The agent answers "The lever that pays out is the ___". After a win it
    experiences the sentence "The lever that pays out is the <color> one."; after
    a loss "The <color> lever did not pay out.". The decision context and the
    win experience share the same words, which is exactly the kind of
    association (context -> next token) the fast memory stores; whether and how
    the policy uses it is learned.
    """

    COLORS = ["red", "green", "blue", "yellow"]
    system_prompt = ("You are in a room with a red, a green, a blue and a yellow lever. One of the levers pays out "
                     "much more often than the others, the rest almost never. Each round you pull one lever. "
                     "Try different levers until one pays out, then keep pulling the one that pays out.")
    action_prefix = "The lever that pays out is the"

    def __init__(self, n_arms: int = 4, rounds: int = 10, p_good: float = 0.9, p_bad: float = 0.1, seed: int = 0,
                 report_losses: bool = True):
        # report_losses=False: losses are experienced as "Round t: no payout." without naming the lever.
        # Measured limitation of the meta-trained memory: it stores "context -> next token" and copies the
        # colour named after "the" whatever the outcome, so naming the losing lever makes it *repeat*
        # that lever (p=0.99 after "the red lever did not pay out").
        self.report_losses = report_losses
        self.actions = self.COLORS[:n_arms]
        self.n = n_arms
        self.rounds = rounds
        self.p_good, self.p_bad = p_good, p_bad
        self.rng = random.Random(seed)
        self.name = f"TextBandit{n_arms}x{rounds}"

    def _obs(self):
        return f"Round {self.t + 1} of {self.rounds}. Which lever pays out? Options: {', '.join(self.actions)}."

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        self.good = self.rng.randrange(self.n)
        self.probs = [self.p_good if i == self.good else self.p_bad for i in range(self.n)]
        self.t = 0
        return self._obs()

    def step(self, a):
        win = self.rng.random() < self.probs[int(a)]
        self.t += 1
        done = self.t >= self.rounds
        info = {"success": win, "good": self.good, "optimal": int(a) == self.good}
        return self._obs(), float(win), done, False, info

    def transition_text(self, obs, a, reward, next_obs, done, info):
        if reward > 0:
            return f"Round {self.t}: the lever that pays out is the {self.actions[a]} one."
        if not self.report_losses:
            return f"Round {self.t}: no payout."
        return f"Round {self.t}: the {self.actions[a]} lever did not pay out."


ENVS = {
    "frozenlake": lambda seed, **kw: FrozenLakeText(seed=seed, **kw),
    "cliff": lambda seed, **kw: CliffWalkingText(seed=seed, **kw),
    "taxi": lambda seed, **kw: TaxiText(seed=seed, **kw),
    "blackjack": lambda seed, **kw: BlackjackText(seed=seed, **kw),
    "bandit": lambda seed, **kw: TextBandit(seed=seed, **kw),
}


def make_env(name: str, seed: int = 0, **kw) -> TextEnv:
    return ENVS[name](seed, **kw)
