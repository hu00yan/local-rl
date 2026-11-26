"""Algorithm plugin interface.

The env + data layer is the product; algorithms are swappable plugins:
  Policy     : act(observation_text, obs) -> Action        (any model behind it)
  Algorithm  : wraps a policy; observe(transition) for streaming / online methods
               (Stream-AC / AVG-style, one update per step), update(batch) for
               batch methods (PPO / GRPO over groups of episodes), state_dict()
               so the learned part (e.g. a small skill layer / LoRA) is a portable artifact.
Register with @register("name").
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any

from ..env.env import CodingEnv
from ..env.textio import render_observation
from ..schema import Action, Episode, Observation

REGISTRY: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        REGISTRY[name] = cls
        cls.name = name
        return cls
    return deco


@dataclass
class Transition:
    obs_text: str
    action: Action
    reward: float
    next_obs_text: str
    done: bool
    info: dict


class Policy(abc.ABC):
    @abc.abstractmethod
    def act(self, obs_text: str, obs: Observation) -> Action: ...

    def reset(self, task_id: str | None = None, task=None) -> None:  # noqa: B027
        pass


class Algorithm(abc.ABC):
    name = "base"
    mode = "streaming"  # or "batch"

    def __init__(self, policy: Policy):
        self.policy = policy

    def act(self, obs_text: str, obs: Observation) -> Action:
        return self.policy.act(obs_text, obs)

    def observe(self, t: Transition) -> dict[str, Any]:
        """Streaming update hook, called every step. Return metrics."""
        return {}

    def update(self, episodes: list[Episode]) -> dict[str, Any]:
        """Batch update hook (e.g. GRPO over a group of rollouts). Return metrics."""
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {}


def run_episode(env: CodingEnv, algo: Algorithm) -> tuple[Episode, list[Transition], dict]:
    obs, info = env.reset()
    algo.policy.reset(env.task.id, task=env.task)
    text = render_observation(obs)
    total, trans, metrics = 0.0, [], []
    while True:
        a = algo.act(text, obs)
        obs, r, term, trunc, info = env.step(a)
        nxt = render_observation(obs)
        t = Transition(text, a, r, nxt, term or trunc, info)
        trans.append(t)
        metrics.append(algo.observe(t))
        total += r
        text = nxt
        if term or trunc:
            break
    ep = env.to_episode(total, info)
    return ep, trans, {"return": total, "success": info.get("success", False), "steps": env.t}
