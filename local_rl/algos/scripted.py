"""Dummy policies for P0 plumbing tests."""
from __future__ import annotations

import random

from ..env.tasks import get_task
from ..schema import Action, Observation
from .base import Algorithm, Policy, register


class ScriptedPolicy(Policy):
    """Replays the task's reference solution. Proves env + verifier + logging work end to end."""
    def __init__(self):
        self._plan: list[dict] = []

    def reset(self, task_id=None, task=None):
        if task is not None:
            self._plan = list(task.solution)
            return
        try:
            self._plan = list(get_task(task_id).solution) if task_id else []
        except KeyError:
            self._plan = []

    def act(self, obs_text: str, obs: Observation) -> Action:
        return Action.from_dict(self._plan.pop(0)) if self._plan else Action(type="submit")


class RandomPolicy(Policy):
    """Random bash/read actions from a small vocabulary; submits with prob p_submit."""
    VOCAB = ["ls", "cat *.py", "pwd", "echo hi", "wc -l *", "python3 -c 'print(1)'", "true", "false"]

    def __init__(self, seed: int = 0, p_submit: float = 0.2):
        self.rng = random.Random(seed)
        self.p_submit = p_submit

    def act(self, obs_text: str, obs: Observation) -> Action:
        if self.rng.random() < self.p_submit:
            return Action(type="submit")
        if obs.files and self.rng.random() < 0.3:
            return Action(type="read_file", path=self.rng.choice(obs.files))
        return Action(type="bash", command=self.rng.choice(self.VOCAB))


@register("noop")
class NoopAlgorithm(Algorithm):
    """Learns nothing; counts steps and rewards. Template for real plugins."""
    def __init__(self, policy: Policy):
        super().__init__(policy)
        self.steps, self.reward_sum = 0, 0.0

    def observe(self, t):
        self.steps += 1
        self.reward_sum += t.reward
        return {"step": self.steps, "r": t.reward}

    def state_dict(self):
        return {"steps": self.steps, "reward_sum": self.reward_sum}
