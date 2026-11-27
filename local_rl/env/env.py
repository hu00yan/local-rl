"""Gym-like coding env.

    env = CodingEnv(task)
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)

Reward (minimal, P0): verifier hooks run after `submit` or when steps run out.
  +1.0 if verifier exit code == 0 else 0.0;   -0.01 per step (minimum-time shaping,
  cf. Vasan's thesis);  -0.05 extra for a bash action with non-zero exit.
Custom verifier hooks: callables (sandbox, task) -> float, summed into the final reward.
Every step is also logged as schema Events so rollouts land in the same store as human data.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from ..schema import Action, Episode, Event, Observation
from .sandbox import SubprocessSandbox, make_sandbox
from .tasks import Task

Verifier = Callable[[SubprocessSandbox, Task], float]


def exit_code_verifier(sb: SubprocessSandbox, task: Task) -> float:
    return 1.0 if sb.exec(task.verify_cmd).exit_code == 0 else 0.0


@dataclass
class StepOutput:
    obs: Observation
    reward: float
    terminated: bool
    truncated: bool
    info: dict = field(default_factory=dict)


class CodingEnv:
    def __init__(self, task: Task, sandbox: SubprocessSandbox | None = None,
                 verifiers: list[Verifier] | None = None, step_penalty: float = 0.01, error_penalty: float = 0.05):
        self.task = task
        self.sb = sandbox or make_sandbox()
        self.verifiers = verifiers or [exit_code_verifier]
        self.step_penalty, self.error_penalty = step_penalty, error_penalty
        self.t = 0
        self.events: list[Event] = []
        self.done = False

    def _obs(self, out: str = "", code: int | None = None) -> Observation:
        return Observation(task=self.task.prompt, last_output=out, exit_code=code, files=self.sb.list_files(),
                           step=self.t, max_steps=self.task.max_steps)

    def _log(self, **kw) -> None:
        self.events.append(Event(source="sandbox", session_id=self.task.id, ts=time.time(), **kw))

    def reset(self) -> tuple[Observation, dict]:
        self.sb.reset(self.task.files)
        self.t, self.events, self.done = 0, [], False
        self._log(actor="user", kind="message", text=self.task.prompt)
        return self._obs(), {"task_id": self.task.id, "sandbox": self.sb.kind}

    def _verify(self) -> tuple[float, dict]:
        scores = {getattr(v, "__name__", f"v{i}"): float(v(self.sb, self.task)) for i, v in enumerate(self.verifiers)}
        return sum(scores.values()), scores

    def step(self, action: Action) -> tuple[Observation, float, bool, bool, dict]:
        assert not self.done, "episode finished; call reset()"
        self.t += 1
        reward = -self.step_penalty
        out, code, info = "", None, {}
        self._log(actor="agent", kind="tool_call", tool=action.type, args=action.to_dict(),
                  text=action.command, call_id=str(self.t))
        try:
            if action.type == "bash":
                r = self.sb.exec(action.command or "")
                out, code = r.output, r.exit_code
                if code != 0:
                    reward -= self.error_penalty
            elif action.type == "write_file":
                self.sb.write(action.path or "", action.content or "")
                out, code = f"wrote {action.path}", 0
            elif action.type == "read_file":
                out, code = self.sb.read(action.path or ""), 0
            elif action.type == "submit":
                pass
            else:
                out, code = f"unknown action type {action.type!r}", 2
        except (OSError, PermissionError, TypeError, ValueError) as e:  # e.g. {"content": 42} from the model
            out, code = f"{type(e).__name__}: {e}", 1
            reward -= self.error_penalty
        if action.type != "submit":
            self._log(actor="tool", kind="tool_result", text=out, exit_code=code, call_id=str(self.t))
        terminated = action.type == "submit"
        truncated = not terminated and self.t >= self.task.max_steps
        if terminated or truncated:
            v, scores = self._verify()
            reward += v
            info.update(verifier=scores, success=v >= 1.0)
            self._log(actor="env", kind="reward", text=f"{v}", extra={"scores": scores})
            self.done = True
        return self._obs(out, code), reward, terminated, truncated, info

    def to_episode(self, total_reward: float, info: dict) -> Episode:
        return Episode(source="sandbox", events=list(self.events), session_id=self.task.id, task=self.task.prompt,
                       outcome={"return": total_reward, "success": info.get("success", False), "steps": self.t},
                       meta={"sandbox": self.sb.kind})

    def close(self) -> None:
        self.sb.close()
