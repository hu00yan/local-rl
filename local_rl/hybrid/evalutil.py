"""Greedy per-task evaluation used by the gate (library copy of scripts/train_grpo.evaluate)."""
from __future__ import annotations

import torch

from ..env import CodingEnv
from ..env.textio import parse_action_strict, render_observation
from ..schema import Action


@torch.no_grad()
def evaluate(policy, tasks, max_steps: int = 4) -> dict:
    """{'per_task': {id: 0/1}, 'success': mean, 'format_rate': f}. `policy` must be greedy (temperature 0)."""
    was_training = policy.model.training
    policy.model.eval()
    res, fmt = {}, []
    try:
        for t in tasks:
            env = CodingEnv(t)
            obs, _ = env.reset()
            info = {}
            for _ in range(min(max_steps, t.max_steps)):
                g = policy.generate_batch([render_observation(obs, include_spec=False)])[0]
                a, ok = parse_action_strict(g.text)
                fmt.append(ok)
                obs, _, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            if not env.done:
                _, _, _, _, info = env.step(Action(type="submit"))
            res[t.id] = float(bool(info.get("success")))
            env.close()
    finally:
        policy.model.train(was_training)
    return {"per_task": res, "success": sum(res.values()) / max(1, len(res)), "format_rate": sum(fmt) / max(1, len(fmt))}
