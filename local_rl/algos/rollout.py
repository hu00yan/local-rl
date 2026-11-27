"""Rollout / learner split (async-ready, synchronous for now).

RolloutWorker  : runs G copies of one task in lockstep with batched generation, returns a Group.
RolloutQueue   : bounded queue between workers and the learner; tags each group with the policy
                 version that produced it and drops groups that are too stale (max_staleness).
                 Today the trainer calls produce() then consume() in one thread; moving the worker
                 into a thread/process (or onto a vLLM server) only requires calling put()/get() from
                 different places — the learner already handles off-policy groups via the PPO ratio.
"""
from __future__ import annotations

import json
import queue
import time
from dataclasses import dataclass, field

from ..env.env import CodingEnv
from ..env.tasks import Task
from ..env.textio import parse_action_strict, render_observation


@dataclass
class Turn:
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    format_ok: bool
    truncated: bool = False
    submitted: bool = False      # the action was `submit`


@dataclass
class Trajectory:
    task_id: str
    turns: list[Turn]
    env_return: float
    success: bool
    reward: float = 0.0          # env_return + shaping used for the advantage
    steps: int = 0
    guided: bool = False         # off-policy reference trajectory (excluded from on-policy stats)


@dataclass
class Group:
    task_id: str
    trajs: list[Trajectory]
    version: int
    gen_time_s: float = 0.0
    meta: dict = field(default_factory=dict)


class RolloutWorker:
    def __init__(self, policy, group_size: int = 4, max_steps: int | None = None, format_reward: float = 0.1,
                 sandbox_factory=None, process_solved: float = 0.0, process_delta: float = 0.0,
                 slow_s: float = 10.0, guide: bool = False, repeat_penalty: float = 0.0,
                 trunc_penalty: float = 0.0, submit_bonus: float = 0.0, undo_penalty: float = 0.0):
        self.policy, self.G, self.max_steps = policy, group_size, max_steps
        self.format_reward = format_reward
        self.process_solved = process_solved  # format-agnostic: mid-episode verifier already passes
        self.process_delta = process_delta    # format-agnostic: workspace file set changed
        self.sandbox_factory = sandbox_factory
        self.slow_s = slow_s  # steps slower than this are recorded in Group.meta["slow"] (stall forensics)
        self.guide = guide    # off-policy expert guidance when the whole group fails (see guided_trajectory)
        # RSI-Loopers-style hygiene: it only counts a win if the answer finished cleanly and did not loop.
        self.repeat_penalty = repeat_penalty  # per consecutive repeat of the identical non-submit action
        self.trunc_penalty = trunc_penalty    # per turn that hit max_new_tokens without closing the action
        self.submit_bonus = submit_bonus      # clean finish: the model itself submits and the verifier passes
        self.undo_penalty = undo_penalty      # verifier passed mid-episode but the final state fails

    def rollout_group(self, task: Task) -> Group:
        t0 = time.time()
        if self.max_steps:
            task = Task(**{**task.__dict__, "max_steps": min(task.max_steps, self.max_steps)})
        envs = [CodingEnv(task, sandbox=self.sandbox_factory() if self.sandbox_factory else None) for _ in range(self.G)]
        obs = [e.reset()[0] for e in envs]
        turns: list[list[Turn]] = [[] for _ in envs]
        rets = [0.0] * self.G
        proc = [0.0] * self.G
        solved = [False] * self.G
        prev_files = [tuple(e.sb.list_files()) for e in envs]
        last_key: list[str | None] = [None] * self.G
        hygiene = [0.0] * self.G
        infos: list[dict] = [{} for _ in envs]
        active = list(range(self.G))
        gen_s = env_s = 0.0
        slow: list[dict] = []
        try:
            while active:
                tg = time.time()
                outs = self.policy.generate_batch([render_observation(obs[i], include_spec=False) for i in active])
                dt = time.time() - tg
                gen_s += dt
                if dt > self.slow_s:
                    slow.append({"where": "generate", "s": round(dt, 2), "batch": len(active),
                                 "prompt_tokens": max(len(g.prompt_ids) for g in outs)})
                still = []
                for i, g in zip(active, outs):
                    action, ok = parse_action_strict(g.text)
                    turns[i].append(Turn(g.prompt_ids, g.completion_ids, g.text, ok, g.meta.get("truncated", False),
                                         action.type == "submit"))
                    te = time.time()
                    obs[i], r, term, trunc, info = envs[i].step(action)
                    rets[i] += r
                    hygiene[i] += _hygiene(action, turns[i][-1].truncated, last_key, i,
                                           self.repeat_penalty, self.trunc_penalty)
                    if not (term or trunc):
                        proc[i] += _process_bonus(envs[i], solved, prev_files, i,
                                                  self.process_solved, self.process_delta,
                                                  track_solved=bool(self.undo_penalty))
                        still.append(i)
                    else:
                        infos[i] = info
                    dt = time.time() - te
                    env_s += dt
                    if dt > self.slow_s:
                        slow.append({"where": "env", "s": round(dt, 2), "action": action.to_dict()})
                active = still
        finally:
            for e in envs:
                e.close()
        trajs = []
        for i in range(self.G):
            fmt = sum(t.format_ok for t in turns[i]) / max(1, len(turns[i]))
            ok = bool(infos[i].get("success"))
            hygiene[i] += _finish_shaping(ok, solved[i], turns[i], self.submit_bonus, self.undo_penalty)
            trajs.append(Trajectory(task.id, turns[i], rets[i], ok,
                                    reward=rets[i] + self.format_reward * fmt + proc[i] + hygiene[i],
                                    steps=len(turns[i])))
        meta = {"gen_s": round(gen_s, 2), "env_s": round(env_s, 2), "slow": slow}
        if self.guide and task.solution and not any(t.success for t in trajs):
            g = self.guided_trajectory(task)
            if g is not None:
                trajs.append(g)
                meta["guided"] = True
        return Group(task.id, trajs, self.policy.version, time.time() - t0, meta)

    def guided_trajectory(self, task: Task) -> Trajectory | None:
        """Off-policy guidance (LUFFY, Yan et al. 2025, arXiv:2504.14945): when every on-policy rollout
        in a group fails, add the task's reference solution as one extra group member. It is executed in a
        real sandbox and scored by the same verifier and shaping as on-policy samples, so it only gets a
        positive advantage if it actually solves the task. Completions are the exact token ids of the
        canonical action text after the policy's prefilled prefix, so logprobs are recomputed consistently."""
        from ..schema import Action
        from ..env.textio import render_action
        steps = task.max_steps
        sol = [a for a in task.solution if a.get("type") != "read_file"][: max(1, steps)]
        if not sol:
            return None
        env = CodingEnv(task, sandbox=self.sandbox_factory() if self.sandbox_factory else None)
        try:
            ob = env.reset()[0]
            turns, ret, info, proc, solved = [], 0.0, {}, 0.0, [False]
            prev = [tuple(env.sb.list_files())]
            for k, ad in enumerate(sol):
                a = Action.from_dict(ad)
                text = render_action(a)
                prefix = self.policy.action_prefix or ""
                if not text.startswith(prefix):
                    return None
                comp = self.policy.tok(text[len(prefix):], add_special_tokens=False)["input_ids"]
                # no EOS: on-policy samples end at the "</action>" stop string, so the expert sample does too
                pids = self.policy.prompt_ids(render_observation(ob, include_spec=False))
                turns.append(Turn(pids, comp, text, True, False))
                ob, r, term, trunc, info = env.step(a)
                ret += r
                if term or trunc:
                    break
                proc += _process_bonus(env, solved, prev, 0, self.process_solved, self.process_delta)
            if not env.done:  # ran out of reference actions before the episode ended: verify now
                ob, r, term, trunc, info = env.step(Action(type="submit"))
                ret += r
        finally:
            env.close()
        return Trajectory(task.id, turns, ret, bool(info.get("success")),
                          reward=ret + self.format_reward * 1.0 + proc, steps=len(turns), guided=True)



def _hygiene(action, truncated: bool, last_key: list, i: int, repeat_penalty: float,
             trunc_penalty: float) -> float:
    """Penalise looping (same action twice in a row) and unfinished generations."""
    pen = 0.0
    key = None if action.type == "submit" else json.dumps(action.to_dict(), sort_keys=True)
    if repeat_penalty and key is not None and key == last_key[i]:
        pen -= repeat_penalty
    last_key[i] = key
    if trunc_penalty and truncated:
        pen -= trunc_penalty
    return pen


def _finish_shaping(success: bool, solved_mid: bool, turns: list, submit_bonus: float,
                    undo_penalty: float) -> float:
    submitted = bool(turns) and turns[-1].submitted
    out = 0.0
    if submit_bonus and success and submitted:
        out += submit_bonus
    if undo_penalty and solved_mid and not success:
        out -= undo_penalty
    return out


def _process_bonus(env, solved: list[bool], prev_files: list[tuple], i: int,
                   process_solved: float, process_delta: float, track_solved: bool = False) -> float:
    """Dense, format-agnostic progress: reward a changed workspace and a mid-episode solve.

    Does not look at whether the action JSON was well-formed — only at the sandbox state.
    """
    bonus = 0.0
    files = tuple(env.sb.list_files())
    if process_delta and files != prev_files[i]:
        bonus += process_delta
    prev_files[i] = files
    if (process_solved or track_solved) and not solved[i]:
        try:
            if env.sb.exec(env.task.verify_cmd).exit_code == 0:
                bonus += process_solved
                solved[i] = True
        except (OSError, PermissionError):
            pass
    return bonus


class RolloutQueue:
    def __init__(self, maxsize: int = 64, max_staleness: int = 1):
        self.q: queue.Queue[Group] = queue.Queue(maxsize)
        self.max_staleness = max_staleness
        self.dropped = 0

    def put(self, g: Group) -> None:
        self.q.put(g)

    def get_batch(self, n: int, current_version: int, timeout: float | None = None) -> list[Group]:
        out: list[Group] = []
        while len(out) < n:
            try:
                g = self.q.get(timeout=timeout)
            except queue.Empty:
                break
            if current_version - g.version > self.max_staleness:
                self.dropped += 1
                continue
            out.append(g)
        return out
