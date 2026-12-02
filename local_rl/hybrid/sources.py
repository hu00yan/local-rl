"""Candidate-update sources for the hybrid loop. Each source mutates the backend's trainable weights in place and
returns a JSON-able record of what it did; the loop (not the source) decides accept/rollback.

  DemoSFTSource : sample K rollouts per task from the CURRENT model; keep only trajectories the sandbox verifier
                  passes and that are 'clean' (all actions well-formed, no repeated action, ends with submit); for tasks with
                  no clean success ask a teacher (reference solution, or a stronger-model hook -- also verifier-filtered);
                  optionally add verified rehearsal data for old tasks; supervised update (ReST-EM / rejection-sampling SFT).
  RLSource      : GRPO (existing trainer) on tasks the model solves *sometimes* (0 < p < 1 over K probes), i.e. where
                  group-relative advantage has variance; skips (no gate run) when no such task exists.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field

import torch

from ..algos.grpo import GRPOConfig, GRPOTrainer, sequence_logprobs
from ..algos.rollout import RolloutWorker
from ..env import CodingEnv
from ..env.sandbox import SubprocessSandbox
from ..env.tasks import Task
from ..env.textio import render_action, render_observation
from ..schema import Action


@dataclass
class Ctx:
    backend: object
    edit_tasks: list[Task]
    rehearsal_tasks: list[Task]
    edit_id: str
    seed: int
    out_dir: str                       # rounds/<edit_id>/ : demos.jsonl etc. are written here
    max_steps: int = 4
    extra: dict = field(default_factory=dict)

    def rng(self) -> random.Random:
        return random.Random(f"{self.seed}-{self.edit_id}")


def seed_everything(ctx: Ctx) -> None:
    import zlib
    torch.manual_seed(zlib.crc32(f"{ctx.seed}-{ctx.edit_id}".encode()))  # stable across processes (hash() is salted)


# ---------------------------------------------------------------------------------------------------
# verified data
# ---------------------------------------------------------------------------------------------------
def reference_samples(policy, task: Task) -> list[dict]:
    """Execute the task's reference solution in a real sandbox; one (prompt, action) pair per turn. Returns [] unless
    the verifier passes (so a wrong reference can never be taught)."""
    env = CodingEnv(task)
    out, info = [], {}
    try:
        ob = env.reset()[0]
        for ad in task.solution:
            a = Action.from_dict(ad)
            text = render_action(a)
            prefix = policy.action_prefix or ""
            if not text.startswith(prefix):
                return []
            comp = policy.tok(text[len(prefix):], add_special_tokens=False)["input_ids"]
            out.append({"prompt_ids": policy.prompt_ids(render_observation(ob, include_spec=False)),
                        "completion_ids": comp, "task": task.id, "text": text, "src": "reference"})
            ob, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
    finally:
        env.close()
    return out if info.get("success") else []


def clean_trajectory(traj, max_steps: int) -> bool:
    """Verifier-passed AND well-behaved: this is what separates a demo from a lucky/sloppy success."""
    if not traj.success or not traj.turns or len(traj.turns) > max_steps:
        return False
    if not all(t.format_ok for t in traj.turns) or not traj.turns[-1].submitted:
        return False
    keys = [t.text for t in traj.turns]
    return all(a != b for a, b in zip(keys, keys[1:]))


def collect_verified(sample_policy, tasks: list[Task], k: int, max_steps: int, max_per_task: int = 2) -> tuple[list[dict], dict]:
    """K on-policy rollouts per task; keep clean verified ones (shortest, de-duplicated). Returns (samples, per-task stats)."""
    worker = RolloutWorker(sample_policy, group_size=k, max_steps=max_steps, format_reward=0.0,
                           sandbox_factory=lambda: SubprocessSandbox(timeout_s=10))
    samples, stats = [], {}
    for t in tasks:
        g = worker.rollout_group(t)
        succ = [tr for tr in g.trajs if tr.success]
        good = sorted((tr for tr in g.trajs if clean_trajectory(tr, max_steps)), key=lambda tr: len(tr.turns))
        seen, kept = set(), []
        for tr in good:
            key = tuple(x.text for x in tr.turns)
            if key not in seen:
                seen.add(key)
                kept.append(tr)
        for tr in kept[:max_per_task]:
            samples += [{"prompt_ids": x.prompt_ids, "completion_ids": x.completion_ids, "task": t.id, "text": x.text,
                         "src": "self"} for x in tr.turns]
        stats[t.id] = {"k": k, "success": len(succ), "clean_kept": min(len(kept), max_per_task)}
    return samples, stats


class ReferenceTeacher:
    """Oracle hook: the task's own reference solution (verifier-checked). Replace with `PolicyTeacher` for a stronger model."""
    name = "reference"

    def demos(self, policy, task: Task) -> list[dict]:
        return reference_samples(policy, task)


class PolicyTeacher:
    """Stronger-model hook: sample from another policy (e.g. a 7B/27B backend on GPU) with the SAME clean+verified filter.
    The teacher policy must share the tokenizer family (prompt/completion ids are re-tokenised with the student)."""
    name = "policy"

    def __init__(self, teacher_policy, k: int = 8, max_steps: int = 4):
        self.p, self.k, self.max_steps = teacher_policy, k, max_steps

    def demos(self, policy, task: Task) -> list[dict]:
        s, _ = collect_verified(self.p, [task], self.k, self.max_steps, max_per_task=1)
        out = []
        for x in s:   # re-tokenise with the student's tokenizer
            comp = policy.tok(x["text"][len(policy.action_prefix or ""):], add_special_tokens=False)["input_ids"]
            out.append({**x, "completion_ids": comp, "src": "teacher-policy"})
        return out


# ---------------------------------------------------------------------------------------------------
# updates
# ---------------------------------------------------------------------------------------------------
def sft_update(backend, samples: list[dict], epochs: int, lr: float, batch: int, seed: int) -> dict:
    model, tok = backend.model, backend.tok
    params = backend.trainable_params()
    opt = backend.make_optimizer(lr)
    backend.enable_grad_ckpt()
    rng = random.Random(seed)
    data = list(samples)
    log = []
    model.train()
    for ep in range(1, epochs + 1):
        rng.shuffle(data)
        tot = n = 0
        gn = 0.0
        for i in range(0, len(data), batch):
            mb = data[i:i + batch]
            logp, mask = sequence_logprobs(model, mb, tok.pad_token_id, 1.0)
            loss = -(logp.sum() / mask.sum().clamp(min=1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            tot += loss.item() * len(mb)
            n += len(mb)
        log.append({"epoch": ep, "nll_per_token": round(tot / max(1, n), 4), "grad_norm": round(gn, 3)})
    model.eval()
    return {"epochs": log}


class DemoSFTSource:
    name = "demo_sft"

    def __init__(self, k: int = 8, temperature: float = 0.8, epochs: int = 8, lr: float = 5e-5, batch: int = 4,
                 teacher=None, rehearsal_k: int = 4, max_per_task: int = 2):
        self.k, self.temperature, self.epochs, self.lr, self.batch = k, temperature, epochs, lr, batch
        self.teacher = teacher if teacher is not None else ReferenceTeacher()
        self.rehearsal_k, self.max_per_task = rehearsal_k, max_per_task

    def apply(self, ctx: Ctx) -> dict:
        be = ctx.backend
        seed_everything(ctx)
        t0 = time.time()
        sp = be.policy(self.temperature)
        be.model.eval()
        with torch.no_grad():
            own, stats = collect_verified(sp, ctx.edit_tasks, self.k, ctx.max_steps, self.max_per_task)
        taught = {}
        samples = list(own)
        have = {s["task"] for s in own}
        for t in ctx.edit_tasks:
            if t.id not in have and self.teacher is not None:
                d = self.teacher.demos(sp, t)
                taught[t.id] = {"teacher": self.teacher.name, "pairs": len(d)}
                samples += d
        rehearsal = []
        if ctx.rehearsal_tasks:
            with torch.no_grad():
                rehearsal, rstats = collect_verified(sp, ctx.rehearsal_tasks, self.rehearsal_k, ctx.max_steps, 1)
            # Measured: the CPU baseline solves tasks by repeating an action until the step cap and never submits, so its own
            # successes are verified but not *clean*. Rehearse a skill the model HAS (>=1 verified success) in clean form
            # through the teacher; skills it does not have are not rehearsed (that would be teaching, not retention).
            have_clean = {x["task"] for x in rehearsal}
            re_taught = 0
            if self.teacher is not None:
                for t in ctx.rehearsal_tasks:
                    if t.id not in have_clean and rstats[t.id]["success"] > 0:
                        d = self.teacher.demos(sp, t)
                        rehearsal += d
                        re_taught += bool(d)
            stats["rehearsal"] = {"tasks": len(ctx.rehearsal_tasks), "pairs": len(rehearsal), "self_clean_tasks": len(have_clean),
                                  "teacher_rehearsed_tasks": re_taught,
                                  "verified_but_unclean_tasks": sum(1 for t in ctx.rehearsal_tasks
                                                                    if rstats[t.id]["success"] > 0 and t.id not in have_clean)}
        samples += rehearsal
        os.makedirs(ctx.out_dir, exist_ok=True)
        with open(os.path.join(ctx.out_dir, "demos.jsonl"), "w") as f:   # the interpretability record: exactly what was taught
            for s in samples:
                f.write(json.dumps({k: s[k] for k in ("task", "src", "text")}) + "\n")
        if not samples:
            return {"skipped": True, "reason": "no verified demos (no clean self-success and no teacher demo)", "collect": stats}
        snap_norm = be.snapshot()
        rec = sft_update(be, samples, self.epochs, self.lr, self.batch, seed=ctx.seed)
        return {"n_pairs": len(samples), "n_self": len(own), "n_teacher": sum(v["pairs"] for v in taught.values()),
                "n_rehearsal": len(rehearsal), "collect": stats, "teacher": taught, "train": rec,
                "delta_l2": round(be.delta_l2(snap_norm), 5), "lr": self.lr, "epochs": self.epochs, "s": round(time.time() - t0, 1)}


class RLSource:
    name = "rl"

    def __init__(self, iters: int = 6, probe_k: int = 4, lr: float = 5e-5, group_size: int = 4, groups_per_iter: int = 3,
                 temperature: float = 0.8, **cfg_kw):
        self.iters, self.probe_k, self.lr = iters, probe_k, lr
        self.group_size, self.groups_per_iter, self.temperature, self.cfg_kw = group_size, groups_per_iter, temperature, cfg_kw

    def apply(self, ctx: Ctx) -> dict:
        be = ctx.backend
        seed_everything(ctx)
        t0 = time.time()
        sp = be.policy(self.temperature)
        be.model.eval()
        with torch.no_grad():
            _, probe = collect_verified(sp, ctx.edit_tasks, self.probe_k, ctx.max_steps, 0)
        unstable = [t for t in ctx.edit_tasks if 0 < probe[t.id]["success"] < probe[t.id]["k"]]
        if not unstable:
            return {"skipped": True, "reason": "no solvable-but-unstable task (every task is 0/K or K/K)", "probe": probe}
        cfg = GRPOConfig(group_size=self.group_size, groups_per_iter=min(self.groups_per_iter, len(unstable)),
                         max_new_tokens=48, max_steps=ctx.max_steps, micro_batch=2, lr=self.lr, seed=ctx.seed,
                         grad_ckpt=be.cfg.grad_ckpt, format_reward=0.05, process_solved=0.4, **self.cfg_kw)
        tr = GRPOTrainer(sp, unstable, cfg)
        snap = be.snapshot()
        hist = []
        for _ in range(self.iters):
            m = tr.train_iter()
            hist.append({"reward": round(m["reward_mean"], 3), "succ": round(m["success_rate"], 3), "gnorm": round(m.get("grad_norm", 0.0), 3)})
        be.model.eval()
        return {"unstable_tasks": [t.id for t in unstable], "probe": probe, "iters": hist,
                "delta_l2": round(be.delta_l2(snap), 5), "s": round(time.time() - t0, 1)}
