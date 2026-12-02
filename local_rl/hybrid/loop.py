"""edit -> gate -> accept/rollback, as a resumable loop with an append-only edit log.

Layout under `out_dir`:
  accepted/<edit_id>/{trainable.safetensors, eval.json}   weights + per-task gate results of an ACCEPTED edit
  accepted/v000/...                                       the starting checkpoint (written once)
  rounds/<edit_id>/{demos.jsonl, cand/, decision.json}    everything about one candidate edit
  edit_log.jsonl                                          one line per edit (accepted, rejected or skipped)

Crash safety / idempotence: `decision.json` is the commit point. The current accepted checkpoint is *derived from
decision files* (last accepted one), never from directory listings, so a crash anywhere before `decision.json` just
means the step is redone from the same accepted checkpoint with the same derived seeds. Re-running a finished loop
is a no-op. The log is rebuilt from decisions, so it cannot contain duplicates or lose a decided edit.

Selection discipline: every number used for accept/rollback comes from gate tasks (new-family gate seeds + a retention
suite). HELDOUT ids are rejected at construction. Held-out reporting is a separate script and never feeds back.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from ..env.tasks import HELDOUT, Task
from ..stats import paired_compare
from .evalutil import evaluate
from .sources import Ctx


@dataclass
class Step:
    name: str
    source: object                      # has .name and .apply(ctx) -> dict (may return {"skipped": True, ...})
    edit_tasks: list[Task]              # what to learn from (demo pool / RL pool)
    target_gate: list[Task]             # hidden gate tasks of the NEW skill (never edited on)
    rehearse: bool = True               # replay verified data of already-accepted skills during the edit


@dataclass
class LoopConfig:
    out_dir: str
    seed: int = 0
    max_lost: int = 0                   # retention tasks the edit may break (0 = none)
    min_target_gain: int = 1            # target gate tasks the edit must newly solve
    fmt_slack: float = 0.05
    max_steps: int = 4


def decide_multi(cur: dict, cand: dict, target_ids: list[str], retain_ids: list[str], cfg: LoopConfig) -> tuple[bool, str, dict]:
    """cur/cand: {'per_task': {...}, 'format_rate': f}. Returns (accept, reason, numbers)."""
    c, n = cur["per_task"], cand["per_task"]
    lost = [i for i in retain_ids if c[i] >= 0.5 and n[i] < 0.5]
    gained_ret = [i for i in retain_ids if c[i] < 0.5 and n[i] >= 0.5]
    gain = sum(n[i] for i in target_ids) - sum(c[i] for i in target_ids)
    nums = {"lost_retain": lost, "gained_retain": gained_ret, "target_gain": gain,
            "target_before": sum(c[i] for i in target_ids), "target_after": sum(n[i] for i in target_ids),
            "format_before": round(cur["format_rate"], 3), "format_after": round(cand["format_rate"], 3)}
    if len(lost) > cfg.max_lost:
        return False, f"regression: lost {len(lost)} retained tasks (> {cfg.max_lost}): {lost[:3]}", nums
    if cand["format_rate"] < cur["format_rate"] - cfg.fmt_slack:
        return False, f"format collapse {cur['format_rate']:.2f}->{cand['format_rate']:.2f}", nums
    if gain < cfg.min_target_gain:
        return False, f"no gain on new-skill gate ({nums['target_before']:g}->{nums['target_after']:g}, need +{cfg.min_target_gain})", nums
    return True, f"target +{gain:g}, retention ok (lost {len(lost)})", nums


def _atomic_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class EditLoop:
    def __init__(self, backend, steps: list[Step], base_retain: list[Task], cfg: LoopConfig, eval_fn=None):
        self.be, self.steps, self.base_retain, self.cfg = backend, steps, list(base_retain), cfg
        self.eval_fn = eval_fn or (lambda tasks: evaluate(backend.policy(0.0), tasks, cfg.max_steps))
        held = set(HELDOUT)
        ids = [t.id for t in base_retain] + [t.id for s in steps for t in s.target_gate]
        if held & set(ids):
            raise ValueError("held-out tasks may not be used by the gate")
        if len(set(ids)) != len(ids):
            raise ValueError("gate/retention task ids must be unique")
        for s in steps:
            if {t.id for t in s.edit_tasks} & set(ids):
                raise ValueError(f"step {s.name}: edit tasks overlap gate tasks")
        os.makedirs(cfg.out_dir, exist_ok=True)

    # ---- paths / derived state ----------------------------------------------------------------
    def _p(self, *a) -> str:
        return os.path.join(self.cfg.out_dir, *a)

    def edit_id(self, i: int) -> str:
        return f"{i:02d}-{self.steps[i].name}"

    def _decision(self, i: int):
        p = self._p("rounds", self.edit_id(i), "decision.json")
        return json.load(open(p)) if os.path.exists(p) else None

    def _accepted_dir(self, upto: int) -> str:
        """Directory of the last accepted checkpoint among steps < upto (v000 if none)."""
        for j in range(upto - 1, -1, -1):
            d = self._decision(j)
            if d and d["accepted"]:
                return self._p("accepted", self.edit_id(j))
        return self._p("accepted", "v000")

    def _retain_tasks(self, upto: int) -> list[Task]:
        out = list(self.base_retain)
        for j in range(upto):
            d = self._decision(j)
            if d and d["accepted"]:
                out += self.steps[j].target_gate
        return out

    def _load_eval(self, d: str) -> dict:
        p = os.path.join(d, "eval.json")
        return json.load(open(p)) if os.path.exists(p) else {"per_task": {}, "format_rate": 1.0}

    # ---- main ---------------------------------------------------------------------------------
    def run(self, until: int | None = None, crash_after: str | None = None) -> list[dict]:
        """crash_after (tests only): raise after the named phase of the first undecided step."""
        os.makedirs(self._p("accepted"), exist_ok=True)
        v0 = self._p("accepted", "v000")
        if not os.path.exists(os.path.join(v0, "trainable.safetensors")):
            tmp = v0 + ".tmp"
            self.be.save_trainable(tmp)
            ev = self.eval_fn(self.base_retain)
            _atomic_json(os.path.join(tmp, "eval.json"), ev)
            os.replace(tmp, v0)
        for i, step in enumerate(self.steps[: until if until is not None else len(self.steps)]):
            if self._decision(i) is None:
                self._do_step(i, step, crash_after)
            self._sync_log(i)
        return self.log()

    def _do_step(self, i: int, step: Step, crash_after) -> None:
        eid = self.edit_id(i)
        t0 = time.time()
        base_dir = self._accepted_dir(i)
        self.be.load_trainable(base_dir)                                   # always start from the accepted state
        retain = self._retain_tasks(i)
        cached = self._load_eval(base_dir)
        need = [t for t in retain + step.target_gate if t.id not in cached["per_task"]]
        fresh = self.eval_fn(need) if need else {"per_task": {}, "format_rate": cached["format_rate"]}
        cur = {"per_task": {**cached["per_task"], **fresh["per_task"]},
               "format_rate": cached["format_rate"] if not need else (fresh["format_rate"] if not cached["per_task"] else
                                                                      (cached["format_rate"] + fresh["format_rate"]) / 2)}
        if crash_after == "before_apply":
            raise RuntimeError("simulated crash: before_apply")
        ctx = Ctx(self.be, step.edit_tasks, retain if step.rehearse else [], eid, self.cfg.seed,
                  self._p("rounds", eid), self.cfg.max_steps)
        info = step.source.apply(ctx)
        target_ids, retain_ids = [t.id for t in step.target_gate], [t.id for t in retain]
        if info.get("skipped"):
            rec = {"accepted": False, "skipped": True, "reason": info["reason"], "numbers": {}, "paired": {}}
            self.be.load_trainable(base_dir)
        else:
            if crash_after == "after_apply":
                raise RuntimeError("simulated crash: after_apply")
            cand = self.eval_fn(retain + step.target_gate)
            self.be.save_trainable(self._p("rounds", eid, "cand"))
            ok, why, nums = decide_multi(cur, cand, target_ids, retain_ids, self.cfg)
            paired = {"retention": paired_compare([cur["per_task"][k] for k in retain_ids], [cand["per_task"][k] for k in retain_ids]) if retain_ids else None,
                      "target": paired_compare([cur["per_task"][k] for k in target_ids], [cand["per_task"][k] for k in target_ids])}
            rec = {"accepted": ok, "skipped": False, "reason": why, "numbers": nums, "paired": paired,
                   "cand_per_task": cand["per_task"], "cur_per_task": {k: cur["per_task"][k] for k in cand["per_task"]}}
            if ok:
                tmp = self._p("accepted", eid + ".tmp")
                self.be.save_trainable(tmp)
                _atomic_json(os.path.join(tmp, "eval.json"), cand)
                if os.path.exists(self._p("accepted", eid)):       # orphan from a crash between save and decision
                    import shutil
                    shutil.rmtree(self._p("accepted", eid))
                os.replace(tmp, self._p("accepted", eid))
            else:
                self.be.load_trainable(base_dir)                    # ROLLBACK
        if crash_after == "before_decision":
            raise RuntimeError("simulated crash: before_decision")
        rec.update(edit_id=eid, step=i, source=step.source.name, edit_tasks=[t.id for t in step.edit_tasks],
                   target_gate=[t.id for t in step.target_gate], retention_n=len(retain), info=info,
                   base=os.path.basename(base_dir), wall_s=round(time.time() - t0, 1))
        _atomic_json(self._p("rounds", eid, "decision.json"), rec)         # COMMIT POINT

    def _sync_log(self, i: int) -> None:
        eid = self.edit_id(i)
        path = self._p("edit_log.jsonl")
        seen = set()
        if os.path.exists(path):
            seen = {json.loads(l)["edit_id"] for l in open(path) if l.strip()}
        if eid not in seen:
            d = self._decision(i)
            slim = {k: v for k, v in d.items() if k not in ("cand_per_task", "cur_per_task")}
            with open(path, "a") as f:
                f.write(json.dumps(slim) + "\n")

    def log(self) -> list[dict]:
        p = self._p("edit_log.jsonl")
        return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []

    def finalize(self) -> str:
        """Load the last accepted checkpoint into the model (what you deploy) and return its directory."""
        d = self._accepted_dir(len(self.steps))
        self.be.load_trainable(d)
        return d
