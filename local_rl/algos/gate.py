"""Hidden-gate acceptance with rollback (adapted from rse_looper.gspo.accept_3regime_rsi_step).

The RSI-Loopers loop does a few RL steps, evaluates the candidate on problems the optimiser never trains on, and
keeps the candidate only if it is not worse; otherwise it reverts and counts a failure toward a patience limit.
We keep that skeleton but (a) use a gate task set that is disjoint from both the training tasks and the final
held-out report, and (b) reject any candidate that loses more than `max_lost` previously-solved tasks even if the
total went up (their "no regression in any regime" rule, per task instead of per looping regime).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch


def decide(cur: dict, cand: dict, max_lost: int = 1, fmt_slack: float = 0.05) -> tuple[bool, str]:
    """cur/cand are `evaluate()` outputs ({"per_task": {id: p}, "format_rate": f}). Strict gain, or a tie with
    format not degrading; never accept more than `max_lost` newly-failed tasks."""
    pc, pn = cur["per_task"], cand["per_task"]
    ids = sorted(set(pc) & set(pn))
    lost = sum(pc[i] >= 0.5 and pn[i] < 0.5 for i in ids)
    tc, tn = sum(pc[i] for i in ids), sum(pn[i] for i in ids)
    if lost > max_lost:
        return False, f"lost {lost} solved tasks (> {max_lost})"
    if tn > tc + 1e-9:
        return True, f"gate {tc:g}->{tn:g}"
    if abs(tn - tc) <= 1e-9 and cand["format_rate"] >= cur["format_rate"] - fmt_slack:
        return True, f"tie {tn:g}, format {cur['format_rate']:.2f}->{cand['format_rate']:.2f}"
    return False, f"gate {tc:g}->{tn:g}"


@dataclass
class Snapshot:
    lora: list
    opt: dict
    step: int
    meta: dict = field(default_factory=dict)


def take_snapshot(trainer) -> Snapshot:
    return Snapshot([p.detach().clone() for p in trainer.params], copy.deepcopy(trainer.opt.state_dict()), trainer.step)


@torch.no_grad()
def restore_snapshot(trainer, snap: Snapshot) -> None:
    for p, s in zip(trainer.params, snap.lora):
        p.copy_(s)
    trainer.opt.load_state_dict(copy.deepcopy(snap.opt))


class Gate:
    """Tracks the accepted baseline and the consecutive-rejection patience counter."""

    def __init__(self, trainer, baseline_eval: dict, max_lost: int = 1, patience: int = 3):
        self.trainer, self.cur, self.max_lost, self.patience = trainer, baseline_eval, max_lost, patience
        self.snap = take_snapshot(trainer)
        self.rejects = 0
        self.log: list[dict] = []

    @property
    def exhausted(self) -> bool:
        return self.rejects >= self.patience

    def step(self, cand_eval: dict) -> bool:
        ok, why = decide(self.cur, cand_eval, self.max_lost)
        rec = {"step": self.trainer.step, "accepted": ok, "why": why, "cand": cand_eval["success"],
               "base": self.cur["success"], "format": cand_eval["format_rate"]}
        if ok:
            self.cur, self.snap, self.rejects = cand_eval, take_snapshot(self.trainer), 0
        else:
            restore_snapshot(self.trainer, self.snap)
            self.rejects += 1
        self.log.append(rec)
        return ok

    def revert_to_best(self) -> None:
        restore_snapshot(self.trainer, self.snap)
