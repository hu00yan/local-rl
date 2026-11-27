"""Ideas adapted from eelbaz/Recursive-Self-Improving-Loopers (see docs/looper_lessons.md)."""
import math

import torch

from local_rl.algos.grpo import policy_loss
from local_rl.stats import paired_compare


def test_clip_higher_keeps_gradient_in_the_extra_band():
    old = torch.zeros(1, 1)
    mask = torch.ones(1, 1)
    adv = torch.tensor([1.0])
    for hi, expect_grad in ((0.0, 0.0), (0.28, 1.0)):
        logp = torch.full((1, 1), math.log(1.24), requires_grad=True)  # ratio 1.24: above 1.2, below 1.28
        loss, st = policy_loss(logp, old, adv, mask, 0.2, "dr_grpo", 1.0, clip_eps_high=hi)
        g, = torch.autograd.grad(loss, logp)
        assert abs(abs(g.item()) - 1.24 * expect_grad) < 1e-5
        assert (st["clipfrac"] == 1.0) == (hi == 0.0)


def test_paired_compare_counts_and_significance():
    base = [0] * 10 + [1] * 10
    cand = [1] * 10 + [1] * 10
    r = paired_compare(base, cand, n_boot=2000, n_perm=2000)
    assert r["fixed"] == 10 and r["broken"] == 0 and r["delta"] == 0.5 and r["p_one_sided"] < 0.01
    same = paired_compare(base, base, n_boot=500, n_perm=500)
    assert same["delta"] == 0 and same["p_one_sided"] == 1.0
    swap = paired_compare([1, 0], [0, 1], n_boot=500, n_perm=500)
    assert swap["fixed"] == 1 and swap["broken"] == 1 and swap["p_one_sided"] == 1.0


# ---- reward hygiene (repetition / truncation / clean finish / undo) ----
from local_rl.algos.rollout import RolloutWorker  # noqa: E402
from local_rl.env.sandbox import SubprocessSandbox  # noqa: E402
from local_rl.env.tasks import ALL_TASKS  # noqa: E402
from local_rl.llm.policy import GenOutput  # noqa: E402


class _Tok:
    eos_token_id = 0


class _Script:
    version = 0
    action_prefix = '<action>{"type": "'
    tok = _Tok()

    def __init__(self, texts, truncated=False):
        self.texts, self.k, self.truncated = texts, 0, truncated

    def prompt_ids(self, text):
        return [1]

    def generate_batch(self, prompts):
        t = self.texts[min(self.k, len(self.texts) - 1)]
        self.k += 1
        return [GenOutput([1], [2], t, {"truncated": self.truncated}) for _ in prompts]


def _a(cmd):
    return '<action>{"type": "bash", "command": "%s"}</action>' % cmd


SUBMIT = '<action>{"type": "submit"}</action>'


def _run(policy, **kw):
    w = RolloutWorker(policy, group_size=1, max_steps=4, format_reward=0.0,
                      sandbox_factory=lambda: SubprocessSandbox(timeout_s=5), **kw)
    return w.rollout_group(ALL_TASKS["touch_done"]).trajs[0]


def test_clean_submit_beats_timing_out_and_beats_undoing():
    # the env itself charges a small per-step cost, so compare against the same run without the option
    clean = _run(_Script([_a("touch done.txt"), SUBMIT]), submit_bonus=0.2, undo_penalty=0.3)
    clean0 = _run(_Script([_a("touch done.txt"), SUBMIT]))
    sloppy = _run(_Script([_a("touch done.txt"), _a("true"), _a("true")]), submit_bonus=0.2)
    sloppy0 = _run(_Script([_a("touch done.txt"), _a("true"), _a("true")]))
    undone = _run(_Script([_a("touch done.txt"), _a("rm done.txt"), _a("true")]), undo_penalty=0.3)
    undone0 = _run(_Script([_a("touch done.txt"), _a("rm done.txt"), _a("true")]))
    assert clean.success and sloppy.success and not undone.success
    assert abs(clean.reward - clean0.reward - 0.2) < 1e-9          # bonus only for the clean finish
    assert sloppy.reward == sloppy0.reward                          # timing out gets no bonus
    assert abs(undone.reward - undone0.reward + 0.3) < 1e-9         # solved, then undid it


def test_repeat_and_truncation_penalties():
    rep = _run(_Script([_a("true")] * 4), repeat_penalty=0.1)       # 2 repeats within max_steps=3
    rep0 = _run(_Script([_a("true")] * 4))
    assert abs(rep.reward - rep0.reward + 0.2) < 1e-9
    seq = [_a("true"), _a("echo 1"), _a("true")]
    assert _run(_Script(seq), repeat_penalty=0.1).reward == _run(_Script(seq)).reward
    trunc = _run(_Script([_a("true"), SUBMIT], truncated=True), trunc_penalty=0.25)
    trunc0 = _run(_Script([_a("true"), SUBMIT], truncated=True))
    assert abs(trunc.reward - trunc0.reward + 0.5) < 1e-9


# ---- gate + frontier sampler ----
from local_rl.algos.gate import Gate, decide  # noqa: E402
from local_rl.algos.grpo import frontier_weight  # noqa: E402


def _ev(vals, fmt=0.9):
    return {"per_task": {f"t{i}": v for i, v in enumerate(vals)}, "format_rate": fmt, "success": sum(vals) / len(vals)}


def test_gate_rule():
    cur = _ev([1, 1, 0, 0])
    assert decide(cur, _ev([1, 1, 1, 0]))[0]                       # strict gain
    assert not decide(cur, _ev([0, 0, 1, 1]))[0]                   # same total, lost 2 solved tasks
    assert decide(cur, _ev([1, 0, 1, 0]))[0]                       # tie, lost 1 (<= max_lost), format fine
    assert not decide(cur, _ev([1, 0, 1, 0], fmt=0.5))[0]          # tie with format collapse
    assert not decide(cur, _ev([1, 0, 0, 0]))[0]                   # plain regression
    assert not decide(cur, _ev([0, 0, 1, 1, ][:4]), )[0]


def test_gate_rolls_back_weights_and_optimizer():
    class T:
        pass
    t = T()
    t.params = [torch.nn.Parameter(torch.ones(3))]
    t.opt = torch.optim.AdamW(t.params, lr=0.1)
    t.step = 0
    g = Gate(t, _ev([1, 0]), max_lost=0, patience=2)
    t.params[0].grad = torch.ones(3)
    t.opt.step()
    t.step = 1
    moved = t.params[0].detach().clone()
    assert not torch.equal(moved, torch.ones(3))
    assert g.step(_ev([0, 0])) is False and not g.exhausted      # regression -> rollback
    assert torch.equal(t.params[0].detach(), torch.ones(3))
    assert t.opt.state_dict()["state"] == {}                     # Adam moments rolled back too
    t.opt.step()
    assert g.step(_ev([1, 1])) is True                           # gain -> accepted and becomes new baseline
    kept = t.params[0].detach().clone()
    assert g.step(_ev([0, 0])) is False
    assert g.step(_ev([0, 0])) is False and g.exhausted
    g.revert_to_best()
    assert torch.equal(t.params[0].detach(), kept)


def test_frontier_weights():
    assert frontier_weight(None) == 1.0 and frontier_weight(0.5) == 1.0
    assert frontier_weight(0.0) == frontier_weight(1.0) == 0.15
    assert frontier_weight(0.25) == 0.75


def test_frontier_sampler_prefers_uncertain_tasks_but_never_starves():
    import random
    from types import SimpleNamespace
    from local_rl.algos.grpo import GRPOConfig, GRPOTrainer
    tasks = [SimpleNamespace(id=f"t{i}") for i in range(4)]
    st = SimpleNamespace(cfg=GRPOConfig(sampler="frontier"), rng=random.Random(0), tasks=tasks,
                         task_p={"t0": 1.0, "t1": 0.0, "t2": 0.5})  # t3 unseen
    counts = {t.id: 0 for t in tasks}
    for _ in range(2000):
        for t in GRPOTrainer._choose(st, 2):
            counts[t.id] += 1
    assert counts["t2"] > counts["t0"] * 2 and counts["t3"] > counts["t1"] * 2
    assert min(counts.values()) > 100
