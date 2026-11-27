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
