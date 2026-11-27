"""Paired comparison of two eval runs over the same items (0/1 cells).

Idea taken from rse_looper.grader (paired bootstrap CI + one-sided sign-flip permutation test +
fixed/broken counts). That repo ships these functions but reports no per-item data or CIs in its
README; here every comparison we print goes through them.
"""
from __future__ import annotations

import numpy as np


def paired_compare(a, b, n_boot: int = 10000, n_perm: int = 10000, seed: int = 42) -> dict:
    """a = baseline outcomes, b = candidate outcomes (same order, values in [0,1])."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("a and b must be non-empty 1-D arrays of equal length")
    d = b - a
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    obs = float(d.mean())
    if obs <= 0:
        p = 1.0
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
        perm = (signs * d[None, :]).mean(axis=1)
        p = float((np.sum(perm >= obs - 1e-12) + 1) / (n_perm + 1))
    return {"n": int(d.size), "base": round(float(a.mean()), 4), "cand": round(float(b.mean()), 4),
            "delta": round(obs, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "fixed": int(((a < 0.5) & (b >= 0.5)).sum()), "broken": int(((a >= 0.5) & (b < 0.5)).sum()),
            "p_one_sided": round(p, 5)}
