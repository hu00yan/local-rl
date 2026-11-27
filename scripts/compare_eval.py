#!/usr/bin/env python3
"""Paired comparison of two policies in one or more eval_policy.py outputs.

  python scripts/compare_eval.py --traces runs/X/traces.jsonl runs/Y/traces.jsonl --base main24 --cand v3_105
Outcomes are per (set, task, sample); multiple sample draws per task are kept as separate pairs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from local_rl.stats import paired_compare  # noqa: E402


def load(paths):
    rows = {}
    for p in paths:
        for l in open(p):
            if l.strip():
                t = json.loads(l)
                rows[(t["policy"], t["set"], t["task"], t["sample"])] = float(bool(t["success"]))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True, nargs="+")
    ap.add_argument("--sets", default="train,heldout,generated,heldout+generated+generated@1x20")
    a = ap.parse_args(argv)
    rows = load(a.traces)
    out = {}
    for cand in a.cand:
        for st in [s for s in a.sets.split(",") if s]:
            members = set(st.split("+"))  # "heldout+generated" pools sets
            keys = sorted(k[1:] for k in rows if k[0] == a.base and k[1] in members and (cand,) + k[1:] in rows)
            if not keys:
                continue
            r = paired_compare([rows[(a.base,) + k] for k in keys], [rows[(cand,) + k] for k in keys])
            out[f"{cand}/{st}"] = r
            print(f"{cand:>14s} vs {a.base} [{st:9s}] n={r['n']:3d} {r['base']:.2f}->{r['cand']:.2f} "
                  f"fixed={r['fixed']} broken={r['broken']} 95%CI={r['ci95']} p={r['p_one_sided']}")
    return out


if __name__ == "__main__":
    main()
