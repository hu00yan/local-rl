#!/usr/bin/env python3
"""Final report for hybrid runs: evaluate checkpoints on sets that were NEVER in any gate, paired vs the first one.

  python scripts/hybrid_report.py --out runs/hybrid-report.json base=runs/hybrid-r1/accepted/v000 r1=<dir> r2=<dir>
`<dir>` of a run = its final accepted checkpoint (printed by run_hybrid.py as "final accepted checkpoint").
Sets: old held-out (HELDOUT), fresh generated old-family tasks, held-out instances of the NEW families
(seed_for('heldout')), plus the in-gate sets for reference (marked in_gate=true, not evidence of generalisation).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    import torch
    from local_rl.env.families2 import FAMILIES, new_tasks, seed_for
    from local_rl.env.tasks import HELDOUT, generate_tasks
    from local_rl.hybrid.backend import PRESETS, Backend
    from local_rl.hybrid.evalutil import evaluate
    from local_rl.stats import paired_compare

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="cpu-0.5b")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fresh-gen", default="7x10")
    ap.add_argument("--heldout-n", type=int, default=4)
    ap.add_argument("ckpts", nargs="+", help="label=dir ; the first one is the reference")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sets = {"old_heldout": (list(HELDOUT.values()) if isinstance(HELDOUT, dict) else list(HELDOUT), False)}
    s, n = a.fresh_gen.split("x")
    sets["old_fresh_generated"] = (list(generate_tasks(int(n), int(s)).values()), False)
    for fam in FAMILIES:
        sets[f"new_{fam}_heldout"] = (list(new_tasks(fam, seed_for("heldout", fam), a.heldout_n).values()), False)
        sets[f"new_{fam}_ingate"] = (list(new_tasks(fam, seed_for("gate", fam), 4).values()), True)
    be = Backend(PRESETS[a.preset])
    res = {}
    for spec in a.ckpts:
        label, d = spec.split("=", 1)
        be.load_trainable(d)
        pol = be.policy(temperature=0.0)
        res[label] = {k: evaluate(pol, ts, max_steps=4)["per_task"] for k, (ts, _) in sets.items()}
        print(label, {k: round(sum(v.values()) / len(v), 2) for k, v in res[label].items()}, flush=True)
    ref = a.ckpts[0].split("=")[0]
    agg = {}
    groups = {"old_heldout": ["old_heldout"], "old_fresh_generated": ["old_fresh_generated"],
              "new_families_heldout": [f"new_{f}_heldout" for f in FAMILIES], "new_families_ingate": [f"new_{f}_ingate" for f in FAMILIES]}
    for lab in res:
        agg[lab] = {}
        for g, keys in groups.items():
            ids = [(k, t) for k in keys for t in res[lab][k]]
            x = [res[lab][k][t] for k, t in ids]
            row = {"n": len(x), "success": sum(x) / len(x)}
            if lab != ref:
                y = [res[ref][k][t] for k, t in ids]
                row["vs_" + ref] = paired_compare(y, x)
            agg[lab][g] = row
        for f in FAMILIES:
            k = f"new_{f}_heldout"
            agg[lab][k] = {"n": len(res[lab][k]), "success": sum(res[lab][k].values()) / len(res[lab][k])}
    json.dump({"per_task": res, "summary": agg, "in_gate_sets": [k for k, (_, g) in sets.items() if g]}, open(a.out, "w"), indent=1)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
