#!/usr/bin/env python3
"""Run the hybrid edit -> gate -> accept/rollback loop over a sequence of NEW task families.

  python scripts/run_hybrid.py --out runs/hybrid-r1 --init runs/cpu-process/ckpt-64/adapter \
        --families fixr,sortu,jsonf,repl --preset cpu-0.5b
  --ungated      accept every edit (measures raw sequential forgetting)
  --no-rehearse  no verified replay of old skills during an edit
  --config FILE  JSON dict of the same options (used by `remote run`, so GPU and CPU runs share one config)
Resumable: re-running the same command continues from the last committed decision.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULTS = dict(out="runs/hybrid", init="", preset="cpu-0.5b", families="fixr,sortu,jsonf,repl", demo_n=8, gate_n=4,
                retain_gen="11x10", k=8, epochs=8, lr=5e-5, batch=4, rehearse=True, ungated=False, rl=False, rl_iters=6,
                seed=0, threads=4, max_steps=4, max_lost=0, min_gain=1, teacher="reference")


def build(cfg: dict):
    import torch
    from local_rl.env.families2 import new_tasks, seed_for
    from local_rl.env.tasks import generate_tasks
    from local_rl.hybrid.backend import PRESETS, Backend
    from local_rl.hybrid.loop import EditLoop, LoopConfig, Step
    from local_rl.hybrid.sources import DemoSFTSource, RLSource

    torch.set_num_threads(cfg["threads"])
    bcfg = PRESETS[cfg["preset"]]
    bcfg.seed = cfg["seed"]
    be = Backend(bcfg)
    if cfg["init"]:
        if os.path.exists(os.path.join(cfg["init"], "trainable.safetensors")):
            be.load_trainable(cfg["init"])
        else:                                   # a plain PEFT adapter dir (e.g. runs/cpu-process/ckpt-64/adapter)
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(be.model, load_file(os.path.join(cfg["init"], "adapter_model.safetensors")))
    seed_s, n_s = cfg["retain_gen"].split("x")
    retain = list(generate_tasks(int(n_s), int(seed_s)).values())
    steps = []
    for i, fam in enumerate(cfg["families"].split(",")):
        demo = list(new_tasks(fam, seed_for("demo", fam), cfg["demo_n"]).values())
        gate = list(new_tasks(fam, seed_for("gate", fam), cfg["gate_n"]).values())
        src = RLSource(iters=cfg["rl_iters"]) if cfg["rl"] else DemoSFTSource(k=cfg["k"], epochs=cfg["epochs"], lr=cfg["lr"], batch=cfg["batch"])
        steps.append(Step(fam, src, demo, gate, rehearse=cfg["rehearse"]))
    lc = LoopConfig(out_dir=cfg["out"], seed=cfg["seed"], max_steps=cfg["max_steps"],
                    max_lost=10**6 if cfg["ungated"] else cfg["max_lost"],
                    min_target_gain=-10**6 if cfg["ungated"] else cfg["min_gain"], fmt_slack=10.0 if cfg["ungated"] else 0.05)
    return EditLoop(be, steps, retain, lc), be


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", dest=k, action=argparse.BooleanOptionalAction, default=None)
        else:
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    a = vars(ap.parse_args(argv))
    cfg = dict(DEFAULTS)
    cf = a.pop("config")
    if cf:
        cfg.update(json.load(open(cf)))
    cfg.update({k: v for k, v in a.items() if v is not None})
    os.makedirs(cfg["out"], exist_ok=True)
    json.dump(cfg, open(os.path.join(cfg["out"], "config.json"), "w"), indent=1)
    loop, be = build(cfg)
    log = loop.run()
    d = loop.finalize()
    for r in log:
        print(f"[{r['edit_id']}] {'ACCEPT' if r['accepted'] else ('SKIP' if r.get('skipped') else 'ROLLBACK')}: {r['reason']}", flush=True)
    print("final accepted checkpoint:", d, flush=True)


if __name__ == "__main__":
    main()
