#!/usr/bin/env python3
"""Remote GPU runs for the hybrid loop. Colab first, automatic Kaggle fallback.

  python scripts/remote_run.py probe  --preset gpu-7b-qlora            # read-only: balance / quota / auth
  python scripts/remote_run.py run    --preset gpu-7b-qlora --out runs/hybrid-7b [--backend auto|colab|kaggle] [--dry-run]
                                      [--config cfg.json] [any run_hybrid option as --key value]
`run` costs Colab units / Kaggle GPU hours: it refuses to start unless a probe says the backend is available.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_hybrid import DEFAULTS  # noqa: E402

from local_rl.remote.orchestrate import probe_all, run_remote  # noqa: E402
from local_rl.remote.providers import ColabProvider, KaggleProvider  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "run"])
    ap.add_argument("--backend", default="auto", choices=["auto", "colab", "kaggle"])
    ap.add_argument("--config")
    ap.add_argument("--dry-run", action="store_true", help="probe + build the job file, do not launch")
    ap.add_argument("--fallback-on-failure", action="store_true")
    ap.add_argument("--deep-probe", action="store_true", help="Colab: launch a tiny GPU VM to test runtime connect (consumes units)")
    ap.add_argument("--hours", type=float, default=1.0, help="estimated GPU hours (quota check)")
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", dest=k, action=argparse.BooleanOptionalAction, default=None)
        else:
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    a = vars(ap.parse_args())
    cfg = dict(DEFAULTS)
    if a["config"]:
        cfg.update(json.load(open(a["config"])))
    cfg.update({k: a[k] for k in DEFAULTS if a[k] is not None})
    provs = [ColabProvider(deep_probe=a["deep_probe"]), KaggleProvider()]
    if a["cmd"] == "probe":
        print(json.dumps([p.__dict__ for p in probe_all(cfg, provs, a["hours"])], indent=1, default=str))
        return
    rep = run_remote(cfg, cfg["out"], provs, a["backend"], a["fallback_on_failure"], a["hours"], a["dry_run"])
    print(json.dumps(rep, indent=1, default=str))
    sys.exit(0 if rep.get("ok") else 2)


if __name__ == "__main__":
    main()
