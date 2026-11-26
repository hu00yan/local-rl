"""CLI:  python -m local_rl <command>

  consent init [--grant src ...]  write ~/.local-rl/consent.json (nothing granted by default)
  discover                         list files each connector would read (reads nothing)
  ingest [--sources ...] [--dry-run] [--store DIR]
                                   parse -> episodes -> privacy pipeline -> local store
  tasks                            list toy tasks
  demo [--task ID] [--policy scripted|random] [--store DIR]
                                   run one sandbox episode end to end and print the trace
"""
from __future__ import annotations

import argparse
import json
import sys

from .algos import REGISTRY as ALGOS, RandomPolicy, ScriptedPolicy, run_episode
from .connectors import REGISTRY as CONNECTORS
from .env import CodingEnv, TASKS, get_task
from .episodes import build_episodes
from .privacy import Anonymizer, ConsentManifest, PrivacyPipeline, gitleaks_available
from .privacy.consent import DEFAULT_PATH
from .storage import DEFAULT_ROOT, LocalStore
from . import record_cli


def cmd_consent(a):
    m = ConsentManifest.load(a.path)
    if a.grant:
        m.grant(*a.grant)
    print("wrote", m.save(a.path))
    print(json.dumps(m.sources, indent=2))


def cmd_discover(a):
    for name, cls in CONNECTORS.items():
        c = cls()
        files = c.discover()
        print(f"[{name}] confidence={c.format_confidence} files={len(files)}")
        for f in files[:5]:
            print("   ", f)


def cmd_ingest(a):
    consent = ConsentManifest.load(a.consent)
    pipe = PrivacyPipeline(consent, Anonymizer(), use_gitleaks=not a.no_gitleaks)
    store = None if a.dry_run else LocalStore(a.store)
    for name in a.sources or list(CONNECTORS):
        if not consent.allows(name):
            print(f"[{name}] skipped: no consent (edit {a.consent})")
            continue
        conn = CONNECTORS[name]()
        eps = build_episodes(conn.events())
        clean = []
        for ep in eps:
            ep2, _ = pipe.process(ep)
            if ep2 and ep2.events:
                clean.append(ep2)
        n = store.append(clean) if store else 0
        red = sum(sum(e.meta.get("privacy", {}).get("redactions", {}).values()) for e in clean)
        print(f"[{name}] episodes={len(clean)} redactions={red} stored={n}")


def cmd_tasks(a):
    for t in TASKS.values():
        print(f"{t.id:14s} {t.prompt}")


def cmd_demo(a):
    task = get_task(a.task)
    policy = ScriptedPolicy() if a.policy == "scripted" else RandomPolicy(seed=a.seed)
    algo = ALGOS["noop"](policy)
    env = CodingEnv(task)
    try:
        ep, trans, res = run_episode(env, algo)
    finally:
        env.close()
    print(f"== task {task.id}: {task.prompt}")
    for i, t in enumerate(trans, 1):
        act = json.dumps(t.action.to_dict(), ensure_ascii=False)
        print(f"step {i}: action={act[:120]} reward={t.reward:+.3f}")
    print(f"== result: success={res['success']} return={res['return']:+.3f} steps={res['steps']} "
          f"events={len(ep.events)} algo_state={algo.state_dict()}")
    if a.store:
        LocalStore(a.store).append([ep])
        print("stored episode in", a.store)
    return 0 if (res["success"] or a.policy != "scripted") else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="local-rl")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("consent"); c.add_argument("action", choices=["init"]); c.add_argument("--grant", nargs="*")
    c.add_argument("--path", default=DEFAULT_PATH); c.set_defaults(fn=cmd_consent)
    sub.add_parser("discover").set_defaults(fn=cmd_discover)
    i = sub.add_parser("ingest"); i.add_argument("--sources", nargs="*"); i.add_argument("--dry-run", action="store_true")
    i.add_argument("--store", default=DEFAULT_ROOT); i.add_argument("--consent", default=DEFAULT_PATH)
    i.add_argument("--no-gitleaks", action="store_true"); i.set_defaults(fn=cmd_ingest)
    sub.add_parser("tasks").set_defaults(fn=cmd_tasks)
    d = sub.add_parser("demo"); d.add_argument("--task", default="fix_add"); d.add_argument("--seed", type=int, default=0)
    d.add_argument("--policy", choices=["scripted", "random"], default="scripted"); d.add_argument("--store")
    d.set_defaults(fn=cmd_demo)
    record_cli.add_parser(sub)
    a = p.parse_args(argv)
    if a.cmd == "ingest" and not a.no_gitleaks and not gitleaks_available():
        print("note: gitleaks not found; regex scanner only", file=sys.stderr)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
