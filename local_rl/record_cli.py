"""Unified dispatcher: python -m local_rl record start|stop|pause|resume|status|inspect|check

Starts the host OS's native recorder (a visible process, never a hidden install).
Linux: recorder/linux/record.py
macOS: recorder/macos/.build/release/localrl-recorder (build it first)
Windows: recorder/windows/bin/.../localrl-recorder.exe (dotnet build first)
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from .privacy.consent import DEFAULT_PATH, ConsentManifest
from .schema import Event, read_jsonl

REPO = Path(__file__).resolve().parents[1]
CTRL = Path.home() / ".local-rl"
PID = CTRL / "recorder.pid"
STATUS = CTRL / "recorder.status.json"
CMD = CTRL / "recorder.cmd"


def _pid() -> int | None:
    try:
        p = int(PID.read_text().strip())
        os.kill(p, 0)
        return p
    except (FileNotFoundError, ValueError, OSError, ProcessLookupError):
        return None


def _status() -> dict:
    try:
        return json.loads(STATUS.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def cmd_status(_a=None) -> int:
    p, st = _pid(), _status()
    if not p:
        print("not running")
        return 1
    print(f"running pid={p} state={st.get('state', '?')} session={st.get('session_id')} events={st.get('events')} file={st.get('path')}")
    return 0


def _signal_or_cmd(sig, word: str) -> int:
    p = _pid()
    if not p:
        print("not running", file=sys.stderr)
        return 1
    if sys.platform == "win32":
        CTRL.mkdir(parents=True, exist_ok=True)
        CMD.write_text(word)
        return 0
    os.kill(p, sig)
    return 0


def cmd_stop(_a=None) -> int:
    if sys.platform == "win32":
        return _signal_or_cmd(0, "stop")
    rc = _signal_or_cmd(signal.SIGTERM, "stop")
    # wait briefly so status updates
    for _ in range(20):
        if not _pid():
            break
        time.sleep(0.1)
    return rc


def cmd_pause(_a=None) -> int:
    return _signal_or_cmd(signal.SIGUSR1 if sys.platform != "win32" else 0, "pause")


def cmd_resume(_a=None) -> int:
    return _signal_or_cmd(signal.SIGUSR2 if sys.platform != "win32" else 0, "resume")


def _macos_bin() -> Path | None:
    for p in (REPO / "recorder/macos/.build/release/localrl-recorder",
              REPO / "recorder/macos/.build/debug/localrl-recorder"):
        if p.exists():
            return p
    return None


def _windows_bin() -> Path | None:
    hits = list((REPO / "recorder/windows").glob("**/localrl-recorder.exe"))
    return hits[0] if hits else None


def cmd_check(a) -> int:
    if sys.platform.startswith("linux"):
        return subprocess.call([sys.executable, str(REPO / "recorder/linux/record.py"), "--check-permissions"])
    if sys.platform == "darwin":
        b = _macos_bin()
        if not b:
            print("Build the recorder first:  cd recorder/macos && swift build -c release")
            print("See recorder/macos/README.md for first-run permissions (Accessibility + Input Monitoring).")
            return 2
        return subprocess.call([str(b), "--check-permissions"])
    if sys.platform == "win32":
        b = _windows_bin()
        if not b:
            print("Build first:  cd recorder/windows && dotnet build -c Release")
            return 2
        return subprocess.call([str(b), "--check-permissions"])
    print("unsupported platform", sys.platform, file=sys.stderr)
    return 2


def cmd_start(a) -> int:
    extra = []
    if a.out:
        extra += ["--out", a.out]
    if a.i_consent:
        extra += ["--i-consent"]
    if a.no_text:
        extra += ["--no-text"]
    if a.screenshots_every:
        extra += ["--screenshots-every", str(a.screenshots_every)]
    extra += ["--control-dir", str(CTRL)]
    env = os.environ.copy()
    if sys.platform.startswith("linux"):
        cmd = [sys.executable, str(REPO / "recorder/linux/record.py"), *extra]
    elif sys.platform == "darwin":
        b = _macos_bin()
        if not b:
            print("""macOS recorder is not built yet. On your Mac, once:

  xcode-select --install          # if `swift` is not found
  cd recorder/macos && swift build -c release
  python -m local_rl consent init --grant macos_recorder

Then grant Accessibility and Input Monitoring to the binary
  recorder/macos/.build/release/localrl-recorder
(and to your Terminal). Cmd-Q the terminal, reopen, and re-run
  python -m local_rl record start

Full steps: recorder/macos/README.md
""")
            return 2
        cmd = [str(b), *extra]
    elif sys.platform == "win32":
        b = _windows_bin()
        if not b:
            print("Windows recorder is not built.  cd recorder/windows && dotnet build -c Release")
            print("See recorder/windows/README.md")
            return 2
        cmd = [str(b), *extra]
    else:
        print("unsupported platform", sys.platform, file=sys.stderr)
        return 2
    if a.detach:
        CTRL.mkdir(parents=True, exist_ok=True)
        log = open(CTRL / "recorder.log", "a", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        print(f"started pid={proc.pid}  (visible log: {CTRL / 'recorder.log'})")
        print("python -m local_rl record status|pause|stop")
        return 0
    return subprocess.call(cmd, env=env)


def cmd_inspect(a) -> int:
    path = a.file
    if not path:
        rec = Path(a.out or (Path.home() / ".local-rl/recordings"))
        files = sorted(rec.glob("rec-*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            print("no recordings in", rec, file=sys.stderr)
            return 1
        path = str(files[0])
        print("latest:", path)
    evs = [Event.from_dict(d) for d in read_jsonl(path)]
    kinds = Counter((e.extra or {}).get("type") or e.kind for e in evs)
    redacted = sum(1 for e in evs if (e.extra or {}).get("secure") or (e.text or "").startswith("[REDACTED"))
    ts = [e.ts for e in evs if e.ts is not None]
    print(f"events={len(evs)}  redacted={redacted}  source={evs[0].source if evs else '?'}")
    if ts:
        print(f"span={ts[-1] - ts[0]:.1f}s  start={ts[0]:.0f}")
    print("types:", dict(kinds))
    from .cua_compat import event_to_cua, event_to_pyautogui
    n_cua = 0
    for e in evs:
        typ = (e.extra or {}).get("type")
        if typ in ("session_start", "session_end", "session_pause", "session_resume"):
            print(f"  {typ}")
            continue
        line = f"  {typ:16s} {(e.text or '')[:80]}"
        cua = event_to_cua(e)
        if cua:
            n_cua += 1
            line += f"  => {event_to_pyautogui(e)}"
        print(line)
    print(f"mapped to OpenCUA/pyautogui actions: {n_cua}")
    return 0


def add_parser(sub):
    r = sub.add_parser("record", help="start/stop the host OS operation recorder")
    rs = r.add_subparsers(dest="record_cmd", required=True)
    st = rs.add_parser("start")
    st.add_argument("--out"); st.add_argument("--i-consent", action="store_true")
    st.add_argument("--no-text", action="store_true")
    st.add_argument("--screenshots-every", type=float)
    st.add_argument("--detach", action="store_true", help="run in the background (still writes a visible status/log; not a hidden install)")
    st.set_defaults(fn=cmd_start)
    rs.add_parser("stop").set_defaults(fn=cmd_stop)
    rs.add_parser("pause").set_defaults(fn=cmd_pause)
    rs.add_parser("resume").set_defaults(fn=cmd_resume)
    rs.add_parser("status").set_defaults(fn=cmd_status)
    ch = rs.add_parser("check"); ch.set_defaults(fn=cmd_check)
    ins = rs.add_parser("inspect"); ins.add_argument("file", nargs="?"); ins.add_argument("--out")
    ins.set_defaults(fn=cmd_inspect)
    r.set_defaults(fn=lambda a: (r.print_help(), 0)[1])


def cmd_consent(a) -> int:
    m = ConsentManifest.load(a.path)
    if a.grant:
        m.grant(*a.grant)
    print("wrote", m.save(a.path))
    print(json.dumps(m.sources, indent=2))
    return 0


def main(argv=None) -> int:
    """Standalone entry: python -m local_rl.record_cli <consent|start|stop|...>

    Used by the macOS recorder tarball so consent/inspect work without importing
    the training stack (env, algos, connectors).
    """
    import argparse
    p = argparse.ArgumentParser(prog="python -m local_rl.record_cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("consent")
    c.add_argument("action", choices=["init"])
    c.add_argument("--grant", nargs="*")
    c.add_argument("--path", default=str(DEFAULT_PATH))
    c.set_defaults(fn=cmd_consent)
    add_parser(sub)
    # add_parser nests everything under "record"; also accept the subcommands at the top level
    # so `python -m local_rl.record_cli start` works in the tarball README.
    add_parser_flat(sub)
    a = p.parse_args(argv)
    return a.fn(a) or 0


def add_parser_flat(sub):
    """Top-level aliases of the record subcommands (start/stop/inspect/...)."""
    st = sub.add_parser("start")
    st.add_argument("--out"); st.add_argument("--i-consent", action="store_true")
    st.add_argument("--no-text", action="store_true")
    st.add_argument("--screenshots-every", type=float)
    st.add_argument("--detach", action="store_true")
    st.set_defaults(fn=cmd_start)
    sub.add_parser("stop").set_defaults(fn=cmd_stop)
    sub.add_parser("pause").set_defaults(fn=cmd_pause)
    sub.add_parser("resume").set_defaults(fn=cmd_resume)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    ins = sub.add_parser("inspect"); ins.add_argument("file", nargs="?"); ins.add_argument("--out")
    ins.set_defaults(fn=cmd_inspect)


if __name__ == "__main__":
    raise SystemExit(main())

