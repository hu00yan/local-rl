#!/usr/bin/env python3
"""localrl Linux operation recorder (visible CLI, listen-only, no screen recording).

Input: evdev if /dev/input is readable, otherwise X11 RECORD on $DISPLAY.
UI: AT-SPI2 tree when the a11y bus is up, plus EWMH/xprop active window on X11.
Wayland without evdev: window/app via AT-SPI only; global key/mouse is not available
from the compositor. See README.

Signals: SIGINT/SIGTERM stop, SIGUSR1 pause/resume toggle, SIGUSR2 resume.
This process never hides: a status line is printed, a pid/status file is written
under ~/.local-rl, and it refuses to run as root unless --allow-root.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

from keys import KeyCoalescer  # noqa: E402
from redaction import clean, is_excluded_app, is_secure_role  # noqa: E402

DEFAULT_OUT = os.path.expanduser("~/.local-rl/recordings")
DEFAULT_CTRL = os.path.expanduser("~/.local-rl")
CONSENT = os.path.expanduser("~/.local-rl/consent.json")


def consent_ok(path=CONSENT, i_consent=False) -> bool:
    if i_consent:
        return True
    try:
        d = json.load(open(path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(d.get("granted_at")) and bool((d.get("sources") or {}).get("linux_recorder"))


def session_id() -> str:
    return "rec-" + datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


class Writer:
    def __init__(self, path: str, session: str, record_text: bool = True):
        self.path, self.session, self.record_text = path, session, record_text
        os.makedirs(os.path.dirname(path) or ".", mode=0o700, exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")
        os.chmod(path, 0o600)
        self.n = 0
        self.lock = threading.Lock()

    def write(self, typ: str, text=None, ts=None, **extra):
        ev = {
            "source": "linux_recorder", "actor": "user", "kind": "ui",
            "ts": ts if ts is not None else time.time(),
            "session_id": self.session, "id": uuid.uuid4().hex,
            "schema_version": "0.1.0",
            "extra": {"type": typ, "os": "linux", **{k: v for k, v in extra.items() if v is not None}},
        }
        if text is not None:
            ev["text"] = text
        line = json.dumps(ev, ensure_ascii=False)
        with self.lock:
            self._f.write(line + "\n")
            self._f.flush()
            self.n += 1

    def close(self):
        with self.lock:
            self._f.flush()
            self._f.close()


class Recorder:
    def __init__(self, args):
        self.args = args
        self.session = session_id()
        self.out = os.path.join(args.out, self.session + ".jsonl")
        self.w = Writer(self.out, self.session, record_text=not args.no_text)
        self.keys = KeyCoalescer()
        self.paused = False
        self.stop_evt = threading.Event()
        self.app = None
        self.wm_class = None
        self.title = None
        self.window_id = None
        self.focused_secure = False
        self.excluded = False
        self.input_backend = "none"
        self.ui_backend = "none"
        self._last_status = 0
        self._ctx = {"pointer": (None, None)}

    def excluded_now(self) -> bool:
        return is_excluded_app(self.app, self.wm_class)

    def emit_key_item(self, item: dict):
        typ = item["kind"]
        if typ == "type_text":
            text = item["text"]
            if not self.w.record_text and not item.get("secure"):
                text = None
            else:
                text = clean(text) if not item.get("secure") else text
            extra = {"end_ts": item["end_ts"], "chars": item["chars"], "app": self.app, "wm_class": self.wm_class}
            if item.get("secure"):
                extra["secure"] = True
            self.w.write("type_text", text=text, ts=item["ts"], **extra)
        elif typ == "shortcut":
            self.w.write("shortcut", text=None if self.excluded else item["text"], ts=item["ts"],
                         app=self.app, wm_class=self.wm_class)
        else:
            self.w.write("key", text=item["text"], ts=item["ts"], app=self.app, wm_class=self.wm_class)

    def on_raw(self, ev: dict):
        if self.paused or self.stop_evt.is_set():
            return
        kind = ev["kind"]
        if ev.get("x") is not None:
            self._ctx["pointer"] = (ev.get("x"), ev.get("y"))
        if kind == "raw_key":
            secure = self.focused_secure or self.excluded
            for item in self.keys.key(ev.get("chars"), ev["key_name"], ev.get("modifiers") or [], ev["ts"], secure):
                self.emit_key_item(item)
        elif kind == "raw_click":
            for item in self.keys.flush():
                self.emit_key_item(item)
            x, y = ev.get("x"), ev.get("y")
            if x is None:
                x, y = self._ctx["pointer"]
            extra = {"x": x, "y": y, "button": ev.get("button", "left"), "clicks": ev.get("clicks", 1),
                     "app": self.app, "wm_class": self.wm_class, "window_id": self.window_id}
            # click target from AT-SPI if we have a focused element description cached
            if self.focused_secure or self.excluded:
                extra["target"] = {"secure": True, "value": "[REDACTED:secure]"}
            elif getattr(self, "_focus_desc", None):
                extra["target"] = self._focus_desc
            self.w.write("click", ts=ev["ts"], **extra)
        elif kind == "raw_scroll":
            x, y = ev.get("x"), ev.get("y")
            if x is None:
                x, y = self._ctx["pointer"]
            self.w.write("scroll", ts=ev["ts"], dx=int(ev.get("dx") or 0), dy=int(ev.get("dy") or 0),
                         x=x, y=y, app=self.app, wm_class=self.wm_class)

    def refresh_window(self):
        from x11_window import active_window
        from atspi_ui import focused, snapshot_tree
        info = active_window(os.environ.get("DISPLAY"))
        app = (info or {}).get("app")
        title = (info or {}).get("title")
        wid = (info or {}).get("window_id")
        wm = (info or {}).get("wm_class")
        changed = (wid and wid != self.window_id) or (app and app != self.app)
        if info:
            self.app, self.title, self.window_id, self.wm_class = app or self.app, title, wid, wm
        self.excluded = self.excluded_now()
        desc = focused(clean, self.excluded)
        self._focus_desc = desc
        if desc:
            self.focused_secure = bool(desc.get("secure") or is_secure_role(desc.get("role"), desc.get("states")))
            if not self.app and desc.get("app"):
                self.app = desc["app"]
        if changed:
            for item in self.keys.flush():
                self.emit_key_item(item)
            self.w.write("app_activated", text=None if self.excluded else (self.app or self.title),
                         excluded=self.excluded, app=self.app, wm_class=self.wm_class,
                         window_id=self.window_id, title=None if self.excluded else clean(self.title))
            if self.excluded:
                self.w.write("ui_snapshot", redacted=True, app=self.app, wm_class=self.wm_class)
            else:
                tree, n = snapshot_tree(clean, self.args.ax_depth, self.args.ax_max_nodes, self.excluded)
                extra = {"nodes": n, "app": self.app, "wm_class": self.wm_class, "window_id": self.window_id}
                if tree:
                    extra["tree"] = tree
                    self.ui_backend = "atspi"
                elif info:
                    extra["tree"] = {"role": "window", "title": clean(self.title), "frame": info.get("frame"),
                                     "note": "AT-SPI unavailable; X11 window only"}
                    self.ui_backend = "x11-window"
                self.w.write("ui_snapshot", text=clean(self.title), **extra)
            if desc:
                self.w.write("focus", **{k: desc[k] for k in desc})

    def write_status(self, state: str):
        st = {"state": state, "pid": os.getpid(), "session_id": self.session, "path": self.out,
              "events": self.w.n, "os": "linux", "input": self.input_backend, "ui": self.ui_backend,
              "started_at": getattr(self, "started_at", None), "app": self.app}
        path = os.path.join(self.args.control_dir, "recorder.status.json")
        os.makedirs(self.args.control_dir, mode=0o700, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, path)
        with open(os.path.join(self.args.control_dir, "recorder.pid"), "w") as f:
            f.write(str(os.getpid()))

    def status_line(self, state="RECORDING"):
        print(f"[local-rl recorder] {state}  session={self.session}  events={self.w.n}  "
              f"input={self.input_backend}  ui={self.ui_backend}  file={self.out}", flush=True)

    def set_paused(self, p: bool):
        if p == self.paused:
            return
        if p:
            for item in self.keys.flush():
                self.emit_key_item(item)
            self.w.write("session_pause")
            self.paused = True
            self.status_line("PAUSED")
        else:
            self.paused = False
            self.w.write("session_resume")
            self.status_line("RECORDING")
        self.write_status("paused" if p else "recording")

    def run(self):
        if not self.args.allow_root and os.geteuid() == 0:
            print("Refusing to run as root (would see every seat's devices). Use --allow-root if you mean it.", file=sys.stderr)
            return 7
        self.started_at = time.time()
        # input
        started = []
        evdev_devs = []
        try:
            from evdev_input import EvdevSource, list_readable_devices
            evdev_devs = list_readable_devices()
        except ImportError:
            evdev_devs = []
        self._sources = []
        if evdev_devs:
            src = EvdevSource(self.on_raw, evdev_devs)
            started = src.start()
            if started:
                self._sources.append(src)
                self.input_backend = "evdev"
        if self.input_backend == "none" and os.environ.get("DISPLAY"):
            from x11_input import X11RecordSource
            src = X11RecordSource(self.on_raw, os.environ.get("DISPLAY"))
            src.start()
            self._sources.append(src)
            self.input_backend = "x11-record"
        if self.input_backend == "none":
            wayland = os.environ.get("WAYLAND_DISPLAY")
            print("No input source. " + (
                "On Wayland, evdev is required (sudo usermod -aG input $USER, then log out). "
                "Compositors do not expose a portable global keystream; AT-SPI still records focus/tree."
                if wayland else
                "No readable /dev/input and no $DISPLAY. See recorder/linux/README.md (udev/input group)."
            ), file=sys.stderr)
            if not wayland:
                return 8
            self.input_backend = "none (wayland: evdev missing)"

        self.refresh_window()
        self.w.write("session_start", input=self.input_backend, ui=self.ui_backend,
                     display=os.environ.get("DISPLAY"), wayland=os.environ.get("WAYLAND_DISPLAY"),
                     screenshots=False, user=os.environ.get("USER"))
        self.write_status("recording")
        print(f"Recording this user's session only. Output: {self.out}", flush=True)
        print("Ctrl-C to stop. In another terminal: python -m local_rl record pause|resume|stop", flush=True)
        self.status_line()

        def handle(sig, _frame):
            if sig in (signal.SIGINT, signal.SIGTERM):
                self.stop_evt.set()
            elif sig == signal.SIGUSR1:
                self.set_paused(not self.paused)
            elif sig == signal.SIGUSR2:
                self.set_paused(False)
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):
            signal.signal(s, handle)

        try:
            while not self.stop_evt.is_set():
                now = time.time()
                if not self.paused:
                    try:
                        self.refresh_window()
                    except Exception:
                        pass
                    for item in self.keys.flush_if_idle(now):
                        self.emit_key_item(item)
                if now - self._last_status > 2:
                    self.status_line("PAUSED" if self.paused else "RECORDING")
                    self.write_status("paused" if self.paused else "recording")
                    self._last_status = now
                self.stop_evt.wait(0.4)
        finally:
            for item in self.keys.flush():
                self.emit_key_item(item)
            for s in self._sources:
                try:
                    s.stop()
                except Exception:
                    pass
            self.w.write("session_end", events=self.w.n)
            self.w.close()
            self.write_status("stopped")
            print(f"\nsaved {self.out}  events={self.w.n}", flush=True)
        return 0


def cmd_check() -> int:
    print("DISPLAY=", os.environ.get("DISPLAY"), " WAYLAND_DISPLAY=", os.environ.get("WAYLAND_DISPLAY"))
    try:
        from evdev_input import list_readable_devices
        devs = list_readable_devices()
        print("evdev readable:", devs or "(none — add user to group 'input' or use X11 RECORD)")
    except ImportError:
        print("evdev module not installed (pip install evdev); X11 RECORD can still work")
        devs = []
    if os.environ.get("DISPLAY"):
        try:
            from x11_input import X11RecordSource
            err = X11RecordSource(lambda e: None, os.environ.get("DISPLAY")).available()
            print("X11 RECORD:", "ok" if not err else err)
        except Exception as e:
            print("X11 RECORD:", e)
        from x11_window import active_window
        print("active window:", active_window())
    else:
        print("X11: no $DISPLAY")
    from atspi_ui import probe
    print("AT-SPI:", probe())
    print("consent linux_recorder:", consent_ok())
    print("euid:", os.geteuid())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="local-rl Linux recorder (visible, listen-only, no screen recording)")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--control-dir", default=DEFAULT_CTRL)
    p.add_argument("--i-consent", action="store_true")
    p.add_argument("--no-text", action="store_true", help="do not store typed characters, only counts/shortcuts")
    p.add_argument("--ax-depth", type=int, default=6)
    p.add_argument("--ax-max-nodes", type=int, default=400)
    p.add_argument("--check-permissions", action="store_true")
    p.add_argument("--allow-root", action="store_true")
    p.add_argument("--screenshots-every", type=float, help="not implemented on Linux (opt-in screenshots: use grim/ImageMagick yourself later)")
    a = p.parse_args(argv)
    if a.check_permissions:
        return cmd_check()
    if a.screenshots_every:
        print("note: Linux recorder does not capture screenshots in this version; flag ignored.", file=sys.stderr)
    if not consent_ok(i_consent=a.i_consent):
        print("No consent. Run `python -m local_rl consent init --grant linux_recorder` or pass --i-consent.", file=sys.stderr)
        return 3
    pidf = os.path.join(a.control_dir, "recorder.pid")
    if os.path.exists(pidf):
        try:
            old = int(open(pidf).read().strip())
            os.kill(old, 0)
            print(f"Already running as pid {old}. `python -m local_rl record status` or `record stop`.", file=sys.stderr)
            return 9
        except (ValueError, OSError, ProcessLookupError):
            pass
    return Recorder(a).run()


if __name__ == "__main__":
    sys.exit(main())
