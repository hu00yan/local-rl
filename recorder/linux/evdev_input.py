"""Listen-only evdev source. Never EVIOCGRAB (never swallows or blocks input).

Requires membership in the `input` group (see README). If /dev/input is missing
or unreadable, the main recorder falls back to X11 RECORD.
"""
from __future__ import annotations

import os
import threading
from typing import Callable

from keys import evdev_lookup


def list_readable_devices() -> list[str]:
    try:
        from evdev import list_devices
    except ImportError:
        return []
    out = []
    for p in list_devices():
        if os.access(p, os.R_OK):
            out.append(p)
    return out


def _caps(dev) -> set[str]:
    try:
        from evdev import ecodes
        caps = dev.capabilities(verbose=False)
        kinds = set()
        if ecodes.EV_KEY in caps:
            keys = set(caps[ecodes.EV_KEY])
            if keys & {ecodes.BTN_LEFT, ecodes.BTN_RIGHT, ecodes.BTN_MIDDLE}:
                kinds.add("mouse")
            if any(1 <= k <= 83 for k in keys):  # KEY_ESC .. typical keyboard
                kinds.add("keyboard")
        if ecodes.EV_REL in caps:
            kinds.add("pointer")
        return kinds
    except Exception:
        return set()


class EvdevSource:
    def __init__(self, on_event: Callable[[dict], None], devices: list[str] | None = None):
        self.on_event = on_event
        self.paths = devices or list_readable_devices()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.mods = {"shift": False, "ctrl": False, "alt": False, "meta": False}

    def start(self) -> list[str]:
        started = []
        for p in self.paths:
            try:
                from evdev import InputDevice
                dev = InputDevice(p)
            except (OSError, ImportError):
                continue
            kinds = _caps(dev)
            t = threading.Thread(target=self._loop, args=(dev, kinds), name=f"evdev:{os.path.basename(p)}", daemon=True)
            t.start()
            self._threads.append(t)
            started.append(f"{p}({','.join(sorted(kinds)) or '?'})")
        return started

    def stop(self) -> None:
        self._stop.set()

    def _loop(self, dev, kinds) -> None:
        from evdev import categorize, ecodes
        try:
            for ev in dev.read_loop():
                if self._stop.is_set():
                    break
                self._handle(ev, ecodes, categorize)
        except OSError:
            return

    def _handle(self, ev, ecodes, categorize) -> None:
        import time
        ts = ev.timestamp() if ev.timestamp() else time.time()
        if ev.type == ecodes.EV_KEY:
            code, val = ev.code, ev.value  # 0 release, 1 press, 2 repeat
            # modifiers
            name = None
            for mod, codes in (("shift", (42, 54)), ("ctrl", (29, 97)), ("alt", (56, 100)), ("meta", (125, 126))):
                if code in codes:
                    self.mods[mod] = val != 0
                    name = mod
                    break
            if val == 0 or val == 2:
                if name:
                    return
                if val == 0:
                    return  # we record on press, like the macOS tap (keyDown only)
            if ev.code in (ecodes.BTN_LEFT, ecodes.BTN_RIGHT, ecodes.BTN_MIDDLE, getattr(ecodes, "BTN_SIDE", -1),
                           getattr(ecodes, "BTN_EXTRA", -1)):
                if val != 1:
                    return
                button = {ecodes.BTN_LEFT: "left", ecodes.BTN_RIGHT: "right", ecodes.BTN_MIDDLE: "middle"}.get(ev.code, "other")
                self.on_event({"kind": "raw_click", "button": button, "clicks": 1, "ts": ts, "source": "evdev"})
                return
            chars, key_name = evdev_lookup(code, self.mods["shift"])
            mods = [m for m, on in self.mods.items() if on and key_name != m]
            self.on_event({"kind": "raw_key", "chars": chars, "key_name": key_name, "modifiers": mods, "ts": ts, "source": "evdev"})
        elif ev.type == ecodes.EV_REL:
            if ev.code in (ecodes.REL_WHEEL, ecodes.REL_HWHEEL, getattr(ecodes, "REL_WHEEL_HI_RES", -2)):
                dx = ev.value if ev.code == ecodes.REL_HWHEEL else 0
                dy = ev.value if ev.code in (ecodes.REL_WHEEL, getattr(ecodes, "REL_WHEEL_HI_RES", -2)) else 0
                if ev.code == getattr(ecodes, "REL_WHEEL_HI_RES", -2):
                    return  # prefer discrete REL_WHEEL
                self.on_event({"kind": "raw_scroll", "dx": int(dx), "dy": int(dy), "ts": ts, "source": "evdev"})
