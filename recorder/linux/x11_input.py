"""X11 RECORD extension: listen-only keyboard/mouse on $DISPLAY (no evdev needed).

Works on this box's Xvfb. Never grabs the pointer or keyboard.
"""
from __future__ import annotations

import threading
from typing import Callable


class X11RecordSource:
    def __init__(self, on_event: Callable[[dict], None], display_name: str | None = None):
        self.on_event = on_event
        self.display_name = display_name
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ctx = None
        self._ctrl = None
        self.mods = {"shift": False, "ctrl": False, "alt": False, "meta": False}

    def available(self) -> str | None:
        try:
            from Xlib import display
            d = display.Display(self.display_name)
            if not d.has_extension("RECORD"):
                d.close()
                return "X11 RECORD extension not present"
            d.close()
            return None
        except Exception as e:
            return f"X11 unavailable: {e}"

    def start(self) -> str:
        err = self.available()
        if err:
            raise RuntimeError(err)
        self._thread = threading.Thread(target=self._loop, name="x11-record", daemon=True)
        self._thread.start()
        return f"x11-record({self.display_name or ''})"

    def stop(self) -> None:
        self._stop.set()
        try:
            if self._ctrl is not None and self._ctx is not None:
                self._ctrl.record_disable_context(self._ctx)
                self._ctrl.flush()
        except Exception:
            pass

    def _loop(self) -> None:
        from Xlib import X, display
        from Xlib.ext import record
        from Xlib.protocol import rq
        # record_dpy creates+enables the context (blocks). local_dpy looks up
        # keysyms and is used to disable the context from the other thread.
        record_dpy = display.Display(self.display_name)
        local_dpy = display.Display(self.display_name)
        self._ctrl = local_dpy
        ctx = record_dpy.record_create_context(
            0,
            [record.AllClients],
            [{
                "core_requests": (0, 0), "core_replies": (0, 0),
                "ext_requests": (0, 0, 0, 0), "ext_replies": (0, 0, 0, 0),
                "delivered_events": (0, 0), "device_events": (X.KeyPress, X.ButtonRelease),
                "errors": (0, 0), "client_started": False, "client_died": False,
            }],
        )
        self._ctx = ctx
        record_dpy.sync()

        def callback(reply):
            if self._stop.is_set() or reply.category != record.FromServer or not reply.data:
                return
            data_str = reply.data
            while data_str:
                event, data_str = rq.EventField(None).parse_binary_value(data_str, record_dpy.display, None, None)
                self._handle(event, local_dpy)

        try:
            record_dpy.record_enable_context(ctx, callback)
        finally:
            try:
                record_dpy.record_free_context(ctx)
                record_dpy.close()
                local_dpy.close()
            except Exception:
                pass

    def _handle(self, event, data_dpy) -> None:
        import time
        from Xlib import X
        ts = time.time()
        typ = event.type
        if typ == X.KeyPress:
            keycode = int(event.detail)
            evdev_code = keycode - 8
            # modifier state from the event
            state = int(event.state)
            self.mods["shift"] = bool(state & X.ShiftMask)
            self.mods["ctrl"] = bool(state & X.ControlMask)
            self.mods["alt"] = bool(state & X.Mod1Mask)
            self.mods["meta"] = bool(state & (X.Mod4Mask | getattr(X, "Mod5Mask", 0)))
            chars, key_name = None, f"key{evdev_code}"
            try:
                from Xlib import XK
                from keys import evdev_lookup, x11_keysym_to_name
                shift = self.mods["shift"]
                ks = data_dpy.keycode_to_keysym(keycode, 1 if shift else 0)
                if ks == 0:
                    ks = data_dpy.keycode_to_keysym(keycode, 0)
                name = XK.keysym_to_string(ks) if ks else None
                chars, key_name = evdev_lookup(evdev_code, shift)
                mapped = x11_keysym_to_name(name)
                if mapped:
                    chars, key_name = mapped
            except Exception:
                from keys import evdev_lookup, x11_keysym_to_name
                chars, key_name = evdev_lookup(evdev_code, self.mods["shift"])
            if key_name in self.mods:
                return
            mods = [m for m, on in self.mods.items() if on]
            self.on_event({"kind": "raw_key", "chars": chars, "key_name": key_name, "modifiers": mods,
                           "ts": ts, "x": int(event.root_x), "y": int(event.root_y), "source": "x11"})
        elif typ == X.ButtonPress:
            button = {1: "left", 2: "middle", 3: "right"}.get(int(event.detail))
            if button:
                self.on_event({"kind": "raw_click", "button": button, "clicks": 1 if event.detail else 1,
                               "x": int(event.root_x), "y": int(event.root_y), "ts": ts, "source": "x11"})
            elif int(event.detail) in (4, 5, 6, 7):  # wheel
                dy = 1 if event.detail == 4 else (-1 if event.detail == 5 else 0)
                dx = 1 if event.detail == 7 else (-1 if event.detail == 6 else 0)
                self.on_event({"kind": "raw_scroll", "dx": dx, "dy": dy, "x": int(event.root_x),
                               "y": int(event.root_y), "ts": ts, "source": "x11"})
