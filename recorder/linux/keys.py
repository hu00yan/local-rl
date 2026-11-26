"""Evdev / X11 keycode mapping and a small keystroke coalescer (Linux only).

Special key names are aligned with the shared UI event vocabulary (return, tab,
escape, delete, left, right, ...). Modifier names stay native: ctrl, alt, shift, meta.
"""
from __future__ import annotations

import unicodedata

# evdev KEY_* (linux/input-event-codes.h) -> event key name
EVDEV_SPECIAL = {
    1: "escape", 14: "delete", 15: "tab", 28: "return", 29: "ctrl", 42: "shift",
    54: "shift", 56: "alt", 97: "ctrl", 100: "alt", 125: "meta", 126: "meta",
    57: "space", 103: "up", 105: "left", 106: "right", 108: "down",
    102: "home", 107: "end", 104: "page_up", 109: "page_down",
    111: "forward_delete", 110: "insert", 69: "num_lock", 58: "caps_lock",
    87: "f11", 88: "f12",
    **{i: f"f{i - 58}" for i in range(59, 69)},  # F1-F10
}

# US QWERTY, unshifted / shifted, for evdev codes when no compose info is available.
_US = {
    2: "1!", 3: "2@", 4: "3#", 5: "4$", 6: "5%", 7: "6^", 8: "7&", 9: "8*", 10: "9(",
    11: "0)", 12: "-_", 13: "=+", 16: "qQ", 17: "wW", 18: "eE", 19: "rR", 20: "tT",
    21: "yY", 22: "uU", 23: "iI", 24: "oO", 25: "pP", 26: "[{", 27: "]}", 30: "aA",
    31: "sS", 32: "dD", 33: "fF", 34: "gG", 35: "hH", 36: "jJ", 37: "kK", 38: "lL",
    39: ";:", 40: "'\"", 41: "`~", 43: "\\|", 44: "zZ", 45: "xX", 46: "cC", 47: "vV",
    48: "bB", 49: "nN", 50: "mM", 51: ",<", 52: ".>", 53: "/?",
}


def evdev_lookup(code: int, shift: bool) -> tuple[str | None, str]:
    """Return (chars_or_None, key_name) for an evdev KEY_* code."""
    if code in EVDEV_SPECIAL:
        name = EVDEV_SPECIAL[code]
        return (" " if name == "space" else None), name
    pair = _US.get(code)
    if pair:
        ch = pair[1] if shift and len(pair) > 1 else pair[0]
        return ch, ch.lower() if ch.isalpha() else ch
    return None, f"key{code}"


def x11_keycode_to_evdev(keycode: int) -> int:
    """On Linux, X11 keycodes are typically evdev + 8."""
    return keycode - 8


def is_printable(chars: str | None) -> bool:
    if not chars:
        return False
    return all((c == " " or (not unicodedata.category(c).startswith("C"))) for c in chars)


def is_combo(modifiers: list[str]) -> bool:
    return any(m in ("ctrl", "alt", "meta") for m in modifiers)


class KeyCoalescer:
    """Merge keystrokes into type_text / shortcut / key. Flushes on pause, focus change, or a non-text key."""

    def __init__(self, pause_seconds: float = 1.5):
        self.pause_seconds = pause_seconds
        self.buffer = ""
        self.start_ts: float | None = None
        self.last_ts = 0.0
        self.redacted_count = 0

    def key(self, chars: str | None, key_name: str, modifiers: list[str], ts: float, secure: bool) -> list[dict]:
        out: list[dict] = []
        if self.last_ts and ts - self.last_ts > self.pause_seconds:
            out += self.flush()
        self.last_ts = ts
        if secure:
            if self.buffer:
                out += self.flush()
            if self.start_ts is None:
                self.start_ts = ts
            self.redacted_count += 1
            return out
        if self.redacted_count:
            out += self.flush()
        if is_combo(modifiers):
            out += self.flush()
            out.append({"kind": "shortcut", "text": "+".join(modifiers + [key_name]), "ts": ts})
        elif chars and is_printable(chars):
            if self.start_ts is None:
                self.start_ts = ts
            self.buffer += chars
        elif key_name == "delete" and self.buffer:
            self.buffer = self.buffer[:-1]
        else:
            out += self.flush()
            out.append({"kind": "key", "text": key_name, "ts": ts})
        return out

    def flush_if_idle(self, now: float) -> list[dict]:
        return self.flush() if (self.start_ts is not None and now - self.last_ts > self.pause_seconds) else []

    def flush(self) -> list[dict]:
        start, n, buf, last = self.start_ts, self.redacted_count, self.buffer, self.last_ts
        self.buffer, self.start_ts, self.redacted_count = "", None, 0
        if start is None:
            return []
        if n:
            return [{"kind": "type_text", "text": "[REDACTED:secure]", "ts": start,
                     "end_ts": last, "chars": n, "secure": True}]
        if not buf:
            return []
        return [{"kind": "type_text", "text": buf, "ts": start, "end_ts": last, "chars": len(buf)}]



X11_SPECIAL = {
    "Return": "return", "KP_Enter": "return", "Tab": "tab", "Escape": "escape",
    "BackSpace": "delete", "Delete": "forward_delete", "space": "space",
    "Left": "left", "Right": "right", "Up": "up", "Down": "down",
    "Home": "home", "End": "end", "Page_Up": "page_up", "Page_Down": "page_down",
    chr(13): "return", chr(10): "return", chr(9): "tab", chr(27): "escape",
}


def x11_keysym_to_name(name: str | None) -> tuple[str | None, str] | None:
    """Map an X keysym string to (chars, key_name). None = caller should use evdev fallback."""
    if not name:
        return None
    mapped = X11_SPECIAL.get(name)
    if mapped:
        return (" " if mapped == "space" else None), mapped
    if len(name) == 1 and name.isprintable():
        return name, (name.lower() if name.isalpha() else name)
    return None
