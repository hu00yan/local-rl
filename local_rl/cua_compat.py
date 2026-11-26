"""Project recorder UI events onto existing computer-use action formats.

We do not invent a new action dialect. This module is a pure mapping from our
JSONL Event (source=*_recorder, kind=ui) onto:

- OpenCUA / AgentNet / PyAutoGUI function calls
  (https://arxiv.org/html/2508.09123 , Table 1): click, doubleClick, write, press,
  hotkey, scroll, ...
- OSWorld computer_13 JSON
  (https://github.com/xlang-ai/OSWorld/blob/main/desktop_env/actions.py):
  CLICK, DOUBLE_CLICK, TYPING, PRESS, HOTKEY, SCROLL, ...

Observations: ui_snapshot trees use role/title/value/frame/children, which is
the same information OSWorld's a11y_tree carries (tag, name, text, position, size).
Screenshots stay opt-in; OpenCUA's default observation is a screenshot, which we
deliberately do not require.

Code mode (agent writes and runs code / bash) is already the CodingEnv action
space (bash, write_file, read_file, submit) and is how OSWorld's `pyautogui`
space and HybridCUA work. This file only covers GUI events coming out of the
recorders.
"""
from __future__ import annotations

from typing import Any

from .schema import Event

# OpenCUA Table 1 names
_CLICK_FN = {1: "click", 2: "doubleClick", 3: "tripleClick"}


def event_to_cua(ev: Event | dict) -> dict[str, Any] | None:
    """Return an OpenCUA-style action dict, or None if this event is not an action
    (focus / ui_snapshot / session_* / app_activated are observations)."""
    d = ev.to_dict() if isinstance(ev, Event) else ev
    extra = d.get("extra") or {}
    typ = extra.get("type")
    if typ == "type_text":
        if extra.get("secure"):
            return None  # never replay redacted keystrokes
        return {"fn": "write", "text": d.get("text") or ""}
    if typ == "key":
        return {"fn": "press", "key": d.get("text")}
    if typ == "shortcut":
        keys = [k for k in (d.get("text") or "").split("+") if k]
        return {"fn": "hotkey", "keys": keys}
    if typ == "click":
        clicks = int(extra.get("clicks") or 1)
        fn = _CLICK_FN.get(clicks, "click")
        if extra.get("button") == "middle" and clicks == 1:
            fn = "middleClick"
        return {"fn": fn, "x": extra.get("x"), "y": extra.get("y"),
                "button": extra.get("button") or "left"}
    if typ == "scroll":
        out: dict[str, Any] = {"fn": "scroll", "dx": extra.get("dx") or 0, "dy": extra.get("dy") or 0}
        if extra.get("x") is not None:
            out["x"], out["y"] = extra.get("x"), extra.get("y")
        return out
    return None


def event_to_osworld(ev: Event | dict) -> dict[str, Any] | None:
    """Return an OSWorld computer_13 action dict, or None."""
    cua = event_to_cua(ev)
    if not cua:
        return None
    fn = cua["fn"]
    if fn == "write":
        return {"action_type": "TYPING", "text": cua.get("text")}
    if fn == "press":
        return {"action_type": "PRESS", "key": cua.get("key")}
    if fn == "hotkey":
        return {"action_type": "HOTKEY", "keys": cua.get("keys")}
    if fn == "scroll":
        return {"action_type": "SCROLL", "dx": cua.get("dx"), "dy": cua.get("dy")}
    if fn == "doubleClick":
        return {"action_type": "DOUBLE_CLICK", "x": cua.get("x"), "y": cua.get("y")}
    if fn == "middleClick":
        return {"action_type": "CLICK", "x": cua.get("x"), "y": cua.get("y"), "button": "middle"}
    if fn in ("click", "tripleClick"):
        a: dict[str, Any] = {"action_type": "CLICK", "x": cua.get("x"), "y": cua.get("y"),
                             "button": cua.get("button") or "left"}
        if fn == "tripleClick":
            a["num_clicks"] = 3
        return a
    return None


def event_to_pyautogui(ev: Event | dict) -> str | None:
    """One-line pyautogui call, executable in OSWorld's pyautogui / code-mode action space."""
    cua = event_to_cua(ev)
    if not cua:
        return None
    fn = cua["fn"]
    if fn == "write":
        return "pyautogui.write(" + repr(cua.get("text") or "") + ")"
    if fn == "press":
        key = cua.get("key") or ""
        key = {"return": "enter", "delete": "backspace", "forward_delete": "delete"}.get(key, key)
        return f"pyautogui.press({key!r})"
    if fn == "hotkey":
        keys = ", ".join(repr(_hotkey_key(k)) for k in (cua.get("keys") or []))
        return f"pyautogui.hotkey({keys})"
    if fn == "scroll":
        dy, dx = int(cua.get("dy") or 0), int(cua.get("dx") or 0)
        parts = []
        if dy:
            parts.append(f"pyautogui.scroll({dy})")
        if dx:
            parts.append(f"pyautogui.hscroll({dx})")
        return "; ".join(parts) or "pyautogui.scroll(0)"
    if fn in ("click", "doubleClick", "tripleClick", "middleClick"):
        x, y = cua.get("x"), cua.get("y")
        button = cua.get("button") or "left"
        clicks = {"click": 1, "doubleClick": 2, "tripleClick": 3, "middleClick": 1}[fn]
        if fn == "middleClick":
            button = "middle"
        if x is None:
            return f"pyautogui.click(button={button!r}, clicks={clicks})"
        return f"pyautogui.click({x}, {y}, button={button!r}, clicks={clicks})"
    return None


def _hotkey_key(k: str) -> str:
    return {"cmd": "command", "opt": "alt", "meta": "win", "win": "win", "return": "enter"}.get(k, k)


def tree_to_osworld_rows(node: dict | None, rows: list | None = None) -> list[list]:
    """Flatten a ui_snapshot tree into OSWorld-style [tag, name, text, class, description, position, size] rows."""
    rows = rows if rows is not None else []
    if not node:
        return rows
    frame = node.get("frame") or [None, None, None, None]
    pos = (frame[0], frame[1]) if len(frame) >= 2 else (None, None)
    size = (frame[2], frame[3]) if len(frame) >= 4 else (None, None)
    rows.append([node.get("role"), node.get("title") or node.get("name"), node.get("value") or node.get("text"),
                 node.get("identifier") or node.get("class"), node.get("desc") or node.get("description"),
                 pos, size])
    for ch in node.get("children") or []:
        tree_to_osworld_rows(ch, rows)
    return rows
