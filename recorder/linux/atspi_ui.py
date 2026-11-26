"""AT-SPI2 focused element + bounded accessibility tree.

Tries system typelibs via gi (often installed as gir1.2-atspi-2.0). If the a11y
bus is down or gi is missing, functions return None and the recorder still logs
X11 window titles. Wayland sessions without evdev typically still have AT-SPI
for GTK/Qt/Firefox/Chromium apps.
"""
from __future__ import annotations

import sys
from typing import Any


def _import_atspi():
    try:
        import gi
    except ImportError:
        sys.path.append("/usr/lib/python3/dist-packages")
        try:
            import gi  # noqa: F401
        except ImportError:
            return None
    try:
        import gi as _gi
        _gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
        return Atspi
    except (ValueError, ImportError):
        return None


def probe() -> str:
    Atspi = _import_atspi()
    if Atspi is None:
        return "AT-SPI typelib/gi not available (apt install gir1.2-atspi-2.0 python3-gi)"
    try:
        # get_desktop(0) talks to the bus
        desk = Atspi.get_desktop(0)
        n = desk.get_child_count() if desk else -1
        return f"AT-SPI ok (desktop children={n})"
    except Exception as e:
        return f"AT-SPI bus not reachable ({e}). Start at-spi-bus-launcher; enable toolkit accessibility."


def _states(Atspi, acc) -> list[str]:
    try:
        st = acc.get_state_set()
        names = []
        for name in ("PROTECTED", "EDITABLE", "FOCUSED", "SELECTED", "VISIBLE", "SHOWING"):
            typ = getattr(Atspi.StateType, name, None)
            if typ is not None and st.contains(typ):
                names.append(name.lower())
        return names
    except Exception:
        return []


def describe(Atspi, acc, policy_clean, excluded: bool) -> dict[str, Any] | None:
    if acc is None:
        return None
    d: dict[str, Any] = {}
    try:
        d["role"] = acc.get_role_name() or ""
    except Exception:
        d["role"] = ""
    try:
        d["app"] = acc.get_application().get_name() if acc.get_application() else None
    except Exception:
        pass
    states = _states(Atspi, acc)
    if states:
        d["states"] = states
    secure = excluded or ("protected" in states) or ("password" in (d.get("role") or "").lower())
    if secure:
        d["secure"] = True
        d["value"] = "[REDACTED:secure]"
    else:
        try:
            name = acc.get_name()
            if name:
                d["title"] = policy_clean(name)
        except Exception:
            pass
        try:
            val = acc.get_text(0, 200) if hasattr(acc, "get_text") else None
        except Exception:
            val = None
        if not val:
            try:
                val = acc.get_text_iface().get_text(0, 200) if hasattr(acc, "get_text_iface") else None
            except Exception:
                val = None
        if val:
            d["value"] = policy_clean(str(val))
    try:
        comp = acc.query_component() if hasattr(acc, "query_component") else None
        if comp:
            ext = comp.get_extents(0)  # screen coords
            d["frame"] = [int(ext.x), int(ext.y), int(ext.width), int(ext.height)]
    except Exception:
        pass
    return d


def focused(policy_clean, excluded: bool = False) -> dict[str, Any] | None:
    Atspi = _import_atspi()
    if Atspi is None:
        return None
    try:
        acc = Atspi.get_desktop(0)
        # walk to focused descendant — Atspi has get_focus / Focused
        foc = None
        try:
            foc = Atspi.get_has_keyboard_focus() if hasattr(Atspi, "get_has_keyboard_focus") else None
        except Exception:
            foc = None
        if foc is None:
            try:
                from gi.repository import Atspi as A
                foc = A.get_focused() if hasattr(A, "get_focused") else None
            except Exception:
                foc = None
        if foc is None:
            foc = _find_focused(Atspi, Atspi.get_desktop(0), depth=8)
        return describe(Atspi, foc, policy_clean, excluded)
    except Exception:
        return None


def _find_focused(Atspi, acc, depth: int):
    if acc is None or depth < 0:
        return None
    try:
        st = acc.get_state_set()
        if st.contains(Atspi.StateType.FOCUSED):
            return acc
    except Exception:
        pass
    try:
        n = min(acc.get_child_count() or 0, 80)
    except Exception:
        return None
    for i in range(n):
        try:
            ch = acc.get_child_at_index(i)
        except Exception:
            continue
        hit = _find_focused(Atspi, ch, depth - 1)
        if hit is not None:
            return hit
    return None


def snapshot_tree(policy_clean, max_depth: int = 6, max_nodes: int = 400, excluded: bool = False) -> tuple[dict | None, int]:
    Atspi = _import_atspi()
    if Atspi is None:
        return None, 0
    try:
        foc = focused(policy_clean, excluded)
        # snapshot the focused application's window if possible
        desk = Atspi.get_desktop(0)
        app = None
        try:
            acc = _find_focused(Atspi, desk, 10)
            app = acc.get_application() if acc else None
        except Exception:
            app = None
        root = app or desk
        budget = [max_nodes]
        tree = _walk(Atspi, root, max_depth, budget, policy_clean, excluded)
        return tree, max_nodes - budget[0]
    except Exception:
        return None, 0


def _walk(Atspi, acc, depth, budget, policy_clean, excluded) -> dict | None:
    if acc is None or budget[0] <= 0:
        return None
    budget[0] -= 1
    node = describe(Atspi, acc, policy_clean, excluded) or {}
    if depth <= 0 or budget[0] <= 0:
        return node
    kids = []
    try:
        n = min(acc.get_child_count() or 0, 80)
    except Exception:
        n = 0
    for i in range(n):
        if budget[0] <= 0:
            node["truncated"] = True
            break
        try:
            ch = acc.get_child_at_index(i)
        except Exception:
            continue
        child = _walk(Atspi, ch, depth - 1, budget, policy_clean, excluded)
        if child:
            kids.append(child)
    if kids:
        node["children"] = kids
    return node
