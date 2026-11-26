"""Active window on X11 via python-xlib (EWMH) or xprop/xdotool fallback."""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any


def _atom(d, name):
    return d.intern_atom(name)


def active_window_xlib(display_name: str | None = None) -> dict[str, Any] | None:
    try:
        from Xlib import display, X
        from Xlib.error import XError
    except ImportError:
        return None
    try:
        d = display.Display(display_name)
        root = d.screen().root
        p = root.get_full_property(_atom(d, "_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
        if not p or not p.value:
            d.close()
            return None
        wid = int(p.value[0])
        if wid == 0:
            d.close()
            return None
        w = d.create_resource_object("window", wid)
        info: dict[str, Any] = {"window_id": hex(wid), "backend": "x11"}
        try:
            cls = w.get_wm_class()
            if cls:
                info["wm_class"] = ",".join(cls)
                info["app"] = cls[-1]
        except XError:
            pass
        try:
            name = w.get_wm_name()
            if name:
                info["title"] = name if isinstance(name, str) else str(name)
        except XError:
            pass
        try:
            net = w.get_full_property(_atom(d, "_NET_WM_NAME"), d.intern_atom("UTF8_STRING"))
            if net and net.value:
                info["title"] = net.value.decode("utf-8", "replace") if isinstance(net.value, bytes) else str(net.value)
        except (XError, UnicodeDecodeError):
            pass
        try:
            pid = w.get_full_property(_atom(d, "_NET_WM_PID"), X.AnyPropertyType)
            if pid and pid.value:
                info["pid"] = int(pid.value[0])
        except XError:
            pass
        try:
            geo = w.get_geometry()
            info["frame"] = [int(geo.x), int(geo.y), int(geo.width), int(geo.height)]
        except XError:
            pass
        d.close()
        return info
    except Exception:
        return None


def active_window_xprop() -> dict[str, Any] | None:
    if not shutil.which("xprop"):
        return None
    try:
        out = subprocess.check_output(["xprop", "-root", "_NET_ACTIVE_WINDOW"], text=True, timeout=2)
    except (subprocess.SubprocessError, OSError):
        return None
    # _NET_ACTIVE_WINDOW(WINDOW): window id # 0x1000003
    wid = None
    for part in out.replace(",", " ").split():
        if part.startswith("0x"):
            wid = part
    if not wid or wid in ("0x0", "0x00"):
        return None
    info: dict[str, Any] = {"window_id": wid, "backend": "x11"}
    try:
        props = subprocess.check_output(["xprop", "-id", wid, "WM_CLASS", "WM_NAME", "_NET_WM_NAME", "_NET_WM_PID"],
                                        text=True, timeout=2, stderr=subprocess.DEVNULL)
    except (subprocess.SubprocessError, OSError):
        return info
    for line in props.splitlines():
        if "WM_CLASS" in line and "=" in line:
            vals = [x.strip().strip('"') for x in line.split("=", 1)[1].split(",")]
            info["wm_class"] = ",".join(vals)
            if vals:
                info["app"] = vals[-1]
        elif "_NET_WM_NAME" in line and "=" in line:
            info["title"] = line.split("=", 1)[1].strip().strip('"')
        elif line.startswith("WM_NAME") and "=" in line and "title" not in info:
            info["title"] = line.split("=", 1)[1].strip().strip('"')
        elif "_NET_WM_PID" in line and "=" in line:
            try:
                info["pid"] = int(line.split("=", 1)[1].strip())
            except ValueError:
                pass
    return info


def active_window(display_name: str | None = None) -> dict[str, Any] | None:
    return active_window_xlib(display_name or os.environ.get("DISPLAY")) or active_window_xprop()
