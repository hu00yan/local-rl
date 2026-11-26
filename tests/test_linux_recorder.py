import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recorder/linux"))

from keys import KeyCoalescer, evdev_lookup, x11_keycode_to_evdev, x11_keysym_to_name  # noqa: E402
from redaction import clean, is_excluded_app, is_secure_role  # noqa: E402


def test_evdev_us_keymap():
    assert evdev_lookup(30, False) == ("a", "a")  # KEY_A
    assert evdev_lookup(30, True) == ("A", "a")
    assert evdev_lookup(28, False) == (None, "return")
    assert evdev_lookup(57, False) == (" ", "space")
    assert evdev_lookup(2, True) == ("!", "!")
    assert x11_keycode_to_evdev(38) == 30  # X11 keycode = evdev + 8


def test_coalescer_and_shortcuts():
    k = KeyCoalescer(pause_seconds=1.0)
    out = []
    for i, c in enumerate("hellp"):
        out += k.key(c, c, [], i * 0.1, False)
    out += k.key(None, "delete", [], 0.6, False)
    out += k.key("o", "o", [], 0.7, False)
    out += k.key("s", "s", ["ctrl"], 0.8, False)
    assert out[0]["kind"] == "type_text" and out[0]["text"] == "hello"
    assert out[1] == {"kind": "shortcut", "text": "ctrl+s", "ts": 0.8}


def test_secure_never_leaks_text():
    k = KeyCoalescer()
    out = []
    for c in "hunter2":
        out += k.key(c, c, [], 1.0, True)
    out += k.flush()
    assert out == [{"kind": "type_text", "text": "[REDACTED:secure]", "ts": 1.0, "end_ts": 1.0, "chars": 7, "secure": True}]
    assert "hunter" not in json.dumps(out)


def test_linux_redaction():
    assert is_excluded_app("KeePassXC", None)
    assert is_excluded_app(None, "org.keepassxc.KeePassXC")
    assert is_secure_role("password text", [])
    assert is_secure_role("entry", ["protected"])
    assert not is_secure_role("text", ["editable", "focused"])
    assert "[REDACTED:github_token]" in (clean("ghp_" + "a" * 36) or "")

def test_x11_keysym_names():
    assert x11_keysym_to_name("Return") == (None, "return")
    assert x11_keysym_to_name(chr(13)) == (None, "return")
    assert x11_keysym_to_name("a") == ("a", "a")
    assert x11_keysym_to_name("space") == (" ", "space")
