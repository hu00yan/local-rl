from local_rl.cua_compat import event_to_cua, event_to_osworld, event_to_pyautogui, tree_to_osworld_rows
from local_rl.schema import Event


def ev(typ, text=None, **extra):
    extra.setdefault("os", "linux")
    extra["type"] = typ
    return Event(source="linux_recorder", actor="user", kind="ui", ts=1.0, session_id="s", text=text, extra=extra)


def test_open_cua_and_osworld_and_pyautogui():
    cases = [
        ev("type_text", "hello", end_ts=2, chars=5),
        ev("key", "return"),
        ev("shortcut", "ctrl+s"),
        ev("click", x=10, y=20, button="left", clicks=1),
        ev("click", x=1, y=2, button="left", clicks=2),
        ev("scroll", dx=0, dy=-3, x=5, y=5),
    ]
    cua = list(map(event_to_cua, cases))
    assert cua[0] == {"fn": "write", "text": "hello"}
    assert cua[1] == {"fn": "press", "key": "return"}
    assert cua[2] == {"fn": "hotkey", "keys": ["ctrl", "s"]}
    assert cua[3]["fn"] == "click" and cua[4]["fn"] == "doubleClick"
    assert cua[5] == {"fn": "scroll", "dx": 0, "dy": -3, "x": 5, "y": 5}
    assert event_to_osworld(cases[0]) == {"action_type": "TYPING", "text": "hello"}
    assert event_to_osworld(cases[2])["action_type"] == "HOTKEY"
    assert event_to_pyautogui(cases[0]) == "pyautogui.write('hello')"
    assert "press('enter')" in (event_to_pyautogui(cases[1]) or "")
    assert event_to_pyautogui(cases[2]) == "pyautogui.hotkey('ctrl', 's')"
    assert "click(10, 20" in (event_to_pyautogui(cases[3]) or "")


def test_secure_and_observations_are_not_actions():
    assert event_to_cua(ev("type_text", "[REDACTED:secure]", secure=True)) is None
    assert event_to_cua(ev("focus", role="entry")) is None
    assert event_to_cua(ev("ui_snapshot", tree={"role": "window"})) is None
    assert event_to_cua(ev("app_activated", "Terminal")) is None


def test_tree_flatten():
    tree = {"role": "window", "title": "x", "frame": [0, 0, 100, 80],
            "children": [{"role": "button", "title": "OK", "frame": [10, 10, 40, 20]}]}
    rows = tree_to_osworld_rows(tree)
    assert rows[0][0] == "window" and rows[1][0] == "button" and rows[1][5] == (10, 10)
