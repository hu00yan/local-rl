"""Events from all three recorders must round-trip through the shared Event schema."""
import json
from pathlib import Path

from local_rl.schema import Event

FIX = Path(__file__).parent / "fixtures/recordings"


def _check(name):
    evs = [Event.from_dict(json.loads(l)) for l in (FIX / name).read_text().splitlines() if l.strip()]
    assert evs
    for e in evs:
        d = e.to_dict()
        e2 = Event.from_dict(d)
        assert e2.source.endswith("_recorder") and e2.kind == "ui"
        assert (e2.extra or {}).get("type")
        assert (e2.extra or {}).get("os") in ("linux", "windows", "macos")
    return evs


def test_linux_fixture():
    evs = _check("linux_sample.jsonl")
    types = {e.extra["type"] for e in evs}
    assert {"session_start", "type_text", "click", "ui_snapshot"} <= types


def test_macos_fixture():
    evs = _check("macos_sample.jsonl")
    assert evs[0].source == "macos_recorder"
    assert any(e.extra["type"] == "ui_snapshot" for e in evs)
    assert not any(e.extra.get("type") == "ax_snapshot" for e in evs)


def test_windows_fixture():
    evs = _check("windows_sample.jsonl")
    assert evs[0].source == "windows_recorder"
    # password event must not contain the typed secret
    blob = json.dumps([e.to_dict() for e in evs])
    assert "hunter2" not in blob and "REDACTED" in blob
