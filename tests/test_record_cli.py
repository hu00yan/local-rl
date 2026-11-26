import json
from pathlib import Path

from local_rl.cli import main
from local_rl.privacy import ConsentManifest


def test_record_status_when_idle():
    assert main(["record", "status"]) == 1


def test_inspect_fixture(tmp_path, capsys):
    src = Path("tests/fixtures/recordings/linux_sample.jsonl")
    assert main(["record", "inspect", str(src)]) == 0
    out = capsys.readouterr().out
    assert "type_text" in out and "pyautogui.write" in out and "mapped to OpenCUA" in out


def test_consent_default_denies_recorders():
    m = ConsentManifest()
    assert not m.allows("linux_recorder") and not m.allows("windows_recorder")
    m.grant("linux_recorder")
    assert m.allows("linux_recorder")
