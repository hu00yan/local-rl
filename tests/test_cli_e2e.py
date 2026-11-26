import json

from local_rl.cli import main
from local_rl.privacy import ConsentManifest
from local_rl.storage import LocalStore


def test_ingest_end_to_end(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    proj = home / ".claude/projects/-x"
    proj.mkdir(parents=True)
    (proj / "s.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"type": "user", "sessionId": "S", "cwd": f"{home}/code", "timestamp": "2026-11-01T10:00:00Z",
         "message": {"role": "user", "content": "deploy with key ghp_" + "Ab3dE6gH9jK2mN5pQ8sT1vW4yZ7bC0eF3hJ6"}},
        {"type": "assistant", "sessionId": "S", "timestamp": "2026-11-01T10:00:02Z",
         "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": "ls"}}]}},
    ]) + "\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    consent = tmp_path / "consent.json"
    store = tmp_path / "store"
    # no consent -> nothing stored
    main(["ingest", "--sources", "claude_code", "--consent", str(consent), "--store", str(store), "--no-gitleaks"])
    assert "no consent" in capsys.readouterr().out
    ConsentManifest().grant("claude_code").save(str(consent))
    main(["ingest", "--sources", "claude_code", "--consent", str(consent), "--store", str(store), "--no-gitleaks"])
    eps = list(LocalStore(str(store)).iter("claude_code"))
    assert len(eps) == 1
    blob = json.dumps(eps[0].to_dict())
    assert "ghp_" not in blob and str(home) not in blob and "REDACTED:github_token" in blob


def test_demo_cli(capsys):
    assert main(["demo", "--task", "count_lines"]) == 0
    assert "success=True" in capsys.readouterr().out
