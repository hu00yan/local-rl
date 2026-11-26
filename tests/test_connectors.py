import json
import sqlite3

from local_rl.connectors import (AiderConnector, ClaudeCodeConnector, CodexConnector, CursorConnector,
                                 GeminiConnector, ShellHistoryConnector)
from local_rl.episodes import build_episodes


def kinds(evs):
    return [(e.actor, e.kind) for e in evs]


def test_claude_code(write, tmp_path):
    p = write("claude/projects/-Users-me-proj/abc.jsonl", [
        {"type": "user", "uuid": "1", "sessionId": "S", "cwd": "/Users/me/proj", "timestamp": "2026-11-01T10:00:00Z",
         "message": {"role": "user", "content": "fix the test"}},
        {"type": "assistant", "uuid": "2", "sessionId": "S", "timestamp": "2026-11-01T10:00:05Z",
         "message": {"role": "assistant", "model": "m", "content": [
             {"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "running"},
             {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest"}}]}},
        {"type": "user", "uuid": "3", "sessionId": "S", "timestamp": "2026-11-01T10:00:09Z",
         "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "1 failed", "is_error": True}]}},
        {"type": "some_new_type", "sessionId": "S"},
        "garbage line",
    ])
    c = ClaudeCodeConnector(roots=[str(tmp_path / "claude/projects")])
    assert c.discover() == [p]
    evs = list(c.events())
    assert kinds(evs)[:5] == [("user", "message"), ("agent", "reasoning"), ("agent", "message"),
                              ("agent", "tool_call"), ("tool", "tool_result")]
    assert evs[3].text == "pytest" and evs[4].call_id == "t1" and evs[4].exit_code == 1
    eps = build_episodes(evs)
    assert len(eps) == 1 and eps[0].task == "fix the test" and eps[0].outcome["tool_errors"] == 1


def test_codex_envelope_and_legacy(write, tmp_path):
    write("codex/sessions/2026/11/01/rollout-2026-11-01T10-00-00-X.jsonl", [
        {"timestamp": "2026-11-01T10:00:00Z", "type": "session_meta", "payload": {"id": "X", "cwd": "/home/me/r", "cli_version": "0.50"}},
        {"timestamp": "2026-11-01T10:00:01Z", "type": "response_item", "payload": {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "<environment_context>cwd</environment_context>"}]}},
        {"timestamp": "2026-11-01T10:00:02Z", "type": "response_item", "payload": {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "list files"}]}},
        {"timestamp": "2026-11-01T10:00:03Z", "type": "response_item", "payload": {"type": "function_call", "name": "shell",
         "arguments": json.dumps({"command": ["bash", "-lc", "ls"]}), "call_id": "c1"}},
        {"timestamp": "2026-11-01T10:00:04Z", "type": "response_item", "payload": {"type": "function_call_output", "call_id": "c1",
         "output": json.dumps({"output": "a.py\n", "metadata": {"exit_code": 0}})}},
        {"timestamp": "2026-11-01T10:00:05Z", "type": "event_msg", "payload": {"type": "token_count"}},
    ])
    write("codex/sessions/old.jsonl", [
        {"id": "L", "timestamp": "2025-05-01T00:00:00Z", "instructions": ""},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
    ])
    evs = list(CodexConnector(roots=[str(tmp_path / "codex/sessions")]).events())
    call = next(e for e in evs if e.kind == "tool_call")
    res = next(e for e in evs if e.kind == "tool_result")
    assert call.text == "bash -lc ls" and res.text == "a.py\n" and res.exit_code == 0 and call.session_id == "X"
    assert any(e.session_id == "L" and e.text == "hi" for e in evs)
    assert not any(e.actor == "user" and "environment_context" in (e.text or "") for e in evs)


def test_gemini_jsonl_and_checkpoint(write, tmp_path):
    write("g/tmp/abc/chats/session-1.jsonl", [
        {"sessionId": "G1", "projectHash": "abc", "startTime": "2026-11-01T00:00:00Z"},
        {"id": "m1", "timestamp": "2026-11-01T00:00:01Z", "type": "user", "content": "read file"},
        {"id": "m2", "timestamp": "2026-11-01T00:00:02Z", "type": "gemini", "content": "ok",
         "toolCalls": [{"id": "t", "name": "read_file", "args": {"path": "a"}, "result": [{"x": 1}], "status": "success"}]},
    ])
    write("g/tmp/abc/checkpoint-x.json", json.dumps({"history": [
        {"role": "user", "parts": [{"text": "hello"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "ls", "args": {}}}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "ls", "response": {"out": "a"}}}]}]}))
    evs = list(GeminiConnector(roots=[str(tmp_path / "g/tmp")]).events())
    assert ("agent", "tool_call") in kinds(evs) and ("tool", "tool_result") in kinds(evs)
    assert any(e.session_id == "G1" and e.text == "read file" for e in evs)
    assert any(e.text == "hello" for e in evs)


def test_cursor_vscdb_never_reads_auth(tmp_path):
    db = tmp_path / "state.vscdb"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE cursorDiskKV (key TEXT PRIMARY KEY, value BLOB)")
    con.execute("CREATE TABLE ItemTable (key TEXT PRIMARY KEY, value BLOB)")
    rows = {
        "composerData:C1": {"composerId": "C1", "createdAt": 1762000000000, "name": "chat",
                            "fullConversationHeadersOnly": [{"bubbleId": "b1", "type": 1}, {"bubbleId": "b2", "type": 2}]},
        "bubbleId:C1:b1": {"type": 1, "text": "add a test"},
        "bubbleId:C1:b2": {"type": 2, "text": "done", "toolFormerData": {"name": "edit_file", "rawArgs": "{\"path\":\"t.py\"}",
                                                                          "toolCallId": "x", "result": "ok"}},
        "cursorAuth/accessToken": "SHOULD-NEVER-BE-READ",
    }
    for k, v in rows.items():
        con.execute("INSERT INTO cursorDiskKV VALUES (?,?)", (k, json.dumps(v)))
    con.commit(); con.close()
    evs = list(CursorConnector(roots=[str(db)]).events())
    assert kinds(evs) == [("user", "message"), ("agent", "message"), ("agent", "tool_call"), ("tool", "tool_result")]
    assert evs[2].args == {"path": "t.py"}
    assert not any("SHOULD-NEVER" in json.dumps(e.to_dict()) for e in evs)


def test_aider(write):
    p = write("repo/.aider.chat.history.md",
              "\n# aider chat started at 2026-11-01 10:00:00\n\n> Aider v0.80\n> Model: x\n\n"
              "#### make it faster\n#### and add docs\n\nSure, here is the change.\n\nmain.py\n\n"
              "> Applied edit to main.py\n\n# aider chat started at 2026-11-02 09:00:00\n\n#### second\n\nok\n")
    evs = list(AiderConnector(roots=[p]).events())
    users = [e for e in evs if e.actor == "user"]
    assert users[0].text == "make it faster\nand add docs" and len({e.session_id for e in evs}) == 2
    assert any(e.kind == "tool_result" and "Applied edit" in e.text for e in evs)


def test_shell_zsh_extended_and_bash(write):
    z = write("zsh_history", ": 1762000000:0;cd proj\n: 1762000005:2;make \\\n  test\n: 1762009000:0;ls\n")
    b = write("bash_history", "#1762000000\ngit status\n#1762000003\ngit diff\nno_ts_cmd\n")
    evs = list(ShellHistoryConnector(roots=[z]).events())
    assert [e.text for e in evs] == ["cd proj", "make \n  test", "ls"] and evs[1].extra["elapsed_s"] == 2
    eps = build_episodes(evs, min_events=1)
    assert len(eps) == 2  # 9000s gap splits episodes
    bev = list(ShellHistoryConnector(roots=[b]).events())
    assert bev[0].ts == 1762000000 and bev[2].ts is None
