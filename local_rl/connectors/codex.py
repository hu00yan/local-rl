"""OpenAI Codex CLI: ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl (+ ~/.codex/archived_sessions)

Format confidence: MEDIUM-HIGH. Current "envelope" format: each line
{timestamp, type, payload}; type in session_meta | response_item | event_msg |
turn_context | compacted. response_item.payload.type in message | reasoning |
function_call{name, arguments(json str), call_id} | function_call_output{call_id,
output} | local_shell_call | custom_tool_call(_output). Legacy (2025 H1) files
had bare items per line (first line {id, timestamp, instructions}); handled by
treating a line without `payload` as the payload itself. event_msg is mostly
duplicative UI stream (kept only for user_message / exec exit codes).
"""
from __future__ import annotations

import json
import os
from typing import Iterator

from ..schema import Event, read_jsonl
from .base import Connector, parse_ts, stringify


class CodexConnector(Connector):
    source = "codex"
    format_confidence = "medium-high"

    def default_roots(self):
        home = os.environ.get("CODEX_HOME", "~/.codex")
        return [home + "/sessions", home + "/archived_sessions"]

    def patterns(self):
        return ["**/rollout-*.jsonl", "**/*.jsonl"]

    def parse_file(self, path: str) -> Iterator[Event]:
        session = os.path.splitext(os.path.basename(path))[0]
        cwd = None
        for r in read_jsonl(path):
            env_type = r.get("type")
            p = r.get("payload") if isinstance(r.get("payload"), dict) else r
            ts = parse_ts(r.get("timestamp") or p.get("timestamp"))
            if env_type == "session_meta" or ("instructions" in p and "id" in p and env_type is None):
                session = p.get("id") or session
                cwd = p.get("cwd") or cwd
                yield Event(source=self.source, actor="system", kind="meta", ts=ts, session_id=session, cwd=cwd,
                            extra={k: p.get(k) for k in ("cli_version", "originator", "model_provider") if p.get(k)})
                continue
            if env_type == "turn_context":
                cwd = p.get("cwd") or cwd
                continue
            if env_type in ("event_msg",):
                if p.get("type") == "exec_command_end":
                    yield Event(source=self.source, actor="tool", kind="meta", ts=ts, session_id=session,
                                call_id=p.get("call_id"), exit_code=p.get("exit_code"), cwd=cwd,
                                extra={"type": "exec_command_end"})
                continue
            if env_type == "compacted":
                yield Event(source=self.source, actor="system", kind="meta", ts=ts, session_id=session,
                            text=stringify(p.get("message")), extra={"type": "compacted"})
                continue
            it = p.get("type")
            base = dict(source=self.source, ts=ts, session_id=session, cwd=cwd)
            if it == "message":
                role = p.get("role")
                text = stringify(p.get("content"))
                if role == "user" and text.lstrip().startswith(("<environment_context>", "<user_instructions>")):
                    yield Event(actor="system", kind="meta", text=text, extra={"type": "context"}, **base)
                elif role in ("developer", "system"):
                    yield Event(actor="system", kind="meta", text=text, extra={"type": role}, **base)
                else:
                    yield Event(actor="user" if role == "user" else "agent", kind="message", text=text, **base)
            elif it == "reasoning":
                summ = stringify(p.get("summary")) or stringify(p.get("content"))
                yield Event(actor="agent", kind="reasoning", text=summ, **base)
            elif it in ("function_call", "custom_tool_call", "local_shell_call"):
                raw = p.get("arguments") if it == "function_call" else p.get("input") or p.get("action")
                try:
                    args = json.loads(raw) if isinstance(raw, str) else (raw or {})
                except json.JSONDecodeError:
                    args = {"raw": raw}
                if not isinstance(args, dict):
                    args = {"raw": args}
                cmd = args.get("command")
                text = " ".join(cmd) if isinstance(cmd, list) else cmd
                yield Event(actor="agent", kind="tool_call", tool=p.get("name") or it, args=args,
                            call_id=p.get("call_id") or p.get("id"), text=text, **base)
            elif it in ("function_call_output", "custom_tool_call_output"):
                out = p.get("output")
                exit_code = None
                if isinstance(out, str):
                    try:
                        j = json.loads(out)
                        if isinstance(j, dict):
                            exit_code = (j.get("metadata") or {}).get("exit_code")
                            out = j.get("output", out)
                    except json.JSONDecodeError:
                        pass
                yield Event(actor="tool", kind="tool_result", call_id=p.get("call_id"), text=stringify(out),
                            exit_code=exit_code, **base)
            elif it is not None:
                yield Event(actor="system", kind="meta", extra={"type": it}, **base)
