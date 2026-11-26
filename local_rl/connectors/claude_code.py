"""Claude Code: ~/.claude/projects/<sanitized-cwd>/<session-uuid>.jsonl

Format confidence: HIGH for current versions (verified against public docs and
real files). Records: {type: user|assistant|system|summary|..., uuid, parentUuid,
timestamp, sessionId, cwd, gitBranch, message:{role, content}}. Content is a
string or list of blocks: text | thinking | tool_use{id,name,input} |
tool_result{tool_use_id, content, is_error}. Unknown record types -> META.
"""
from __future__ import annotations

import os
from typing import Iterator

from ..schema import Event, read_jsonl
from .base import Connector, parse_ts, stringify


class ClaudeCodeConnector(Connector):
    source = "claude_code"
    format_confidence = "high"

    def default_roots(self):
        return [os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude") + "/projects"]

    def patterns(self):
        return ["*/*.jsonl"]

    def parse_file(self, path: str) -> Iterator[Event]:
        for r in read_jsonl(path):
            typ = r.get("type")
            base = dict(source=self.source, ts=parse_ts(r.get("timestamp")),
                        session_id=r.get("sessionId") or os.path.splitext(os.path.basename(path))[0],
                        cwd=r.get("cwd"))
            extra = {k: r[k] for k in ("uuid", "parentUuid", "gitBranch", "version", "isSidechain") if k in r}
            msg = r.get("message") or {}
            if typ in ("user", "assistant") and isinstance(msg, dict):
                actor = "user" if typ == "user" else "agent"
                content = msg.get("content")
                if isinstance(content, str):
                    yield Event(actor=actor, kind="message", text=content, extra=extra, **base)
                    continue
                for blk in content or []:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "text":
                        yield Event(actor=actor, kind="message", text=blk.get("text", ""), extra=extra, **base)
                    elif bt in ("thinking", "redacted_thinking"):
                        yield Event(actor="agent", kind="reasoning", text=blk.get("thinking", ""), extra=extra, **base)
                    elif bt == "tool_use":
                        inp = blk.get("input") if isinstance(blk.get("input"), dict) else {"raw": blk.get("input")}
                        yield Event(actor="agent", kind="tool_call", tool=blk.get("name"), args=inp,
                                    call_id=blk.get("id"), text=inp.get("command") if isinstance(inp, dict) else None,
                                    extra={**extra, "model": msg.get("model")} if msg.get("model") else extra, **base)
                    elif bt == "tool_result":
                        yield Event(actor="tool", kind="tool_result", call_id=blk.get("tool_use_id"),
                                    text=stringify(blk.get("content")),
                                    exit_code=1 if blk.get("is_error") else None, extra=extra, **base)
                    elif bt == "image":
                        yield Event(actor=actor, kind="meta", text="[image omitted]", extra=extra, **base)
            elif typ == "summary":
                yield Event(actor="system", kind="meta", text=r.get("summary"), extra={"type": "summary"}, **base)
            else:
                yield Event(actor="system", kind="meta", extra={"type": typ, **extra}, **base)
