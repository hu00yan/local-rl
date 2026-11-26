"""aider: .aider.chat.history.md in each repo root (path configurable via --chat-history-file).

Format confidence: MEDIUM (markdown, no timestamps per message). Structure:
  "# aider chat started at YYYY-MM-DD HH:MM:SS"  -> new session
  "#### <text>"                                    -> user message (multi-line prompts repeat ####)
  "> <text>"                                       -> aider tool/system output (commands, diffs applied, errors)
  other lines                                      -> assistant reply
"""
from __future__ import annotations

import datetime as _dt
import os
import re
from typing import Iterator

from ..schema import Event
from .base import Connector

_START = re.compile(r"^# aider chat started at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


class AiderConnector(Connector):
    source = "aider"
    format_confidence = "medium"

    def default_roots(self):
        return [os.getcwd(), "~"]

    def patterns(self):
        return [".aider.chat.history.md", "*/.aider.chat.history.md", "*/*/.aider.chat.history.md"]

    def parse_file(self, path: str) -> Iterator[Event]:
        cwd = os.path.dirname(os.path.abspath(path))
        session, ts = None, None
        buf: list[str] = []
        cur: str | None = None
        n = 0

        def flush():
            if cur and buf and "".join(buf).strip():
                actor, kind = {"user": ("user", "message"), "tool": ("tool", "tool_result"),
                               "agent": ("agent", "message")}[cur]
                return Event(source=self.source, actor=actor, kind=kind, text="\n".join(buf).strip(),
                             ts=ts, session_id=session, cwd=cwd)
            return None

        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.rstrip("\n")
                m = _START.match(line)
                if m:
                    ev = flush()
                    if ev:
                        yield ev
                    buf, cur = [], None
                    n += 1
                    try:
                        ts = _dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
                    except ValueError:
                        ts = None
                    session = f"{os.path.basename(cwd)}#{n}@{m.group(1)}"
                    yield Event(source=self.source, actor="system", kind="meta", ts=ts, session_id=session, cwd=cwd,
                                extra={"type": "session_start"})
                    continue
                if line.startswith("####"):
                    kind = "user"
                    text = line[4:].lstrip()
                elif line.startswith(">"):
                    kind = "tool"
                    text = line[1:].lstrip()
                else:
                    kind = "agent" if (line.strip() or cur == "agent") else cur
                    text = line
                if kind != cur:
                    ev = flush()
                    if ev:
                        yield ev
                    buf, cur = [], kind
                buf.append(text)
        ev = flush()
        if ev:
            yield ev
