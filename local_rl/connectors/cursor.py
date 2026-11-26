"""Cursor.

What is possible (documented, P0):
1. Agent transcripts (CLI / background agents): ~/.cursor/projects/<sanitized>/agent-transcripts/*
   Format confidence: LOW-MEDIUM. Files are JSONL or JSON with role/content-ish
   records; parsed generically (any dict with role|type + content|text).
2. IDE chat/composer history: SQLite `state.vscdb` (table cursorDiskKV)
     macOS: ~/Library/Application Support/Cursor/User/globalStorage/state.vscdb
     Linux: ~/.config/Cursor/User/globalStorage/state.vscdb
   keys `composerData:<composerId>` (conversation header, ordered bubble ids in
   fullConversationHeadersOnly) and `bubbleId:<composerId>:<bubbleId>` (type 1 =
   user, 2 = assistant; `text`, optional `toolFormerData{name, rawArgs, result}`).
   Format confidence: MEDIUM — reverse-engineered, undocumented, changes between versions.
   SAFETY: we copy the db (+ -wal) to a temp dir and open it read-only; we only
   SELECT keys LIKE 'composerData:%' / 'bubbleId:%' and never read `cursorAuth/*`
   or any other key (tokens live there).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from typing import Iterator

from ..schema import Event, read_jsonl
from .base import Connector, parse_ts, stringify

DB_CANDIDATES = [
    "~/Library/Application Support/Cursor/User/globalStorage/state.vscdb",
    "~/.config/Cursor/User/globalStorage/state.vscdb",
]


class CursorConnector(Connector):
    source = "cursor"
    format_confidence = "low-medium (transcripts) / medium (state.vscdb)"

    def default_roots(self):
        return ["~/.cursor/projects"] + DB_CANDIDATES

    def patterns(self):
        return ["*/agent-transcripts/**/*.jsonl", "*/agent-transcripts/**/*.json", "*/agent-transcripts/**/*.txt"]

    def parse_file(self, path: str) -> Iterator[Event]:
        if path.endswith(".vscdb"):
            yield from self._parse_vscdb(path)
        elif path.endswith(".jsonl"):
            yield from self._parse_records(read_jsonl(path), os.path.basename(path))
        elif path.endswith(".json"):
            with open(path, encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            recs = data if isinstance(data, list) else data.get("messages") or data.get("conversation") or [data]
            yield from self._parse_records(recs, os.path.basename(path))
        else:  # plain text transcript
            with open(path, encoding="utf-8", errors="replace") as f:
                yield Event(source=self.source, actor="system", kind="message", text=f.read(),
                            session_id=os.path.basename(path), extra={"format": "txt"})

    def _parse_records(self, recs, session) -> Iterator[Event]:
        for r in recs:
            if not isinstance(r, dict):
                continue
            role = r.get("role") or r.get("type")
            content = r.get("content", r.get("text", r.get("message")))
            ts = parse_ts(r.get("timestamp") or r.get("createdAt"))
            if role in ("user", "human", 1):
                yield Event(source=self.source, actor="user", kind="message", text=stringify(content), ts=ts, session_id=session)
            elif role in ("assistant", "ai", 2):
                yield Event(source=self.source, actor="agent", kind="message", text=stringify(content), ts=ts, session_id=session)
                for tc in r.get("tool_calls") or r.get("toolCalls") or []:
                    if isinstance(tc, dict):
                        yield Event(source=self.source, actor="agent", kind="tool_call", tool=tc.get("name"),
                                    args=tc.get("args") or tc.get("input") or {}, ts=ts, session_id=session)
            elif role in ("tool", "tool_result"):
                yield Event(source=self.source, actor="tool", kind="tool_result", text=stringify(content), ts=ts, session_id=session)
            else:
                yield Event(source=self.source, actor="system", kind="meta", extra={"type": str(role)}, ts=ts, session_id=session)

    def _parse_vscdb(self, path: str) -> Iterator[Event]:
        with tempfile.TemporaryDirectory() as d:
            dst = os.path.join(d, "state.vscdb")
            shutil.copy2(path, dst)
            for suf in ("-wal", "-shm"):
                if os.path.exists(path + suf):
                    shutil.copy2(path + suf, dst + suf)
            con = sqlite3.connect(f"file:{dst}?mode=ro", uri=True)
            try:
                tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "cursorDiskKV" not in tables:
                    return
                bubbles: dict[str, dict] = {}
                for k, v in con.execute("SELECT key, value FROM cursorDiskKV WHERE key LIKE 'bubbleId:%'"):
                    try:
                        bubbles[k] = json.loads(v)
                    except (TypeError, json.JSONDecodeError):
                        continue
                for k, v in con.execute("SELECT key, value FROM cursorDiskKV WHERE key LIKE 'composerData:%'"):
                    try:
                        comp = json.loads(v)
                    except (TypeError, json.JSONDecodeError):
                        continue
                    if not isinstance(comp, dict):
                        continue
                    cid = comp.get("composerId") or k.split(":", 1)[1]
                    ts0 = parse_ts(comp.get("createdAt"))
                    headers = comp.get("fullConversationHeadersOnly") or []
                    order = [h.get("bubbleId") for h in headers if isinstance(h, dict)]
                    inline = comp.get("conversation") or []  # older versions stored bubbles inline
                    items = [bubbles.get(f"bubbleId:{cid}:{b}") for b in order] if order else inline
                    for b in items:
                        if not isinstance(b, dict):
                            continue
                        t = b.get("type")
                        actor = "user" if t == 1 else "agent"
                        ts = parse_ts(b.get("createdAt")) or ts0
                        if b.get("text"):
                            yield Event(source=self.source, actor=actor, kind="message", text=b["text"], ts=ts,
                                        session_id=cid, extra={"name": comp.get("name")} if comp.get("name") else {})
                        tf = b.get("toolFormerData")
                        if isinstance(tf, dict) and tf.get("name"):
                            raw = tf.get("rawArgs") or tf.get("params")
                            try:
                                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
                            except json.JSONDecodeError:
                                args = {"raw": raw}
                            yield Event(source=self.source, actor="agent", kind="tool_call", tool=tf["name"],
                                        args=args if isinstance(args, dict) else {"raw": args},
                                        call_id=tf.get("toolCallId"), ts=ts, session_id=cid)
                            if tf.get("result") is not None:
                                yield Event(source=self.source, actor="tool", kind="tool_result",
                                            call_id=tf.get("toolCallId"), text=stringify(tf.get("result")),
                                            ts=ts, session_id=cid)
            finally:
                con.close()
