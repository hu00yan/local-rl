"""Gemini CLI: ~/.gemini/tmp/<project-hash|slug>/

Format confidence: MEDIUM. Observed layouts across versions:
  chats/session-*.jsonl : line 1 = metadata {sessionId, projectHash, startTime},
                          then message records {id, timestamp, type: user|gemini|info|error,
                          content, toolCalls:[{id,name,args,result,status}], thoughts}
  chats/session-*.json  : legacy single JSON {sessionId, messages:[...same records]}
  logs.json             : list of user prompts {sessionId, messageId, type:'user', message, timestamp}
  checkpoint-*.json     : {history:[{role:user|model, parts:[{text}|{functionCall}|{functionResponse}]}]}
"""
from __future__ import annotations

import json
import os
from typing import Iterator

from ..schema import Event, read_jsonl
from .base import Connector, parse_ts, stringify


class GeminiConnector(Connector):
    source = "gemini"
    format_confidence = "medium"

    def default_roots(self):
        return ["~/.gemini/tmp"]

    def patterns(self):
        return ["*/chats/session-*.jsonl", "*/chats/session-*.json", "*/checkpoint-*.json", "*/logs.json"]

    def parse_file(self, path: str) -> Iterator[Event]:
        name = os.path.basename(path)
        if path.endswith(".jsonl"):
            recs = list(read_jsonl(path))
            session = name
            if recs and "sessionId" in recs[0] and "type" not in recs[0]:
                session = recs[0]["sessionId"]
                recs = recs[1:]
            yield from self._messages(recs, session)
            return
        with open(path, encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        if name == "logs.json" and isinstance(data, list):
            for r in data:
                if isinstance(r, dict) and r.get("type") == "user":
                    yield Event(source=self.source, actor="user", kind="message", text=r.get("message"),
                                ts=parse_ts(r.get("timestamp")), session_id=r.get("sessionId"),
                                extra={"from": "logs.json"})
        elif isinstance(data, dict) and "history" in data:
            yield from self._history(data["history"], name)
        elif isinstance(data, dict) and "messages" in data:
            yield from self._messages(data["messages"], data.get("sessionId", name))
        elif isinstance(data, list):
            yield from self._history(data, name)

    def _messages(self, recs, session) -> Iterator[Event]:
        for r in recs:
            if not isinstance(r, dict):
                continue
            ts = parse_ts(r.get("timestamp"))
            t = r.get("type")
            if t == "user":
                yield Event(source=self.source, actor="user", kind="message", text=stringify(r.get("content")), ts=ts, session_id=session)
            elif t in ("gemini", "model", "assistant"):
                for th in r.get("thoughts") or []:
                    yield Event(source=self.source, actor="agent", kind="reasoning",
                                text=(th.get("description") if isinstance(th, dict) else str(th)), ts=ts, session_id=session)
                if r.get("content"):
                    yield Event(source=self.source, actor="agent", kind="message", text=stringify(r.get("content")), ts=ts, session_id=session)
                for tc in r.get("toolCalls") or []:
                    if not isinstance(tc, dict):
                        continue
                    yield Event(source=self.source, actor="agent", kind="tool_call", tool=tc.get("name"),
                                args=tc.get("args") or {}, call_id=tc.get("id"), ts=ts, session_id=session)
                    if tc.get("result") is not None:
                        yield Event(source=self.source, actor="tool", kind="tool_result", call_id=tc.get("id"),
                                    text=json.dumps(tc.get("result"), ensure_ascii=False)[:20000]
                                    if not isinstance(tc.get("result"), str) else tc["result"],
                                    exit_code=1 if tc.get("status") == "error" else None, ts=ts, session_id=session)
            else:
                yield Event(source=self.source, actor="system", kind="meta", text=stringify(r.get("content")),
                            extra={"type": t}, ts=ts, session_id=session)

    def _history(self, hist, session) -> Iterator[Event]:
        for turn in hist:
            if not isinstance(turn, dict):
                continue
            role = turn.get("role")
            for part in turn.get("parts") or []:
                if not isinstance(part, dict):
                    continue
                if "text" in part:
                    if part.get("thought"):
                        yield Event(source=self.source, actor="agent", kind="reasoning", text=part["text"], session_id=session)
                    else:
                        yield Event(source=self.source, actor="user" if role == "user" else "agent", kind="message",
                                    text=part["text"], session_id=session)
                elif "functionCall" in part:
                    fc = part["functionCall"] or {}
                    yield Event(source=self.source, actor="agent", kind="tool_call", tool=fc.get("name"),
                                args=fc.get("args") or {}, call_id=fc.get("id"), session_id=session)
                elif "functionResponse" in part:
                    fr = part["functionResponse"] or {}
                    yield Event(source=self.source, actor="tool", kind="tool_result", tool=fr.get("name"),
                                call_id=fr.get("id"), text=json.dumps(fr.get("response"), ensure_ascii=False)[:20000],
                                session_id=session)
