"""Episode builder: turn a flat Event stream into Episodes.

- Agent sources: one episode per session_id; split further when the user starts a
  new task after an idle gap (default 30 min). `task` = first user message.
- Shell: commands grouped by idle gap (default 10 min) -> "work bursts".
- outcome: counts of tool calls / errors; for shell, nothing (no exit codes).
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

from .schema import Episode, Event


def _split_by_gap(events: list[Event], gap_s: float) -> list[list[Event]]:
    chunks: list[list[Event]] = []
    last = None
    for ev in events:
        if chunks and ev.ts is not None and last is not None and ev.ts - last > gap_s:
            chunks.append([ev])
        elif chunks:
            chunks[-1].append(ev)
        else:
            chunks.append([ev])
        if ev.ts is not None:
            last = ev.ts
    return chunks


def _outcome(evs: list[Event]) -> dict:
    calls = sum(1 for e in evs if e.kind == "tool_call")
    errors = sum(1 for e in evs if e.kind == "tool_result" and e.exit_code not in (None, 0))
    return {"tool_calls": calls, "tool_errors": errors,
            "user_turns": sum(1 for e in evs if e.actor == "user" and e.kind == "message")}


def build_episodes(events: Iterable[Event], agent_gap_s: float = 1800, shell_gap_s: float = 600,
                   min_events: int = 2) -> list[Episode]:
    by_key: "OrderedDict[tuple[str, str], list[Event]]" = OrderedDict()
    for ev in events:
        key = (ev.source, ev.session_id or ("__shell__" if ev.kind == "command" else "__none__"))
        by_key.setdefault(key, []).append(ev)
    out: list[Episode] = []
    for (src, sid), evs in by_key.items():
        if any(e.ts is not None for e in evs):
            evs = sorted(evs, key=lambda e: (e.ts is None, e.ts or 0.0))  # stable: keeps file order within same ts
        gap = shell_gap_s if src == "shell" else agent_gap_s
        for chunk in _split_by_gap(evs, gap):
            if len(chunk) < min_events:
                continue
            task = next((e.text for e in chunk if e.actor == "user" and e.kind in ("message", "command") and e.text), None)
            out.append(Episode(source=src, events=chunk, session_id=None if sid.startswith("__") else sid,
                               task=(task or "")[:2000] or None, outcome=_outcome(chunk)))
    return out
