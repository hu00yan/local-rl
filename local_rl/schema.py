"""Shared, versioned event / trajectory schema.

Everything that enters the system (agent session logs, shell history, the macOS
recorder, sandbox rollouts) is normalised into `Event`s, grouped into `Episode`s.
Plain dataclasses + JSON so the schema has zero dependencies and the Swift
recorder can emit the same shape.

Versioning: SCHEMA_VERSION follows semver. Readers must accept any 0.1.x and
ignore unknown keys (forward compatible); `extra` holds source-specific fields.
"""
from __future__ import annotations

import dataclasses
import json
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Iterator

SCHEMA_VERSION = "0.1.0"


class Source(str, Enum):
    CLAUDE_CODE = "claude_code"
    CODEX = "codex"
    CURSOR = "cursor"
    GEMINI = "gemini"
    AIDER = "aider"
    SHELL = "shell"
    MACOS = "macos_recorder"
    LINUX = "linux_recorder"
    WINDOWS = "windows_recorder"
    SANDBOX = "sandbox"


class Actor(str, Enum):
    USER = "user"
    AGENT = "agent"
    TOOL = "tool"          # tool / command output, environment feedback
    SYSTEM = "system"
    ENV = "env"


class Kind(str, Enum):
    MESSAGE = "message"          # natural-language text
    REASONING = "reasoning"      # model thinking (often redacted / summarised)
    TOOL_CALL = "tool_call"      # agent invokes a tool (bash, edit, read...)
    TOOL_RESULT = "tool_result"  # output of a tool call
    COMMAND = "command"          # shell command typed by a human
    UI = "ui"                    # computer-use event (key, click, focus, AX snapshot)
    REWARD = "reward"            # verifier / env reward signal
    META = "meta"                # session metadata, model, cwd, etc.


@dataclass
class Event:
    source: str
    actor: str
    kind: str
    ts: float | None = None            # unix seconds; None when the source has no timestamps
    session_id: str | None = None
    text: str | None = None            # main textual payload
    tool: str | None = None            # tool name for tool_call / tool_result
    args: dict[str, Any] | None = None # structured tool arguments
    call_id: str | None = None         # links tool_call <-> tool_result
    exit_code: int | None = None
    cwd: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in dataclasses.asdict(self).items() if v is not None and v != {}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Event":
        names = {f.name for f in dataclasses.fields(cls)}
        known = {k: v for k, v in d.items() if k in names}
        unknown = {k: v for k, v in d.items() if k not in names}
        ev = cls(**known)
        if unknown:
            ev.extra = {**ev.extra, "_unknown": unknown}
        return ev


@dataclass
class Episode:
    """A contiguous unit of work: one agent session, one shell burst, one task rollout."""
    source: str
    events: list[Event]
    episode_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    session_id: str | None = None
    task: str | None = None              # first user instruction / task description
    outcome: dict[str, Any] = field(default_factory=dict)  # reward, success, exit codes
    meta: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @property
    def start_ts(self) -> float | None:
        ts = [e.ts for e in self.events if e.ts is not None]
        return min(ts) if ts else None

    @property
    def end_ts(self) -> float | None:
        ts = [e.ts for e in self.events if e.ts is not None]
        return max(ts) if ts else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "source": self.source,
            "session_id": self.session_id,
            "task": self.task,
            "outcome": self.outcome,
            "meta": self.meta,
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Episode":
        return cls(
            source=d["source"],
            events=[Event.from_dict(e) for e in d.get("events", [])],
            episode_id=d.get("episode_id") or uuid.uuid4().hex,
            session_id=d.get("session_id"),
            task=d.get("task"),
            outcome=d.get("outcome") or {},
            meta=d.get("meta") or {},
            schema_version=d.get("schema_version", SCHEMA_VERSION),
        )


# ---------- RL-facing structured text observation / action (model-agnostic) ----------

@dataclass
class Observation:
    """What a policy (any model: local, API, scripted) sees. Rendered to text by textio."""
    task: str
    last_output: str = ""
    exit_code: int | None = None
    files: list[str] = field(default_factory=list)
    step: int = 0
    max_steps: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Action:
    """A policy action. type: bash | write_file | read_file | submit."""
    type: str
    command: str | None = None
    path: str | None = None
    content: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in dataclasses.asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Action":
        return cls(type=d["type"], command=d.get("command"), path=d.get("path"), content=d.get("content"))


# ---------- JSONL helpers ----------

def write_jsonl(path, records: Iterable[dict[str, Any]]) -> int:
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path) -> Iterator[dict[str, Any]]:
    """Tolerant JSONL reader: skips blank / corrupt lines instead of failing."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj
