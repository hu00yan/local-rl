"""Connector interface. A connector discovers local files for one tool and parses them into Events.

Parsers are TOLERANT by design: these tools change their on-disk formats without
notice, so unknown record types are kept as META events with the raw `type` in
`extra`, and corrupt lines are skipped, never fatal.
"""
from __future__ import annotations

import abc
import datetime as _dt
import glob
import os
from typing import Iterable, Iterator

from ..schema import Event


def parse_ts(v) -> float | None:
    """Accept epoch seconds / ms, or ISO-8601 strings (with Z)."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) / 1000.0 if v > 1e11 else float(v)
    if isinstance(v, str):
        s = v.strip()
        if s.isdigit():
            return parse_ts(int(s))
        try:
            return _dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def stringify(content) -> str:
    """Flatten the many 'content' shapes (str, list of blocks, dict) into text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, dict):
                parts.append(c.get("text") or c.get("output") or c.get("content") and stringify(c.get("content")) or "")
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        return content.get("text") or stringify(content.get("content")) or ""
    return str(content)


class Connector(abc.ABC):
    source: str = "unknown"
    #: human-readable note on how sure we are about the format
    format_confidence: str = "unknown"

    def __init__(self, roots: list[str] | None = None):
        self.roots = [os.path.expanduser(r) for r in (roots or self.default_roots())]

    @abc.abstractmethod
    def default_roots(self) -> list[str]: ...

    @abc.abstractmethod
    def patterns(self) -> list[str]:
        """Glob patterns relative to each root."""

    def discover(self) -> list[str]:
        out: list[str] = []
        for r in self.roots:
            if os.path.isfile(r):
                out.append(r)
                continue
            for p in self.patterns():
                out.extend(glob.glob(os.path.join(r, p), recursive=True))
        return sorted(set(out))

    @abc.abstractmethod
    def parse_file(self, path: str) -> Iterator[Event]: ...

    def events(self, paths: Iterable[str] | None = None) -> Iterator[Event]:
        for p in (paths if paths is not None else self.discover()):
            try:
                yield from self.parse_file(p)
            except (OSError, UnicodeDecodeError, ValueError) as e:  # tolerant
                yield Event(source=self.source, actor="system", kind="meta",
                            text=f"parse_error: {type(e).__name__}", extra={"file": os.path.basename(p)})
