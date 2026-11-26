"""zsh / bash history.

zsh with EXTENDED_HISTORY (`setopt EXTENDED_HISTORY`):  ": <start_epoch>:<elapsed_s>;<command>"
  multi-line commands continue with a trailing backslash. Confidence: HIGH.
bash with HISTTIMEFORMAT set: "#<epoch>" comment line precedes each command. Confidence: HIGH.
Plain history without timestamps: commands get ts=None and are grouped by file order.
No cwd or exit code is recorded by default shells; we leave them None (the
recorder / a preexec hook can add them later — see README).
zsh "metafied" bytes (0x83 escapes) are decoded.
"""
from __future__ import annotations

import os
import re
from typing import Iterator

from ..schema import Event
from .base import Connector

_ZSH = re.compile(r"^: (\d+):(\d+);(.*)$", re.S)


def _unmetafy(b: bytes) -> str:
    out = bytearray()
    it = iter(b)
    for c in it:
        if c == 0x83:
            nxt = next(it, None)
            if nxt is not None:
                out.append(nxt ^ 32)
        else:
            out.append(c)
    return out.decode("utf-8", errors="replace")


class ShellHistoryConnector(Connector):
    source = "shell"
    format_confidence = "high (zsh extended / bash timestamps)"

    def default_roots(self):
        return [os.environ.get("HISTFILE", "~/.zsh_history"), "~/.zsh_history", "~/.bash_history"]

    def patterns(self):
        return []

    def discover(self):
        return sorted({r for r in self.roots if os.path.isfile(r)})

    def parse_file(self, path: str) -> Iterator[Event]:
        with open(path, "rb") as f:
            text = _unmetafy(f.read())
        shell = "zsh" if "zsh" in os.path.basename(path) else "bash"
        lines = text.split("\n")
        pending_ts: float | None = None
        i = 0
        while i < len(lines):
            line = lines[i]
            # join zsh continuation lines
            while line.endswith("\\") and i + 1 < len(lines):
                i += 1
                line = line[:-1] + "\n" + lines[i]
            i += 1
            if not line.strip():
                continue
            m = _ZSH.match(line)
            if m:
                yield Event(source=self.source, actor="user", kind="command", ts=float(m.group(1)),
                            text=m.group(3), extra={"shell": "zsh", "elapsed_s": int(m.group(2))})
                continue
            if line.startswith("#") and line[1:].strip().isdigit():
                pending_ts = float(line[1:].strip())
                continue
            yield Event(source=self.source, actor="user", kind="command", ts=pending_ts, text=line,
                        extra={"shell": shell})
            pending_ts = None
