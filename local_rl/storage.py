"""Local-only episode store. Refuses anything that looks like a remote / network / cloud-sync path."""
from __future__ import annotations

import os
from typing import Iterator

from .schema import Episode, read_jsonl, write_jsonl

DEFAULT_ROOT = os.path.expanduser("~/.local-rl/data")
_FORBIDDEN = ("://", "/Volumes/GoogleDrive", "/Library/CloudStorage", "/Library/Mobile Documents",
              "Dropbox", "OneDrive", "/mnt/gdrive", "/content/drive")


class LocalStore:
    def __init__(self, root: str = DEFAULT_ROOT):
        root = os.path.abspath(os.path.expanduser(root))
        if any(f in root for f in _FORBIDDEN):
            raise ValueError(f"Refusing non-local / cloud-synced store path: {root}")
        self.root = root
        os.makedirs(root, mode=0o700, exist_ok=True)

    def path_for(self, source: str) -> str:
        return os.path.join(self.root, f"{source}.episodes.jsonl")

    def append(self, episodes: list[Episode]) -> int:
        by_src: dict[str, list[Episode]] = {}
        for ep in episodes:
            by_src.setdefault(ep.source, []).append(ep)
        n = 0
        for src, eps in by_src.items():
            p = self.path_for(src)
            n += write_jsonl(p, (e.to_dict() for e in eps))
            os.chmod(p, 0o600)
        return n

    def iter(self, source: str | None = None) -> Iterator[Episode]:
        for fn in sorted(os.listdir(self.root)):
            if not fn.endswith(".episodes.jsonl"):
                continue
            if source and not fn.startswith(source + "."):
                continue
            for d in read_jsonl(os.path.join(self.root, fn)):
                yield Episode.from_dict(d)
