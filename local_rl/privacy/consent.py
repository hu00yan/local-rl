"""Consent manifest.

A JSON file the data owner signs off on (by editing it) before anything is
ingested. Nothing is collected from a source that is not explicitly enabled.
Default location: ~/.local-rl/consent.json. Example produced by `local-rl consent init`.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field

DEFAULT_PATH = os.path.expanduser("~/.local-rl/consent.json")


class ConsentError(PermissionError):
    pass


@dataclass
class ConsentManifest:
    owner: str = "me"
    granted_at: float | None = None
    sources: dict[str, bool] = field(default_factory=lambda: {
        "claude_code": False, "codex": False, "cursor": False, "gemini": False,
        "aider": False, "shell": False, "macos_recorder": False, "linux_recorder": False,
        "windows_recorder": False, "sandbox": True,
    })
    # What may leave the machine. P0: nothing. Colab training uses only exported,
    # already-redacted episodes the owner explicitly copies.
    allow_export: bool = False
    include_reasoning: bool = False       # model "thinking" blocks
    max_tool_output_chars: int = 4000
    excluded_paths: list[str] = field(default_factory=lambda: ["~/.ssh", "~/.gnupg", "~/.aws", "~/.config/gcloud"])
    excluded_apps: list[str] = field(default_factory=lambda: [
        "1Password", "Bitwarden", "KeePassXC", "Keychain Access", "LastPass", "Dashlane", "Enpass"])
    retention_days: int | None = None
    notes: str = "Edit this file to grant consent per source. Data stays local unless allow_export is true."

    def allows(self, source: str) -> bool:
        return bool(self.granted_at) and bool(self.sources.get(source, False))

    def require(self, source: str) -> None:
        if not self.allows(source):
            raise ConsentError(f"No consent for source '{source}'. Edit the consent manifest and set "
                               f"sources.{source}=true and granted_at.")

    def grant(self, *sources: str) -> "ConsentManifest":
        for s in sources:
            self.sources[s] = True
        self.granted_at = time.time()
        return self

    def save(self, path: str = DEFAULT_PATH) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
        os.chmod(path, 0o600)
        return path

    @classmethod
    def load(cls, path: str = DEFAULT_PATH) -> "ConsentManifest":
        if not os.path.exists(path):
            return cls()  # default: nothing granted
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        base = cls()
        for k, v in d.items():
            if hasattr(base, k):
                if k == "sources":
                    base.sources.update(v)
                else:
                    setattr(base, k, v)
        return base
