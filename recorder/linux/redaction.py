"""Linux-side redaction: password-manager apps and AT-SPI password fields.

The Python privacy pipeline runs again on ingest; this is the first line of defence
so raw keystrokes in a password box never hit the JSONL file.
"""
from __future__ import annotations

import re

EXCLUDED_APP_NAMES = {
    "1password", "1password-linux", "bitwarden", "keepassxc", "keepassx", "keepass",
    "seahorse", "kwalletmanager", "kwalletmanager5", "gnome-keyring-prompt",
    "lastpass", "dashlane", "enpass", "proton-pass", "protonpass", "revelation",
}
EXCLUDED_WM_CLASSES = {
    "1password", "bitwarden", "keepassxc", "org.keepassxc.keepassxc", "seahorse",
    "kwalletmanager5", "org.gnome.seahorse.application", "enpass",
}
# AT-SPI roles / states that must never have their value or keystrokes recorded.
SECURE_ROLES = {"password text", "passwordtext", "password"}
TOKEN_RES = [
    ("github_token", re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}")),
    ("openai_key", re.compile(r"sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}")),
    ("aws_access_key", re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
]


def _norm(s: str | None) -> str:
    return (s or "").strip().lower()


def is_excluded_app(name: str | None = None, wm_class: str | None = None) -> bool:
    if _norm(name) in EXCLUDED_APP_NAMES:
        return True
    if wm_class:
        for part in re.split(r"[,\s]+", wm_class):
            if _norm(part) in EXCLUDED_WM_CLASSES or _norm(part) in EXCLUDED_APP_NAMES:
                return True
    return False


def is_secure_role(role: str | None, states: list[str] | None = None) -> bool:
    r = _norm(role).replace("_", " ")
    if r in SECURE_ROLES or "password" in r:
        return True
    st = {s.lower() for s in (states or [])}
    return bool(st & {"protected", "password", "state_protected"})


def clean(text: str | None, max_chars: int = 200) -> str | None:
    if not text:
        return text
    if len(text) > max_chars:
        text = text[:max_chars] + "…"
    for name, rx in TOKEN_RES:
        text = rx.sub(f"[REDACTED:{name}]", text)
    return text
