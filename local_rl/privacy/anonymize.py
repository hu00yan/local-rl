"""Path / username / email anonymisation.

- Home directories (/Users/<name>, /home/<name>, C:\\Users\\<name>) -> ~ ; the
  username itself is replaced everywhere by a stable pseudonym (user_<hash>).
- Emails -> <email_hash>@redacted. Hostnames in prompts -> host_<hash>.
- Stable: the same input maps to the same token within one salt, so episodes
  stay internally consistent (a model can still learn "same file as before").
"""
from __future__ import annotations

import getpass
import hashlib
import os
import re
import socket

_HOME_RE = re.compile(r"(?:/Users|/home|[A-Za-z]:\\\\?Users)[/\\]+([A-Za-z0-9._\-]+)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")


class Anonymizer:
    def __init__(self, salt: str = "local-rl", usernames: list[str] | None = None,
                 extra_terms: list[str] | None = None, keep_ips: tuple[str, ...] = ("127.0.0.1", "0.0.0.0")):
        self.salt = salt
        names = set(usernames or [])
        try:
            names.add(getpass.getuser())
        except Exception:
            pass
        self.usernames = sorted({n for n in names if n and len(n) >= 2}, key=len, reverse=True)
        self.extra_terms = sorted(set(extra_terms or []), key=len, reverse=True)
        try:
            self.hostname = socket.gethostname()
        except Exception:
            self.hostname = None
        self.keep_ips = keep_ips

    def _h(self, s: str, prefix: str) -> str:
        return f"{prefix}_{hashlib.sha256((self.salt + s).encode()).hexdigest()[:8]}"

    def text(self, s: str | None) -> str | None:
        if not s:
            return s

        def home(m: re.Match[str]) -> str:
            return "~"
        s = _HOME_RE.sub(home, s)
        for name in self.usernames:
            s = re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", self._h(name, "user"), s)
        for term in self.extra_terms:
            s = s.replace(term, self._h(term, "term"))
        if self.hostname and len(self.hostname) >= 3:
            s = s.replace(self.hostname, self._h(self.hostname, "host"))
        s = _EMAIL_RE.sub(lambda m: self._h(m.group(0).lower(), "email") + "@redacted", s)
        s = _IPV4_RE.sub(lambda m: m.group(0) if m.group(0) in self.keep_ips else self._h(m.group(0), "ip"), s)
        return s

    def path(self, p: str | None) -> str | None:
        if not p:
            return p
        home = os.path.expanduser("~")
        if p.startswith(home):
            p = "~" + p[len(home):]
        return self.text(p)
