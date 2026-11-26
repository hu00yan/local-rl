"""Secret scanning + redaction.

Layer 1 (always): built-in regexes for common credential formats + high-entropy
assignments. Layer 2 (optional): gitleaks, if the binary is on PATH, run over the
serialized episode as a second opinion. Redaction replaces the match with
`[REDACTED:<rule>]` so downstream training never sees the raw value.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

# (rule_id, pattern). Group 1 if present is the secret part; otherwise whole match.
_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\b((?:AKIA|ASIA)[0-9A-Z]{16})\b")),
    ("github_token", re.compile(r"\b((?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,255})\b")),
    ("github_pat", re.compile(r"\b(github_pat_[A-Za-z0-9_]{22,255})\b")),
    ("openai_key", re.compile(r"\b(sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,})\b")),
    ("anthropic_key", re.compile(r"\b(sk-ant-[A-Za-z0-9_\-]{20,})\b")),
    ("xai_key", re.compile(r"\b(xai-[A-Za-z0-9]{20,})\b")),
    ("google_api_key", re.compile(r"\b(AIza[0-9A-Za-z_\-]{35})\b")),
    ("google_oauth", re.compile(r"\b(ya29\.[0-9A-Za-z_\-]{20,})\b")),
    ("slack_token", re.compile(r"\b(xox[abprs]-[A-Za-z0-9\-]{10,})\b")),
    ("stripe_key", re.compile(r"\b((?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,})\b")),
    ("hf_token", re.compile(r"\b(hf_[A-Za-z0-9]{30,})\b")),
    ("jwt", re.compile(r"\b(eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+([A-Za-z0-9_\-\.=]{20,})")),
    ("url_credentials", re.compile(r"[a-z][a-z0-9+\-.]*://[^/\s:@]+:([^/\s@]+)@")),
    ("generic_assignment", re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|passwd|password|pwd|access[_-]?key|client[_-]?secret)"
        r"\s*[=:]\s*[\"']?([^\s\"'`]{8,})")),
]


@dataclass
class SecretFinding:
    rule: str
    start: int
    end: int
    preview: str  # first 4 chars only, never the full secret


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {c: s.count(c) for c in set(s)}
    return -sum(n / len(s) * math.log2(n / len(s)) for n in freq.values())


def scan_text(text: str) -> list[SecretFinding]:
    findings: list[SecretFinding] = []
    if not text:
        return findings
    for rule, pat in _RULES:
        for m in pat.finditer(text):
            g = 1 if m.groups() else 0
            s, e = m.span(g)
            val = text[s:e]
            if rule == "generic_assignment" and (_entropy(val) < 3.0 or val.startswith("[REDACTED")):
                continue  # skip `password=changeme`-ish low entropy noise? keep conservative
            findings.append(SecretFinding(rule, s, e, val[:4]))
    # merge overlaps, keep earliest/longest
    findings.sort(key=lambda f: (f.start, -(f.end - f.start)))
    merged: list[SecretFinding] = []
    for f in findings:
        if merged and f.start < merged[-1].end:
            continue
        merged.append(f)
    return merged


def redact_text(text: str | None, findings: list[SecretFinding] | None = None) -> tuple[str | None, list[SecretFinding]]:
    if not text:
        return text, []
    findings = scan_text(text) if findings is None else findings
    out, last = [], 0
    for f in findings:
        out.append(text[last:f.start])
        out.append(f"[REDACTED:{f.rule}]")
        last = f.end
    out.append(text[last:])
    return "".join(out), findings


def gitleaks_available() -> str | None:
    return shutil.which("gitleaks") or (
        os.path.expanduser("~/.local/bin/gitleaks") if os.path.exists(os.path.expanduser("~/.local/bin/gitleaks")) else None)


def gitleaks_scan(text: str) -> list[dict]:
    """Run gitleaks on a text blob (no git). Returns its JSON findings (secrets masked by --redact)."""
    exe = gitleaks_available()
    if not exe or not text:
        return []
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "blob.txt")
        rep = os.path.join(d, "report.json")
        with open(src, "w", encoding="utf-8") as f:
            f.write(text)
        subprocess.run([exe, "dir", src, "--no-banner", "--redact", "-r", rep, "-f", "json", "--exit-code", "0"],
                       capture_output=True, timeout=120)
        try:
            with open(rep, encoding="utf-8") as f:
                return json.load(f) or []
        except (OSError, json.JSONDecodeError):
            return []
