"""Privacy pipeline: consent gate -> drop excluded -> secret redaction -> anonymisation -> truncation."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from ..schema import Episode, Event, Kind
from .anonymize import Anonymizer
from .consent import ConsentManifest
from .secrets import gitleaks_scan, redact_text


@dataclass
class PrivacyReport:
    redactions: dict[str, int] = field(default_factory=dict)
    dropped_events: int = 0
    gitleaks_findings: int = 0

    def add(self, rule: str) -> None:
        self.redactions[rule] = self.redactions.get(rule, 0) + 1


class PrivacyPipeline:
    def __init__(self, consent: ConsentManifest, anonymizer: Anonymizer | None = None, use_gitleaks: bool = True):
        self.consent = consent
        self.anon = anonymizer or Anonymizer()
        self.use_gitleaks = use_gitleaks
        self._excluded = [os.path.expanduser(p) for p in consent.excluded_paths]
        self._excluded_tilde = list(consent.excluded_paths)

    def _excluded_event(self, ev: Event) -> bool:
        blob = " ".join(filter(None, [ev.text, ev.cwd, json.dumps(ev.args) if ev.args else None]))
        if any(p in blob for p in self._excluded + self._excluded_tilde):
            return True
        app = (ev.extra or {}).get("app")
        if app and any(a.lower() in str(app).lower() for a in self.consent.excluded_apps):
            return True
        if ev.kind == Kind.REASONING.value and not self.consent.include_reasoning:
            return True
        return False

    def _clean_str(self, s, report: PrivacyReport):
        if not isinstance(s, str):
            return s
        s, findings = redact_text(s)
        for f in findings:
            report.add(f.rule)
        return self.anon.text(s)

    def _clean_obj(self, o, report: PrivacyReport):
        if isinstance(o, str):
            return self._clean_str(o, report)
        if isinstance(o, dict):
            return {k: self._clean_obj(v, report) for k, v in o.items()}
        if isinstance(o, list):
            return [self._clean_obj(v, report) for v in o]
        return o

    def process(self, ep: Episode) -> tuple[Episode | None, PrivacyReport]:
        report = PrivacyReport()
        if not self.consent.allows(ep.source):
            return None, report
        kept: list[Event] = []
        for ev in ep.events:
            if self._excluded_event(ev):
                report.dropped_events += 1
                continue
            ev.text = self._clean_str(ev.text, report)
            if ev.text and ev.kind == Kind.TOOL_RESULT.value and len(ev.text) > self.consent.max_tool_output_chars:
                ev.text = ev.text[: self.consent.max_tool_output_chars] + "\n[...truncated]"
            ev.args = self._clean_obj(ev.args, report)
            ev.cwd = self.anon.path(ev.cwd)
            ev.extra = self._clean_obj(ev.extra, report)
            kept.append(ev)
        ep.events = kept
        ep.task = self._clean_str(ep.task, report)
        ep.meta = self._clean_obj(ep.meta, report)
        if self.use_gitleaks:
            blob = json.dumps(ep.to_dict(), ensure_ascii=False)
            hits = gitleaks_scan(blob)
            report.gitleaks_findings = len(hits)
            if hits:
                # Second-opinion hit after regex pass: redact the reported secrets in-place.
                ep.meta["gitleaks_rules"] = sorted({h.get("RuleID", "?") for h in hits})
                # --redact masks values in the report, so we can't substitute; quarantine instead.
                ep.meta["quarantined"] = True
        ep.meta["privacy"] = {"redactions": report.redactions, "dropped_events": report.dropped_events,
                              "gitleaks_findings": report.gitleaks_findings}
        return ep, report
