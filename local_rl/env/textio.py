"""Model-agnostic structured-text I/O.

Any policy — a local 27B, an API model, a tiny skill layer, a scripted bot —
talks to the env through the same text protocol:

  observation  -> render_observation() -> plain text with tagged sections
  model output -> parse_action()       -> Action (JSON object inside <action>...</action>,
                                          or a bare JSON object, or a ```bash block)
"""
from __future__ import annotations

import json
import re

from ..schema import Action, Observation

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
ACTION_SPEC = (
    'Respond with exactly one action as JSON inside <action></action>. Types:\n'
    '  {"type":"bash","command":"..."}\n'
    '  {"type":"write_file","path":"rel/path","content":"..."}\n'
    '  {"type":"read_file","path":"rel/path"}\n'
    '  {"type":"submit"}'
)


def _strip_ansi(s: str) -> str:
    return _ANSI.sub("", s)


def render_observation(obs: Observation, max_output: int = 4000, include_spec: bool = True) -> str:
    out = _strip_ansi(obs.last_output or "")
    if len(out) > max_output:
        out = out[: max_output // 2] + "\n[...]\n" + out[-max_output // 2:]
    parts = [f"<task>\n{obs.task}\n</task>",
             f"<step>{obs.step}/{obs.max_steps}</step>",
             f"<files>\n" + "\n".join(obs.files[:200]) + "\n</files>"]
    if obs.exit_code is not None or out:
        parts.append(f"<last_result exit_code=\"{obs.exit_code}\">\n{out}\n</last_result>")
    if include_spec:
        parts.append(f"<action_spec>\n{ACTION_SPEC}\n</action_spec>")
    return "\n".join(parts)


def parse_action(text: str) -> Action:
    """Lenient: tagged JSON > first JSON object > ```bash fence > submit fallback."""
    m = re.search(r"<action>\s*(\{.*?\})\s*</action>", text, re.S)
    cands = [m.group(1)] if m else []
    cands += re.findall(r"\{[^{}]*\"type\"[^{}]*\}", text, re.S)
    for c in cands:
        try:
            d = json.loads(c)
            if isinstance(d, dict) and d.get("type") in ("bash", "write_file", "read_file", "submit"):
                return Action.from_dict(d)
        except json.JSONDecodeError:
            continue
    fence = re.search(r"```(?:bash|sh)?\n(.*?)```", text, re.S)
    if fence:
        return Action(type="bash", command=fence.group(1).strip())
    return Action(type="submit")


def parse_action_strict(text: str) -> tuple[Action, bool]:
    """Like parse_action, but also reports whether the output followed the protocol exactly
    (one well-formed <action>{json}</action>). Used for format reward / diagnostics."""
    m = re.search(r"<action>\s*(\{.*?\})\s*(?:</action>|$)", text.strip(), re.S)
    if m:
        try:
            d = json.loads(m.group(1))
            if isinstance(d, dict) and d.get("type") in ("bash", "write_file", "read_file", "submit"):
                a = Action.from_dict(d)
                ok = not ((a.type == "bash" and not a.command) or (a.type in ("write_file", "read_file") and not a.path))
                return a, ok
        except json.JSONDecodeError:
            pass
    return parse_action(text), False


def render_action(a: Action) -> str:
    return f"<action>{json.dumps(a.to_dict(), ensure_ascii=False)}</action>"
