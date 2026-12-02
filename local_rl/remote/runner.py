"""Subprocess seam. Everything that shells out goes through a Runner, so probe/fallback logic is testable with a fake."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class Res:
    rc: int
    out: str = ""


class SubprocessRunner:
    def run(self, cmd: list[str], timeout: float | None = None, log_path: str | None = None, env: dict | None = None) -> Res:
        e = dict(os.environ, **(env or {}))
        try:
            if log_path:                               # stream to a file: long jobs must not buffer in memory
                with open(log_path, "w") as f:
                    p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=e, stdin=subprocess.DEVNULL)
                return Res(p.returncode, open(log_path, errors="replace").read())
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=e, stdin=subprocess.DEVNULL)
            return Res(p.returncode, (p.stdout or "") + (p.stderr or ""))
        except subprocess.TimeoutExpired:
            return Res(124, "timeout")
        except FileNotFoundError as ex:
            return Res(127, str(ex))


def find_cli(name: str, env_var: str, extra: list[str]) -> str | None:
    """Locate a CLI: explicit env var, PATH, then known install dirs (existence checks only)."""
    for c in [os.environ.get(env_var), shutil.which(name), *extra]:
        if c and os.path.isfile(os.path.expanduser(c)) and os.access(os.path.expanduser(c), os.X_OK):
            return os.path.expanduser(c)
    return None
