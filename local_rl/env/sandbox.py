"""Isolated workspaces.

SubprocessSandbox (default, works everywhere): a fresh temp dir per episode,
commands via `bash -c` with cwd pinned, a scrubbed environment (no inherited
tokens / API keys, HOME pointed into the sandbox), timeouts, output caps,
and best-effort rlimits (CPU, memory, file size, nproc) on POSIX. NOT a security
boundary against a malicious model — use DockerSandbox (network=none) for that.

DockerSandbox: same API, runs each command via `docker exec` inside a
long-lived container with the workspace bind-mounted and --network none.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass

SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL")

# Non-interactive defaults for a headless agent shell. Without these, `git commit` (no -m) tries to
# spawn an editor and `git commit -m` fails on a missing identity -- a real dev box has both configured.
HEADLESS_ENV = {
    "TERM": "dumb", "PAGER": "cat", "GIT_PAGER": "cat", "EDITOR": "true", "VISUAL": "true", "GIT_EDITOR": "true",
    "GIT_TERMINAL_PROMPT": "0", "GIT_AUTHOR_NAME": "agent", "GIT_AUTHOR_EMAIL": "agent@localhost",
    "GIT_COMMITTER_NAME": "agent", "GIT_COMMITTER_EMAIL": "agent@localhost", "PIP_NO_INPUT": "1",
}


@dataclass
class ExecResult:
    exit_code: int
    output: str
    timed_out: bool = False


def _limits(cpu_s: int, mem_mb: int, nproc: int = 0):
    def fn():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
            if nproc:
                try:
                    soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
                    cap = nproc if hard == resource.RLIM_INFINITY else min(nproc, hard)
                    resource.setrlimit(resource.RLIMIT_NPROC, (cap, hard))
                except (ValueError, OSError):
                    pass
            resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
            except (ValueError, OSError):
                pass  # macOS often rejects RLIMIT_AS
            os.setsid()
        except Exception:
            pass
    return fn


class SubprocessSandbox:
    kind = "subprocess"

    def __init__(self, timeout_s: float = 20, max_output: int = 20000, cpu_s: int = 30, mem_mb: int = 2048,
                 nproc: int = 0):
        self.timeout_s, self.max_output, self.cpu_s, self.mem_mb = timeout_s, max_output, cpu_s, mem_mb
        self.nproc = nproc  # RLIMIT_NPROC is per-uid, so 0 (off) by default; the process-group kill is the real guard
        self.root: str | None = None

    def reset(self, files: dict[str, str] | None = None) -> str:
        self.close()
        # root = <outer>/ws, with GIT_CEILING_DIRECTORIES=<outer>: git in the workspace can never discover a
        # repo in a parent dir. Before this, an episode ran `git init` in /tmp itself (2026-11-26 23:47 CST) and
        # later git tasks "passed" by `git add`-ing into that shared /tmp repo (see docs/guided_rl.md).
        self._outer = tempfile.mkdtemp(prefix="localrl-")
        self.root = os.path.join(self._outer, "ws")
        os.makedirs(self.root)
        os.makedirs(os.path.join(self.root, ".home"), exist_ok=True)
        for rel, content in (files or {}).items():
            self.write(rel, content)
        return self.root

    def _resolve(self, rel: str) -> str:
        assert self.root, "call reset() first"
        p = os.path.realpath(os.path.join(self.root, rel))
        if not (p == os.path.realpath(self.root) or p.startswith(os.path.realpath(self.root) + os.sep)):
            raise PermissionError(f"path escapes sandbox: {rel}")
        return p

    def write(self, rel: str, content: str) -> None:
        p = self._resolve(rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)

    def read(self, rel: str) -> str:
        with open(self._resolve(rel), encoding="utf-8", errors="replace") as f:
            return f.read()

    def list_files(self) -> list[str]:
        assert self.root
        out = []
        for d, dirs, files in os.walk(self.root):
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            for fn in files:
                out.append(os.path.relpath(os.path.join(d, fn), self.root))
        return sorted(out)

    def env(self) -> dict[str, str]:
        e = {k: os.environ[k] for k in SAFE_ENV_KEYS if k in os.environ}
        e.update(HEADLESS_ENV)
        if getattr(self, "_outer", None):
            e["GIT_CEILING_DIRECTORIES"] = self._outer
        e.update(HOME=os.path.join(self.root or "/tmp", ".home"), PYTHONDONTWRITEBYTECODE="1", LOCALRL_SANDBOX="1")
        return e

    def exec(self, command: str, timeout_s: float | None = None) -> ExecResult:
        """Run in its own session; on timeout kill the WHOLE process group, not just bash.

        subprocess.run(timeout=) only kills the direct child: background jobs (`cmd &`), pipelines and
        editors survive as orphans, keep burning CPU (up to RLIMIT_CPU each) and, if they hold the
        stdout pipe, make the post-kill read block until they exit."""
        assert self.root, "call reset() first"
        import signal
        to_s = timeout_s or self.timeout_s
        p = subprocess.Popen(["bash", "-c", command], cwd=self.root, env=self.env(), stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             preexec_fn=_limits(self.cpu_s, self.mem_mb, self.nproc) if os.name == "posix" else None)
        to = False
        try:
            raw, _ = p.communicate(timeout=to_s)
        except subprocess.TimeoutExpired:
            to = True
            raw = b""
        finally:
            # Always reap the group: also catches `cmd &` that outlives a bash that exited cleanly.
            if os.name == "posix":
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        if to:
            try:
                raw, _ = p.communicate(timeout=2)
            except subprocess.TimeoutExpired:  # a grandchild in another group still holds the pipe
                p.kill()
                raw = b""
            raw = (raw or b"") + b"\n[timeout]"
        p.wait()
        out = raw.decode("utf-8", errors="replace")
        code = 124 if to else p.returncode
        if len(out) > self.max_output:
            out = out[: self.max_output] + "\n[...output truncated]"
        return ExecResult(code, out, to)

    def close(self) -> None:
        if self.root and os.path.isdir(self.root):
            shutil.rmtree(self.root, ignore_errors=True)
        if getattr(self, "_outer", None) and os.path.isdir(self._outer):
            shutil.rmtree(self._outer, ignore_errors=True)
        self.root, self._outer = None, None


class DockerSandbox(SubprocessSandbox):
    kind = "docker"

    def __init__(self, image: str = "python:3.12-slim", **kw):
        super().__init__(**kw)
        self.image = image
        self.container: str | None = None
        if not shutil.which("docker"):
            raise RuntimeError("docker not found; use SubprocessSandbox")

    def reset(self, files=None) -> str:
        root = super().reset(files)
        self.container = f"localrl-{uuid.uuid4().hex[:10]}"
        subprocess.run(["docker", "run", "-d", "--rm", "--name", self.container, "--network", "none",
                        "--memory", f"{self.mem_mb}m", "--pids-limit", "256", "-v", f"{root}:/ws", "-w", "/ws",
                        self.image, "sleep", "infinity"], check=True, capture_output=True)
        return root

    def exec(self, command: str, timeout_s: float | None = None) -> ExecResult:
        try:
            p = subprocess.run(["docker", "exec", self.container, "bash", "-c", command], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=timeout_s or self.timeout_s)
            return ExecResult(p.returncode, p.stdout.decode("utf-8", "replace")[: self.max_output])
        except subprocess.TimeoutExpired:
            return ExecResult(124, "[timeout]", True)

    def close(self) -> None:
        if self.container:
            subprocess.run(["docker", "rm", "-f", self.container], capture_output=True)
            self.container = None
        super().close()


def make_sandbox(kind: str = "auto", **kw) -> SubprocessSandbox:
    if kind == "docker" or (kind == "auto" and shutil.which("docker") and os.environ.get("LOCALRL_DOCKER") == "1"):
        return DockerSandbox(**kw)
    return SubprocessSandbox(**kw)
