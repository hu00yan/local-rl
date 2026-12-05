"""Colab and Kaggle providers: probe() says whether the backend can take the job NOW, run() executes a job file.

probe() only uses read-only CLI calls (`colab usage|sessions`, `kaggle quota`) and never reads credential files:
the CLIs do their own auth; we only check that the env vars / token files EXIST to give a precise message.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import time
from dataclasses import dataclass, field

from .jobpack import ARTIFACT
from .runner import Res, SubprocessRunner, find_cli


@dataclass
class Probe:
    backend: str
    available: bool
    reason: str
    gpu: str | None = None
    needs: str | None = None           # exact credential/action the user must supply, when that is the blocker
    detail: dict = field(default_factory=dict)


@dataclass
class RunOutcome:
    backend: str
    started: bool                      # the job actually began executing remotely (False -> safe to try the next backend)
    rc: int
    log: str = ""
    artifact: bytes | None = None
    detail: dict = field(default_factory=dict)


def model_size_b(model: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", model)
    return float(m.group(1)) if m else 1.0


def colab_gpu_for(model: str, mode: str) -> str:
    """Smallest Colab accelerator that fits (weights+LoRA+optimizer+activations with grad ckpt, bs small)."""
    b = model_size_b(model)
    if mode == "full":
        return "L4" if b <= 1.0 else ("A100" if b <= 3.5 else "H100")
    if mode == "qlora":
        return "T4" if b <= 3.5 else ("L4" if b <= 9 else ("A100" if b <= 40 else "H100"))
    return "T4" if b <= 1.6 else ("L4" if b <= 4 else ("A100" if b <= 14 else "H100"))


def kaggle_fits(model: str, mode: str) -> tuple[bool, str]:
    """Kaggle = T4x2 (2x16GB, 29GB total, no NVLink) or P100 16GB. Conservative fit rule."""
    b = model_size_b(model)
    if mode == "full" and b > 1.0:
        return False, f"full-parameter {b}B does not fit 2xT4"
    if mode == "qlora" and b > 14:
        return False, f"QLoRA {b}B does not fit 2xT4 with activations (>14B needs A100/H100)"
    if mode == "lora" and b > 3.5:
        return False, f"bf16/fp16 LoRA {b}B does not fit 2xT4 (use qlora)"
    return True, "fits T4x2"


# ----------------------------------------------------------------------------------------------- Colab

class ColabProvider:
    name = "colab"

    def __init__(self, runner=None, min_units: float = 1.0, cli: str | None = None, deep_probe: bool = False):
        self.r = runner or SubprocessRunner()
        self.min_units = min_units
        self.cli = cli or find_cli("colab", "LOCALRL_COLAB", ["~/.local/share/uv/tools/google-colab-cli/bin/colab"]) or "colab"
        self.deep = deep_probe          # deep probe launches a tiny GPU VM (consumes units): off unless asked

    def probe(self, cfg: dict, est_hours: float = 1.0) -> Probe:
        from local_rl.hybrid.backend import PRESETS
        b = PRESETS[cfg["preset"]]
        gpu = colab_gpu_for(b.model, b.mode)
        u = self.r.run([self.cli, "usage"], timeout=60)
        if u.rc != 0:
            return Probe("colab", False, f"`colab usage` failed (rc={u.rc}): {u.out.strip()[:200]}", gpu,
                         needs="Colab auth: run `colab` once interactively to sign in with the Google account")
        m = re.search(r"balance:\s*([0-9.]+)", u.out)
        rate = re.search(r"rate:\s*([0-9.]+)", u.out)
        if not m:
            return Probe("colab", False, f"cannot parse `colab usage` output: {u.out.strip()[:120]!r}", gpu)
        bal = float(m.group(1))
        detail = {"balance_units": bal, "usage_rate_per_hr": float(rate.group(1)) if rate else None, "gpu_requested": gpu}
        if bal < self.min_units:
            return Probe("colab", False, f"balance {bal:.2f} compute units < {self.min_units} needed for {gpu}", gpu,
                         needs="Colab compute units (buy units or a Colab Pro/Pro+ plan)", detail=detail)
        s = self.r.run([self.cli, "sessions"], timeout=60)
        detail["sessions"] = s.out.strip()[:200]
        if self.deep:
            code = "import subprocess;print(subprocess.check_output(['nvidia-smi','-L']).decode())"
            path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "localrl_connect_probe.py")
            open(path, "w").write(code)
            c = self.r.run([self.cli, "run", "--gpu", gpu, "--timeout", "180", path], timeout=300)
            detail["connect_test"] = c.out.strip()[-200:]
            if c.rc != 0 or "GPU" not in c.out:
                return Probe("colab", False, f"runtime connect test failed for {gpu} (rc={c.rc})", gpu, detail=detail)
        return Probe("colab", True, f"balance {bal:.2f} units, {gpu} requested", gpu, detail=detail)

    def run(self, job_path: str, cfg: dict, workdir: str, timeout_s: int = 3600) -> RunOutcome:
        from local_rl.hybrid.backend import PRESETS
        b = PRESETS[cfg["preset"]]
        gpu = colab_gpu_for(b.model, b.mode)
        session = f"localrl-{int(time.time())}"
        log_path = os.path.join(workdir, "colab.log")
        # --timeout is "seconds without output"; pip/model download are quiet, so keep it generous
        res = self.r.run([self.cli, "run", "--gpu", gpu, "--session", session, "--timeout", "900", job_path],
                         timeout=timeout_s, log_path=log_path)
        left = self.r.run([self.cli, "sessions"], timeout=60)
        if session in left.out:                         # only ever stop the session we created
            self.r.run([self.cli, "stop", "-s", session], timeout=60)
        started = "extracted repo to" in res.out
        art = parse_stdout_artifact(res.out)
        return RunOutcome("colab", started, parse_exit(res.out, res.rc), res.out, art, {"gpu": gpu, "session": session})


def parse_stdout_artifact(text: str) -> bytes | None:
    import base64
    lines = text.splitlines()
    try:
        i, j = lines.index("LOCALRL_ARTIFACT_BEGIN"), lines.index("LOCALRL_ARTIFACT_END")
    except ValueError:
        return None
    return base64.b64decode("".join(lines[i + 1:j]))


def flatten_kernel_log(text: str) -> str:
    """Kaggle `kernels output` writes a JSON array of {stream_name,time,data}; Colab logs are plain text."""
    s = text.strip()
    if s.startswith("["):
        try:
            events = json.loads(s)
        except json.JSONDecodeError:
            return text
        if isinstance(events, list) and events and isinstance(events[0], dict) and "data" in events[0]:
            return "".join(str(e.get("data") or "") for e in events)
    return text


def parse_exit(text: str, default: int) -> int:
    m = re.findall(r"LOCALRL_EXIT (\{.*\})", flatten_kernel_log(text))
    return json.loads(m[-1])["rc"] if m else (default or 1)


# ----------------------------------------------------------------------------------------------- Kaggle

TERMINAL = ("complete", "error", "cancel", "failed")


class KaggleProvider:
    name = "kaggle"

    def __init__(self, runner=None, cli: str | None = None, min_gpu_hours: float = 1.0, sleep=time.sleep, poll_s: int = 60):
        self.r = runner or SubprocessRunner()
        self.cli = cli or find_cli("kaggle", "LOCALRL_KAGGLE", [os.path.join(os.path.dirname(os.sys.executable), "kaggle")]) or "kaggle"
        self.min_h, self.sleep, self.poll_s = min_gpu_hours, sleep, poll_s

    @staticmethod
    def credentials_present() -> bool:
        """Existence only. We never open these files."""
        h = os.path.expanduser("~/.kaggle")
        return bool(os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
                    or os.path.exists(os.path.join(h, "access_token")) or os.path.exists(os.path.join(h, "kaggle.json")))

    NEEDS = ("Kaggle API token: create at https://www.kaggle.com/settings/api (\"Generate New Token\"), then set env "
             "KAGGLE_API_TOKEN or save it to ~/.kaggle/access_token (or run `kaggle auth login`). The account also needs "
             "phone verification to enable GPU + Internet in notebooks")

    def probe(self, cfg: dict, est_hours: float = 1.0) -> Probe:
        from local_rl.hybrid.backend import PRESETS
        b = PRESETS[cfg["preset"]]
        ok, why = kaggle_fits(b.model, b.mode)
        if not ok:
            return Probe("kaggle", False, why, "T4x2")
        r = self.r.run([self.cli, "quota", "-v"], timeout=60)
        if r.rc != 0:
            auth = "auth" in r.out.lower() or not self.credentials_present()
            return Probe("kaggle", False, ("not authenticated: " if auth else "`kaggle quota` failed: ") + r.out.strip()[:160], "T4x2",
                         needs=self.NEEDS if auth else None, detail={"credentials_present": self.credentials_present()})
        rows = list(csv.DictReader(io.StringIO(r.out)))
        gpu = [x for x in rows if "gpu" in (x.get("resource") or "").lower()]
        detail = {"quota_rows": rows}
        if not gpu:
            return Probe("kaggle", True, "authenticated; no GPU quota row reported (unknown, will try)", "T4x2", detail=detail)
        rem = float(re.sub(r"[^0-9.]", "", str(gpu[0].get("remaining") or "0")) or 0)  # CLI may print "30.00h"
        detail["gpu_remaining_h"] = rem
        detail["refresh_at"] = gpu[0].get("refreshAt")
        need = max(self.min_h, float(est_hours))
        if rem < need:
            return Probe("kaggle", False,
                         f"GPU weekly quota too low ({rem:.1f}h left, need {need:.1f}h, refreshes {gpu[0].get('refreshAt')})",
                         "T4x2", detail=detail)
        return Probe("kaggle", True, f"GPU quota {rem:.1f}h remaining (need {need:.1f}h)", "T4x2", detail=detail)

    def _username(self) -> str | None:
        u = os.environ.get("LOCALRL_KAGGLE_USER") or os.environ.get("KAGGLE_USERNAME")
        if u:
            return u
        r = self.r.run([self.cli, "config", "view"], timeout=30)        # CLI prints username/paths, parse that line only
        m = re.search(r"username:\s*(\S+)", r.out)
        return m.group(1) if m else None

    def run(self, job_path: str, cfg: dict, workdir: str, timeout_s: int = 12 * 3600) -> RunOutcome:
        user = self._username()
        if not user:
            return RunOutcome("kaggle", False, 1, "cannot determine Kaggle username (set LOCALRL_KAGGLE_USER)")
        slug = f"localrl-{int(time.time())}"
        kdir = os.path.join(workdir, "kaggle-kernel")
        os.makedirs(kdir, exist_ok=True)
        with open(job_path) as f, open(os.path.join(kdir, "script.py"), "w") as g:
            g.write(f.read())
        meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "script.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4",   # = T4 x2. Omitting it gives P100, which current PyTorch wheels no longer support
                "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
        json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=1)
        # `-t` is Kaggle's official kernel wall cap (seconds); this is what actually stops the GPU billing.
        push = self.r.run([self.cli, "kernels", "push", "-p", kdir, "-t", str(int(timeout_s))], timeout=300)
        if push.rc != 0 or "error" in push.out.lower():
            return RunOutcome("kaggle", False, push.rc or 1, push.out, detail={"stage": "push"})
        ref = f"{user}/{slug}"
        t0, status = time.time(), ""
        while time.time() - t0 < timeout_s:
            st = self.r.run([self.cli, "kernels", "status", ref], timeout=60)
            status = st.out.lower()
            if any(t in status for t in TERMINAL):
                break
            self.sleep(self.poll_s)
        else:
            return RunOutcome("kaggle", True, 124, f"timeout waiting for {ref}", detail={"ref": ref})
        odir = os.path.join(workdir, "kaggle-output")
        os.makedirs(odir, exist_ok=True)
        self.r.run([self.cli, "kernels", "output", ref, "-p", odir], timeout=1800)
        art = None
        p = os.path.join(odir, ARTIFACT)
        if os.path.exists(p):
            art = open(p, "rb").read()
        log = ""
        for f in os.listdir(odir):
            if f.endswith(".log"):
                log += open(os.path.join(odir, f), errors="replace").read()
        log = flatten_kernel_log(log)
        started = "extracted repo to" in log or art is not None or "complete" in status
        rc = parse_exit(log, 0 if "complete" in status else 1)
        return RunOutcome("kaggle", started, rc, log, art, {"ref": ref, "final_status": status.strip()[:80], "gpu": "T4x2"})
