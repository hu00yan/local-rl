"""Remote path tests: probe logic, Colab->Kaggle fallback, job packing, ingest into the loop. All with a fake CLI runner."""
import io
import json
import os
import py_compile
import sys
import tarfile

import pytest

from local_rl.remote.jobpack import build_job
from local_rl.remote.orchestrate import choose_order, ingest, run_remote
from local_rl.remote.providers import (ColabProvider, KaggleProvider, Probe, RunOutcome, colab_gpu_for, kaggle_fits,
                                       flatten_kernel_log, model_size_b, parse_exit, parse_stdout_artifact)
from local_rl.remote.runner import Res

CFG = {"preset": "gpu-7b-qlora", "out": "x", "init": ""}


class FakeRunner:
    """Maps a command-prefix to a canned Res; records every call."""
    def __init__(self, table):
        self.table, self.calls = table, []

    def run(self, cmd, timeout=None, log_path=None, env=None):
        self.calls.append(list(cmd))
        key = " ".join(cmd[1:])
        for k, v in self.table.items():
            if key.startswith(k):
                v = v(cmd) if callable(v) else v
                if log_path:
                    open(log_path, "w").write(v.out)
                return v
        return Res(0, "")


def test_model_size_and_gpu_choice():
    assert model_size_b("Qwen/Qwen2.5-7B-Instruct") == 7 and model_size_b("Qwen/Qwen2.5-0.5B-Instruct") == 0.5
    assert model_size_b("Qwen/Qwen2.5-1.5B-Instruct") == 1.5 and model_size_b("Qwen/Qwen2.5-32B-Instruct") == 32
    assert colab_gpu_for("x-1.5B", "lora") == "T4" and colab_gpu_for("x-7B", "qlora") == "L4"
    assert colab_gpu_for("x-32B", "qlora") == "A100" and colab_gpu_for("x-7B", "full") == "H100"
    assert kaggle_fits("x-7B", "qlora")[0] and not kaggle_fits("x-32B", "qlora")[0] and not kaggle_fits("x-7B", "full")[0]


def test_colab_probe_balance(monkeypatch):
    low = FakeRunner({"usage": Res(0, "Current balance: 0.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n")})
    p = ColabProvider(low, cli="colab").probe(CFG)
    assert not p.available and "0.00" in p.reason and "compute units" in p.needs
    ok = FakeRunner({"usage": Res(0, "Current balance: 42.50 compute units\nUsage rate: 1.76/hr\n"), "sessions": Res(0, "none")})
    p = ColabProvider(ok, cli="colab").probe(CFG)
    assert p.available and p.gpu == "L4" and p.detail["balance_units"] == 42.5
    assert not any(c[1] == "run" for c in ok.calls)                         # shallow probe never launches a VM
    bad = FakeRunner({"usage": Res(1, "not logged in")})
    p = ColabProvider(bad, cli="colab").probe(CFG)
    assert not p.available and "sign in" in p.needs
    garbage = FakeRunner({"usage": Res(0, "???")})
    assert not ColabProvider(garbage, cli="colab").probe(CFG).available


def test_colab_deep_probe_runs_tiny_gpu_job_only_when_balance_ok():
    r = FakeRunner({"usage": Res(0, "Current balance: 9.0 compute units\n"), "sessions": Res(0, ""), "run": Res(0, "GPU 0: NVIDIA L4")})
    p = ColabProvider(r, cli="colab", deep_probe=True).probe(CFG)
    assert p.available and any(c[1] == "run" for c in r.calls)
    r0 = FakeRunner({"usage": Res(0, "Current balance: 0.0 compute units\n")})
    assert not ColabProvider(r0, cli="colab", deep_probe=True).probe(CFG).available and not any(c[1] == "run" for c in r0.calls)
    rf = FakeRunner({"usage": Res(0, "Current balance: 9.0 compute units\n"), "sessions": Res(0, ""), "run": Res(1, "no runtime")})
    assert not ColabProvider(rf, cli="colab", deep_probe=True).probe(CFG).available


QUOTA = "resource,used,remaining,total,refreshAt\ngpu,10.0,20.0,30,2026-12-06T00:00:00Z\ntpu,0,20,20,2026-12-06T00:00:00Z\n"


def test_kaggle_probe(monkeypatch):
    for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", "/nonexistent")
    noauth = FakeRunner({"quota": Res(1, "Authentication required to call the Kaggle API.")})
    p = KaggleProvider(noauth, cli="kaggle").probe(CFG)
    assert not p.available and "KAGGLE_API_TOKEN" in p.needs and p.detail["credentials_present"] is False
    ok = FakeRunner({"quota": Res(0, QUOTA)})
    p = KaggleProvider(ok, cli="kaggle").probe(CFG)
    assert p.available and p.detail["gpu_remaining_h"] == 20.0 and p.gpu == "T4x2"
    empty = FakeRunner({"quota": Res(0, QUOTA.replace("gpu,10.0,20.0", "gpu,30.0,0.0"))})
    p = KaggleProvider(empty, cli="kaggle").probe(CFG)
    assert not p.available and "too low" in p.reason and "2026-12-06" in p.reason        # weekly quota check
    suffixed = FakeRunner({"quota": Res(0, "resource,used,remaining,total,refreshAt\ngpu,0.00h,30.00h,30.00h,2026-12-05T00:00:00Z\n")})
    p = KaggleProvider(suffixed, cli="kaggle").probe(CFG, 2.0)
    assert p.available and p.detail["gpu_remaining_h"] == 30.0
    short = FakeRunner({"quota": Res(0, "resource,used,remaining,total,refreshAt\ngpu,28.5h,1.50h,30.00h,2026-12-06T00:00:00Z\n")})
    p = KaggleProvider(short, cli="kaggle").probe(CFG, 2.0)
    assert not p.available and "need 2.0h" in p.reason and p.detail["gpu_remaining_h"] == 1.5
    big = {**CFG, "preset": "gpu-32b-qlora"}
    p = KaggleProvider(ok, cli="kaggle").probe(big)
    assert not p.available and "A100" in p.reason and not ok.calls[1:]                      # too big: skipped without calling the API


def test_choose_order_colab_first_then_kaggle():
    P = lambda b, a: Probe(b, a, "")
    assert choose_order([P("kaggle", True), P("colab", True)]) == ["colab", "kaggle"]
    assert choose_order([P("kaggle", True), P("colab", False)]) == ["kaggle"]
    assert choose_order([P("kaggle", False), P("colab", False)]) == []
    assert choose_order([P("kaggle", True), P("colab", True)], "kaggle") == ["kaggle"]
    assert choose_order([P("kaggle", True), P("colab", False)], "colab") == []             # forced backend never falls back


class _Prov:
    def __init__(self, name, probe, outcome):
        self.name, self._p, self._o, self.ran = name, probe, outcome, 0

    def probe(self, cfg, h=1.0):
        return self._p

    def run(self, job, cfg, wd, timeout_s=None):
        self.ran += 1
        return self._o


def _artifact(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for n, c in files.items():
            b = c.encode()
            ti = tarfile.TarInfo(n); ti.size = len(b)
            t.addfile(ti, io.BytesIO(b))
    return buf.getvalue()


ART = _artifact({"edit_log.jsonl": json.dumps({"edit_id": "00-a", "accepted": True}) + "\n",
                 "accepted/00-a/trainable.safetensors": "w", "rounds/00-a/decision.json": "{}"})


@pytest.fixture
def stub_job(monkeypatch):
    monkeypatch.setattr("local_rl.remote.orchestrate.build_job", lambda cfg, p, **k: (open(p, "w").write("#"), {"path": p, "rev": "t", "size_mb": 0})[1])


def test_falls_back_to_kaggle_when_colab_runtime_never_starts(tmp_path, stub_job):
    colab = _Prov("colab", Probe("colab", True, "ok"), RunOutcome("colab", False, 1, "runtime unavailable"))
    kag = _Prov("kaggle", Probe("kaggle", True, "ok"), RunOutcome("kaggle", True, 0, "", ART, {"gpu": "T4x2"}))
    rep = run_remote(CFG, str(tmp_path), [colab, kag])
    assert rep["ok"] and rep["backend"] == "kaggle" and [a["backend"] for a in rep["attempts"]] == ["colab", "kaggle"]
    assert rep["ingest"]["edits"] == [("00-a", True)]
    assert os.path.exists(tmp_path / "accepted" / "00-a" / "trainable.safetensors")
    assert len(open(tmp_path / "remote_runs.jsonl").read().splitlines()) == 1


def test_kaggle_used_directly_when_colab_unavailable_and_colab_never_run(tmp_path, stub_job):
    colab = _Prov("colab", Probe("colab", False, "balance 0.00"), RunOutcome("colab", True, 0))
    kag = _Prov("kaggle", Probe("kaggle", True, "ok"), RunOutcome("kaggle", True, 0, "", ART))
    rep = run_remote(CFG, str(tmp_path), [colab, kag])
    assert rep["ok"] and colab.ran == 0 and kag.ran == 1


def test_no_backend_reports_exact_credentials_and_runs_nothing(tmp_path, stub_job):
    colab = _Prov("colab", Probe("colab", False, "balance 0.00", needs="Colab compute units"), None)
    kag = _Prov("kaggle", Probe("kaggle", False, "not authenticated", needs="Kaggle API token"), None)
    rep = run_remote(CFG, str(tmp_path), [colab, kag])
    assert not rep["ok"] and rep["needs"] == ["Colab compute units", "Kaggle API token"] and colab.ran == kag.ran == 0


def test_started_but_failed_does_not_silently_rerun_elsewhere(tmp_path, stub_job):
    colab = _Prov("colab", Probe("colab", True, "ok"), RunOutcome("colab", True, 3, "boom", ART))
    kag = _Prov("kaggle", Probe("kaggle", True, "ok"), RunOutcome("kaggle", True, 0, "", ART))
    rep = run_remote(CFG, str(tmp_path), [colab, kag])
    assert not rep["ok"] and kag.ran == 0 and "ingested" in rep["error"]                    # partial results kept, no double spend
    rep2 = run_remote(CFG, str(tmp_path / "b"), [colab, kag], fallback_on_failure=True)
    assert rep2["ok"] and kag.ran == 1


def test_ingest_is_idempotent_and_keeps_local_decisions(tmp_path):
    a = ingest(ART, str(tmp_path))
    assert "accepted/00-a" in a["merged"] and not a["problems"]
    (tmp_path / "accepted" / "00-a" / "trainable.safetensors").write_text("LOCAL")
    b = ingest(ART, str(tmp_path))
    assert b["merged"] == [] and "accepted/00-a" in b["kept_local"]
    assert (tmp_path / "accepted" / "00-a" / "trainable.safetensors").read_text() == "LOCAL"
    assert len(open(tmp_path / "edit_log.jsonl").read().splitlines()) == 1
    bad = ingest(_artifact({"edit_log.jsonl": json.dumps({"edit_id": "01-b", "accepted": True}) + "\n"}), str(tmp_path / "c"))
    assert "weights missing" in bad["problems"][0]


def test_kaggle_run_pushes_polls_and_pulls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALRL_KAGGLE_USER", "alice")
    job = tmp_path / "job.py"; job.write_text("print(1)")
    states = iter(["Status: running", "Status: running", "Status: complete"])

    def output(cmd):
        d = cmd[cmd.index("-p") + 1]
        open(os.path.join(d, "localrl_artifact.tar.gz"), "wb").write(ART)
        open(os.path.join(d, "k.log"), "w").write('extracted repo to /x\nLOCALRL_EXIT {"rc": 0, "wall_s": 5}\n')
        return Res(0, "")
    r = FakeRunner({"kernels push": Res(0, "Kernel version 1 successfully pushed"), "kernels status": lambda c: Res(0, next(states)),
                    "kernels output": output})
    slept = []
    o = KaggleProvider(r, cli="kaggle", sleep=slept.append, poll_s=7).run(str(job), CFG, str(tmp_path), timeout_s=7200)
    assert o.started and o.rc == 0 and o.artifact == ART and len(slept) == 2 and slept[0] == 7
    push = next(c for c in r.calls if c[1:3] == ["kernels", "push"])
    assert push[push.index("-t") + 1] == "7200"
    meta = json.load(open(tmp_path / "kaggle-kernel" / "kernel-metadata.json"))
    assert meta["enable_gpu"] and meta["enable_internet"] and meta["machine_shape"] == "NvidiaTeslaT4" and meta["id"].startswith("alice/")
    failed = FakeRunner({"kernels push": Res(1, "403 Forbidden: phone verification required")})
    o = KaggleProvider(failed, cli="kaggle").run(str(job), CFG, str(tmp_path / "f"))
    assert not o.started                                                                    # push failure -> fallback-eligible



def test_parse_exit_reads_kaggle_json_array_logs():
    raw = """LOCALRL_EXIT {"rc": 3, "wall_s": 1}\n"""
    assert parse_exit(raw, 1) == 3
    kaggle = (
        '[{"stream_name":"stdout","time":1.0,"data":"extracted repo to /x\\n"}'
        ',{"stream_name":"stdout","time":2.0,"data":"LOCALRL_EXIT {\\"rc\\": 0, \\"wall_s\\": 12.5}\\n"}]'
    )
    assert "extracted repo to /x" in flatten_kernel_log(kaggle)
    assert parse_exit(kaggle, 1) == 0
    assert parse_exit("no marker", 7) == 7


def test_colab_run_parses_stdout_artifact_and_stops_only_its_session(tmp_path):
    import base64
    b64 = base64.b64encode(ART).decode()
    out = f'extracted repo to /w\nLOCALRL_ARTIFACT_BEGIN\n{b64}\nLOCALRL_ARTIFACT_END\nLOCALRL_EXIT {{"rc": 0, "wall_s": 3}}\n'
    seen = {}

    def run(cmd):
        seen["s"] = cmd[cmd.index("--session") + 1]
        return Res(0, out)
    r = FakeRunner({"run": run, "sessions": lambda c: Res(0, f"{seen['s']}  T4\nother-user-session  L4"), "stop": Res(0, "")})
    o = ColabProvider(r, cli="colab").run(str(tmp_path / "j.py"), CFG, str(tmp_path))
    assert o.started and o.rc == 0 and o.artifact == ART
    stops = [c for c in r.calls if c[1] == "stop"]
    assert len(stops) == 1 and stops[0][-1] == seen["s"]
    assert parse_stdout_artifact("nothing") is None


def test_build_job_compiles_and_embeds_config(tmp_path):
    info = build_job({**CFG, "init": ""}, str(tmp_path / "job.py"))
    py_compile.compile(info["path"], doraise=True)
    src = open(info["path"]).read()
    assert "gpu-7b-qlora" in src and "bitsandbytes" in src and "run_hybrid.py" in src
    big = tmp_path / "init"; big.mkdir(); (big / "adapter_model.safetensors").write_bytes(b"0" * (2 * 2**20))
    with pytest.raises(ValueError, match="inline limit"):
        build_job({**CFG, "init": str(big)}, str(tmp_path / "j2.py"), max_inline_mb=1)


def test_ingested_remote_run_is_continued_by_local_loop_without_redoing_edits(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, os.path.dirname(__file__))
    import test_hybrid as H
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(H.MODEL, local_files_only=True)
    except Exception:
        pytest.skip("tokenizer not cached")
    remote, local = tmp_path / "remote", tmp_path / "local"
    be, steps, old, ev = H._mk(tok, str(remote))
    rl = H.EditLoop(be, steps, old, H.LoopConfig(out_dir=str(remote)), eval_fn=ev)
    rl.run(until=2)                                                  # the remote GPU got through two edits, then died
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:                # exactly what the job returns (no cand/ dirs)
        for d, _, fs in os.walk(remote):
            for f in fs:
                p = os.path.join(d, f)
                if os.sep + "cand" + os.sep not in p:
                    t.add(p, arcname=os.path.relpath(p, remote))
    ingest(buf.getvalue(), str(local))
    be2, steps2, old2, ev2 = H._mk(tok, str(local))
    ll = H.EditLoop(be2, steps2, old2, H.LoopConfig(out_dir=str(local)), eval_fn=ev2)
    log = ll.run()                                                   # local box finishes the remaining edits through the same gate
    assert [r["edit_id"] for r in log] == ["00-s0", "01-s1", "02-s2", "03-s3"] and [r["accepted"] for r in log] == [True, False, False, True]
    assert log[:2] == rl.log()[:2]                                   # remote decisions kept verbatim, not re-decided
