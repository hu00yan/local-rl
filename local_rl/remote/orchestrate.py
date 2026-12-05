"""`remote run`: probe -> pick backend (Colab first, Kaggle fallback) -> pack -> run -> pull back -> ingest into the edit log.

Results come back in exactly the loop's own on-disk layout (accepted/<id>/, rounds/<id>/decision.json, edit_log.jsonl),
so ingesting = merging those files into the local out_dir. A local `scripts/run_hybrid.py --out <same dir>` then treats the
remote decisions as already-committed steps and continues from the last accepted remote checkpoint (same gate, same log).
The gate itself ran remotely, in the same EditLoop code, on the same task seeds; held-out was never in it.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
import time

from .jobpack import build_job
from .providers import ColabProvider, KaggleProvider, Probe, RunOutcome


def probe_all(cfg: dict, providers: list, est_hours: float = 1.0) -> list[Probe]:
    return [p.probe(cfg, est_hours) for p in providers]


def choose_order(probes: list[Probe], prefer: str = "auto") -> list[str]:
    """Backends to try, in order. auto = Colab then Kaggle; only available ones; a forced backend never falls back."""
    if prefer in ("colab", "kaggle"):
        return [prefer] if any(p.backend == prefer and p.available for p in probes) else []
    return [p.backend for p in sorted(probes, key=lambda p: ["colab", "kaggle"].index(p.backend)) if p.available]


def ingest(artifact: bytes, out_dir: str) -> dict:
    """Merge a remote run's artifact into the local loop dir. Idempotent: an edit already decided locally is kept as is."""
    tmp = out_dir.rstrip("/") + ".ingest-tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with tarfile.open(fileobj=io.BytesIO(artifact), mode="r:gz") as t:
        t.extractall(tmp, filter="data")
    remote_log = []
    lp = os.path.join(tmp, "edit_log.jsonl")
    if os.path.exists(lp):
        remote_log = [json.loads(l) for l in open(lp) if l.strip()]
    problems, merged, kept = [], [], []
    for r in remote_log:
        eid = r["edit_id"]
        if r.get("accepted") and not os.path.exists(os.path.join(tmp, "accepted", eid, "trainable.safetensors")):
            problems.append(f"{eid}: accepted in log but weights missing from artifact (too big for inline return?)")
    os.makedirs(out_dir, exist_ok=True)
    for sub in ("accepted", "rounds"):
        src = os.path.join(tmp, sub)
        if not os.path.isdir(src):
            continue
        for name in sorted(os.listdir(src)):
            dst = os.path.join(out_dir, sub, name)
            if os.path.exists(dst):
                kept.append(f"{sub}/{name}")
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copytree(os.path.join(src, name), dst)
            merged.append(f"{sub}/{name}")
    have = set()
    ll = os.path.join(out_dir, "edit_log.jsonl")
    if os.path.exists(ll):
        have = {json.loads(l)["edit_id"] for l in open(ll) if l.strip()}
    with open(ll, "a") as f:
        for r in remote_log:
            if r["edit_id"] not in have:
                f.write(json.dumps(r) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    return {"merged": merged, "kept_local": kept, "edits": [(r["edit_id"], r["accepted"]) for r in remote_log], "problems": problems}


def run_remote(cfg: dict, out_dir: str, providers: list | None = None, prefer: str = "auto", fallback_on_failure: bool = False,
               est_hours: float = 1.0, dry_run: bool = False) -> dict:
    """Returns a report dict (also appended to <out_dir>/remote_runs.jsonl)."""
    os.makedirs(out_dir, exist_ok=True)
    providers = providers or [ColabProvider(), KaggleProvider()]
    probes = probe_all(cfg, providers, est_hours)
    order = choose_order(probes, prefer)
    rep = {"ts": time.strftime("%Y-%m-%d %H:%M:%S %z"), "probes": [p.__dict__ for p in probes], "order": order, "attempts": []}
    if not order:
        needs = [p.needs for p in probes if p.needs and (prefer in ("auto", p.backend))]
        rep.update(ok=False, error="no remote GPU backend available", needs=needs)
        _ledger(out_dir, rep)
        return rep
    wd = os.path.join(out_dir, "remote")
    os.makedirs(wd, exist_ok=True)
    timeout_s = max(60, int(float(est_hours) * 3600))
    cfg = dict(cfg)
    cfg["remote_wall_s"] = timeout_s          # job watchdog packs a few minutes before this hard cap
    job = build_job(cfg, os.path.join(wd, "job.py"))
    rep["job"] = job
    rep["timeout_s"] = timeout_s
    if dry_run:
        rep.update(ok=True, dry_run=True)
        return rep
    by_name = {p.name: p for p in providers}
    for name in order:
        t0 = time.time()
        o: RunOutcome = by_name[name].run(job["path"], cfg, wd, timeout_s=timeout_s)
        rep["attempts"].append({"backend": name, "started": o.started, "rc": o.rc, "wall_s": round(time.time() - t0, 1), **o.detail})
        if o.artifact:
            rep["ingest"] = ingest(o.artifact, out_dir)
        if o.started and o.rc == 0:
            rep.update(ok=True, backend=name)
            break
        if not o.started or fallback_on_failure:
            continue                     # never started (or user opted in): try the next backend
        rep.update(ok=False, backend=name, error=f"job started on {name} but failed (rc={o.rc}); partial results ingested; "
                   "re-run to resume (the loop is idempotent) or pass --fallback-on-failure")
        break
    else:
        rep.update(ok=False, error="all candidate backends failed to start or finish")
    _ledger(out_dir, rep)
    return rep


def _ledger(out_dir: str, rep: dict) -> None:
    with open(os.path.join(out_dir, "remote_runs.jsonl"), "a") as f:
        f.write(json.dumps(rep, default=str) + "\n")
