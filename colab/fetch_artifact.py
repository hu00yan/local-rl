#!/usr/bin/env python3
"""Unpack the run dir from a saved `colab run ... > job.log` transcript.
  python colab/fetch_artifact.py job.log runs/colab-1
"""
import base64, io, json, sys, tarfile

log, dest = sys.argv[1], sys.argv[2]
lines = open(log, encoding="utf-8", errors="replace").read().splitlines()
summ = [l for l in lines if l.startswith("LOCALRL_SUMMARY ")]
if summ:
    s = json.loads(summ[-1][len("LOCALRL_SUMMARY "):])
    print(json.dumps({k: s.get(k) for k in ("device", "train_s", "s_per_iter", "reward_curve", "eval", "checks", "cuda_max_mem_gb")}, indent=1))
try:
    i, j = lines.index("LOCALRL_ARTIFACT_BEGIN"), lines.index("LOCALRL_ARTIFACT_END")
except ValueError:
    sys.exit("no artifact block in log")
data = base64.b64decode("".join(lines[i + 1:j]))
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
    t.extractall(dest, filter="data")
print("extracted to", dest)
