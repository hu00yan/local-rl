import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_job_builds_and_runs_locally(tmp_path):
    job = tmp_path / "job.py"
    subprocess.check_call([sys.executable, os.path.join(ROOT, "colab", "build_job.py"), "--out", str(job)], cwd=ROOT)
    env = dict(os.environ, LOCALRL_JOB_LOCAL="1")
    p = subprocess.run([sys.executable, str(job), "--help"], capture_output=True, text=True, env=env, timeout=120)
    assert "extracted repo" in p.stdout and "--preset" in p.stdout
    assert "LOCALRL_ARTIFACT_BEGIN" in p.stdout and "LOCALRL_ARTIFACT_END" in p.stdout
