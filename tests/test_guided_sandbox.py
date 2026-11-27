"""Sandbox stall guards, headless git, and LUFFY-style guided trajectories."""
import subprocess
import time

from local_rl.algos.grpo import GRPOConfig, GRPOTrainer
from local_rl.algos.rollout import RolloutWorker
from local_rl.env.sandbox import SubprocessSandbox
from local_rl.env.tasks import ALL_TASKS, HELDOUT, Task
from local_rl.llm.policy import GenOutput


def _orphans(tag: str) -> str:
    return subprocess.run(["pgrep", "-f", tag], capture_output=True, text=True).stdout.strip()


def test_timeout_kills_whole_process_group():
    sb = SubprocessSandbox(timeout_s=1)
    sb.reset()
    try:
        t = time.time()
        r = sb.exec("sleep 77.123 & sleep 77.124 | cat; wait")
        assert r.timed_out and r.exit_code == 124
        assert time.time() - t < 5
        time.sleep(0.2)
        assert not _orphans("sleep 77.12"), "background job survived the timeout"
        r = sb.exec("(sleep 77.125 &) ; echo quick")  # bash exits at once; the detached child must die too
        time.sleep(0.2)
        assert "quick" in r.output and not _orphans("sleep 77.125")
    finally:
        sb.close()


def test_headless_git_commit_works_and_editor_never_blocks():
    sb = SubprocessSandbox(timeout_s=5)
    sb.reset({"README.md": "# x\n"})
    try:
        t = time.time()
        assert sb.exec("git init -q && git commit --allow-empty").exit_code != 0  # editor=true -> empty msg abort
        assert time.time() - t < 3
        assert sb.exec("git add README.md && git commit -qm init").exit_code == 0
        assert sb.exec(ALL_TASKS["git_commit"].verify_cmd).exit_code == 0
    finally:
        sb.close()


class _Tok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 1000 + 1 for c in text]}


class _FailPolicy:
    """Always emits an action that cannot solve anything."""
    version = 0
    action_prefix = '<action>{"type": "'
    tok = _Tok()

    def prompt_ids(self, text):
        return [1, 2, 3]

    def generate_batch(self, prompts):
        return [GenOutput([1], [2], '<action>{"type": "bash", "command": "true"}</action>', {}) for _ in prompts]


def _worker(**kw):
    return RolloutWorker(_FailPolicy(), group_size=3, max_steps=4, format_reward=0.05,
                         sandbox_factory=lambda: SubprocessSandbox(timeout_s=5), **kw)


def test_guided_reference_solves_every_train_and_heldout_task():
    w = _worker(guide=True)
    for pool in (ALL_TASKS, HELDOUT):
        for t in pool.values():
            g = w.guided_trajectory(Task(**{**t.__dict__, "max_steps": min(t.max_steps, 4)}))
            assert g is not None and g.success and g.guided, t.id
            assert all(tu.text.startswith(_FailPolicy.action_prefix) for tu in g.turns)


def test_guided_only_when_group_fails_and_excluded_from_stats():
    g = _worker(guide=True).rollout_group(ALL_TASKS["count_lines"])
    assert g.meta.get("guided") and len(g.trajs) == 4 and g.trajs[-1].guided and g.trajs[-1].success
    assert _worker(guide=False).rollout_group(ALL_TASKS["count_lines"]).meta.get("guided") is None
    tr = GRPOTrainer.__new__(GRPOTrainer)
    tr.cfg = GRPOConfig()
    samples, stats = tr._samples([g])
    assert stats["success_rate"] == 0.0  # on-policy only
    assert samples and all(s["adv"] > 0 for s in samples)  # only the reference moves; failures are not pushed down
    assert len(samples) == len(g.trajs[-1].turns)


def test_non_string_write_content_is_an_error_not_a_crash():
    from local_rl.env import CodingEnv
    from local_rl.schema import Action
    env = CodingEnv(ALL_TASKS["touch_done"])
    env.reset()
    try:
        obs, r, *_ = env.step(Action(type="write_file", path="a.txt", content=42))
        assert obs.exit_code == 1 and r < 0
    finally:
        env.close()


def test_luffy_shaping_bounds_reference_gradient():
    import torch
    from local_rl.algos.grpo import policy_loss
    logp = torch.log(torch.tensor([[1e-4, 0.5]])).requires_grad_(True)
    mask = torch.ones(1, 2)
    adv = torch.tensor([1.0])
    plain, _ = policy_loss(logp, logp.detach(), adv, mask, 0.2, "dr_grpo", 1.0)
    g_plain, = torch.autograd.grad(plain, logp)
    shaped, _ = policy_loss(logp, logp.detach(), adv, mask, 0.2, "dr_grpo", 1.0,
                            offp=torch.tensor([True]), shaping_gamma=0.1)
    g_shaped, = torch.autograd.grad(shaped, logp)
    assert g_plain.abs().tolist()[0] == [1.0, 1.0]
    assert g_shaped.abs().max() <= 0.25 + 1e-6 and g_shaped[0, 0].abs() < 1e-2


def test_git_task_cannot_pass_via_a_parent_repo():
    """Regression: a repo in a parent dir (the shared /tmp) must neither be discovered nor satisfy a verifier."""
    import os
    sb = SubprocessSandbox(timeout_s=5)
    sb.reset({"README.md": "# x\n"})
    try:
        outer = os.path.dirname(sb.root)
        subprocess.run("git init -q && git -c safe.directory='*' commit -q --allow-empty -m init",
                       shell=True, cwd=outer, check=True, capture_output=True,
                       env={**os.environ, "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@b",
                            "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@b"})
        r = sb.exec("git config --global --add safe.directory '*'; git add README.md; git rev-parse --show-toplevel")
        assert r.exit_code != 0, r.output  # no repo found above the workspace
        assert sb.exec(ALL_TASKS["git_commit"].verify_cmd).exit_code != 0
        assert sb.exec("git init -q && git add README.md && git commit -qm init").exit_code == 0
        assert sb.exec(ALL_TASKS["git_commit"].verify_cmd).exit_code == 0
    finally:
        sb.close()
