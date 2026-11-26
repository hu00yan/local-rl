"""Held-out / generated tasks stay out of the train set; scripted solutions work; process reward is format-agnostic."""
from local_rl.algos import REGISTRY, ScriptedPolicy, run_episode
from local_rl.algos.rollout import RolloutWorker
from local_rl.env import CodingEnv
from local_rl.env.tasks import ALL_TASKS, HELDOUT, TRAIN_TASK_IDS, generate_tasks
from local_rl.llm.policy import GenOutput
from local_rl.schema import Action


def test_heldout_disjoint_from_train():
    assert TRAIN_TASK_IDS == frozenset(ALL_TASKS)
    overlap = TRAIN_TASK_IDS & frozenset(HELDOUT)
    assert not overlap, overlap
    assert len(HELDOUT) == 10


def test_generated_disjoint_and_deterministic():
    a = generate_tasks(10, seed=0)
    b = generate_tasks(10, seed=0)
    c = generate_tasks(10, seed=1)
    assert list(a) == list(b)
    assert [t.prompt for t in a.values()] == [t.prompt for t in b.values()]
    assert set(a) != set(c)
    assert set(a).isdisjoint(TRAIN_TASK_IDS) and set(a).isdisjoint(HELDOUT)
    assert set(c).isdisjoint(TRAIN_TASK_IDS | set(HELDOUT) | set(a))


def test_scripted_solves_heldout_and_generated():
    for pool in (HELDOUT, generate_tasks(10, seed=0)):
        for task in pool.values():
            env = CodingEnv(task)
            try:
                _ep, _tr, res = run_episode(env, REGISTRY["noop"](ScriptedPolicy()))
            finally:
                env.close()
            assert res["success"], (task.id, res)


def test_heldout_submit_alone_fails():
    for task in HELDOUT.values():
        env = CodingEnv(task)
        env.reset()
        _, r, term, _, info = env.step(Action(type="submit"))
        env.close()
        assert term and not info["success"] and r < 0.5, task.id


class _ScriptedGen:
    """Policy surface for RolloutWorker: emits pre-canned action texts (possibly ill-formed)."""
    version = 0

    def __init__(self, texts):
        self.texts = list(texts)
        self.i = 0

    def generate_batch(self, prompts):
        out = []
        for _ in prompts:
            text = self.texts[min(self.i, len(self.texts) - 1)]
            self.i += 1
            out.append(GenOutput(prompt_ids=[1], completion_ids=[2], text=text, meta={}))
        return out


def test_process_reward_for_mid_episode_solve_ignores_format():
    # Ill-formed but parseable bash (no <action> wrapper) that actually creates the file.
    pol = _ScriptedGen(['```bash\ntouch done.txt\n```', '<action>{"type":"submit"}</action>'])
    w = RolloutWorker(pol, group_size=1, max_steps=3, format_reward=0.0, process_solved=0.4, process_delta=0.05)
    g = w.rollout_group(ALL_TASKS["touch_done"])
    t = g.trajs[0]
    assert t.success
    assert t.turns[0].format_ok is False  # fenced bash, not strict <action> JSON
    # file appeared mid-episode (delta) and verifier passed mid-episode (solved), then submit
    assert t.reward >= 1.0 + 0.4 + 0.05 - 0.03  # env +1, two step penalties, process bonuses
    assert t.reward > t.env_return  # process signal added something format-agnostic


def test_process_reward_zero_when_disabled_and_format_only_does_not_solve():
    # Well-formed actions that do nothing useful.
    pol = _ScriptedGen(['<action>{"type":"bash","command":"true"}</action>',
                        '<action>{"type":"submit"}</action>'])
    w = RolloutWorker(pol, group_size=1, max_steps=3, format_reward=0.1, process_solved=0.4, process_delta=0.05)
    g = w.rollout_group(ALL_TASKS["touch_done"])
    t = g.trajs[0]
    assert not t.success
    assert all(tu.format_ok for tu in t.turns)
    # format reward only; no file change, no mid-episode solve
    assert abs(t.reward - (t.env_return + 0.1)) < 1e-9


def test_fix_tasks_cannot_be_gamed_by_overwriting_the_test():
    """Copying the buggy source over the visible test file must not count as solved."""
    from local_rl.env.tasks import TASKS, generate_tasks
    tasks = [TASKS["fix_add"], HELDOUT["fix_mul"], generate_tasks(10, 0)["gen_fix_0_6"]]
    for task in tasks:
        env = CodingEnv(task)
        env.reset()
        # whatever the visible test filename is, overwrite every .py test-looking file
        srcs = [p for p in env.sb.list_files() if p.endswith(".py") and not p.startswith("test_")]
        tests = [p for p in env.sb.list_files() if p.startswith("test_") or p.startswith("test/")]
        assert srcs and tests, (task.id, env.sb.list_files())
        env.step(Action(type="bash", command=f"cp {srcs[0]} {tests[0]}"))
        if not env.done:
            _, _, _, _, info = env.step(Action(type="submit"))
        else:
            info = {"success": False}
        env.close()
        assert not info["success"], f"{task.id} was gamed by overwriting {tests[0]}"
