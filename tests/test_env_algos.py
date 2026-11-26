import pytest

from local_rl.adapters import CooperativePolicy, CriticAdapter, ProposerAdapter, RerankerAdapter
from local_rl.adapters.base import FunctionModel
from local_rl.algos import REGISTRY, RandomPolicy, ScriptedPolicy, run_episode
from local_rl.env import CodingEnv, SubprocessSandbox, TASKS
from local_rl.env.textio import parse_action, render_observation
from local_rl.schema import Action


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_scripted_solves_every_task(task_id):
    env = CodingEnv(TASKS[task_id])
    try:
        ep, trans, res = run_episode(env, REGISTRY["noop"](ScriptedPolicy()))
    finally:
        env.close()
    assert res["success"], (task_id, [t.next_obs_text for t in trans])
    assert ep.outcome["success"] and any(e.kind == "reward" for e in ep.events)


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_unsolved_gets_no_success(task_id):
    env = CodingEnv(TASKS[task_id])
    env.reset()
    _, r, term, _, info = env.step(Action(type="submit"))
    env.close()
    assert term and not info["success"] and r < 0.5


def test_random_policy_runs_and_truncates():
    env = CodingEnv(TASKS["fix_add"])
    ep, trans, res = run_episode(env, REGISTRY["noop"](RandomPolicy(seed=1, p_submit=0.0)))
    env.close()
    assert res["steps"] == TASKS["fix_add"].max_steps and not res["success"]


def test_sandbox_isolation():
    sb = SubprocessSandbox(timeout_s=2)
    sb.reset({"a.txt": "x"})
    with pytest.raises(PermissionError):
        sb.write("../escape.txt", "no")
    r = sb.exec("env")
    assert "OPENAI_API_KEY" not in r.output and "LOCALRL_SANDBOX=1" in r.output
    assert sb.exec("sleep 5").timed_out
    sb.close()


def test_textio_parse():
    assert parse_action('<action>{"type":"bash","command":"ls"}</action>').command == "ls"
    assert parse_action('blah {"type":"read_file","path":"a"} blah').path == "a"
    assert parse_action("```bash\necho hi\n```").command == "echo hi"
    assert parse_action("no idea").type == "submit"


def test_cooperative_policy_with_reranker():
    model = FunctionModel(lambda p: '<action>{"type":"bash","command":"rm -rf /"}</action>'
                          if "suggestions" not in p else '<action>{"type":"submit"}</action>')
    pol = CooperativePolicy(model, n_samples=2, proposer=ProposerAdapter(), reranker=RerankerAdapter(CriticAdapter()))
    env = CodingEnv(TASKS["create_hello"])
    obs, _ = env.reset()
    a = pol.act(render_observation(obs), obs)
    env.close()
    assert a.type == "submit"
