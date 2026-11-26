import math
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from local_rl.algos.grpo import GRPOConfig, GRPOTrainer, compute_advantages, policy_loss, sequence_logprobs  # noqa: E402
from local_rl.algos.rollout import Group, RolloutQueue, Trajectory, Turn  # noqa: E402
from local_rl.env.tasks import CURRICULUM  # noqa: E402
from local_rl.env.textio import parse_action_strict  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    try:
        t = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:
        pytest.skip("tokenizer not cached (offline)")
    t.padding_side = "left"
    return t


def tiny_trainer(tok, seed=0, **kw):
    from local_rl.llm import LLMPolicy, make_tiny_model, set_seed
    torch.set_num_threads(2)
    set_seed(seed)
    model = make_tiny_model(tok, seed=seed)
    pol = LLMPolicy(model, tok, max_new_tokens=6, temperature=1.0)
    cfg = GRPOConfig(group_size=2, groups_per_iter=2, max_new_tokens=6, max_steps=1, micro_batch=2, lr=1e-2, seed=seed, **kw)
    return GRPOTrainer(pol, list(CURRICULUM.values())[:3], cfg), model


def force_rewards(groups, pattern=(1.0, 0.0)):
    for g in groups:
        for i, t in enumerate(g.trajs):
            t.reward = pattern[i % len(pattern)]
    return groups


def test_advantages():
    r = [1.0, 0.0, 0.0, 1.0]
    assert compute_advantages(r, "dr_grpo") == [0.5, -0.5, -0.5, 0.5]
    g = compute_advantages(r, "grpo")
    assert math.isclose(g[0], 0.5 / math.sqrt(1 / 3) / (1 + 1e-4 / math.sqrt(1 / 3)), rel_tol=1e-3)
    assert compute_advantages(r, "rloo") == pytest.approx([1 - 1 / 3, -2 / 3, -2 / 3, 1 - 1 / 3])
    assert compute_advantages([0.3, 0.3], "grpo") == [0.0, 0.0]


def test_policy_loss_clip_and_norm():
    logp = torch.zeros(2, 3, requires_grad=True)
    old = torch.zeros(2, 3)
    mask = torch.tensor([[1, 1, 1], [0, 0, 1.0]])
    adv = torch.tensor([1.0, -1.0])
    loss, _ = policy_loss(logp, old, adv, mask, 0.2, "dr_grpo", norm_const=2 * 3)
    loss.backward()
    # Dr.GRPO: every token gets the same weight A / (N * Tmax) regardless of sequence length
    assert torch.allclose(logp.grad, torch.tensor([[-1, -1, -1], [0, 0, 1.0]]) / 6)
    logp2 = torch.zeros(2, 3, requires_grad=True)
    loss2, _ = policy_loss(logp2, old, adv, mask, 0.2, "grpo", norm_const=2)
    loss2.backward()
    # GRPO: per-sequence mean -> the short sequence's single token gets 3x the weight (length bias)
    assert torch.allclose(logp2.grad, torch.tensor([[-1 / 3, -1 / 3, -1 / 3], [0, 0, 1.0]]) / 2)
    # clipping: ratio far above 1+eps with A>0 -> no gradient
    lp = torch.full((1, 1), 1.0, requires_grad=True)
    l3, st = policy_loss(lp, torch.zeros(1, 1), torch.tensor([1.0]), torch.ones(1, 1), 0.2, "dr_grpo", 1.0)
    l3.backward()
    assert lp.grad.abs().item() == 0 and st["clipfrac"] == 1.0


def test_logprobs_padding_invariant(tok):
    from local_rl.llm import make_tiny_model
    m = make_tiny_model(tok).eval()
    a = {"prompt_ids": [1, 2, 3, 4, 5, 6, 7], "completion_ids": [8, 9]}
    b = {"prompt_ids": [5, 6], "completion_ids": [10, 11, 12, 13]}
    with torch.no_grad():
        both, mask = sequence_logprobs(m, [a, b], tok.pad_token_id)
        sa, _ = sequence_logprobs(m, [a], tok.pad_token_id)
        sb, _ = sequence_logprobs(m, [b], tok.pad_token_id)
    assert torch.allclose(both[0, -2:], sa[0, -2:], atol=1e-5) and torch.allclose(both[1], sb[0], atol=1e-5)
    assert mask[0].tolist() == [0, 0, 1, 1]


def test_queue_staleness():
    q = RolloutQueue(max_staleness=1)
    for v in (0, 2, 3):
        q.put(Group("t", [], version=v))
    got = q.get_batch(3, current_version=3, timeout=0)
    assert [g.version for g in got] == [2, 3] and q.dropped == 1


def test_strict_parser():
    assert parse_action_strict('<action>{"type": "bash", "command": "ls"}</action>')[1]
    assert parse_action_strict('<action>{"type": "bash", "command": "ls"}')[1]          # stop string cut
    assert not parse_action_strict('<action>{"type": "run_shell", "command": "ls"}</action>')[1]
    assert not parse_action_strict('<action>{"type": "bash"}</action>')[1]
    assert not parse_action_strict("echo hi")[1]


def test_trainer_updates_only_lora(tok):
    tr, model = tiny_trainer(tok)
    tr.produce()
    groups = force_rewards(tr.queue.get_batch(2, tr.policy.version, timeout=0))
    base_before = {k: v.clone() for k, v in model.state_dict().items() if "lora_" not in k}
    lora_before = {k: v.clone() for k, v in model.state_dict().items() if "lora_B" in k}
    m = tr.consume(groups)
    assert not m["skipped"] and m["n_samples"] > 0 and m["grad_norm"] > 0
    sd = model.state_dict()
    assert all(torch.equal(base_before[k], sd[k]) for k in base_before)
    assert any(not torch.equal(lora_before[k], sd[k]) for k in lora_before)
    assert tr.policy.version == 1


def test_train_iter_metrics(tok):
    tr, _ = tiny_trainer(tok, adv="rloo")
    m = tr.train_iter()
    for k in ("reward_mean", "success_rate", "format_rate", "loss", "rollout_s", "peak_rss_mb", "tokens_generated"):
        assert k in m


def _run(tok, seed, iters=2):
    tr, model = tiny_trainer(tok, seed=seed)
    out = []
    for _ in range(iters):
        tr.produce()
        groups = force_rewards(tr.queue.get_batch(2, tr.policy.version, timeout=0))
        out.append(tr.consume(groups))
    lora = {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}
    return out, lora, [[t.turns[0].completion_ids for t in g.trajs] for g in groups]


def test_determinism_with_seed(tok):
    m1, l1, c1 = _run(tok, 7)
    m2, l2, c2 = _run(tok, 7)
    assert c1 == c2 and [x["loss"] for x in m1] == [x["loss"] for x in m2]
    assert all(torch.equal(l1[k], l2[k]) for k in l1)
    _, l3, c3 = _run(tok, 8)
    assert c3 != c1 or any(not torch.equal(l1[k], l3[k]) for k in l1)


def test_checkpoint_resume_is_exact(tok, tmp_path):
    def step(tr):
        tr.produce()
        return tr.consume(force_rewards(tr.queue.get_batch(2, tr.policy.version, timeout=0)))
    tr, model = tiny_trainer(tok, seed=3)
    step(tr)
    ck = tr.save(str(tmp_path / "ck"))
    ref = step(tr)
    ref_lora = {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}
    tr2, model2 = tiny_trainer(tok, seed=3)  # same frozen base (only the adapter is checkpointed)
    with torch.no_grad():  # scramble LoRA + consume RNG: load() must restore all of it
        for n, p in model2.named_parameters():
            if "lora_" in n:
                p.add_(torch.randn_like(p))
    tr2.load(ck)
    assert tr2.step == 1 and tr2.policy.version == 1
    got = step(tr2)
    assert got["loss"] == ref["loss"]
    sd2 = model2.state_dict()
    assert all(torch.allclose(ref_lora[k], sd2[k], atol=0, rtol=0) for k in ref_lora)
    assert os.path.exists(os.path.join(ck, "adapter", "adapter_model.safetensors"))
