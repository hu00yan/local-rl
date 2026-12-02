import json
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from local_rl.env.families2 import FAMILIES, new_tasks, seed_for  # noqa: E402
from local_rl.env import CodingEnv  # noqa: E402
from local_rl.env.tasks import HELDOUT, Task  # noqa: E402
from local_rl.hybrid.backend import PRESETS, Backend, BackendConfig  # noqa: E402
from local_rl.hybrid.loop import EditLoop, LoopConfig, Step, decide_multi  # noqa: E402
from local_rl.hybrid.sources import clean_trajectory, collect_verified, reference_samples, sft_update  # noqa: E402
from local_rl.schema import Action  # noqa: E402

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


# ---- new task families -----------------------------------------------------------------------------
@pytest.mark.parametrize("fam", FAMILIES)
def test_new_family_reference_passes_and_unsolved_fails(fam):
    for t in new_tasks(fam, seed_for("demo", fam), 3).values():
        env = CodingEnv(t); env.reset()
        info = {}
        for a in t.solution:
            _, _, term, trunc, info = env.step(Action.from_dict(a))
            if term or trunc:
                break
        env.close()
        assert info["success"], t.id
        env = CodingEnv(t); env.reset()
        _, _, _, _, info = env.step(Action(type="submit"))
        env.close()
        assert not info["success"], f"{t.id} passes without doing anything"


def test_fixr_needs_code_reading_and_seeds_are_disjoint():
    t = list(new_tasks("fixr", 5, 6).values())
    assert all("area" not in x.prompt and "perim" not in x.prompt and "mean2" not in x.prompt for x in t)
    buggy = {tuple(l for l in x.files[[k for k in x.files if not k.startswith("test_")][0]].splitlines() if "return" in l) for x in t}
    assert len(buggy) > 1                                   # different instances have different bugs
    ids = set()
    for fam in FAMILIES:
        for kind in ("demo", "gate", "heldout"):
            for off in range(3):
                new = set(new_tasks(fam, seed_for(kind, fam, off), 4))
                assert not (ids & new)
                ids |= new
    assert not (ids & set(HELDOUT))


# ---- backend ---------------------------------------------------------------------------------------
def test_backend_validation_and_presets():
    for name, cfg in PRESETS.items():
        if name.startswith("cpu"):
            cfg.validate()
    with pytest.raises(ValueError):
        BackendConfig(mode="qlora", device="cpu").validate()
    with pytest.raises(ValueError):
        BackendConfig(gen_backend="vllm").validate()
    with pytest.raises(ValueError):
        BackendConfig(mode="nope").validate()


def _tiny_full(tok):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=2048, tie_word_embeddings=True,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return Qwen2ForCausalLM(cfg)


def test_full_parameter_mode_trains_and_roundtrips(tok, tmp_path):
    be = Backend(BackendConfig(mode="full", grad_ckpt=False), model=_tiny_full(tok), tok=tok)
    assert be.n_trainable() == sum(p.numel() for p in be.model.parameters())     # every parameter trainable
    be.save_trainable(str(tmp_path / "a"))
    ids = tok("hello world", add_special_tokens=False)["input_ids"]
    snap = be.snapshot()
    sft_update(be, [{"prompt_ids": ids[:1], "completion_ids": ids[1:]}] * 2, epochs=2, lr=1e-2, batch=2, seed=0)
    assert be.delta_l2(snap) > 0
    be.load_trainable(str(tmp_path / "a"))
    assert be.delta_l2(snap) == 0.0


def test_lora_backend_checkpoint_holds_only_lora(tok, tmp_path):
    from local_rl.llm import make_tiny_model
    be = Backend(BackendConfig(), model=make_tiny_model(tok), tok=tok)
    assert all("lora_" in n for n in be.trainable_named())
    be.save_trainable(str(tmp_path / "c"))
    from safetensors.torch import load_file
    assert set(load_file(str(tmp_path / "c" / "trainable.safetensors"))) == set(be.trainable_named())


# ---- verified demo source ---------------------------------------------------------------------------
class _Tok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 1000 + 1 for c in text]}


class _Scripted:
    version = 0
    action_prefix = '<action>{"type": "'
    tok = _Tok()

    def __init__(self, seqs):
        self.seqs, self.k = seqs, 0

    def prompt_ids(self, text):
        return [1, 2]

    def generate_batch(self, prompts):
        from local_rl.llm.policy import GenOutput
        outs = []
        for j, _ in enumerate(prompts):
            seq = self.seqs[j % len(self.seqs)]
            outs.append(GenOutput([1, 2], [3], seq[min(self.k, len(seq) - 1)], {}))
        self.k += 1
        return outs


def _bash(c):
    return '<action>{"type": "bash", "command": "%s"}</action>' % c


def test_collect_verified_keeps_only_clean_verified():
    t = [x for x in new_tasks("jsonf", 3, 1).values()][0]
    good = [a for a in t.solution]
    from local_rl.env.textio import render_action
    good_seq = [render_action(Action.from_dict(a)) for a in good]
    sloppy = [good_seq[0], _bash("true")]                            # solves, but never submits (episode ends by step cap)
    wrong = [_bash("true"), '<action>{"type": "submit"}</action>']
    # group of 3 members: good / sloppy / wrong
    samples, stats = collect_verified(_Scripted([good_seq, sloppy, wrong]), [t], k=3, max_steps=2)
    assert stats[t.id]["success"] == 2 and stats[t.id]["clean_kept"] == 1     # sloppy success is verified but not clean
    assert {s["text"] for s in samples} == set(good_seq)             # nothing from the sloppy/wrong members
    none, st2 = collect_verified(_Scripted([wrong]), [t], k=3, max_steps=2)
    assert none == [] and st2[t.id]["clean_kept"] == 0


def test_reference_samples_require_verifier_pass():
    t = list(new_tasks("repl", 1, 1).values())[0]
    pol = _Scripted([["x"]])
    assert reference_samples(pol, t)
    bad = Task(**{**t.__dict__, "solution": [{"type": "bash", "command": "true"}, {"type": "submit"}]})
    assert reference_samples(pol, bad) == []


# ---- the loop: accept / rollback / skip / crash-resume ------------------------------------------------
class _Bump:
    """Fake update source: adds `delta` to the first trainable tensor (deterministic, instant)."""
    def __init__(self, delta, name="bump", skip=False):
        self.delta, self.name, self.skip = delta, name, skip

    def apply(self, ctx):
        if self.skip:
            return {"skipped": True, "reason": "nothing to learn"}
        p = ctx.backend.trainable_params()[0]
        with torch.no_grad():
            p.add_(self.delta)
        return {"delta": self.delta}


def _mk(tok, out_dir, deltas=(1.0, 2.0, None, 1.0)):
    from local_rl.llm import make_tiny_model
    be = Backend(BackendConfig(), model=make_tiny_model(tok), tok=tok)
    p0 = be.trainable_params()[0]
    with torch.no_grad():
        p0.zero_()
    mk = lambda i: Task(id=f"gate_new{i}", prompt="", files={}, verify_cmd="true")
    old = [Task(id=f"gate_old{i}", prompt="", files={}, verify_cmd="true") for i in range(3)]
    steps = []
    for i, d in enumerate(deltas):
        steps.append(Step(f"s{i}", _Bump(d or 0, skip=d is None), [Task(id=f"edit{i}", prompt="", files={}, verify_cmd="true")], [mk(i)]))

    thr = [0.5, 2.5, 99.0, 1.9]

    def ev(tasks):                      # success is a pure function of the weights
        v = float(be.trainable_params()[0].detach().flatten()[0])
        per = {}
        for t in tasks:
            per[t.id] = float(v >= thr[int(t.id[-1])]) if t.id.startswith("gate_new") else float(abs(v) <= 2.0)
        return {"per_task": per, "success": sum(per.values()) / max(1, len(per)), "format_rate": 1.0}
    return be, steps, old, ev


def test_decide_multi_rules():
    cfg = LoopConfig(out_dir="x")
    cur = {"per_task": {"o1": 1, "o2": 1, "n": 0}, "format_rate": 0.9}
    ok, why, _ = decide_multi(cur, {"per_task": {"o1": 1, "o2": 1, "n": 1}, "format_rate": 0.9}, ["n"], ["o1", "o2"], cfg)
    assert ok
    assert not decide_multi(cur, {"per_task": {"o1": 0, "o2": 1, "n": 1}, "format_rate": 0.9}, ["n"], ["o1", "o2"], cfg)[0]   # regression
    assert not decide_multi(cur, {"per_task": {"o1": 1, "o2": 1, "n": 0}, "format_rate": 0.9}, ["n"], ["o1", "o2"], cfg)[0]   # no gain
    assert not decide_multi(cur, {"per_task": {"o1": 1, "o2": 1, "n": 1}, "format_rate": 0.7}, ["n"], ["o1", "o2"], cfg)[0]   # format
    assert decide_multi(cur, {"per_task": {"o1": 0, "o2": 1, "n": 1}, "format_rate": 0.9}, ["n"], ["o1", "o2"], LoopConfig(out_dir="x", max_lost=1))[0]


def test_loop_rejects_heldout_in_gate(tok, tmp_path):
    be, steps, old, ev = _mk(tok, str(tmp_path))
    bad = Task(id=list(HELDOUT)[0], prompt="", files={}, verify_cmd="true")
    with pytest.raises(ValueError):
        EditLoop(be, steps, old + [bad], LoopConfig(out_dir=str(tmp_path)), eval_fn=ev)


def _snapshot_equal(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_loop_accepts_rolls_back_skips_and_logs(tok, tmp_path):
    be, steps, old, ev = _mk(tok, str(tmp_path))
    loop = EditLoop(be, steps, old, LoopConfig(out_dir=str(tmp_path)), eval_fn=ev)
    log = loop.run()
    assert [(r["edit_id"], r["accepted"], r.get("skipped", False)) for r in log] == [
        ("00-s0", True, False), ("01-s1", False, False), ("02-s2", False, True), ("03-s3", True, False)]
    assert "regression" in log[1]["reason"] and log[1]["numbers"]["lost_retain"]
    assert log[1]["paired"]["retention"]["broken"] == 3                       # paired stats are in the edit log
    loop.finalize()
    assert abs(float(be.trainable_params()[0].detach().flatten()[0]) - 2.0) < 1e-6              # 1.0 + (rolled back 2.0) + skip + 1.0
    # rejected candidate is kept on disk for inspection, but is NOT the accepted state
    assert os.path.exists(tmp_path / "rounds" / "01-s1" / "cand" / "trainable.safetensors")
    again = loop.run()                                                           # re-running a finished loop is a no-op
    assert again == log and len(open(tmp_path / "edit_log.jsonl").read().splitlines()) == 4


@pytest.mark.parametrize("phase", ["before_apply", "after_apply", "before_decision"])
def test_loop_resumes_after_crash_with_identical_result(tok, tmp_path, phase):
    ref_dir, run_dir = tmp_path / "ref", tmp_path / "run"
    be, steps, old, ev = _mk(tok, str(ref_dir))
    ref = EditLoop(be, steps, old, LoopConfig(out_dir=str(ref_dir)), eval_fn=ev)
    ref.run()
    ref.finalize()
    want = be.snapshot()
    be2, steps2, old2, ev2 = _mk(tok, str(run_dir))
    loop = EditLoop(be2, steps2, old2, LoopConfig(out_dir=str(run_dir)), eval_fn=ev2)
    with pytest.raises(RuntimeError, match="simulated crash"):
        # crash in the middle of step 1 (after step 0 committed)
        loop.run(until=1)
        loop.run(crash_after=phase)
    # fresh process: new backend object (weights are whatever they were), same out_dir
    be3, steps3, old3, ev3 = _mk(tok, str(run_dir))
    with torch.no_grad():
        be3.trainable_params()[0].add_(123.0)        # garbage in the live weights must not leak into the loop
    loop3 = EditLoop(be3, steps3, old3, LoopConfig(out_dir=str(run_dir)), eval_fn=ev3)
    loop3.run()
    loop3.finalize()
    assert _snapshot_equal(be3.snapshot(), want)
    strip = lambda L: [{k: v for k, v in r.items() if k != "wall_s"} for r in L]
    assert strip(loop3.log()) == strip(ref.log())
    assert len(open(run_dir / "edit_log.jsonl").read().splitlines()) == 4


def test_nullspace_projector_annihilates_old_inputs():
    from local_rl.hybrid.nullspace import input_projector, project_A_delta, project_lora_delta, is_lora_A
    torch.manual_seed(0)
    n, d, r = 40, 16, 4
    # old inputs live in a 3-D subspace
    basis = torch.randn(3, d)
    X = torch.randn(n, 3) @ basis
    P = input_projector(X, energy=0.999)
    assert torch.linalg.norm(X @ P.T if False else X @ P) / torch.linalg.norm(X) < 1e-4
    # a random A-update is largely cancelled on those inputs after projection
    dA = torch.randn(r, d)
    dA_p = project_A_delta(dA, P)
    rel = torch.linalg.norm(dA_p @ X.T) / torch.linalg.norm(dA @ X.T)
    assert rel < 1e-3, rel
    # and it still moves a direction orthogonal to the old span
    null = torch.linalg.svd(X, full_matrices=True).Vh[3:]
    x_new = null[0]
    assert torch.linalg.norm(dA_p @ x_new) > 0.1 * torch.linalg.norm(dA @ x_new)
    base = {"layer.lora_A.weight": torch.zeros(r, d), "layer.lora_B.weight": torch.ones(8, r)}
    cand = {"layer.lora_A.weight": dA.clone(), "layer.lora_B.weight": 2 * torch.ones(8, r)}
    out = project_lora_delta(base, cand, {"layer.lora_A.weight": P})
    assert torch.allclose(out["layer.lora_A.weight"], dA_p)
    assert torch.equal(out["layer.lora_B.weight"], cand["layer.lora_B.weight"])  # B is not projected
    assert is_lora_A("model.layers.0.self_attn.q_proj.lora_A.weight")
