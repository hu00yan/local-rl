"""MFU arithmetic and static-shape padding (no pretrained weights)."""
import pytest
import torch

from local_rl.algos.grpo import _batch_tensors, sequence_logprobs
from local_rl.algos.mfu import PEAK_FLOPS, QWEN25_05B_PARAMS, flops, generate_flops, learn_flops, mfu, summarize
from local_rl.llm.policy import make_tiny_model

@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    try:
        t = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("tokenizer not cached (offline)")
    t.padding_side = "left"
    return t


def test_conventional_6n_and_peaks():
    assert QWEN25_05B_PARAMS == 494_032_768
    assert abs(PEAK_FLOPS["cpu_avx512_fp32"] - 1.2288e12) < 1e6
    assert PEAK_FLOPS["l4_bf16_dense"] == 121e12
    assert PEAK_FLOPS["tpu_v5e1_bf16"] == 197e12
    assert PEAK_FLOPS["tpu_v6e1_bf16"] == 918e12
    # 1000 tokens, dense fwd+bwd
    assert flops(QWEN25_05B_PARAMS, 1000, 6) == 6 * QWEN25_05B_PARAMS * 1000
    # LoRA learner: old logp fwd (2N) + train fwd (2N) + dX bwd (2N) = 6N -- same as dense
    # at ppo_epochs=1, because skipping dW (2N) is exactly offset by the extra old-logp fwd (2N).
    assert learn_flops(100, 10, ppo_epochs=1, lora=True, old_logp=True) == flops(100, 10, 6)
    assert learn_flops(100, 10, ppo_epochs=1, lora=False, old_logp=True) == flops(100, 10, 8)
    assert generate_flops(100, 20, 5) == flops(100, 25, 2)
    assert abs(mfu(1.2288e12, 1.0, PEAK_FLOPS["cpu_avx512_fp32"]) - 1.0) < 1e-9


def test_summarize_splits_generate_and_learn():
    d = summarize(QWEN25_05B_PARAMS, prompt_tokens=10_000, new_tokens=2_000, seq_tokens=8_000,
                  gen_s=10.0, env_s=1.0, learn_s=10.0, peak="cpu_avx512_fp32")
    assert d["tok_s_generate"] == 200.0
    # generate MFU uses 2N*(10k+2k)/10s / 1.2288 TFLOPS
    expect_g = generate_flops(QWEN25_05B_PARAMS, 10_000, 2_000) / (10 * PEAK_FLOPS["cpu_avx512_fp32"])
    assert abs(d["mfu_generate"] - expect_g) < 1e-6
    assert d["mfu_iter_wall"] < d["mfu_learn"]  # env time dilutes the iter figure


def test_static_pad_to_preserves_completion_logprobs(tok):
    torch.manual_seed(0)
    m = make_tiny_model(tok, seed=0)
    m.eval()
    samples = [
        {"prompt_ids": [3, 4, 5, 6, 7], "completion_ids": [8, 9, 10]},
        {"prompt_ids": [11, 12], "completion_ids": [13]},
    ]
    dyn, md = sequence_logprobs(m, samples, tok.pad_token_id)
    st, ms = sequence_logprobs(m, samples, tok.pad_token_id, pad_to=32, pad_comp=8)
    # Static tensors are wider; the right-aligned real tokens must match.
    assert st.shape[1] == 8 and dyn.shape[1] == 3
    assert torch.allclose(st[0, -3:], dyn[0], atol=1e-5)
    assert torch.allclose(st[1, -1:], dyn[1, -1:], atol=1e-5)
    assert ms[0, -3:].sum() == 3 and ms[1].sum() == 1
    ids, att, pos, cmask, T = _batch_tensors(samples, tok.pad_token_id, "cpu", pad_to=32, pad_comp=8)
    assert ids.shape == (2, 32) and T == 8 and att[0].sum() == 8 and att[1].sum() == 3
