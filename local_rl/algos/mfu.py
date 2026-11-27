"""MFU helpers. Numerator is the PaLM/Megatron convention: passes * N * tokens
(6N for dense fwd+bwd, 2N for forward-only). See docs/mfu_audit.md for sources and caveats."""
from __future__ import annotations

# Qwen/Qwen2.5-0.5B-Instruct, counted on this box: sum of non-LoRA parameters after load_model (tied embeddings once). Previous run summaries reported 502,830,976, which is base+LoRA.
QWEN25_05B_PARAMS = 494_032_768
QWEN25_05B_LORA_R16_PARAMS = 8_798_208  # r=16 on q,k,v,o,gate,up,down

# Theoretical peak FLOPs. CPU: 8 cores * 2.4 GHz * 16 FP32 * 2 (FMA) * 2 ports.
# AMX is in cpuid flags but prctl(ARCH_REQ_XCOMP_PERM, XTILEDATA) returns EINVAL on this VM,
# so AMX is not a usable peak here. L4/TPU figures are vendor dense (no 2:4 sparsity) peaks.
PEAK_FLOPS = {
    "cpu_avx512_fp32": 8 * 2.4e9 * 16 * 2 * 2,          # 1.2288e12
    "cpu_avx512_bf16": 8 * 2.4e9 * 32 * 2 * 2,          # 2.4576e12 (VDPBF16PS, 2x FP32)
    "l4_fp32": 30.3e12,
    "l4_bf16_dense": 121e12,
    "l4_bf16_sparse": 242e12,
    "tpu_v5e1_bf16": 197e12,
    "tpu_v6e1_bf16": 918e12,
}


def flops(n_params: int, n_tokens: int, passes: float = 6) -> float:
    return float(passes) * n_params * n_tokens


def mfu(used_flops: float, wall_s: float, peak_flops: float) -> float:
    if wall_s <= 0 or peak_flops <= 0:
        return 0.0
    return used_flops / (wall_s * peak_flops)


def learn_flops(n_params: int, seq_tokens: int, ppo_epochs: int = 1, lora: bool = True,
                old_logp: bool = True, ref_logp: bool = False) -> float:
    """Learner FLOPs on non-padding tokens of prompt+completion.

    Each logprob pass is a full forward over the sequence (2N). Backward through a frozen
    base still computes dX (≈2N) but skips dW on frozen weights (the other ≈2N). LoRA dW is
    ~2*N_lora and is ignored here (N_lora/N ≈ 1.75%).
    """
    fwd = 2.0 * (int(old_logp) + int(ref_logp) + ppo_epochs)
    bwd = (2.0 if lora else 4.0) * ppo_epochs
    return flops(n_params, seq_tokens, fwd + bwd)


def generate_flops(n_params: int, prompt_tokens: int, new_tokens: int) -> float:
    """Autoregressive generate: 2N * prefill + 2N * decode. Ignores the small seq^2 attention extra."""
    return flops(n_params, prompt_tokens + new_tokens, 2)


def summarize(n_params: int, prompt_tokens: int, new_tokens: int, seq_tokens: int,
              gen_s: float, env_s: float, learn_s: float, peak: str = "cpu_avx512_fp32",
              ppo_epochs: int = 1, lora: bool = True, old_logp: bool = True, ref_logp: bool = False,
              gemm_peak: float | None = None) -> dict:
    pk = PEAK_FLOPS[peak]
    g = generate_flops(n_params, prompt_tokens, new_tokens)
    l = learn_flops(n_params, seq_tokens, ppo_epochs, lora, old_logp, ref_logp)
    wall = gen_s + env_s + learn_s
    out = {
        "n_params": n_params,
        "prompt_tokens": prompt_tokens,
        "new_tokens": new_tokens,
        "seq_tokens_nonpad": seq_tokens,
        "flops_generate": g,
        "flops_learn": l,
        "peak_name": peak,
        "peak_flops": pk,
        "mfu_generate": round(mfu(g, gen_s, pk), 6),
        "mfu_learn": round(mfu(l, learn_s, pk), 6),
        "mfu_iter_wall": round(mfu(g + l, wall, pk), 6),
        "tok_s_generate": round(new_tokens / gen_s, 2) if gen_s else 0.0,
        "tok_s_learn_seq": round(seq_tokens / learn_s, 2) if learn_s else 0.0,
    }
    if gemm_peak:
        out["gemm_peak_flops"] = gemm_peak
        out["mfu_generate_vs_gemm"] = round(mfu(g, gen_s, gemm_peak), 6)
        out["mfu_learn_vs_gemm"] = round(mfu(l, learn_s, gemm_peak), 6)
    return out
