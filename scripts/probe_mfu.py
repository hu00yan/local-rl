#!/usr/bin/env python3
"""Short unpaid local MFU probe. Caps threads. Does not write checkpoints or start a train loop.

  OMP_WAIT_POLICY=PASSIVE python scripts/probe_mfu.py --threads 4
"""
from __future__ import annotations

import argparse, json, os, resource, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from local_rl.algos.grpo import sequence_logprobs
from local_rl.algos.mfu import PEAK_FLOPS, QWEN25_05B_PARAMS, generate_flops, learn_flops, mfu
from local_rl.env.tasks import ALL_TASKS
from local_rl.env.textio import render_observation
from local_rl.env import CodingEnv
from local_rl.llm import LLMPolicy, load_model, set_seed

def _free():
    import gc, ctypes
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if os.uname().sysname == "Linux" else r / 2**20


def gemm_peak(threads: int, dtype=torch.float32, seconds: float = 2.0) -> dict:
    """Achieved matmul throughput: the honest 'what this box can actually do' peak."""
    torch.set_num_threads(threads)
    # 4k is large enough to be compute-bound on 8 AVX-512 cores, small enough for 16GB.
    n = 4096
    a = torch.randn(n, n, dtype=dtype)
    b = torch.randn(n, n, dtype=dtype)
    for _ in range(3):
        torch.mm(a, b)
    t0, k = time.time(), 0
    while time.time() - t0 < seconds:
        torch.mm(a, b)
        k += 1
    wall = time.time() - t0
    flops = k * 2 * n * n * n  # GEMM is 2MNK
    return {"dtype": str(dtype).replace("torch.", ""), "threads": threads, "n": n, "reps": k,
            "s": round(wall, 3), "tflops": round(flops / wall / 1e12, 3),
            "flops": flops / wall}


def time_generate(pol, texts, repeats: int, use_cache: bool | None) -> dict:
    # First call is warmup (oneDNN / allocator)
    kw_cache = {}
    # Monkeypatch: LLMPolicy always passes use_cache=True; for the False case call model.generate directly.
    if use_cache is False:
        prompts = [pol.prompt_ids(t) for t in texts]
        L = max(len(p) for p in prompts)
        pad = pol.tok.pad_token_id
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in prompts], device=pol.device)
        mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=pol.device)
        def _once():
            return pol.model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                      max_new_tokens=pol.max_new_tokens, pad_token_id=pad,
                                      eos_token_id=pol.tok.eos_token_id, use_cache=False)
        _once()
        t0 = time.time()
        out = None
        for _ in range(repeats):
            out = _once()
        wall = time.time() - t0
        new = int((out.shape[1] - L) * len(texts) * repeats)
        prompt = L * len(texts) * repeats  # padded
        prompt_np = sum(len(p) for p in prompts) * repeats
        return {"use_cache": False, "repeats": repeats, "s": round(wall, 3), "new_tokens": new,
                "prompt_tokens_nonpad": prompt_np, "tok_s": round(new / wall, 2),
                "mfu_isa": round(mfu(generate_flops(QWEN25_05B_PARAMS, prompt_np, new), wall,
                                     PEAK_FLOPS["cpu_avx512_fp32"]), 5)}
    pol.generate_batch(texts)  # warmup
    t0 = time.time()
    outs = None
    for _ in range(repeats):
        outs = pol.generate_batch(texts)
    wall = time.time() - t0
    new = sum(len(o.completion_ids) for o in outs) * repeats
    prompt_np = sum(len(o.prompt_ids) for o in outs) * repeats
    return {"use_cache": True, "repeats": repeats, "s": round(wall, 3), "new_tokens": new,
            "prompt_tokens_nonpad": prompt_np, "tok_s": round(new / wall, 2),
            "mfu_isa": round(mfu(generate_flops(QWEN25_05B_PARAMS, prompt_np, new), wall,
                                 PEAK_FLOPS["cpu_avx512_fp32"]), 5)}


def time_learn(model, tok, samples, micro_batch: int, pad_to: int, grad_ckpt: bool, epochs: int = 2) -> dict:
    pad = tok.pad_token_id
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.train()
    else:
        model.eval()
    mbs = [samples[i:i + micro_batch] for i in range(0, len(samples), micro_batch)]
    kw = dict(pad_to=pad_to, pad_comp=48 if pad_to else 0)
    # warmup
    with torch.no_grad():
        sequence_logprobs(model, mbs[0], pad, 0.8, **kw)
    logp, mask = sequence_logprobs(model, mbs[0], pad, 0.8, **kw)
    (logp * mask).sum().backward()
    model.zero_grad(set_to_none=True)
    seq = sum(len(s["prompt_ids"]) + len(s["completion_ids"]) for s in samples)
    t0 = time.time()
    for _ in range(epochs):
        with torch.no_grad():
            for mb in mbs:
                sequence_logprobs(model, mb, pad, 0.8, **kw)
        for mb in mbs:
            logp, mask = sequence_logprobs(model, mb, pad, 0.8, **kw)
            (-(logp * mask).sum()).backward()
        model.zero_grad(set_to_none=True)
    wall = time.time() - t0
    # FLOPs: each epoch does old-logp fwd + train fwd + lora bwd, times epochs
    used = epochs * learn_flops(QWEN25_05B_PARAMS, seq, ppo_epochs=1, lora=True, old_logp=True)
    packed = (pad_to * len(samples) * epochs) if pad_to else seq * epochs
    return {"grad_ckpt": grad_ckpt, "pad_to": pad_to, "micro_batch": micro_batch, "epochs": epochs,
            "s": round(wall, 3), "seq_tokens_nonpad": seq * epochs,
            "seq_tokens_packed": packed,
            "tok_s": round(seq * epochs / wall, 2),
            "mfu_isa_nonpad": round(mfu(used, wall, PEAK_FLOPS["cpu_avx512_fp32"]), 5),
            "mfu_isa_packed": round(mfu(epochs * learn_flops(QWEN25_05B_PARAMS, packed // max(epochs, 1),
                                                             1, True, True), wall,
                                        PEAK_FLOPS["cpu_avx512_fp32"]), 5) if pad_to else None,
            "peak_rss_mb": round(_peak_mb(), 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out", default="runs/mfu-probe/summary.json")
    p.add_argument("--device", default="cpu", help="cpu | cuda | auto (cuda if available). Do not use this to start a Colab session.")
    a = p.parse_args()
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(a.threads))
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    torch.set_num_threads(a.threads)
    set_seed(0)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    def dump():
        with open(a.out, "w") as f:
            json.dump(out, f, indent=2)
    out = {"threads": a.threads, "loadavg_start": os.getloadavg(), "peak_isa_fp32": PEAK_FLOPS["cpu_avx512_fp32"]}

    out["gemm_fp32_t4"] = gemm_peak(a.threads, torch.float32); dump()
    torch.set_num_threads(a.threads)
    # bf16 GEMM (AVX-512 BF16 / oneDNN); AMX is not enabled on this VM
    try:
        out["gemm_bf16_t4"] = gemm_peak(a.threads, torch.bfloat16); dump()
    except Exception as e:
        out["gemm_bf16_t4"] = {"error": str(e)}; dump()
    _free()

    t0 = time.time()
    model, tok = load_model(a.model, device=None if a.device=="cuda" else a.device, seed=0)
    if a.device == "cuda":
        model = model.to("cuda")
    model.eval()
    out["load_s"] = round(time.time() - t0, 2); dump()
    n_all = sum(p.numel() for p in model.parameters())
    n_base = sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n)
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n and p.requires_grad)
    out["params"] = {"total": n_all, "base": n_base, "lora": n_lora, "config_hidden": model.config.hidden_size,
                     "layers": model.config.num_hidden_layers, "vocab": model.config.vocab_size,
                     "tied": bool(model.config.tie_word_embeddings)}
    assert n_base == QWEN25_05B_PARAMS, (n_base, QWEN25_05B_PARAMS)

    pol = LLMPolicy(model, tok, max_new_tokens=48, temperature=0.0)
    # Realistic prompts from the train tasks
    texts = []
    for t in list(ALL_TASKS.values())[:4]:
        env = CodingEnv(t)
        obs, _ = env.reset()
        texts.append(render_observation(obs, include_spec=False))
        env.close()

    out["generate_cache_on"] = time_generate(pol, texts, repeats=2, use_cache=True); dump(); _free()
    # after setting config.use_cache=False (as --grad-ckpt does) but still calling policy.generate_batch
    model.config.use_cache = False
    out["generate_after_config_use_cache_false"] = time_generate(pol, texts, repeats=2, use_cache=True); dump(); _free()
    out["generate_use_cache_false"] = time_generate(pol, texts, repeats=1, use_cache=False); dump(); _free()
    model.config.use_cache = True

    # static prompt pad
    pol.pad_prompt_to = 512
    out["generate_pad_prompt_512"] = time_generate(pol, texts, repeats=2, use_cache=True); dump(); _free()
    pol.pad_prompt_to = 0

    # Learner-shaped samples from the just-generated batch
    samples = [{"prompt_ids": o.prompt_ids, "completion_ids": o.completion_ids or [tok.eos_token_id]}
               for o in pol.generate_batch(texts)]
    # 8 samples (repeat) to look like a micro-batch group
    samples8 = (samples * 2)[:8]
    # Always use grad checkpointing here: a 4x~750 no-ckpt backward peaked at 13.4 GB earlier and OOM'd this box.
    out["learn_ckpt_dynamic"] = time_learn(model, tok, samples8, micro_batch=4, pad_to=0, grad_ckpt=True); dump(); _free()
    out["learn_ckpt_static_512"] = time_learn(model, tok, samples8, micro_batch=4, pad_to=512, grad_ckpt=True); dump(); _free()

    # Estimate L4 / TPU MFU if the same tok/s scaled only by peak (upper bound: assumes we hit the same
    # fraction of peak). Also a more optimistic bound: learner at 20% of device peak, generate at 5%.
    gemm = out["gemm_fp32_t4"]["flops"]
    out["projections"] = {}
    for name, peak in [("l4_bf16_dense", PEAK_FLOPS["l4_bf16_dense"]),
                       ("tpu_v5e1_bf16", PEAK_FLOPS["tpu_v5e1_bf16"]),
                       ("tpu_v6e1_bf16", PEAK_FLOPS["tpu_v6e1_bf16"])]:
        # If we kept today's CPU MFU fraction against ISA peak, and against achieved GEMM.
        isa_frac_learn = out["learn_ckpt_dynamic"]["mfu_isa_nonpad"]
        out["projections"][name] = {
            "peak_tflops": peak / 1e12,
            "if_same_isa_fraction_learn_tflops": round(isa_frac_learn * peak / 1e12, 3),
            "if_learn_20pct_peak_seq_tok_s": round(0.20 * peak / (6 * QWEN25_05B_PARAMS), 1),
            "if_generate_5pct_peak_new_tok_s": round(0.05 * peak / (2 * QWEN25_05B_PARAMS), 1),
        }
    out["loadavg_end"] = os.getloadavg()
    out["peak_rss_mb"] = round(_peak_mb(), 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
