#!/usr/bin/env python3
"""Direct 'weight edit' from reference trajectories: a few epochs of supervised LoRA fine-tuning on the expert
action sequence of chosen TRAIN tasks (no sampling, no reward, no credit assignment). Starts from an existing
adapter, so the result is adapter_before + edit. Optionally interpolates (scale) the edit afterwards.

  python scripts/weight_edit_sft.py --init runs/cpu-process/ckpt-64/adapter --edit-tasks fix_add,count_lines,rename_ext,git_commit \
      --rehearsal --epochs 8 --save-epochs 2,4,8 --out runs/edit-hard

Only tasks in ALL_TASKS (train) are used. HELDOUT/generated references are never touched (asserted).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from local_rl.algos.grpo import sequence_logprobs  # noqa: E402
from local_rl.env import CodingEnv  # noqa: E402
from local_rl.env.tasks import ALL_TASKS, HELDOUT  # noqa: E402
from local_rl.env.textio import render_action, render_observation  # noqa: E402
from local_rl.llm import LLMPolicy, load_model, set_seed  # noqa: E402
from local_rl.schema import Action  # noqa: E402


def build_samples(policy, task) -> list[dict]:
    """Run the full reference solution (incl. read_file and the final submit) in a real sandbox; every turn becomes
    one (prompt = real observation so far, completion = canonical action text) pair."""
    env = CodingEnv(task)
    out = []
    try:
        ob = env.reset()[0]
        for ad in task.solution:
            a = Action.from_dict(ad)
            text = render_action(a)
            prefix = policy.action_prefix or ""
            assert text.startswith(prefix)
            comp = policy.tok(text[len(prefix):], add_special_tokens=False)["input_ids"]
            out.append({"prompt_ids": policy.prompt_ids(render_observation(ob, include_spec=False)),
                        "completion_ids": comp, "task": task.id, "text": text})
            ob, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        assert info.get("success"), f"reference for {task.id} does not pass its own verifier"
    finally:
        env.close()
    return out


def load_adapter(model, path):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    d = path if os.path.isdir(path) else os.path.dirname(path)
    set_peft_model_state_dict(model, load_file(os.path.join(d, "adapter_model.safetensors")))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--edit-tasks", required=True, help="comma-separated TRAIN task ids to teach")
    ap.add_argument("--rehearsal", action="store_true", help="also replay the other train tasks (guards old skills)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--save-epochs", default="2,4,8")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    ids = a.edit_tasks.split(",")
    assert all(i in ALL_TASKS and i not in HELDOUT for i in ids), "edit tasks must be train tasks"
    model, tok = load_model("Qwen/Qwen2.5-0.5B-Instruct", lora_r=16, lora_alpha=32, dtype="float32", qlora=False,
                            device="cpu", seed=a.seed)
    load_adapter(model, a.init)
    pol = LLMPolicy(model, tok, max_new_tokens=48, temperature=0.0)
    use = ids + ([i for i in ALL_TASKS if i not in ids] if a.rehearsal else [])
    data = [s for i in use for s in build_samples(pol, ALL_TASKS[i])]
    print(f"{len(data)} (prompt,action) pairs from {len(use)} train tasks; edit={ids} rehearsal={a.rehearsal}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    init = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    save_at = {int(x) for x in a.save_epochs.split(",") if x}
    rng = random.Random(a.seed)
    log = []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        rng.shuffle(data)
        model.train()
        tot = n = 0
        for k in range(0, len(data), a.batch):
            mb = data[k:k + a.batch]
            logp, mask = sequence_logprobs(model, mb, tok.pad_token_id, 1.0)
            loss = -(logp.sum() / mask.sum().clamp(min=1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += loss.item() * len(mb)
            n += len(mb)
        rec = {"epoch": ep, "nll_per_token": round(tot / n, 4), "grad_norm": round(float(gn), 3), "s": round(time.time() - t0, 1),
               "delta_l2": round(float(sum(((p.detach() - q) ** 2).sum() for p, q in zip(params, init)) ** 0.5), 4)}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if ep in save_at:
            model.save_pretrained(os.path.join(a.out, f"ep{ep}", "adapter"))
    json.dump({"args": vars(a), "log": log, "n_pairs": len(data), "texts": sorted({d["text"] for d in data})},
              open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
