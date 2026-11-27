#!/usr/bin/env python3
"""Frozen greedy eval of one or more LoRA adapters (or the base model) on train / held-out / generated tasks.

  python scripts/eval_policy.py \\
      --adapters base= control=runs/cpu-control/ckpt-24/adapter trained=runs/cpu-main/ckpt-24/adapter \\
      --sets train,heldout,generated --max-steps 2,8 --out runs/heldout-eval

Loads the base 0.5B once, then swaps adapters. temperature=0, no gradient, no updates.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from local_rl.env import CodingEnv  # noqa: E402
from local_rl.env.tasks import ALL_TASKS, HELDOUT, generate_tasks  # noqa: E402
from local_rl.env.textio import parse_action_strict, render_observation  # noqa: E402
from local_rl.llm import LLMPolicy, load_model, set_seed  # noqa: E402
from local_rl.schema import Action  # noqa: E402


def resolve_tasks(name: str, gen_n: int, gen_seed: int):
    if name == "train":
        return list(ALL_TASKS.values())
    if name == "heldout":
        return list(HELDOUT.values())
    if name == "generated":
        return list(generate_tasks(gen_n, gen_seed).values())
    if name.startswith("generated@"):  # generated@SEEDxN, e.g. generated@1x20 (a fresh, never-inspected draw)
        seed, n = name.split("@", 1)[1].split("x")
        return list(generate_tasks(int(n), int(seed)).values())
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, tok, tasks, max_new_tokens, max_steps, samples=1, temperature=0.0,
             log=None, policy_tag="", set_name="", cap_steps=True) -> dict:
    pol = LLMPolicy(model, tok, max_new_tokens=max_new_tokens, temperature=temperature)
    res, fmt = {}, []
    traces = []
    for t in tasks:
        wins = 0
        for s in range(samples):
            env = CodingEnv(t)
            obs, _ = env.reset()
            info, texts = {}, []
            steps = min(max_steps, t.max_steps) if cap_steps else max_steps
            for _ in range(steps):
                g = pol.generate_batch([render_observation(obs, include_spec=False)])[0]
                a, ok = parse_action_strict(g.text)
                fmt.append(ok)
                texts.append({"text": g.text, "format_ok": ok, "action": a.to_dict()})
                obs, _, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            if not env.done:
                _, _, _, _, info = env.step(Action(type="submit"))
            ok_s = bool(info.get("success"))
            wins += ok_s
            traces.append({"policy": policy_tag, "set": set_name, "task": t.id, "sample": s,
                           "success": ok_s, "turns": texts, "max_steps": steps})
            env.close()
        res[t.id] = wins / samples
    out = {"success": sum(res.values()) / max(1, len(res)), "per_task": res,
           "format_rate": sum(fmt) / max(1, len(fmt)), "n_tasks": len(res)}
    if log is not None:
        log.extend(traces)
    return out


def _load_adapter(model, path: str) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    adapter_dir = path if os.path.isdir(path) else os.path.dirname(path)
    weights = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    set_peft_model_state_dict(model, weights)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--adapters", nargs="+", required=True,
                   help="name=path pairs; path empty or '-' means base model (adapter disabled)")
    p.add_argument("--sets", default="train,heldout,generated")
    p.add_argument("--gen-n", type=int, default=10)
    p.add_argument("--gen-seed", type=int, default=0)
    p.add_argument("--max-steps", default="2,8", help="comma-separated step caps; each is run")
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; >0 samples (seeded per cell)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", default="runs/heldout-eval")
    a = p.parse_args(argv)

    threads = a.threads or os.cpu_count() or 4
    torch.set_num_threads(threads)
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    step_caps = [int(x) for x in a.max_steps.split(",") if x.strip()]
    set_names = [s.strip() for s in a.sets.split(",") if s.strip()]
    pairs = []
    for item in a.adapters:
        if "=" not in item:
            raise SystemExit(f"adapter must be name=path, got {item!r}")
        name, path = item.split("=", 1)
        pairs.append((name, None if path in ("", "-", "base") else path))

    t0 = time.time()
    model, tok = load_model(a.model, lora_r=16, lora_alpha=32, dtype="float32", device="cpu", seed=a.seed)
    model.eval()
    print(f"loaded {a.model} in {time.time()-t0:.1f}s", flush=True)

    results = []
    traces = []
    for name, path in pairs:
        if path is None:
            adapter_ctx = model.disable_adapter()
        else:
            _load_adapter(model, path)
            adapter_ctx = _NullCtx()
        with adapter_ctx:
            for set_name in set_names:
                tasks = resolve_tasks(set_name, a.gen_n, a.gen_seed)
                for cap in step_caps:
                    t1 = time.time()
                    set_seed(a.seed)  # same sampling noise for every adapter in a cell
                    ev = evaluate(model, tok, tasks, a.max_new_tokens, cap, samples=a.samples,
                                  temperature=a.temperature, log=traces, policy_tag=name, set_name=set_name)
                    ev.update(policy=name, adapter=path, set=set_name, max_steps=cap,
                              eval_s=round(time.time() - t1, 1))
                    results.append(ev)
                    print(f"[{name} {set_name} steps≤{cap}] success={ev['success']:.2f} "
                          f"format={ev['format_rate']:.2f} {ev['per_task']} ({ev['eval_s']}s)", flush=True)

    summary = {"model": a.model, "results": results, "wall_s": round(time.time() - t0, 1),
               "gen_n": a.gen_n, "gen_seed": a.gen_seed, "samples": a.samples,
               "temperature": a.temperature}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(a.out, "eval.jsonl"), "w") as f:
        for ev in results:
            f.write(json.dumps(ev) + "\n")
    with open(os.path.join(a.out, "traces.jsonl"), "w") as f:
        for tr in traces:
            f.write(json.dumps(tr) + "\n")
    print(json.dumps({"wall_s": summary["wall_s"],
                      "scores": [{k: r[k] for k in ("policy", "set", "max_steps", "success", "format_rate")}
                                 for r in results]}, indent=2))
    return 0


class _NullCtx:
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    sys.exit(main())
