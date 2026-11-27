#!/usr/bin/env python3
"""One entry point for GRPO/Dr.GRPO/RLOO LoRA training on the local-rl env — CPU box today, Colab GPU later.

  python scripts/train_grpo.py --preset cpu --iters 8                  # local CPU, Qwen2.5-0.5B-Instruct
  python scripts/train_grpo.py --preset cpu --dry-run                  # ~1-2 min smoke test, all checks
  python scripts/train_grpo.py --preset colab-1.5b --dry-run           # run THIS first on the GPU
  python scripts/train_grpo.py --preset colab-1.5b --iters 30
  python scripts/train_grpo.py --preset colab-7b-qlora --iters 30      # 4-bit QLoRA (bitsandbytes, CUDA)

Outputs in --out: metrics.jsonl (one line per iter), eval.jsonl, summary.json, ckpt-*/ (LoRA adapter +
optimizer + RNG state; --resume DIR continues bit-for-bit on CPU).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from local_rl.algos.grpo import GRPOConfig, GRPOTrainer, _peak_rss_mb, sequence_logprobs  # noqa: E402
from local_rl.env import CodingEnv  # noqa: E402
from local_rl.env.tasks import ALL_TASKS, CURRICULUM, HELDOUT, TASKS, generate_tasks  # noqa: E402
from local_rl.env.textio import parse_action_strict, render_observation  # noqa: E402
from local_rl.llm import LLMPolicy, load_model, set_seed  # noqa: E402
from local_rl.schema import Action  # noqa: E402

PRESETS = {
    "cpu": dict(model="Qwen/Qwen2.5-0.5B-Instruct", dtype="float32", qlora=False, lora_r=16, group_size=4,
                groups_per_iter=4, max_new_tokens=48, max_steps=2, micro_batch=4, lr=1e-4, temperature=0.8),
    "colab-1.5b": dict(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="bfloat16", qlora=False, lora_r=32, group_size=8,
                       groups_per_iter=10, max_new_tokens=96, max_steps=4, micro_batch=8, lr=5e-5, temperature=0.8),
    "colab-3b": dict(model="Qwen/Qwen2.5-3B-Instruct", dtype="bfloat16", qlora=False, lora_r=32, group_size=8,
                     groups_per_iter=10, max_new_tokens=128, max_steps=4, micro_batch=4, lr=3e-5, temperature=0.8),
    "colab-7b-qlora": dict(model="Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", qlora=True, lora_r=32, group_size=8,
                           groups_per_iter=10, max_new_tokens=128, max_steps=4, micro_batch=2, lr=2e-5, temperature=0.8),
}
TASK_SETS = {"curriculum": CURRICULUM, "toy": TASKS, "all": ALL_TASKS}


@torch.no_grad()
def evaluate(model, tok, tasks, max_new_tokens, max_steps, samples=1, temperature=0.0) -> dict:
    """Greedy (temperature 0) by default: deterministic success rate per task."""
    pol = LLMPolicy(model, tok, max_new_tokens=max_new_tokens, temperature=temperature)
    res, fmt = {}, []
    for t in tasks:
        wins = 0
        for _ in range(samples):
            env = CodingEnv(t)
            obs, _ = env.reset()
            info = {}
            for _ in range(min(max_steps, t.max_steps)):
                g = pol.generate_batch([render_observation(obs, include_spec=False)])[0]
                a, ok = parse_action_strict(g.text)
                fmt.append(ok)
                obs, _, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            if not env.done:
                _, _, _, _, info = env.step(Action(type="submit"))
            wins += bool(info.get("success"))
            env.close()
        res[t.id] = wins / samples
    return {"success": sum(res.values()) / len(res), "per_task": res, "format_rate": sum(fmt) / max(1, len(fmt))}


@torch.no_grad()
def logprob_consistency(model, tok, temperature: float) -> float:
    """Max |logp(generate) - logp(trainer recompute)| on a padded batch. Validates padding/position ids."""
    pol = LLMPolicy(model, tok, max_new_tokens=16, temperature=temperature)
    env = CodingEnv(ALL_TASKS["touch_done"]); o1, _ = env.reset(); env.close()
    env = CodingEnv(ALL_TASKS["fix_add"]); o2, _ = env.reset(); env.close()
    prompts = [render_observation(o1, include_spec=False), render_observation(o2, include_spec=False)]
    torch.manual_seed(123)
    gens = pol.generate_batch(prompts)
    # reference: score each sample alone (no padding)
    worst = 0.0
    batched, mask = sequence_logprobs(model, [{"prompt_ids": g.prompt_ids, "completion_ids": g.completion_ids} for g in gens],
                                      tok.pad_token_id, temperature)
    for i, g in enumerate(gens):
        single, m1 = sequence_logprobs(model, [{"prompt_ids": g.prompt_ids, "completion_ids": g.completion_ids}],
                                       tok.pad_token_id, temperature)
        n = len(g.completion_ids)
        worst = max(worst, float((batched[i, -n:] - single[0, -n:]).detach().abs().max()) if n else 0.0)
    return worst


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="cpu", choices=PRESETS)
    p.add_argument("--model"); p.add_argument("--tasks", default="curriculum", choices=TASK_SETS)
    p.add_argument("--iters", type=int, default=6); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--adv", default="dr_grpo", choices=["dr_grpo", "grpo", "rloo"])
    p.add_argument("--loss", default="dr_grpo", choices=["dr_grpo", "grpo"])
    p.add_argument("--group-size", type=int); p.add_argument("--groups-per-iter", type=int)
    p.add_argument("--lr", type=float); p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=0, help="0 = only before/after")
    p.add_argument("--eval-samples", type=int, default=1)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--out", default="runs/grpo"); p.add_argument("--resume")
    p.add_argument("--dtype", help="override preset dtype (e.g. float16 on T4)")
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="tiny budget + checkpoint round-trip + logprob check")
    p.add_argument("--max-train-s", type=float, default=0, help="stop the train loop after this many seconds (0 = no cap)")
    p.add_argument("--format-reward", type=float, help="override GRPOConfig.format_reward")
    p.add_argument("--process-solved", type=float, help="mid-episode verifier-pass bonus (format-agnostic)")
    p.add_argument("--process-delta", type=float, help="workspace file-set change bonus (format-agnostic)")
    p.add_argument("--max-steps", type=int, help="env steps per training episode (overrides preset)")
    p.add_argument("--max-new-tokens", type=int, help="override preset max_new_tokens")
    p.add_argument("--guide", action="store_true", help="LUFFY-style reference trajectory for all-fail groups")
    p.add_argument("--guide-coef", type=float, default=0.5, help="advantage scale for the reference trajectory")
    p.add_argument("--guide-shaping", type=float, default=0.0, help="LUFFY shaping gamma for reference tokens (e.g. 0.1)")
    p.add_argument("--sampler", default="uniform", choices=["uniform", "frontier"])
    p.add_argument("--frontier-floor", type=float, default=0.15)
    p.add_argument("--gate-set", default="", help="e.g. generated@11x10: hidden gate tasks (never trained on); "
                   "enables accept/rollback every --gate-every iters")
    p.add_argument("--gate-every", type=int, default=6)
    p.add_argument("--gate-max-lost", type=int, default=1)
    p.add_argument("--gate-patience", type=int, default=3)
    for _n in ("repeat-penalty", "trunc-penalty", "submit-bonus", "undo-penalty"):
        p.add_argument(f"--{_n}", type=float, default=0.0)
    p.add_argument("--clip-eps-high", type=float, default=0.0, help="DAPO clip-higher upper bound (e.g. 0.28); 0 = symmetric")
    p.add_argument("--grad-ckpt", action="store_true", help="activation checkpointing in the learner")
    p.add_argument("--micro-batch", type=int, help="override preset micro_batch")
    p.add_argument("--no-trim", action="store_true", help="disable gc+malloc_trim after each iter")
    p.add_argument("--pad-to", type=int, default=0, help="static learner seq length (0 = dynamic per micro-batch)")
    p.add_argument("--pad-prompt-to", type=int, default=0, help="static generate prompt length (0 = dynamic)")
    a = p.parse_args(argv)

    cfgd = dict(PRESETS[a.preset])
    for k in ("model", "group_size", "groups_per_iter", "lr", "dtype"):
        v = getattr(a, k)
        if v is not None:
            cfgd[k] = v
    if a.dry_run:
        cfgd.update(group_size=2, groups_per_iter=2, max_new_tokens=24, max_steps=1)
        a.iters = 1
    torch.set_num_threads(a.threads)
    if a.deterministic:
        torch.use_deterministic_algorithms(True)
    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    model, tok = load_model(cfgd["model"], lora_r=cfgd["lora_r"], lora_alpha=2 * cfgd["lora_r"], dtype=cfgd["dtype"],
                            qlora=cfgd["qlora"], device=None if cfgd["qlora"] else device, seed=a.seed)
    t_load = time.time() - t_start
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"model={cfgd['model']} device={device} load={t_load:.1f}s trainable={n_train/1e6:.2f}M/{n_all/1e6:.0f}M")

    tasks = list(TASK_SETS[a.tasks].values())
    if a.dry_run:
        tasks = tasks[:2]
    cfg = GRPOConfig(group_size=cfgd["group_size"], groups_per_iter=cfgd["groups_per_iter"], adv=a.adv, loss=a.loss,
                     lr=cfgd["lr"], beta=a.beta, micro_batch=cfgd["micro_batch"], max_new_tokens=cfgd["max_new_tokens"],
                     max_steps=cfgd["max_steps"], seed=a.seed)
    if a.format_reward is not None:
        cfg.format_reward = a.format_reward
    if a.process_solved is not None:
        cfg.process_solved = a.process_solved
    if a.process_delta is not None:
        cfg.process_delta = a.process_delta
    if a.max_steps is not None:
        cfg.max_steps = a.max_steps
    if a.max_new_tokens is not None:
        cfg.max_new_tokens = a.max_new_tokens
    if a.micro_batch is not None:
        cfg.micro_batch = a.micro_batch
    cfg.guide_shaping = a.guide_shaping
    cfg.clip_eps_high = a.clip_eps_high
    cfg.sampler, cfg.frontier_floor = a.sampler, a.frontier_floor
    cfg.repeat_penalty, cfg.trunc_penalty = a.repeat_penalty, a.trunc_penalty
    cfg.submit_bonus, cfg.undo_penalty = a.submit_bonus, a.undo_penalty
    cfg.pad_to, cfg.pad_prompt_to = a.pad_to, a.pad_prompt_to
    cfg.guide, cfg.guide_coef, cfg.grad_ckpt, cfg.trim_memory = a.guide, a.guide_coef, a.grad_ckpt, not a.no_trim
    pol = LLMPolicy(model, tok, max_new_tokens=cfg.max_new_tokens, temperature=cfgd["temperature"])
    tr = GRPOTrainer(pol, tasks, cfg, log_path=os.path.join(a.out, "metrics.jsonl"))
    if a.resume:
        tr.load(a.resume)
        print("resumed from", a.resume, "step", tr.step)

    checks = {}
    if a.dry_run:
        checks["logprob_max_abs_diff"] = logprob_consistency(model, tok, cfgd["temperature"])
        print("logprob consistency (generate-batch vs single recompute):", checks["logprob_max_abs_diff"])

    evals = []

    def do_eval(tag):
        t0 = time.time()
        e = evaluate(model, tok, tasks, cfg.max_new_tokens, cfg.max_steps, samples=a.eval_samples)
        e.update(tag=tag, step=tr.step, eval_s=round(time.time() - t0, 1))
        evals.append(e)
        with open(os.path.join(a.out, "eval.jsonl"), "a") as f:
            f.write(json.dumps(e) + "\n")
        print(f"[eval {tag}] success={e['success']:.2f} format={e['format_rate']:.2f} {e['per_task']} ({e['eval_s']}s)")

    do_eval("before")
    gate = None
    gate_tasks = []
    if a.gate_set:
        from local_rl.algos.gate import Gate
        seed_s, n_s = a.gate_set.split("@", 1)[1].split("x")
        gate_tasks = list(generate_tasks(int(n_s), int(seed_s)).values())
        banned = set(ALL_TASKS) | set(HELDOUT) | {t.id for t in tasks}
        assert not banned & {t.id for t in gate_tasks}, "gate tasks must be disjoint from train/heldout"

        def gate_eval():
            return evaluate(model, tok, gate_tasks, cfg.max_new_tokens, cfg.max_steps)
        base = gate_eval()
        gate = Gate(tr, base, max_lost=a.gate_max_lost, patience=a.gate_patience)
        print(f"[gate] baseline {base['success']:.2f} {base['per_task']}")
    t_train = time.time()
    for _ in range(a.iters):
        if a.max_train_s and (time.time() - t_train) >= a.max_train_s:
            print(f"hit --max-train-s={a.max_train_s:.0f}; stopping after {tr.step} iters")
            break
        m = tr.train_iter()
        print(f"iter {m['iter']:3d} reward={m['reward_mean']:+.3f} succ={m['success_rate']:.2f} fmt={m['format_rate']:.2f} "
              f"loss={m['loss']:+.5f} gnorm={m.get('grad_norm', 0):.2e} n={m['n_samples']} zero_adv_groups={m['zero_adv_groups']} "
              f"tok={m['tokens_generated']} roll={m['rollout_s']}s learn={m['learn_s']}s peak_rss={m['peak_rss_mb']}MB "
              f"mfu_gen={m.get('mfu_generate', 0):.4f} mfu_learn={m.get('mfu_learn', 0):.4f} "
              f"mfu_iter={m.get('mfu_iter_wall', 0):.4f} tok/s_gen={m.get('tok_s_generate', 0):.1f}")
        if gate and tr.step % a.gate_every == 0:
            cand = gate_eval()
            ok = gate.step(cand)
            rec = gate.log[-1]
            with open(os.path.join(a.out, "gate.jsonl"), "a") as f:
                f.write(json.dumps({**rec, "per_task": cand["per_task"]}) + "\n")
            print(f"[gate step{tr.step}] {'ACCEPT' if ok else 'REJECT+rollback'}: {rec['why']} "
                  f"(cand {rec['cand']:.2f} vs {rec['base']:.2f}; rejects={gate.rejects}/{gate.patience})")
            if gate.exhausted:
                print("[gate] patience exhausted; stopping at last accepted state")
                break
        if a.eval_every and tr.step % a.eval_every == 0:
            do_eval(f"step{tr.step}")
        if a.save_every and tr.step % a.save_every == 0:
            tr.save(os.path.join(a.out, f"ckpt-{tr.step}"))
    train_s = time.time() - t_train
    if gate:
        gate.revert_to_best()  # the saved/evaluated policy is always the last ACCEPTED state
        print(f"[gate] final = last accepted state; accepted {sum(r['accepted'] for r in gate.log)}/{len(gate.log)}")
    if a.dry_run:  # make sure a real gradient step happens even if every group had equal rewards
        groups = tr.last_groups
        for g in groups:
            for i, t in enumerate(g.trajs):
                t.reward = float(i % 2)
            g.version = pol.version
        before = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_B" in k}
        m = tr.consume(groups)
        after = {k: v for k, v in model.state_dict().items() if "lora_B" in k}
        changed = sum(not torch.equal(before[k], after[k]) for k in before)
        checks["forced_learner_step_updates_lora"] = bool(changed > 0 and m["grad_norm"] > 0)
        print(f"forced learner step: loss={m['loss']:+.5f} grad_norm={m['grad_norm']:.2e} lora_B tensors changed={changed}/{len(before)}")
    ck = tr.save(os.path.join(a.out, f"ckpt-{tr.step}"))
    do_eval("after")

    if a.dry_run:  # checkpoint round trip: reload into a fresh model, compare LoRA weights exactly
        model2, _ = load_model(cfgd["model"], lora_r=cfgd["lora_r"], lora_alpha=2 * cfgd["lora_r"], dtype=cfgd["dtype"],
                               qlora=cfgd["qlora"], device=None if cfgd["qlora"] else device, seed=a.seed + 1)
        tr2 = GRPOTrainer(LLMPolicy(model2, tok, temperature=cfgd["temperature"]), tasks, cfg)
        tr2.load(ck)
        sd1 = {k: v for k, v in model.state_dict().items() if "lora_" in k}
        sd2 = {k: v for k, v in model2.state_dict().items() if "lora_" in k}
        checks["ckpt_roundtrip_equal"] = all(torch.equal(sd1[k], sd2[k]) for k in sd1) and len(sd1) == len(sd2)
        print("checkpoint round-trip exact:", checks["ckpt_roundtrip_equal"])

    summary = {"preset": a.preset, "cfg": cfgd, "grpo": cfg.__dict__, "device": device, "load_s": round(t_load, 1),
               "train_s": round(train_s, 1), "iters": len(tr.history), "iters_requested": a.iters,
               "s_per_iter": round(train_s / max(1, len(tr.history)), 1),
               "tokens_generated": sum(h["tokens_generated"] for h in tr.history),
               "peak_rss_mb": _peak_rss_mb(), "trainable_params": n_train, "total_params": n_all,
               "reward_curve": [round(h["reward_mean"], 4) for h in tr.history],
               "success_curve": [round(h["success_rate"], 4) for h in tr.history],
               "format_curve": [round(h["format_rate"], 4) for h in tr.history],
               "eval": [{k: e[k] for k in ("tag", "step", "success", "format_rate")} for e in evals],
               "checks": checks, "checkpoint": ck}
    if device == "cuda":
        summary["cuda_max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("train_s", "s_per_iter", "peak_rss_mb", "reward_curve", "eval", "checks")}, indent=1))
    ok = all(v if isinstance(v, bool) else v < 1e-3 for v in checks.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
