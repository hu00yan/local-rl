# Hybrid pipeline: edit → gate → accept/rollback

The loop lives in `local_rl/hybrid/`. A candidate update is applied to a checkpoint, scored on a *gate* set (never the held-out set), and either accepted or rolled back. Every decision is written to `edit_log.jsonl`; that log is the interpretability record (what was taught, what the gate saw, paired stats).

```
scripts/run_hybrid.py --out runs/hybrid-r1 --init <adapter-or-trainable> \
    --families fixr,sortu,jsonf,repl --preset cpu-0.5b
```

`--ungated` accepts every edit (used to *measure* sequential forgetting). `--no-rehearse` turns off verified replay of old skills. Re-running the same command continues from the last committed `decision.json`.

## Layout of a run directory

```
accepted/v000/                  starting checkpoint (trainable tensors only)
accepted/<edit_id>/             last accepted checkpoint after that edit
rounds/<edit_id>/demos.jsonl    exactly the trajectories that were taught
rounds/<edit_id>/cand/          rejected candidate, kept for inspection
rounds/<edit_id>/decision.json  COMMIT POINT (accept / rollback / skip)
edit_log.jsonl                  append-only, rebuilt from decisions (no duplicates)
```

A crash before `decision.json` just redoes the step from the last accepted weights. The accepted state is *derived from decisions*, never from directory listings.

## Update sources

- `DemoSFTSource` — ReST-EM / rejection-sampling SFT. Sample K times from the current model; keep only *clean* verified trajectories (verifier passes, well-formed actions, ends with submit, no repeated consecutive action). If the model has no clean success, fall back to a teacher: `ReferenceTeacher` (the task's own solution, also verifier-checked) or `PolicyTeacher` (a stronger model, same filter). Rehearsal: old skills the model still solves are replayed the same way; if those successes are verified but not clean (the 0.5B baseline often solves by repeating an action and never submitting), the teacher supplies a clean form of a skill the model *already has*. Skills it does not have are not rehearsed.
- `RLSource` — probe K rollouts per task, run GRPO only on tasks with `0 < success < K` (solvable but unstable). Skips if nothing is unstable.

## Gate (held-out is never used for selection)

`decide_multi`: reject if more than `max_lost` retained tasks regress, if format rate collapses, or if the new-skill gate does not gain at least `min_target_gain` tasks. Paired bootstrap/permutation stats (`local_rl.stats.paired_compare`) are recorded for both retention and the target, but they do not decide the accept/rollback — the counts do. Held-out ids are rejected at `EditLoop` construction.

New task families (`local_rl/env/families2.py`): `fixr` (a real bug-fix family: the prompt does not name the broken function, the agent must read the code), `sortu`, `jsonf`, `repl`. Demo / gate / held-out seeds are disjoint (`seed_for`).

## Final report (held-out only after the loop)

```
python scripts/hybrid_report.py --out runs/hybrid-report.json \
    base=runs/hybrid-r1/accepted/v000 r1=<final-accepted-dir>
```

Evaluates old HELDOUT, a fresh generated old-family set, and held-out instances of the new families, all vs the initial checkpoint, with paired stats. In-gate sets are also printed and marked `in_gate=true` — they are not evidence of generalisation.

## Scaling and remote GPU

Model size / LoRA vs QLoRA vs full-parameter are `BackendConfig` knobs; see `docs/scaling.md`. `python scripts/remote_run.py probe|run --preset gpu-7b-qlora` probes Colab (compute units + GPU type) and falls back to Kaggle (weekly GPU quota, T4×2). Same config as a local run. This box cannot actually launch a remote job today (Colab balance 0.00, no Kaggle token); the probe/fallback path is unit-tested with mocked CLIs.
