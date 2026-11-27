# Guided GRPO, stall/RSS fixes, a second verifier hack (2026-11-26, America/Los_Angeles)

All on the 8 vCPU / 16 GB CPU box; Colab balance checked at start: **0.00 compute units**, 0 assignments
(`colab usage`), so no GPU/TPU. The box was shared with the Limit-C build and chat-store benches (load
average 4–15 during runs), so the wall-clock numbers below are contended.

## Held-out results (frozen greedy, temperature 0, ≤4 steps, final sandbox with every fix below)

`scripts/eval_policy.py`, `runs/heldout-eval-final/` (not committed), 20:01–20:25 PST, 1432 s.
"Baseline 0.60" = `cpu-main/ckpt-24` after the inline-assert verifier fix.

| policy | train | held-out | generated | format (held-out) |
|---|---|---|---|---|
| base Qwen2.5-0.5B | 0.40 | 0.40 | 0.40 | 0.78 |
| main24 (baseline) | 0.60 | **0.60** | 0.60 | 1.00 |
| process64 (last slice) | 0.60 | 0.60 | 0.60 | 0.90 |
| guided v1, ckpt-72 | 0.70 | 0.50 | 0.60 | 0.85 |
| guided v2, ckpt-72 | 0.70 | 0.50 | 0.60 | 0.69 |
| guided v3, ckpt-96 | 0.60 | 0.60 | 0.60 | 0.97 |
| guided v3, ckpt-105 | 0.60 | 0.60 | 0.60 | 0.97 |

**No held-out lift over 0.60.** Per skill family (held-out task / generated task):

| family | base | main24 | process64 | v1-72 | v2-72 | v3-105 |
|---|---|---|---|---|---|---|
| touch, write-number | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| mkdir | 1/1 | 1/1 | 1/1 | 1/**0** | **0**/1 | 1/1 |
| delete | 0/0 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| copy | 0/0 | 1/1 | 1/1 | **0**/1 | **0**/1 | 1/1 |
| create (exact content) | 1/1 | 0/0 | 1/1 | 1/1 | 1/1 | 1/1 |
| rename | 0/0 | 1/1 | 0/0 | 0/0 | **1**/0 | 0/0 |
| count rows | 0/0 | 0/0 | 0/0 | 0/**1** | 0/0 | 0/0 |
| fix-binop | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| git add+commit | 0/0 | 0/0 | 0/0 | 0/0 (train **1**) | 0/0 | 0/0 |

- v1 is the only policy that ever solved count and git for real: `echo $(( $(wc -l < g5_tbl.csv) - 1 )) > g5_n.txt`
  then submit, and `git init && git add README.md && git commit -m "init"` (train task). It traded away
  copy/mkdir, so the totals don't move.
- v2 got rename back on train + held-out (`for f in notes/*.txt; do mv $f ${f%.txt}.md; done;`) but lost
  mkdir and copy on held-out, and format dropped to 0.69.
- v3 (shaped guidance) is the most stable: same families as process64, format 0.97, no rename/count/git.
- `generated@1x20` (also run, `runs/heldout-eval-guided`) turned out to be the same 10 templates twice, so it
  adds no information; dropped from the final eval.
- Remaining failure mode in traces: the model rarely submits after solving, keeps acting, and undoes its work
  (rename and then rename back; extra `mkdir` nesting).

## What was trained

All runs continue from `cpu-process/ckpt-64`, tasks = the 10 train tasks, 5 groups × 4 per iteration,
≤4 steps, format reward 0.05, process rewards 0.4 / 0.05, lr 1e-4, grad checkpointing on.

**Guidance** (`--guide`): when all 4 on-policy rollouts fail, the task's reference solution gets executed
in a real sandbox, scored by the same verifier, and added to the group as an off-policy sample (LUFFY,
arXiv:2504.14945). It only earns a positive advantage if it actually passes.

| run | PST | iters | guided advantage | what happened |
|---|---|---|---|---|
| v1 `runs/cpu-guided-v1` | 17:21–17:40 | 65–72 | reference counted in the group mean, so all 4 failures got ≈ −0.37 | crashed at iter 73 (model wrote `"content": 42`, an env bug, now fixed). Sampled success on solved tasks fell from 1.0 to 0.25 within 6 iters |
| v2 `runs/cpu-guided` | 17:40–18:03 | 65–75 | only the reference moves, coef 0.5, plain ∇log π | pre-clip grad norm 3.9–5.2 on guided-only steps; format fell 0.95 → 0.21 by iter 75; stopped |
| v3 `runs/cpu-guided-v3` | 18:16–19:39 | 65–105 | only the reference moves, coef 1.0, **LUFFY shaping** f(π)=π/(π+0.1) | grad norm ≤1.08, format 0.71–0.88 sampled / 0.97 greedy; hit the 5400 s cap |

Diagnosis for v1/v2: off-policy reference tokens that the 0.5B policy rates at ~1e-4 get unbounded
∇log π. Shaping caps the per-token gradient at 1/4 and damps very unlikely tokens. That fixed the
instability, but it also removed most of the learning signal: v3 learned nothing new on held-out.
Stream-X / AVG (Vasan) were not implemented. They target streaming TD/actor-critic with small networks,
and they don't map directly onto LoRA-GRPO over an LLM. The thesis piece already in use is the minimum-time
step penalty.

## Verifier hack #2: a shared `/tmp` git repo (found and fixed)

v3's "git solved" (train eval 0.70 at steps 84/96/105) was fake. Its traces only ran
`git config --global --add safe.directory /tmp` and `git add README.md`, with no `git init` and no commit. In the
process-reward run (2026-11-26 07:47 PST) some episode had run `git init` in **/tmp itself**. Each sandbox
was `/tmp/localrl-ws-*`, so git found that parent repo. From 18:56 PST, v3 episodes committed into it
(15 commits, kept in `runs/forensics/tmp-dot-git`), and the verifier `git log -1 | grep -qx init` passed
for every later episode. v1/v2 ran before the first commit, and v1's git success is a real
init/add/commit trace. Under the fixed sandbox v3 drops to 0.60 on train.

Fix (commit `8d25959`): the workspace is now `<private outer>/ws` with `GIT_CEILING_DIRECTORIES=<outer>`,
and git verifiers also require `git rev-parse --show-toplevel` == `$PWD`. There's a regression test with a
repo planted in the parent dir. The inline-assert fix for `fix_*` is kept, and the reference solutions
still pass every train and held-out task (tested).
Still true: SubprocessSandbox is not a security boundary. A model can write anywhere the uid can; use
DockerSandbox for isolation.

## Rollout stalls

- Sandbox (`sandbox.py`): commands run in their own session, and the **whole process group is SIGKILLed** after
  every command and on timeout. Before, only bash got killed, so `cmd &` / pipelines survived as orphans
  that burned up to RLIMIT_CPU each (reproduced: `yes > /dev/null &` kept running after the timeout).
  Headless env: `EDITOR/GIT_EDITOR=true`, `PAGER=cat`, `GIT_TERMINAL_PROMPT=0`, git identity set. A real dev
  box has these, and `git commit` without `-m` now aborts at once instead of looking for an editor.
- Instrumentation: per-group `gen_s`/`env_s` and every step over 10 s go into `metrics.jsonl` (`slow`), plus
  `loadavg_1m`. Over v1+v2+v3 (60 iters) there were **57 slow steps, all in `generate`, 0 in env**
  (max 49.6 s for a 48-token batch). corr(loadavg, gen_s) = 0.70 in v3, and the rollouts over 100 s
  (102–165 s) all had load 7.8–12.2 on 8 vCPU. The worst rollout was 165 s, versus 277–655 s last slice.
- Conclusion: the evidence points to CPU oversubscription (the other jobs plus 8 torch threads), not hung
  commands. The old 277–655 s cases weren't instrumented, so that cause isn't proven. Mitigation: `--threads 4`,
  `OMP_WAIT_POLICY=PASSIVE`.

## Memory

| | before | after |
|---|---|---|
| learner peak, one micro-batch 4×~750 tok (probe) | 13 383 MB | **4 336 MB** (grad ckpt in train mode) |
| training peak RSS | 13 647 MB (process run) | 4 241 / 3 807 / 4 934 MB (v1/v2/v3) |
| RSS between iters | 5.4–8.3 GB, creeping | 2.49–2.59 GB flat (gc + `malloc_trim`); pre-trim max 3.75 GB |

The peak came from activations in the learner pass. HF only checkpoints when `module.training` is
True, and the trainer had called `model.eval()`, so `--grad-ckpt` now switches to train mode (dropout is 0, and
old/new log-probs still match, test passes). The creep was glibc heap fragmentation, fixed by `malloc_trim(0)` after each iteration.

## Next

- Teach "submit when done": reward a submit right after a mid-episode solve, or end the episode on a verifier pass.
- Get more signal from guidance without the v1/v2 collapse: shaping with γ≈0.01–0.03, or a small SFT anchor
  on the references, mixed with a KL to the pre-guidance adapter.
- Use more than 1 greedy sample per task (each cell is 0/1 today). Sampled eval with `--temperature`/`--samples` is now supported.
