# Sequential-edit experiment: gated+rehearse (r1) vs ungated, no rehearsal (r2)

Both runs start from `runs/cpu-process/ckpt-64/adapter` (Qwen2.5-0.5B-Instruct + LoRA r=16, CPU, 4 threads), same four new families in order (`fixr`, `sortu`, `jsonf`, `repl`), same demo/gate seeds (`seed_for`), same 10 old-family retain tasks (`generate_tasks(10, 11)`). Held-out IDs were rejected at loop construction and were **not** used to accept or roll back. Update source: `DemoSFTSource` (K=8, 8 epochs, lr 5e-5); the 0.5B policy produced 0 clean self-demos on the new hard families, so every new-skill demonstration is the verifier-checked reference teacher.

`paired_compare` is one-sided for *improvement* (`p_one_sided` is 1.0 whenever Δ ≤ 0). Forgetting is therefore reported with `broken`, `delta`, and the 95% bootstrap CI, not with that p-value. A two-sided-style “did it get worse?” check is noted as `regress_p` = `paired_compare(cand, base).p_one_sided` where computed.

Times are Asia/Shanghai (UTC+8). r1 wall ~17:35–19:17; r2 wall ~19:17–20:34 on 2026-12-02.

## r1 — gated (`max_lost=0`, `min_gain=1`) + rehearsal

| step | decision | target (n=4) | retain | old-gen only (n=10) | wall_s |
|---|---|---|---|---|---|
| 00-fixr | **ROLLBACK** | 0.00 → 0.00, Δ 0, CI [0, 0], fixed 0 | n=10, 0.60 → 0.60, broken 0 | 0.60 → 0.60, broken 0 | 1535.8 |
| 01-sortu | **ROLLBACK** (already solved; no gain) | 1.00 → 1.00, Δ 0, CI [0, 0] | n=10, 0.60 → 0.60, broken 0 | 0.60 → 0.60, broken 0 | 2037.4 |
| 02-jsonf | **ACCEPT** | 0.00 → 1.00, Δ +1.00, CI [1.00, 1.00], fixed 4, p_one_sided=0.06179 | n=10, 0.60 → 0.60, broken 0 | 0.60 → 0.60, broken 0 | 1602.8 |
| 03-repl | **ACCEPT** | 0.00 → 0.75, Δ +0.75, CI [0.25, 1.00], fixed 3, p_one_sided=0.12659 | n=14 (10 old + 4 jsonf gate), 0.7143 → 0.7143, broken 0 | 0.60 → 0.60, broken 0 | 978.8 |

Rehearsal on the first three steps: 6 of 10 old tasks had verified but unclean successes (the baseline often solves without a `submit`); the teacher supplied a clean form of those skills (`n_rehearsal=12` pairs). After the jsonf accept, rehearsal on the repl step found 10 self-clean tasks (`n_rehearsal=20`). Final accepted checkpoint: `runs/hybrid-r1/accepted/03-repl`.

Cumulative, v000 → r1 final, same 10 old-gen tasks: **0.60 → 0.60, Δ 0, CI [0, 0], broken 0**. jsonf gate stays 4/4 and repl gate stays 3/4 in the final accepted eval. `fixr` never left 0/4 (rolled back). `sortu` was already 4/4 at the baseline, so no edit was applied.

## r2 — ungated (`max_lost` effectively ∞) and `--no-rehearse`

Every candidate is accepted, including a no-gain edit and edits that break retained tasks.

| step | decision | target (n=4) | retain (official, grows with accepted families) | old-gen only (n=10) | wall_s |
|---|---|---|---|---|---|
| 00-fixr | ACCEPT (no gain) | 0.00 → 0.00, Δ 0, broken 0 | n=10, 0.60 → 0.60, broken 0 | 0.60 → 0.60, broken 0 | 1982.8 |
| 01-sortu | ACCEPT | 0.25 → 1.00, Δ +0.75, CI [0.25, 1.00], fixed 3, p_one_sided=0.12659 | n=14, **base already 0.4286** (6/10 old + 0/4 fixr), 0.4286 → 0.4286, broken 0 | 0.60 → 0.60, broken 0 | 821.0 |
| 02-jsonf | ACCEPT | 0.00 → 1.00, Δ +1.00, CI [1.00, 1.00], fixed 4, p_one_sided=0.06179 | n=18, **0.5556 → 0.3333, Δ −0.2222, CI [−0.4444, −0.0556], fixed 0, broken 4** (CI excludes 0) | 0.60 → 0.40, lost `gen_copy_11_4`, `gen_create_11_7` | 785.2 |
| 03-repl | ACCEPT | 0.00 → 0.75, Δ +0.75, CI [0.25, 1.00], fixed 3, p_one_sided=0.12659 | n=22, 0.4545 → 0.4545, Δ 0, CI [−0.2273, 0.2273], **fixed 3, broken 3** | 0.40 → 0.50 (`gen_copy_11_4` returned; `gen_create_11_7` stayed broken) | 1356.5 |

Broken / recovered, by step:

- After the no-gain **fixr** accept, a skill the baseline already had collapsed: sortu *gate* was 4/4 in r1/v000 and **1/4** at the start of r2 step 01 (0.25; vs r1 baseline Δ −0.75, CI [−1.00, −0.25], broken 3, `regress_p`=0.12659). Official retain at step 00 did not include sortu, so this interference was not gated. Step 01 then restored sortu gate to 4/4.
- **jsonf** is the clear forgetting event: lost `gen_copy_11_4`, `gen_create_11_7`, `new_sortu_2100_2`, `new_sortu_2100_3`. The official retain CI excludes 0. Old-gen-only vs v000 at this point: 0.60 → 0.40, Δ −0.20, CI [−0.50, 0.00], broken 2, `regress_p`=0.25187 (n=10 is underpowered; the n=18 retain set is the pre-registered contrast).
- **repl** swapped errors: lost `new_jsonf_2200_0/1/2` (jsonf gate 4/4 → 1/4, Δ −0.75, CI [−1.00, −0.25], broken 3, `regress_p`=0.12499) and regained `gen_copy_11_4`, `new_sortu_2100_2/3`.

Cumulative, v000 → r2 final, same 10 old-gen tasks: **0.60 → 0.50, Δ −0.10, CI [−0.30, 0.00], broken 1** (`gen_create_11_7`), `regress_p`=0.50605. New-skill end state at the *in-loop gate* sets: fixr 0/4, sortu 4/4, jsonf 1/4, repl 3/4. Final checkpoint: `runs/hybrid-r2/accepted/03-repl`.

## Contrast

On the official retain sets used by the loop, r1 never broke a retained task (`broken=0` at every step; old-gen stays 0.60). r2 accepted a no-gain fixr edit that knocked sortu from 4/4 to 1/4, then a jsonf edit whose retain Δ was −0.2222 with CI excluding 0 (`broken=4`), then a repl edit that undid most of the jsonf gate (3 of 4) while restoring some earlier losses. The gated rule `max_lost=0` would have rejected r2's jsonf and repl candidates; r1 also had rehearsal, which r2 did not, so this contrast is gate+rehearse vs neither, not a one-factor ablation.

`p_one_sided` on the successful target lifts (n=4, 3 or 4 fixed) is 0.06179 or 0.12659 — the smallest reachable values for those counts — and should not be read as a weak effect.

True held-out sets (original `HELDOUT` and `seed_for("heldout", family)`) were not scored in this run. The numbers above are in-loop gate and retention only.

## Null-space projection

Forgetting showed up on the ungated path, so a LoRA null-space projector is in `local_rl/hybrid/nullspace.py` (unit test: a random ΔA is annihilated on the old-input span and still moves an orthogonal direction; B is left untouched). It was **not** applied to the 0.5B r1/r2 checkpoints.

Reason to defer a measured 0.5B probe: the recommended pipeline is the gated loop, which already refused the edits that caused the regression. Null-space is the tool for when an update *must* be kept. The follow-up is well-defined — collect LoRA-A activations on retain tasks from `runs/hybrid-r2/accepted/01-sortu`, project the 02-jsonf ΔA, re-eval the n=18 retain set and the jsonf gate, and report whether `broken` falls without losing the +4 jsonf gain. That is another CPU SFT/eval cycle and is not in these numbers.

## Remote GPU (read-only probe, 2026-12-02)

`python scripts/remote_run.py probe --preset gpu-7b-qlora`:

- **Colab:** auth already works (`colab usage` succeeds). **Unavailable:** balance **0.00** compute units (need ≥1.0 for the L4 this preset would request). Credential/entitlement needed: **Colab compute units, or a Colab Pro/Pro+ plan**.
- **Kaggle:** **Unavailable:** not authenticated; `credentials_present=false`. Credential needed: a **Kaggle API token** from https://www.kaggle.com/settings/api, supplied as env `KAGGLE_API_TOKEN` or file `~/.kaggle/access_token` (or `kaggle auth login`). The account also needs **phone verification** to enable GPU + Internet in notebooks. Optional: `LOCALRL_KAGGLE_USER` if `kaggle config view` cannot print the username.
