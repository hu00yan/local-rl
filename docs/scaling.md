# Scaling the hybrid loop: model size, LoRA / QLoRA / full-parameter, Colab → Kaggle

Status legend: **[run]** executed on this box, **[unit]** covered by a unit test only, **[untested]** written to spec but never
run on a GPU (this box is CPU-only, Colab balance 0.00, no Kaggle token). Nothing below the "[run]" lines is a measured GPU result.

## 1. One config, many sizes (`local_rl/hybrid/backend.py`)

Model size, adaptation mode and quantisation are `BackendConfig` fields. The loop (`EditLoop`), the update sources
(`DemoSFTSource`, `RLSource`) and the gate only talk to `Backend`: `.policy()`, `.trainable_params()`, `.save_trainable()` /
`.load_trainable()`, `.snapshot()` / `.restore()`. A checkpoint is *only* the trainable tensors (safetensors), so a LoRA adapter,
a QLoRA adapter and a full-parameter state dict are the same file format and the same rollback mechanism.

| preset | model | mode | dtype | optimizer | target hardware | status |
|---|---|---|---|---|---|---|
| `cpu-0.5b` | Qwen2.5-0.5B-Instruct | LoRA r16 | fp32 | AdamW | this box (4 threads) | **[run]** all experiments |
| `gpu-1.5b-lora` | Qwen2.5-1.5B-Instruct | LoRA r32 | bf16 | AdamW | Colab T4 / Kaggle T4x2 | [untested] |
| `gpu-1.5b-full` | Qwen2.5-1.5B-Instruct | **full parameter** | bf16 | AdamW8bit | Colab L4/A100 | [untested]; tiny-model full-param train + round trip **[unit]** |
| `gpu-7b-qlora` | Qwen2.5-7B-Instruct | QLoRA r32 (NF4) | bf16 | AdamW | Colab L4 (24 GB) / Kaggle T4x2 | [untested] |
| `gpu-32b-qlora` | Qwen2.5-32B-Instruct | QLoRA r16 (NF4) | bf16 | AdamW | A100/H100 40-80 GB | [untested]; not Colab T4, not Kaggle |

Validation (`BackendConfig.validate`) rejects QLoRA and vLLM on CPU, unknown modes, etc. **[unit]**.

### Memory arithmetic (estimates, not measurements)

| model | bf16 weights | NF4 weights (~0.55 B/param incl. scales) | notes |
|---|---|---|---|
| 1.5B | 3 GB | 0.8 GB | LoRA/full both fit a T4 for short episodes |
| 7B | 14 GB | ~4 GB | QLoRA fits a 16 GB T4 with grad ckpt + small batch; L4 is comfortable |
| 14B | 28 GB | ~8 GB | QLoRA on T4x2 only with `device_map="auto"` and short context |
| 27B-32B | 54-64 GB | 15-18 GB | QLoRA needs a ≥40 GB card once activations + KV cache are added |

Full-parameter training adds gradients (1× weights) plus optimizer state (2× fp32 for AdamW, ~0.25× with 8-bit); that is why
`gpu-1.5b-full` uses AdamW8bit and why full-parameter beyond ~3B needs FSDP/DeepSpeed (see §3).

### "27B in under 10 GB"
bitsandbytes NF4 is ~4.5 bits/param, so 27B is ≥13.5 GB as 4-bit; getting under 10 GB means 2-3-bit schemes (GGUF Q2/Q3,
HQQ 2-bit, AQLM, QuIP#). Those are mostly inference formats; LoRA on top of HQQ is supported in PEFT, but I did not verify
training quality, nor that RL gradients behave through such low-bit weights. Treat it as a research option behind the same
`Backend` interface (a new `mode`), not as something this repo does today. The honest 27B path here is QLoRA on one 40-80 GB GPU.

## 2. Remote GPU runs: Colab first, Kaggle fallback (`local_rl/remote/`, `scripts/remote_run.py`)

```
python scripts/remote_run.py probe --preset gpu-7b-qlora            # read-only
python scripts/remote_run.py run   --preset gpu-7b-qlora --out runs/hybrid-7b --families fixr,sortu,jsonf,repl
        [--backend auto|colab|kaggle] [--dry-run] [--fallback-on-failure] [--hours 3] [--deep-probe]
```

**Probe** (`ColabProvider.probe`, `KaggleProvider.probe`, all CLI calls go through an injectable `Runner`):

| | Colab | Kaggle |
|---|---|---|
| auth | `colab usage` must succeed (else: sign in) | `kaggle quota -v` must succeed; credentials are only *existence-checked*, never read |
| quota | balance ≥ 1.0 compute unit | GPU weekly `remaining` hours ≥ `--hours` (reports `refreshAt`) |
| GPU type | picked from model size and mode (`colab_gpu_for`: T4/L4/A100/H100) | T4×2 (`machine_shape: NvidiaTeslaT4`; omitting it gives P100, which current PyTorch wheels dropped); rejects models that cannot fit (`kaggle_fits`) |
| runtime connect | optional `--deep-probe` launches a tiny GPU VM (costs units) | the push/poll itself; a push failure counts as "did not start" |

**Selection** (`choose_order`, `run_remote`): Colab, then Kaggle; only backends whose probe passed; `--backend colab|kaggle` forces one
and never falls back. If a backend *fails to start* (runtime refused, push rejected) the next one is tried automatically. If the job
*started and then failed*, results are ingested but nothing is silently re-run elsewhere (no double spend) unless `--fallback-on-failure`.
Every attempt is appended to `<out>/remote_runs.jsonl` (probes, order, backend, wall time).

**What goes over:** one self-contained job file (`jobpack.build_job`): git-tracked repo files (working tree), the config JSON (same
dict `scripts/run_hybrid.py` uses locally), optionally a small init checkpoint (≤ 20 MB inline, otherwise the build refuses and
points to a Kaggle dataset / HF Hub; not implemented). **What comes back:** `localrl_artifact.tar.gz` (Kaggle: file in
`/kaggle/working`; Colab: base64 between stdout markers; files > 40 MB are skipped and flagged `LOCALRL_SKIPPED_BIG`, so for 7B+
adapters prefer Kaggle, or add an HF Hub upload).

**Feeding results into the gate:** the gate runs remotely inside the same `EditLoop`, on the same task seeds, held-out excluded.
The artifact is in the loop's own layout, `ingest()` merges `accepted/`, `rounds/*/decision.json`, `edit_log.jsonl` into the local
out dir (idempotent; locally decided edits win), and a local `run_hybrid.py --out <same dir>` then continues from the last accepted
remote checkpoint **[unit: test_ingested_remote_run_is_continued_by_local_loop_without_redoing_edits]**.

### Credentials / entitlements needed (exact)

* **Colab:** auth is already present on the box (`colab usage` works **[run]**). Blocker: **balance 0.00 compute units** → need units or a Pro/Pro+ plan.
* **Kaggle:** **no token on the box** (`kaggle quota -v` → "Authentication required" **[run]**). Need an API token from
  https://www.kaggle.com/settings/api supplied as env `KAGGLE_API_TOKEN` or file `~/.kaggle/access_token` (or `kaggle auth login`), and an
  account that can enable GPU + Internet in notebooks (normally phone-verified). Optional `LOCALRL_KAGGLE_USER` if the username cannot be read from `kaggle config view`.

### What was and wasn't exercised
**[run]** real read-only probes: Colab → unavailable (0.00 units), Kaggle → unavailable (no auth), `remote run --dry-run` builds the job
and reports both `needs`. **[unit, mocked CLIs]** balance/quota parsing, GPU choice, Colab→Kaggle fallback, forced backends,
push/poll/pull for Kaggle, stdout-artifact parsing and stopping only our own Colab session, ingest idempotence.
**[untested]** any real remote execution, `kaggle kernels push` field names against a live account, bitsandbytes/vLLM on a GPU.

## 3. Path to 7B-27B on a real GPU (what to switch, in order)

1. **Smoke:** `gpu-1.5b-lora` through `remote run` with `--families sortu --epochs 1` (≈ minutes) to validate packing, pip, artifact return.
2. **7B QLoRA:** `gpu-7b-qlora`. SFT updates go through `sft_update` (already uses grad checkpointing). Generation is HF `generate`, which is
   the bottleneck: 8 samples × tasks × ≤5 steps. Switch `gen_backend="vllm"` only after step 1 works; vLLM needs the merged/adapter weights
   re-synced after every accepted edit (`Backend.policy` raises `NotImplementedError` for vllm today: the hook point is there, the engine is not written).
3. **RL updates (`RLSource`) at scale:** the in-repo `GRPOTrainer` is single-process. For ≥14B or full-parameter use TRL's `GRPOTrainer`
   (+ vLLM colocate/server mode) or Accelerate FSDP/DeepSpeed ZeRO-3 as the *update source*: any library works as long as it returns
   candidate trainable tensors to `EditLoop`, which owns gating, rollback and the log. That boundary is the reason to keep the loop thin.
4. **Full-parameter:** `gpu-1.5b-full` (AdamW8bit) first; beyond ~3B need FSDP/ZeRO; checkpoints are whole state dicts (GBs), so the
   inline artifact route is out: use Kaggle output files or HF Hub.
5. **27B-32B:** one A100/H100 (Colab Pro+ units or cloud), `gpu-32b-qlora`; Kaggle is not an option.
