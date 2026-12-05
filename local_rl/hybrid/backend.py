"""Model backend = configuration, so model size / adaptation mode / quantisation are knobs, not code.

  mode "lora"  : frozen base + PEFT LoRA (what the CPU box runs, 0.5B)
  mode "qlora" : 4-bit (bitsandbytes NF4) frozen base + LoRA   -> 7B on a 16 GB T4, ~27B on a 48-80 GB card
  mode "full"  : every parameter trainable (full-parameter RL/SFT). Needs bf16 + an 8-bit/paged optimiser or
                 sharding (FSDP/DeepSpeed) beyond ~3B; see docs/scaling.md. Works as-is for small models.

Everything the hybrid loop needs from a model goes through `Backend`:
  .model / .tok, .policy(temperature), .trainable_params(), .save_trainable(dir) / .load_trainable(dir),
  .snapshot() / .restore(snap)  (RAM copy of the trainable tensors; use save/load for models too big for RAM).
A checkpoint is ONLY the trainable tensors (safetensors): LoRA A/B for lora/qlora, the whole state dict for full.
Generation can later be swapped for vLLM (`gen_backend="vllm"`, GPU only) without touching the loop.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

# torch is imported inside methods so probe/job-pack work on a CPU box without torch installed.


@dataclass
class BackendConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    mode: str = "lora"                  # lora | qlora | full
    dtype: str = "float32"              # float32 | bfloat16 | float16
    device: str = "cpu"                 # cpu | cuda | auto (device_map="auto" for qlora/multi-GPU)
    lora_r: int = 16
    lora_alpha: int = 32
    targets: list[str] | None = None    # default: all attention+MLP projections
    grad_ckpt: bool = True
    gen_backend: str = "hf"             # hf | vllm (vllm: GPU only, weights are re-synced after each update)
    optimizer: str = "adamw"            # adamw | adamw8bit (bitsandbytes) | adafactor
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.mode not in ("lora", "qlora", "full"):
            raise ValueError(f"mode must be lora|qlora|full, got {self.mode!r}")
        if self.mode == "qlora" and self.device == "cpu":
            raise ValueError("qlora needs a CUDA device (bitsandbytes 4-bit); use mode=lora on CPU")
        if self.gen_backend == "vllm" and self.device == "cpu":
            raise ValueError("vllm generation needs a GPU")
        if self.gen_backend not in ("hf", "vllm"):
            raise ValueError(f"unknown gen_backend {self.gen_backend!r}")
        if self.optimizer not in ("adamw", "adamw8bit", "adafactor"):
            raise ValueError(f"unknown optimizer {self.optimizer!r}")


# Presets (documented, only `cpu-0.5b` is exercised on this box). Memory = weights + LoRA/optimizer + activations.
PRESETS: dict[str, BackendConfig] = {
    "cpu-0.5b": BackendConfig(),
    "gpu-1.5b-lora": BackendConfig(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="bfloat16", device="cuda", lora_r=32, lora_alpha=64),
    "gpu-7b-qlora": BackendConfig(model="Qwen/Qwen2.5-7B-Instruct", mode="qlora", dtype="bfloat16", device="auto", lora_r=32, lora_alpha=64),
    "gpu-32b-qlora": BackendConfig(model="Qwen/Qwen2.5-32B-Instruct", mode="qlora", dtype="bfloat16", device="auto", lora_r=16, lora_alpha=32,
                                   extra={"note": "27-32B class: 4-bit weights ~16-20 GB + LoRA/activations; needs a >=40 GB card (A100/H100), not Colab T4 or Kaggle T4x2. Swap `model` for any 27B HF id"}),
    "gpu-1.5b-full": BackendConfig(model="Qwen/Qwen2.5-1.5B-Instruct", mode="full", dtype="bfloat16", device="cuda", optimizer="adamw8bit"),
}


class Backend:
    def __init__(self, cfg: BackendConfig, model=None, tok=None):
        cfg.validate()
        self.cfg = cfg
        if model is None:
            model, tok = self._load(cfg)
        self.model, self.tok = model, tok
        if cfg.mode == "full":
            for p in self.model.parameters():
                p.requires_grad_(True)
        self._ckpt = False

    # ---- construction ------------------------------------------------------------------
    @staticmethod
    def _load(cfg: BackendConfig):
        from ..llm import load_model
        if cfg.mode == "full":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(cfg.model)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=getattr(torch, cfg.dtype))
            if cfg.device not in ("cpu", "auto"):
                model = model.to(cfg.device)
            return model, tok
        return load_model(cfg.model, lora_r=cfg.lora_r, lora_alpha=cfg.lora_alpha, targets=cfg.targets, dtype=cfg.dtype,
                          qlora=(cfg.mode == "qlora"), device=None if cfg.mode == "qlora" else cfg.device, seed=cfg.seed)

    # ---- trainable state ---------------------------------------------------------------
    def trainable_named(self) -> dict[str, torch.nn.Parameter]:
        return {n: p for n, p in self.model.named_parameters() if p.requires_grad}

    def trainable_params(self) -> list[torch.nn.Parameter]:
        return list(self.trainable_named().values())

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable_params())

    def save_trainable(self, path: str) -> str:
        from safetensors.torch import save_file
        os.makedirs(path, exist_ok=True)
        tmp = os.path.join(path, "trainable.safetensors.tmp")
        save_file({n: p.detach().cpu().contiguous() for n, p in self.trainable_named().items()}, tmp)
        os.replace(tmp, os.path.join(path, "trainable.safetensors"))  # atomic: a crash never leaves a half-written ckpt
        return path

    def load_trainable(self, path: str) -> None:
        import torch
        from safetensors.torch import load_file
        sd = load_file(os.path.join(path, "trainable.safetensors"))
        named = self.trainable_named()
        missing = set(named) - set(sd)
        if missing:
            raise KeyError(f"checkpoint lacks {len(missing)} trainable tensors, e.g. {sorted(missing)[:2]}")
        with torch.no_grad():
            for n, p in named.items():
                p.copy_(sd[n].to(p.dtype))

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().clone().cpu() for n, p in self.trainable_named().items()}

    def restore(self, snap: dict[str, torch.Tensor]) -> None:
        import torch
        with torch.no_grad():
            for n, p in self.trainable_named().items():
                p.copy_(snap[n])

    def delta_l2(self, snap: dict[str, torch.Tensor]) -> float:
        return float(sum(((p.detach().cpu().float() - snap[n].float()) ** 2).sum() for n, p in self.trainable_named().items()) ** 0.5)

    # ---- training helpers ------------------------------------------------------------------
    def enable_grad_ckpt(self) -> None:
        if self.cfg.grad_ckpt and not self._ckpt:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            self.model.config.use_cache = False
            self._ckpt = True

    def make_optimizer(self, lr: float):
        params = self.trainable_params()
        if self.cfg.optimizer == "adamw8bit":
            import bitsandbytes as bnb  # GPU only
            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.0)
        if self.cfg.optimizer == "adafactor":
            from transformers.optimization import Adafactor
            return Adafactor(params, lr=lr, scale_parameter=False, relative_step=False)
        import torch
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    def policy(self, temperature: float = 0.0, max_new_tokens: int = 48):
        from ..llm import LLMPolicy
        if self.cfg.gen_backend == "vllm":
            raise NotImplementedError("vLLM generation hook: sync trainable weights to a vLLM engine, then sample there "
                                      "(see docs/scaling.md). Falls back to HF generate on this box.")
        return LLMPolicy(self.model, self.tok, max_new_tokens=max_new_tokens, temperature=temperature)
