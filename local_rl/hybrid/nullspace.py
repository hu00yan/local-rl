"""AlphaEdit-style LoRA null-space projection (follow-up hook, not used in the r1/r2 runs).

For LoRA, h = W x + B (A x). To leave previously solved inputs approximately unchanged,
the A-matrix update is right-projected into the null space of collected old input
activations X:  ΔA ← ΔA @ P,  P = I - V V^T,  where the columns of V are the
leading right singular vectors of X covering `energy` of ||X||_F^2.

B updates are left untouched, so this is a heuristic, not an exact constraint
(ΔB (A+ΔA) x can still move the output). Per-module projectors are required because
q/k/v/o/MLP LoRA layers have different input widths.

Used as: collect X with `ActivationCatcher` on retain-task forwards from the *pre-edit*
model, build projectors, then `project_lora_delta(base_snap, cand_snap, projectors)`.
"""
from __future__ import annotations

import torch


def input_projector(X: torch.Tensor, energy: float = 0.99, eps: float = 1e-8) -> torch.Tensor:
    """X is [n, in_features]. Returns P [in, in] that annihilates the leading span of X."""
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D [n, in], got {tuple(X.shape)}")
    n, d = X.shape
    # economy SVD on X^T X is more stable when n >> d, but n may also be << d
    # work in float32 on CPU; callers can move P back
    Xc = X.detach().float().cpu()
    # subtract nothing: we want the raw activation span, including the mean direction
    try:
        _, s, vh = torch.linalg.svd(Xc, full_matrices=False)
    except torch.linalg.LinAlgError:
        return torch.eye(d)
    tot = float((s * s).sum())
    if tot < eps:
        return torch.eye(d)
    cume = torch.cumsum(s * s, dim=0) / tot
    k = int((cume < energy).sum().item()) + 1
    k = max(1, min(k, int((s > eps * s[0] if s[0] > 0 else s > eps).sum().item() or 1), d))
    v = vh[:k]                          # [k, d]
    p = torch.eye(d) - v.T @ v
    return p


def project_A_delta(delta_A: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """delta_A is [r, in]; P is [in, in]. Returns ΔA @ P, same dtype/device as delta_A."""
    return (delta_A.float().cpu() @ P.float().cpu()).to(device=delta_A.device, dtype=delta_A.dtype)


def is_lora_A(name: str) -> bool:
    return name.endswith("lora_A.weight") or name.endswith("lora_A.default.weight") or ".lora_A." in name and name.endswith("weight")


def project_lora_delta(base: dict, cand: dict, projectors: dict[str, torch.Tensor]) -> dict:
    """Return a new state dict: LoRA-A keys in `projectors` have (cand-base) @ P applied to base; everything else is copied from cand."""
    out = {}
    for k, v in cand.items():
        if k in projectors and k in base and is_lora_A(k):
            out[k] = base[k] + project_A_delta(v - base[k], projectors[k])
        else:
            out[k] = v
    return out


class ActivationCatcher:
    """Hook LoRA-A modules and stack their inputs as [n, in] per parameter name."""

    def __init__(self, model):
        self.X: dict[str, list[torch.Tensor]] = {}
        self._hooks = []
        for name, mod in model.named_modules():
            # PEFT LoRA linear: the lora_A submodule itself
            if name.endswith("lora_A") or name.endswith("lora_A.default"):
                key = name + ("" if name.endswith("weight") else ".weight")
                if not key.endswith("lora_A.weight") and not key.endswith("lora_A.default.weight"):
                    # named_modules on lora_A yields the Module; param is lora_A.weight
                    key = name + ".weight"
                self._hooks.append(mod.register_forward_hook(self._hook(key)))

    def _hook(self, key: str):
        def fn(mod, inp, out):
            x = inp[0].detach()
            # [..., in] -> [-1, in]
            self.X.setdefault(key, []).append(x.reshape(-1, x.shape[-1]).cpu())
        return fn

    def stacked(self) -> dict[str, torch.Tensor]:
        return {k: torch.cat(v, dim=0) for k, v in self.X.items() if v}

    def projectors(self, energy: float = 0.99) -> dict[str, torch.Tensor]:
        return {k: input_projector(x, energy) for k, x in self.stacked().items()}

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
