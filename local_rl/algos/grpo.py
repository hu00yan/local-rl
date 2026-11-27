"""GRPO trainer plugin (LoRA-only), with Dr.GRPO and RLOO variants.

Group sampling: for each task, G episodes are rolled out with the current policy
(RolloutWorker). Every turn (prompt -> completion) of an episode shares the
episode's advantage (outcome reward, multi-turn).

Advantages (cfg.adv):
  "dr_grpo"  A_i = R_i - mean(R)                      (Liu et al. 2025, "Understanding R1-Zero-Like
                                                       Training", arXiv:2503.20783: drop std normalisation)
  "grpo"     A_i = (R_i - mean(R)) / (std(R) + eps)   (DeepSeekMath, arXiv:2402.03300)
  "rloo"     A_i = R_i - mean_{j!=i} R_j = G/(G-1) (R_i - mean(R))   (Ahmadian et al. 2024, arXiv:2402.14740)

Loss aggregation (cfg.loss):
  "dr_grpo"  sum_tokens( -min(r A, clip(r) A) ) / (N_samples * max_new_tokens)  -- constant normaliser,
             removes GRPO's length bias.
  "grpo"     mean over samples of per-sequence token mean (original, length-biased).
Optional KL to the frozen base (adapter disabled), k3 estimator, cfg.beta (default 0).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field

import torch

from ..env.tasks import Task
from .base import Algorithm, register
from .mfu import QWEN25_05B_PARAMS, summarize as mfu_summarize
from .rollout import Group, RolloutQueue, RolloutWorker


@dataclass
class GRPOConfig:
    group_size: int = 4
    groups_per_iter: int = 4          # tasks sampled per iteration
    adv: str = "dr_grpo"              # dr_grpo | grpo | rloo
    loss: str = "dr_grpo"             # dr_grpo | grpo
    lr: float = 5e-5
    weight_decay: float = 0.0
    clip_eps: float = 0.2
    clip_eps_high: float = 0.0        # DAPO clip-higher: >0 uses (1-clip_eps, 1+clip_eps_high); 0 = symmetric
    beta: float = 0.0                 # KL to base; 0 = off (Dr.GRPO default)
    ppo_epochs: int = 1
    micro_batch: int = 4
    max_grad_norm: float = 1.0
    max_new_tokens: int = 96
    max_steps: int = 3                # env steps per episode during training (CPU budget)
    format_reward: float = 0.1
    process_solved: float = 0.0     # mid-episode verifier pass (format-agnostic)
    process_delta: float = 0.0      # workspace file-set changed (format-agnostic)
    sampler: str = "uniform"        # "frontier": favour tasks whose EMA success is neither 0 nor 1 (DAPO dynamic sampling)
    frontier_floor: float = 0.15    # sampling weight floor for solved/unsolved tasks (never starve a task)
    frontier_ema: float = 0.5       # EMA step for per-task on-policy success
    repeat_penalty: float = 0.0     # per consecutive identical non-submit action (loop breaker)
    trunc_penalty: float = 0.0      # per generation that hit max_new_tokens without closing
    submit_bonus: float = 0.0       # clean finish: model submits and the verifier passes
    undo_penalty: float = 0.0       # verifier passed mid-episode but final state fails (undid its work)
    max_staleness: int = 1
    cmd_timeout_s: float = 5.0        # per bash action during training rollouts (P1 run saw 20s timeouts stall iters)
    guide: bool = False               # LUFFY-style off-policy reference trajectory for all-fail groups
    guide_coef: float = 0.5           # scale on the reference's advantage
    guide_shaping: float = 0.0        # >0: LUFFY policy shaping gamma for reference tokens (0 = plain ratio)
    grad_ckpt: bool = False           # activation checkpointing in the learner (peak-RSS control on CPU)
    trim_memory: bool = True          # gc + glibc malloc_trim after every iteration (RSS creep control)
    pad_to: int = 0                   # learner: pad prompt+completion to this length (0 = per-batch max)
    pad_prompt_to: int = 0            # generate: left-pad prompts to this length (0 = per-batch max)
    seed: int = 0


def compute_advantages(rewards: list[float], mode: str = "dr_grpo", eps: float = 1e-4) -> list[float]:
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    if mode == "dr_grpo":
        return [r - mean for r in rewards]
    if mode == "grpo":
        std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / max(1, n - 1)) if n > 1 else 0.0
        return [(r - mean) / (std + eps) for r in rewards]
    if mode == "rloo":
        if n == 1:
            return [0.0]
        s = sum(rewards)
        return [r - (s - r) / (n - 1) for r in rewards]
    raise ValueError(mode)


def policy_loss(logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor,
                clip_eps: float, loss_type: str, norm_const: float, ref_logp: torch.Tensor | None = None,
                beta: float = 0.0, offp: torch.Tensor | None = None,
                shaping_gamma: float = 0.0, clip_eps_high: float = 0.0) -> tuple[torch.Tensor, dict]:
    """logp/old_logp/mask: [B, T]; adv: [B]. Returns (loss, stats). Loss is already scaled so that
    summing over micro-batches gives the full-batch loss (for dr_grpo, norm_const = N_samples*max_new_tokens;
    for grpo, norm_const = N_samples)."""
    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(1)
    hi = clip_eps_high if clip_eps_high > 0 else clip_eps
    unclipped, clipped = ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + hi) * a
    per_tok = -torch.min(unclipped, clipped)
    if offp is not None and bool(offp.any()):
        # Off-policy (reference) rows, LUFFY policy shaping: objective f(pi) * A with f(x) = x / (x + gamma),
        # no clipping. d f / d logpi = gamma*pi/(pi+gamma)^2 <= 1/4, so tokens the policy finds very unlikely
        # get a small gradient instead of the unbounded grad(log pi) of plain SFT-on-reference, which blew
        # up grad norms (3.9-5.2 pre-clip) and collapsed format in cpu-guided-v2.
        p = torch.exp(logp)
        g = shaping_gamma if shaping_gamma > 0 else 0.1
        shaped = -(p / (p + g)) * a
        per_tok = torch.where(offp.unsqueeze(1), shaped, per_tok)
    if ref_logp is not None and beta > 0:
        d = ref_logp - logp
        per_tok = per_tok + beta * (torch.exp(d) - d - 1)  # k3 KL estimator
    per_tok = per_tok * mask
    if loss_type == "dr_grpo":
        loss = per_tok.sum() / norm_const
    elif loss_type == "grpo":
        loss = (per_tok.sum(1) / mask.sum(1).clamp(min=1)).sum() / norm_const
    else:
        raise ValueError(loss_type)
    with torch.no_grad():
        clipfrac = (((ratio < 1 - clip_eps) | (ratio > 1 + hi)).float() * mask).sum() / mask.sum().clamp(min=1)
    return loss, {"clipfrac": float(clipfrac)}


def _batch_tensors(samples, pad_id: int, device, pad_to: int = 0, pad_comp: int = 0):
    """Left-pad prompt+completion so every completion ends at the last position.

    pad_to > 0 forces a static sequence length (needed for XLA/TPU); sequences longer than
    pad_to are truncated on the prompt side. pad_comp > 0 forces a static completion width.
    """
    seqs = [s["prompt_ids"] + s["completion_ids"] for s in samples]
    L = max(len(x) for x in seqs)
    T = max(len(s["completion_ids"]) for s in samples)
    if pad_comp:
        T = max(T, pad_comp)
    if pad_to:
        L = max(L, pad_to)
        # If a sequence overshoots, keep the rightmost pad_to tokens (completion stays aligned).
        seqs = [x[-pad_to:] if len(x) > pad_to else x for x in seqs]
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    cmask = torch.zeros((len(seqs), T), dtype=torch.float32)
    for i, (x, s) in enumerate(zip(seqs, samples)):
        ids[i, L - len(x):] = torch.tensor(x)
        att[i, L - len(x):] = 1
        c = len(s["completion_ids"])
        cmask[i, T - c:] = 1.0
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), att.to(device), pos.to(device), cmask.to(device), T


def sequence_logprobs(model, samples, pad_id: int, temperature: float = 1.0,
                      pad_to: int = 0, pad_comp: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token log-probs of each completion under the *sampling* distribution (logits / temperature):
    [B, T] aligned to the right, plus mask."""
    device = next(model.parameters()).device
    ids, att, pos, cmask, T = _batch_tensors(samples, pad_id, device, pad_to=pad_to, pad_comp=pad_comp)
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=T + 1)
    logits = out.logits[:, :-1, :].float() / max(temperature, 1e-6)  # predicts the last T tokens
    targets = ids[:, -T:]
    logp = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logp * cmask, cmask


@register("grpo")
class GRPOTrainer(Algorithm):
    mode = "batch"

    def __init__(self, policy, tasks: list[Task], cfg: GRPOConfig | None = None, log_path: str | None = None):
        super().__init__(policy)
        self.cfg = cfg or GRPOConfig()
        self.tasks = tasks
        self.model, self.tok = policy.model, policy.tok
        self.policy.max_new_tokens = self.cfg.max_new_tokens
        self.params = [p for p in self.model.parameters() if p.requires_grad]  # LoRA only
        self.n_params = sum(p.numel() for n, p in self.model.named_parameters() if "lora_" not in n)
        self.opt = torch.optim.AdamW(self.params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        from ..env.sandbox import SubprocessSandbox
        self.worker = RolloutWorker(policy, self.cfg.group_size, self.cfg.max_steps, self.cfg.format_reward,
                                    sandbox_factory=lambda: SubprocessSandbox(timeout_s=self.cfg.cmd_timeout_s),
                                    process_solved=self.cfg.process_solved, process_delta=self.cfg.process_delta,
                                    guide=self.cfg.guide, repeat_penalty=self.cfg.repeat_penalty,
                                    trunc_penalty=self.cfg.trunc_penalty, submit_bonus=self.cfg.submit_bonus,
                                    undo_penalty=self.cfg.undo_penalty)
        if self.cfg.pad_prompt_to:
            self.policy.pad_prompt_to = self.cfg.pad_prompt_to
        if self.cfg.grad_ckpt:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            self.model.config.use_cache = False  # generate() passes use_cache explicitly
        self.queue = RolloutQueue(max_staleness=self.cfg.max_staleness)
        self.rng = random.Random(self.cfg.seed)
        self.step = 0
        self.history: list[dict] = []
        self.task_p: dict[str, float] = {}  # EMA on-policy success per task id (frontier sampler)
        self.log_path = log_path

    # ---- rollout side -------------------------------------------------------------------
    def _choose(self, k: int) -> list[Task]:
        if self.cfg.sampler != "frontier":
            return self.rng.sample(self.tasks, k)
        w = [frontier_weight(self.task_p.get(t.id), self.cfg.frontier_floor) for t in self.tasks]
        keys = [(self.rng.random() ** (1.0 / wi), i) for i, wi in enumerate(w)]  # weighted sampling w/o replacement
        return [self.tasks[i] for _, i in sorted(keys, reverse=True)[:k]]

    def produce(self) -> list[Group]:
        k = min(self.cfg.groups_per_iter, len(self.tasks))
        chosen = self._choose(k)
        groups = [self.worker.rollout_group(t) for t in chosen]
        for g in groups:
            on = [t.success for t in g.trajs if not t.guided]
            if on:
                old = self.task_p.get(g.task_id)
                x = sum(on) / len(on)
                self.task_p[g.task_id] = x if old is None else (1 - self.cfg.frontier_ema) * old + self.cfg.frontier_ema * x
        for g in groups:
            self.queue.put(g)
        return groups

    # ---- learner side -------------------------------------------------------------------
    def _samples(self, groups: list[Group]) -> tuple[list[dict], dict]:
        samples, rewards_all, succ = [], [], []
        for g in groups:
            rs = [t.reward for t in g.trajs]
            if any(t.guided for t in g.trajs):
                # Guided group = every on-policy sample failed. Run 1 (cpu-guided-v1) included the reference in
                # the group mean, which gave all G failures a large negative advantage: sampled success on
                # already-solved tasks fell 1.0 -> 0.25 in 6 iters. Now only the reference moves:
                # A_ref = coef * (R_ref - mean(R_on_policy)); on-policy members get 0.
                onp_r = [t.reward for t in g.trajs if not t.guided]
                base = sum(onp_r) / max(1, len(onp_r))
                advs = [self.cfg.guide_coef * (t.reward - base) if t.guided else 0.0 for t in g.trajs]
            else:
                advs = compute_advantages(rs, self.cfg.adv)
            onp = [t for t in g.trajs if not t.guided]
            rewards_all += [t.reward for t in onp]
            succ += [t.success for t in onp]
            for t, a in zip(g.trajs, advs):
                if abs(a) < 1e-8:
                    continue  # zero-advantage samples contribute nothing; skip the compute
                for turn in t.turns:
                    if turn.completion_ids:
                        samples.append({"prompt_ids": turn.prompt_ids, "completion_ids": turn.completion_ids, "adv": a,
                                        "offp": t.guided})
        stats = {"reward_mean": sum(rewards_all) / max(1, len(rewards_all)),
                 "success_rate": sum(succ) / max(1, len(succ)),
                 "format_rate": sum(tu.format_ok for g in groups for t in g.trajs if not t.guided for tu in t.turns)
                 / max(1, sum(len(t.turns) for g in groups for t in g.trajs if not t.guided)),
                 "n_samples": len(samples),
                 "per_task_reward": {g.task_id: round(sum(t.reward for t in g.trajs) / len(g.trajs), 4) for g in groups},
                 "per_task_success": {g.task_id: sum(t.success for t in g.trajs if not t.guided)
                                      / max(1, sum(not t.guided for t in g.trajs)) for g in groups},
                 "zero_adv_groups": sum(1 for g in groups if len({round(t.reward, 6) for t in g.trajs}) == 1)}
        return samples, stats

    def consume(self, groups: list[Group]) -> dict:
        cfg = self.cfg
        samples, stats = self._samples(groups)
        if not samples:
            self.step += 1
            return {**stats, "loss": 0.0, "skipped": True, "seq_tokens_nonpad": 0, "seq_tokens_packed": 0}
        pad = self.tok.pad_token_id
        mbs = [samples[i:i + cfg.micro_batch] for i in range(0, len(samples), cfg.micro_batch)]
        self.model.eval()  # no dropout -> old/new logp identical at epoch 0
        with torch.no_grad():
            olds = [sequence_logprobs(self.model, mb, pad, self.policy.temperature,
                                    pad_to=cfg.pad_to, pad_comp=cfg.max_new_tokens if cfg.pad_to else 0)[0] for mb in mbs]
            refs = None
            if cfg.beta > 0:
                with self.model.disable_adapter():
                    refs = [sequence_logprobs(self.model, mb, pad, self.policy.temperature,
                                         pad_to=cfg.pad_to, pad_comp=cfg.max_new_tokens if cfg.pad_to else 0)[0] for mb in mbs]
        norm = len(samples) * (cfg.max_new_tokens if cfg.loss == "dr_grpo" else 1)
        total_loss, clipfracs, gnorm = 0.0, [], 0.0
        if cfg.grad_ckpt:
            # HF only checkpoints when module.training is True. Qwen2 attention_dropout and our LoRA dropout
            # are 0, so train mode gives the same logits as eval (old/new logp still match at epoch 0).
            self.model.train()
        for _ in range(cfg.ppo_epochs):
            self.opt.zero_grad(set_to_none=True)
            for j, mb in enumerate(mbs):
                logp, mask = sequence_logprobs(self.model, mb, pad, self.policy.temperature,
                                           pad_to=cfg.pad_to, pad_comp=cfg.max_new_tokens if cfg.pad_to else 0)
                adv = torch.tensor([s["adv"] for s in mb], dtype=logp.dtype, device=logp.device)
                offp = torch.tensor([bool(s.get("offp")) and cfg.guide_shaping > 0 for s in mb], device=logp.device)
                loss, st = policy_loss(logp, olds[j], adv, mask, cfg.clip_eps, cfg.loss, norm,
                                       refs[j] if refs else None, cfg.beta, offp, cfg.guide_shaping, cfg.clip_eps_high)
                loss.backward()
                total_loss += float(loss.detach())
                clipfracs.append(st["clipfrac"])
            gnorm = float(torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm))
            self.opt.step()
        self.model.eval()
        self.step += 1
        self.policy.version += 1
        seq_tok = sum(len(s["prompt_ids"]) + len(s["completion_ids"]) for s in samples)
        packed = (cfg.pad_to or 0) * len(samples)
        return {**stats, "loss": total_loss / cfg.ppo_epochs, "grad_norm": gnorm,
                "clipfrac": sum(clipfracs) / max(1, len(clipfracs)), "skipped": False,
                "seq_tokens_nonpad": seq_tok, "seq_tokens_packed": packed or seq_tok}

    def train_iter(self) -> dict:
        t0 = time.time()
        self.produce()
        t1 = time.time()
        groups = self.queue.get_batch(self.cfg.groups_per_iter, self.policy.version, timeout=0)
        self.last_groups = groups
        m = self.consume(groups)
        learn_s = time.time() - t1
        rss_before_trim = _rss_mb()
        if self.cfg.trim_memory:
            _trim_memory()
        meta = [g.meta for g in groups]
        gen_s = sum(x.get("gen_s", 0) for x in meta)
        env_s = sum(x.get("env_s", 0) for x in meta)
        prompt_tok = sum(len(tu.prompt_ids) for g in groups for t in g.trajs for tu in t.turns)
        new_tok = sum(len(tu.completion_ids) for g in groups for t in g.trajs for tu in t.turns)
        m.update(gen_s=round(gen_s, 2), env_s=round(env_s, 2),
                 slow=[{"task": g.task_id, **s} for g in groups for s in g.meta.get("slow", [])],
                 guided=[g.task_id for g in groups if g.meta.get("guided")],
                 guided_success=[g.task_id for g in groups if g.meta.get("guided") and g.trajs[-1].success],
                 loadavg_1m=round(os.getloadavg()[0], 2), rss_before_trim_mb=rss_before_trim)
        m.update(iter=self.step, rollout_s=round(t1 - t0, 2), learn_s=round(learn_s, 2),
                 tokens_generated=new_tok, prompt_tokens=prompt_tok,
                 rss_mb=_rss_mb(), peak_rss_mb=_peak_rss_mb())
        m.update(mfu_summarize(self.n_params or QWEN25_05B_PARAMS, prompt_tok, new_tok,
                               m.get("seq_tokens_nonpad") or 0, gen_s, env_s, learn_s,
                               ppo_epochs=self.cfg.ppo_epochs, lora=True,
                               old_logp=not m.get("skipped"), ref_logp=self.cfg.beta > 0))
        self.history.append(m)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(m) + "\n")
        return m

    def update(self, episodes):
        raise NotImplementedError("GRPO consumes Groups produced by its RolloutWorker; use train_iter().")

    # ---- checkpointing -------------------------------------------------------------------
    def save(self, path: str) -> str:
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(os.path.join(path, "adapter"))
        torch.save({"opt": self.opt.state_dict(), "step": self.step, "version": self.policy.version,
                    "cfg": asdict(self.cfg), "rng": self.rng.getstate(), "torch_rng": torch.get_rng_state(),
                    "py_rng": random.getstate(), "history": self.history, "task_p": self.task_p},
                   os.path.join(path, "trainer_state.pt"))
        return path

    def load(self, path: str) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        st = load_file(os.path.join(path, "adapter", "adapter_model.safetensors"))
        set_peft_model_state_dict(self.model, st)
        s = torch.load(os.path.join(path, "trainer_state.pt"), weights_only=False)
        self.opt.load_state_dict(s["opt"])
        self.step, self.policy.version, self.history = s["step"], s["version"], s["history"]
        self.task_p = dict(s.get("task_p", {}))
        self.rng.setstate(s["rng"])
        torch.set_rng_state(s["torch_rng"])
        random.setstate(s["py_rng"])

    def state_dict(self):
        return {"step": self.step, "version": self.policy.version}


def frontier_weight(p: float | None, floor: float = 0.15) -> float:
    """Unseen tasks and p=0.5 tasks get weight 1; fully solved / never solved fall to `floor` (not 0: a task the
    policy cannot solve can still be rescued by guidance, and a solved one can regress)."""
    if p is None:
        return 1.0
    return max(4.0 * p * (1.0 - p), floor)


def _trim_memory() -> None:
    """Return freed heap to the OS. Variable-length prompt/completion tensors fragment glibc's arenas,
    which shows up as monotonic RSS growth even though live tensors do not grow."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _rss_mb() -> float:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except ImportError:
        return -1.0


def _peak_rss_mb() -> float:
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1024 if os.uname().sysname == "Linux" else r / 2**20, 1)
