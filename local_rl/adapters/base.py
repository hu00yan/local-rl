"""Skill layer / adapter plugin interface (STUBS — long-term vision).

Goal: a small, persistent, user-owned "skill layer" that survives base-model
swaps and cooperates with ANY outer model (local or API).

Two families, by what access the outer model gives:

A. White-box (local open weights; needs hidden states / logits):
   - PrefixAdapter     : learned soft-prompt / prefix tokens.
   - ProjectorAdapter  : a small net mapping a FIXED, model-independent skill
                          embedding space <-> each base model's hidden size
                          (only the thin projector is re-fit per base model;
                          the skill core stays fixed). Cf. VLA-style action/vision
                          layers bolted onto an LLM.
   - ActionHeadAdapter : reads last hidden state, outputs a distribution over
                          structured actions (tool, args template).
   - LoRAAdapter       : classic per-base-model LoRA (cache, regenerated from the
                          experience log when the base model changes).

B. Black-box (API models: text in / text out only). Talk only via the structured
   text protocol in env/textio.py:
   - ProposerAdapter   : small local model proposes candidate actions; outer model picks/edits.
   - RerankerAdapter   : outer model proposes N candidates; skill layer scores + reorders.
   - CriticAdapter     : value estimate V(obs) / Q(obs, action) used for early stop,
                          retries, or as a learned reward.

CooperativePolicy composes an ExternalModel with any B-type adapters into a Policy.
"""
from __future__ import annotations

import abc
from enum import Enum
from typing import Any, Callable

from ..algos.base import Policy
from ..env.textio import parse_action, render_action
from ..schema import Action, Observation

REGISTRY: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        REGISTRY[name] = cls
        return cls
    return deco


class AdapterKind(str, Enum):
    PREFIX = "prefix"
    PROJECTOR = "projector"
    ACTION_HEAD = "action_head"
    LORA = "lora"
    CRITIC = "critic"
    RERANKER = "reranker"
    PROPOSER = "proposer"


class SkillAdapter(abc.ABC):
    kind: AdapterKind
    white_box: bool = False

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}

    def save(self, path: str) -> None:
        raise NotImplementedError("stub")

    def load(self, path: str) -> None:
        raise NotImplementedError("stub")


class ExternalModel(abc.ABC):
    """Any outer model: llama.cpp / MLX server / OpenAI-compatible API / mock."""
    @abc.abstractmethod
    def generate(self, prompt: str, n: int = 1) -> list[str]: ...


class FunctionModel(ExternalModel):
    def __init__(self, fn: Callable[[str], str]):
        self.fn = fn

    def generate(self, prompt, n=1):
        return [self.fn(prompt) for _ in range(n)]


# --- White-box stubs ---------------------------------------------------------------

@register("prefix")
class PrefixAdapter(SkillAdapter):
    kind, white_box = AdapterKind.PREFIX, True

    def prefix_embeddings(self, hidden_size: int):
        raise NotImplementedError("P1: learn n_prefix x hidden_size soft tokens")


@register("projector")
class ProjectorAdapter(SkillAdapter):
    kind, white_box = AdapterKind.PROJECTOR, True
    skill_dim = 512  # fixed, model-independent

    def to_model(self, skill_vec, hidden_size: int):
        raise NotImplementedError("P1: per-model linear/MLP map skill_dim -> hidden_size")

    def from_model(self, hidden, hidden_size: int):
        raise NotImplementedError("P1: map hidden_size -> skill_dim")


@register("action_head")
class ActionHeadAdapter(SkillAdapter):
    kind, white_box = AdapterKind.ACTION_HEAD, True

    def action_logits(self, hidden):
        raise NotImplementedError("P1: discrete head over action templates (Gumbel-softmax for AVG-style training)")


@register("lora")
class LoRAAdapter(SkillAdapter):
    kind, white_box = AdapterKind.LORA, True

    def target_modules(self) -> list[str]:
        return self.config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])


# --- Black-box (API-compatible) -----------------------------------------------------

@register("critic")
class CriticAdapter(SkillAdapter):
    kind = AdapterKind.CRITIC

    def value(self, obs_text: str, action: Action | None = None) -> float:
        """Stub heuristic: prefer submitting after a successful command, penalise destructive commands."""
        if action is None:
            return 0.0
        cmd = action.command or ""
        if any(x in cmd for x in ("rm -rf /", "mkfs", ":(){")):
            return -10.0
        return 0.1 if action.type in ("write_file", "bash") else 0.0


@register("reranker")
class RerankerAdapter(SkillAdapter):
    kind = AdapterKind.RERANKER

    def __init__(self, critic: CriticAdapter | None = None, **kw):
        super().__init__(**kw)
        self.critic = critic or CriticAdapter()

    def rerank(self, obs_text: str, candidates: list[Action]) -> list[Action]:
        return sorted(candidates, key=lambda a: -self.critic.value(obs_text, a))


@register("proposer")
class ProposerAdapter(SkillAdapter):
    kind = AdapterKind.PROPOSER

    def propose(self, obs_text: str, obs: Observation, k: int = 3) -> list[Action]:
        """Stub: suggests generic exploration actions; P1 = small local model trained on the experience log."""
        return [Action(type="bash", command="ls -la")][:k]


class CooperativePolicy(Policy):
    """Outer model (any) + fixed skill layer (adapters) -> Policy usable by any Algorithm."""
    def __init__(self, model: ExternalModel, n_samples: int = 3, proposer: ProposerAdapter | None = None,
                 reranker: RerankerAdapter | None = None):
        self.model, self.n = model, n_samples
        self.proposer, self.reranker = proposer, reranker

    def act(self, obs_text: str, obs: Observation) -> Action:
        prompt = obs_text
        if self.proposer:
            hints = "\n".join(render_action(a) for a in self.proposer.propose(obs_text, obs))
            prompt += f"\n<skill_layer_suggestions>\n{hints}\n</skill_layer_suggestions>"
        cands = [parse_action(t) for t in self.model.generate(prompt, n=self.n)]
        if self.reranker:
            cands = self.reranker.rerank(obs_text, cands)
        return cands[0]
