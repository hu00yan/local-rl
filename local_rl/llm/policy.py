"""A real LLM policy speaking the env's text protocol.

- load_model(): any HF causal LM (default Qwen/Qwen2.5-0.5B-Instruct on CPU), wrapped with a peft LoRA.
  Optional 4-bit QLoRA (bitsandbytes, CUDA only) for the Colab path.
- LLMPolicy.generate_batch(): left-padded batched sampling; returns token ids so the
  trainer can recompute log-probs exactly (no reliance on generate() scores).
- LLMPolicy.act(): Policy interface for run_episode / any Algorithm.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

import torch

from ..algos.base import Policy
from ..env.textio import parse_action_strict
from ..schema import Action, Observation

SYSTEM_PROMPT = (
    "You are a terminal agent working inside a small sandbox directory. "
    "Each turn, reply with exactly ONE action as JSON inside <action></action> and nothing else.\n"
    "Actions:\n"
    '<action>{"type":"bash","command":"echo hi > a.txt"}</action>\n'
    '<action>{"type":"write_file","path":"a.py","content":"print(1)\\n"}</action>\n'
    '<action>{"type":"read_file","path":"a.py"}</action>\n'
    '<action>{"type":"submit"}</action>  (when the task is done)'
)

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def load_model(name: str = "Qwen/Qwen2.5-0.5B-Instruct", lora_r: int = 16, lora_alpha: int = 32,
               lora_dropout: float = 0.0, targets: list[str] | None = None, dtype: str = "float32",
               qlora: bool = False, device: str | None = None, adapter_path: str | None = None, seed: int = 0):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": getattr(torch, dtype)}
    if qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kw["device_map"] = "auto"
    base = AutoModelForCausalLM.from_pretrained(name, **kw)
    if qlora:
        from peft import prepare_model_for_kbit_training
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    elif device:
        base = base.to(device)
    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    else:
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                         target_modules=targets or DEFAULT_TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg)
    return model, tok


def make_tiny_model(tok, seed: int = 0, lora_r: int = 4):
    """Randomly initialised 2-layer Qwen2 for fast unit tests (no download beyond the tokenizer)."""
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
    set_seed(seed)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=2048,
                      tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    base = Qwen2ForCausalLM(cfg)
    return get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                           task_type="CAUSAL_LM"))


@dataclass
class GenOutput:
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    meta: dict = field(default_factory=dict)


class LLMPolicy(Policy):
    def __init__(self, model, tok, max_new_tokens: int = 96, temperature: float = 1.0, top_p: float = 1.0,
                 system_prompt: str = SYSTEM_PROMPT, max_prompt_tokens: int = 768, action_prefix: str = '<action>{"type": "',
                 stop_strings: tuple[str, ...] = ("</action>",)):
        self.model, self.tok = model, tok
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p
        self.system_prompt = system_prompt
        self.max_prompt_tokens = max_prompt_tokens
        # Prefilled into the assistant turn (not trained on): nudges tiny models into the protocol.
        self.action_prefix = action_prefix
        self.stop_strings = list(stop_strings) if stop_strings else None
        self.pad_prompt_to = 0  # 0 = pad to the batch max; >0 = static left-pad (XLA/TPU)
        self.version = 0  # incremented by the learner after each update (staleness tracking)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def prompt_ids(self, obs_text: str) -> list[int]:
        msgs = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": obs_text}]
        if getattr(self.tok, "chat_template", None):
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
        else:
            ids = self.tok(self.system_prompt + "\n\n" + obs_text + "\n\nAction:")["input_ids"]
        ids = list(ids)
        if self.action_prefix:
            ids += self.tok(self.action_prefix, add_special_tokens=False)["input_ids"]
        return ids[-self.max_prompt_tokens:]

    @torch.no_grad()
    def generate_batch(self, obs_texts: list[str]) -> list[GenOutput]:
        prompts = [self.prompt_ids(t) for t in obs_texts]
        L = max(len(p) for p in prompts)
        if self.pad_prompt_to:
            L = max(L, self.pad_prompt_to)
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in prompts], device=self.device)
        mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        was_training = self.model.training
        self.model.eval()
        # use_cache=True is passed explicitly: GRPOConfig.grad_ckpt sets model.config.use_cache=False
        # so the learner can checkpoint, but generate must still use a KV cache (otherwise every
        # decode step is a full-sequence forward). HF now reads use_cache from generation_config,
        # not model.config, but we do not want to depend on that.
        out = self.model.generate(input_ids=ids, attention_mask=mask, do_sample=self.temperature > 0,
                                  temperature=self.temperature if self.temperature > 0 else None,
                                  top_p=self.top_p, top_k=None, max_new_tokens=self.max_new_tokens,
                                  pad_token_id=pad, eos_token_id=self.tok.eos_token_id,
                                  use_cache=True,
                                  stop_strings=self.stop_strings, tokenizer=self.tok if self.stop_strings else None)
        if was_training:
            self.model.train()
        res = []
        eos = {self.tok.eos_token_id, pad}
        for i, p in enumerate(prompts):
            comp = out[i, L:].tolist()
            cut = next((j for j, t in enumerate(comp) if t in eos), None)
            if cut is not None:
                # keep a sampled EOS (model learns to stop); drop post-stop padding (never sampled)
                comp = comp[: cut + 1] if comp[cut] == self.tok.eos_token_id else comp[:cut]
            text = (self.action_prefix or "") + self.tok.decode(comp, skip_special_tokens=True)
            stopped = cut is not None or any(text.rstrip().endswith(x) for x in (self.stop_strings or []))
            res.append(GenOutput(p, comp, text, {"truncated": not stopped}))
        return res

    def act(self, obs_text: str, obs: Observation) -> Action:
        g = self.generate_batch([obs_text])[0]
        return parse_action_strict(g.text)[0]
