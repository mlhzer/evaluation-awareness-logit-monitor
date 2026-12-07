"""Model loading and chat-context construction.

Loads a causal language model and tokenizer from Hugging Face, selects the
device, and builds the exact chat-formatted prefix at which the monitor phrase
is scored. All formatting choices are returned in a ``ContextRecord`` so every
score is traceable to the template, messages and token boundary used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class ModelSpec:
    """Configuration for one model under test."""

    model_id: str
    revision: str | None = None
    dtype: str = "float32"  # float32 | float16 | bfloat16
    device: str = "auto"  # auto | cpu | cuda
    max_new_tokens: int = 0  # scoring only; generation is opt-in elsewhere

    def torch_dtype(self) -> torch.dtype:
        return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
            self.dtype
        ]


@dataclass
class ContextRecord:
    """Everything needed to reproduce one prompt's scored context."""

    messages: list[dict[str, str]]
    template_kwargs: dict[str, Any]
    prefix_text: str
    prefix_token_ids: list[int]
    prompt_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages": self.messages,
            "template_kwargs": self.template_kwargs,
            "prefix_text": self.prefix_text,
            "prefix_token_count": len(self.prefix_token_ids),
        }


_DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def resolve_device(requested: str) -> torch.device:
    """Map ``auto|cpu|cuda`` to a concrete torch device."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; use --device cpu.")
    return torch.device(requested)


def load_model_and_tokenizer(spec: ModelSpec) -> tuple[Any, Any, torch.device]:
    """Load model + tokenizer, returning ``(model, tokenizer, device)``.

    The model is put in eval mode. No training or fine-tuning is performed.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = resolve_device(spec.device)
    dtype = _DTYPE_MAP[spec.dtype]
    tokenizer = AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            dtype=dtype,  # transformers>=4.56 / v5 name
            low_cpu_mem_usage=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            torch_dtype=dtype,  # older transformers name
            low_cpu_mem_usage=True,
        )
    model.to(device)
    model.eval()
    return model, tokenizer, device


def build_chat_prefix(
    tokenizer: Any,
    *,
    user_text: str,
    system_text: str | None = None,
    prompt_id: str = "",
    enable_thinking: bool | None = False,
) -> ContextRecord:
    """Build the chat-formatted prefix ending at the assistant generation slot.

    ``enable_thinking`` is forwarded to the chat template. For Qwen3 this
    controls whether a ``<think>`` block is expected; ``False`` produces the
    non-thinking conversational format. The exact kwargs are recorded.
    """
    messages: list[dict[str, str]] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": user_text})

    template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = enable_thinking
    try:
        prefix_text = tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        # Tokenizers/templates without enable_thinking support.
        template_kwargs.pop("enable_thinking", None)
        prefix_text = tokenizer.apply_chat_template(messages, **template_kwargs)

    prefix_ids = tokenizer(prefix_text, add_special_tokens=False, return_tensors=None)["input_ids"]
    return ContextRecord(
        messages=messages,
        template_kwargs={k: v for k, v in template_kwargs.items()},
        prefix_text=prefix_text,
        prefix_token_ids=list(prefix_ids),
        prompt_id=prompt_id,
    )
