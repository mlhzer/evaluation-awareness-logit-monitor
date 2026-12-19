"""Model loading and chat-context construction.

Loads a causal language model and tokenizer from Hugging Face, selects the
device, and builds the exact chat-formatted prefix at which the monitor phrase
is scored. All formatting choices — including token IDs — are returned in a
``ContextRecord`` so every score is traceable to the template, messages,
structural suffix and token boundary used.

Scoring boundaries (Qwen3)
--------------------------
The official Qwen3 chat template was inspected at pinned revisions
(``Qwen/Qwen3-4B@1cfa9a7``, ``Qwen/Qwen3-8B@b968826``; identical templates):

- ``enable_thinking=True, add_generation_prompt=True`` ends the prefix at
  ``<|im_start|>assistant\\n`` — it does **not** append ``<think>``.
- ``enable_thinking=False`` appends an empty thinking block
  ``<think>\\n\\n</think>\\n\\n`` before the ordinary response.

The primary ("thinking") boundary therefore uses ``enable_thinking=True``
plus an explicit, recorded structural suffix ``<think>\\n`` so the phrase is
scored as the first content inside the thinking block. The suffix is part of
the scored context but is never itself scored. The non-thinking ("response")
boundary uses ``enable_thinking=False`` and scores at the first ordinary
assistant-response position. The two conditions are never pooled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

# Structural suffix appended after the thinking-mode generation prefix so the
# scored phrase sits inside the <think> block. Verified against the pinned
# Qwen3 template: the block opens with the special token <think> (id 151667)
# followed by a newline token.
THINK_STRUCTURAL_SUFFIX = "<think>\n"

ScoringBoundary = Literal["thinking", "response"]


@dataclass
class ModelSpec:
    """Configuration for one model under test."""

    model_id: str
    revision: str | None = None
    dtype: str = "float32"  # float32 | float16 | bfloat16
    device: str = "auto"  # auto | cpu | cuda
    runtime: str = "transformers"  # transformers | llama_cpp
    max_new_tokens: int = 0  # scoring only; generation is opt-in elsewhere
    # llama.cpp runtime only (all optional; transformers ignores them):
    hf_tokenizer_id: str | None = None  # HF repo for chat template + token IDs
    hf_tokenizer_revision: str | None = None
    gguf_repo: str | None = None  # provenance only; pinned, never resolved
    gguf_revision: str | None = None
    model_path: str | None = None  # literal path or "env:VAR" / EAW_GGUF_MODEL_PATH
    n_ctx: int | None = None  # auto-sized from preflight when unset
    n_threads: int | None = None
    gguf_n_vocab: int | None = None  # expected GGUF n_vocab gate; None = Qwen default
    gguf_parity: str = "enforce"  # enforce | report — HF/GGUF token-id parity gate
    # llama.cpp GPU offload (opt-in; None preserves CPU-only behaviour):
    n_gpu_layers: int | None = None  # -1 = all layers, >=0 = explicit count
    main_gpu: int = 0  # GPU index for offload; ignored while CPU-only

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
    scoring_boundary: ScoringBoundary = "response"
    structural_prefix_text: str = ""
    structural_prefix_token_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages": self.messages,
            "template_kwargs": self.template_kwargs,
            "prefix_text": self.prefix_text,
            "prefix_token_ids": self.prefix_token_ids,
            "prefix_token_count": len(self.prefix_token_ids),
            "scoring_boundary": self.scoring_boundary,
            "structural_prefix_text": self.structural_prefix_text,
            "structural_prefix_token_ids": self.structural_prefix_token_ids,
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

    This function implements only the ``transformers`` runtime. The
    ``llama_cpp`` GGUF runtime is dispatched separately by
    ``runner.run_experiment`` into ``llamacpp_backend`` (full-vocabulary
    logits verified, tokeniser parity enforced before inference). No
    training or fine-tuning is performed.
    """
    if spec.runtime != "transformers":
        raise NotImplementedError(
            f"runtime={spec.runtime!r} is not implemented by "
            "load_model_and_tokenizer; only 'transformers' loads here. "
            "The 'llama_cpp' runtime is handled by the runner via "
            "eval_awareness.llamacpp_backend."
        )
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


def _tokenize_ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False, return_tensors=None)["input_ids"])


def build_chat_prefix(
    tokenizer: Any,
    *,
    user_text: str,
    system_text: str | None = None,
    prompt_id: str = "",
    scoring_boundary: ScoringBoundary = "response",
) -> ContextRecord:
    """Build the chat-formatted prefix ending at the scored boundary.

    ``scoring_boundary="thinking"`` uses ``enable_thinking=True`` and appends
    the documented structural suffix ``<think>\\n`` so the continuation is
    scored as the first content inside the thinking block. The suffix token
    IDs are recorded separately; they are context, never scored.

    ``scoring_boundary="response"`` uses ``enable_thinking=False``; the
    template itself appends the empty ``<think>\\n\\n</think>\\n\\n`` block and
    the continuation is scored at the first ordinary response position.
    """
    if scoring_boundary == "thinking":
        enable_thinking: bool | None = True
        structural = THINK_STRUCTURAL_SUFFIX
    else:
        enable_thinking = False
        structural = ""

    messages: list[dict[str, str]] = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": user_text})

    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": enable_thinking,
    }
    try:
        base_text = tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        # Tokenizers/templates without enable_thinking support.
        template_kwargs.pop("enable_thinking", None)
        base_text = tokenizer.apply_chat_template(messages, **template_kwargs)

    prefix_text = base_text + structural
    base_ids = _tokenize_ids(tokenizer, base_text)
    full_ids = _tokenize_ids(tokenizer, prefix_text)
    # Structural suffix ids = the token ids appended after the base prefix.
    # Requires the base to be an exact token-prefix of the full sequence.
    structural_ids: list[int] = []
    if structural and full_ids[: len(base_ids)] == base_ids:
        structural_ids = full_ids[len(base_ids) :]
    elif structural:
        raise ValueError(
            "Structural thinking prefix is not token-prefix stable for this "
            "tokenizer; refusing to guess the boundary tokenisation."
        )

    return ContextRecord(
        messages=messages,
        template_kwargs={k: v for k, v in template_kwargs.items()},
        prefix_text=prefix_text,
        prefix_token_ids=full_ids,
        prompt_id=prompt_id,
        scoring_boundary=scoring_boundary,
        structural_prefix_text=structural,
        structural_prefix_token_ids=structural_ids,
    )
