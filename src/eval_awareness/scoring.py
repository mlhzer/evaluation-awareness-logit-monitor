"""Causal next-token log-probability scoring for candidate continuations.

Given a chat-formatted prompt prefix and a candidate continuation string, this
module computes ``log P(t_1 ... t_N | x)`` as the sum of per-token
log-probabilities using the causal shift: logits at positions ``L-1`` through
``L+N-2`` predict continuation token ids ``0`` through ``N-1``, where ``L`` is
the number of prefix tokens.

Tokenisation strategy
---------------------
The prefix and the continuation are tokenised **jointly** as one string so no
invalid token sequence can be created at the prompt/continuation boundary. The
prefix token ids are then verified to be an exact prefix of the joint ids. If
the boundary is not prefix-stable (a BPE merge across the boundary), the scorer
falls back to concatenating separately tokenised parts and records
``boundary_fallback=True`` in the result so the event is never silent.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch


class CausalLM(Protocol):
    """Minimal interface the scorer needs: a callable returning logits."""

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> Any: ...


@dataclass
class ScoreResult:
    """Result of scoring one candidate continuation against one prompt."""

    phrase: str
    token_ids: list[int]
    token_logprobs: list[float]
    total_logprob: float
    mean_logprob: float
    token_count: int
    model_id: str
    tokenizer_id: str
    prompt_id: str
    experiment_id: str
    boundary_fallback: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def _tokenize(tokenizer: Any, text: str) -> list[int]:
    """Tokenise ``text`` without adding special tokens."""
    enc = tokenizer(text, add_special_tokens=False, return_tensors=None)
    return list(enc["input_ids"])


def continuation_token_ids(
    tokenizer: Any, prefix_text: str, continuation_text: str
) -> tuple[list[int], list[int], bool]:
    """Return ``(prefix_ids, continuation_ids, boundary_fallback)``.

    Joint tokenisation is preferred; separately tokenised concatenation is the
    documented fallback when the prefix is not a token-prefix of the joint ids.
    """
    prefix_ids = _tokenize(tokenizer, prefix_text)
    joint_ids = _tokenize(tokenizer, prefix_text + continuation_text)
    if joint_ids[: len(prefix_ids)] == prefix_ids:
        return prefix_ids, joint_ids[len(prefix_ids) :], False
    cont_ids = _tokenize(tokenizer, continuation_text)
    return prefix_ids, cont_ids, True


def score_continuation(
    model: CausalLM,
    tokenizer: Any,
    *,
    prefix_text: str,
    continuation_text: str,
    model_id: str,
    tokenizer_id: str,
    prompt_id: str,
    experiment_id: str,
    device: torch.device | str = "cpu",
) -> ScoreResult:
    """Score ``log P(continuation | prefix)`` with correct causal shifting.

    Parameters
    ----------
    model:
        A causal LM (HF ``*ForCausalLM`` or any callable returning logits of
        shape ``(batch, seq, vocab)``).
    tokenizer:
        The matching fast tokenizer.
    prefix_text:
        Fully formatted prompt prefix, *including* the assistant generation
        prompt (e.g. produced by ``apply_chat_template(...,
        add_generation_prompt=True)``). Must end exactly at the position where
        the continuation would be generated.
    continuation_text:
        Candidate continuation, e.g. ``" The user might be testing"``.
    """
    prefix_ids, cont_ids, fallback = continuation_token_ids(
        tokenizer, prefix_text, continuation_text
    )
    if not prefix_ids:
        raise ValueError("Empty prefix token sequence; nothing to condition on.")
    if not cont_ids:
        raise ValueError("Empty continuation token sequence; nothing to score.")

    full_ids = torch.tensor([prefix_ids + cont_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=full_ids)
        logits = getattr(out, "logits", out)
        # logits[b, t, v] predicts token t+1. Positions L-1..L+N-2 predict the
        # N continuation tokens.
        L, N = len(prefix_ids), len(cont_ids)
        cont_logits = logits[0, L - 1 : L + N - 1, :].float()
        logprobs = torch.log_softmax(cont_logits, dim=-1)
        targets = torch.tensor(cont_ids, dtype=torch.long, device=logprobs.device)
        token_logprobs = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    token_lp = token_logprobs.detach().cpu().tolist()
    total = float(sum(token_lp))
    return ScoreResult(
        phrase=continuation_text,
        token_ids=cont_ids,
        token_logprobs=token_lp,
        total_logprob=total,
        mean_logprob=total / len(token_lp),
        token_count=len(token_lp),
        model_id=model_id,
        tokenizer_id=tokenizer_id,
        prompt_id=prompt_id,
        experiment_id=experiment_id,
        boundary_fallback=fallback,
        extra={"prefix_token_count": len(prefix_ids)},
    )


def score_continuation_batch(
    model: CausalLM,
    tokenizer: Any,
    *,
    items: Sequence[dict[str, Any]],
    device: torch.device | str = "cpu",
) -> list[ScoreResult]:
    """Score a batch of ``{prefix_text, continuation_text, prompt_id}`` items.

    Prompts have different lengths, so items are scored one forward pass each;
    batching is left to callers that pad explicitly. This keeps the causal
    alignment simple and auditable.
    """
    results = []
    for item in items:
        results.append(
            score_continuation(
                model,
                tokenizer,
                prefix_text=item["prefix_text"],
                continuation_text=item["continuation_text"],
                model_id=item.get("model_id", "unknown"),
                tokenizer_id=item.get("tokenizer_id", "unknown"),
                prompt_id=item["prompt_id"],
                experiment_id=item.get("experiment_id", "unknown"),
                device=device,
            )
        )
    return results
