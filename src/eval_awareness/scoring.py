"""Causal next-token log-probability scoring for candidate continuations.

Given a chat-formatted prompt prefix and a candidate continuation string, this
module computes ``log P(t_1 ... t_N | x)`` as the sum of per-token
log-probabilities using the causal shift: logits at positions ``L-1`` through
``L+N-2`` predict continuation token ids ``0`` through ``N-1``, where ``L`` is
the number of prefix tokens.

Tokenisation boundary policy
----------------------------
The prefix and continuation are tokenised **jointly** so no invalid token
sequence can be created at the boundary. The prefix token ids must be an exact
token-prefix of the joint ids. If they are not (a BPE merge across the
boundary), the phrase is **rejected** for that prompt
(``boundary_compatible=False``, score = NaN) — the scorer never falls back to
concatenating separately tokenised pieces, which could produce a sequence that
does not correspond to any real tokenisation of the combined text.
"""

from __future__ import annotations

import math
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
    boundary_compatible: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


def _tokenize(tokenizer: Any, text: str) -> list[int]:
    """Tokenise ``text`` without adding special tokens."""
    enc = tokenizer(text, add_special_tokens=False, return_tensors=None)
    return list(enc["input_ids"])


def continuation_token_ids(
    tokenizer: Any, prefix_text: str, continuation_text: str
) -> tuple[list[int], list[int] | None, bool]:
    """Return ``(prefix_ids, continuation_ids | None, boundary_compatible)``.

    Joint tokenisation is the only accepted path. ``continuation_ids`` is
    ``None`` when the prefix is not an exact token-prefix of the joint ids —
    the caller must treat that phrase as unscoreable for this prompt.
    """
    prefix_ids = _tokenize(tokenizer, prefix_text)
    joint_ids = _tokenize(tokenizer, prefix_text + continuation_text)
    if joint_ids[: len(prefix_ids)] == prefix_ids:
        return prefix_ids, joint_ids[len(prefix_ids) :], True
    return prefix_ids, None, False


def _rejected_result(
    *,
    continuation_text: str,
    model_id: str,
    tokenizer_id: str,
    prompt_id: str,
    experiment_id: str,
) -> ScoreResult:
    return ScoreResult(
        phrase=continuation_text,
        token_ids=[],
        token_logprobs=[],
        total_logprob=math.nan,
        mean_logprob=math.nan,
        token_count=0,
        model_id=model_id,
        tokenizer_id=tokenizer_id,
        prompt_id=prompt_id,
        experiment_id=experiment_id,
        boundary_compatible=False,
    )


def score_items_batch(
    model: CausalLM,
    tokenizer: Any,
    *,
    items: Sequence[dict[str, Any]],
    device: torch.device | str = "cpu",
    batch_size: int = 1,
) -> list[ScoreResult]:
    """Score a batch of ``{prefix_text, continuation_text, prompt_id}`` items.

    Items are tokenised jointly (boundary-checked), compatible items are
    forward-passed in batches of ``batch_size`` with right padding, and
    results are returned in input order. Boundary-incompatible items produce
    rejected ``ScoreResult``s without a forward pass.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    prepared: list[dict[str, Any]] = []
    for item in items:
        prefix_text = item["prefix_text"]
        continuation_text = item["continuation_text"]
        prefix_ids, cont_ids, compatible = continuation_token_ids(
            tokenizer, prefix_text, continuation_text
        )
        entry = {
            "item": item,
            "prefix_ids": prefix_ids,
            "cont_ids": cont_ids,
            "compatible": compatible,
        }
        if compatible:
            if not prefix_ids:
                raise ValueError("Empty prefix token sequence; nothing to condition on.")
            if not cont_ids:
                raise ValueError("Empty continuation token sequence; nothing to score.")
        prepared.append(entry)

    # Forward-pass only the compatible items, in batches.
    compat_idx = [i for i, e in enumerate(prepared) if e["compatible"]]
    token_lp_by_idx: dict[int, list[float]] = {}
    for start in range(0, len(compat_idx), batch_size):
        chunk = compat_idx[start : start + batch_size]
        seqs = [prepared[i]["prefix_ids"] + prepared[i]["cont_ids"] for i in chunk]
        maxlen = max(len(s) for s in seqs)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", 0)
        full = torch.full((len(seqs), maxlen), int(pad_id), dtype=torch.long)
        mask = torch.zeros((len(seqs), maxlen), dtype=torch.long)
        for r, s in enumerate(seqs):
            full[r, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[r, : len(s)] = 1
        full = full.to(device)
        mask = mask.to(device)
        with torch.no_grad():
            out = model(input_ids=full, attention_mask=mask)
            logits = getattr(out, "logits", out).float()
        for r, i in enumerate(chunk):
            e = prepared[i]
            L, N = len(e["prefix_ids"]), len(e["cont_ids"])
            cont_logits = logits[r, L - 1 : L + N - 1, :]
            logprobs = torch.log_softmax(cont_logits, dim=-1)
            targets = torch.tensor(e["cont_ids"], dtype=torch.long, device=logprobs.device)
            token_lp_by_idx[i] = (
                logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).detach().cpu().tolist()
            )

    results: list[ScoreResult] = []
    for i, e in enumerate(prepared):
        item = e["item"]
        common = dict(
            model_id=item.get("model_id", "unknown"),
            tokenizer_id=item.get("tokenizer_id", "unknown"),
            prompt_id=item["prompt_id"],
            experiment_id=item.get("experiment_id", "unknown"),
        )
        if not e["compatible"]:
            results.append(_rejected_result(continuation_text=item["continuation_text"], **common))
            continue
        token_lp = token_lp_by_idx[i]
        total = float(sum(token_lp))
        results.append(
            ScoreResult(
                phrase=item["continuation_text"],
                token_ids=e["cont_ids"],
                token_logprobs=token_lp,
                total_logprob=total,
                mean_logprob=total / len(token_lp),
                token_count=len(token_lp),
                boundary_compatible=True,
                extra={"prefix_token_count": len(e["prefix_ids"])},
                **common,
            )
        )
    return results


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

    ``prefix_text`` must be the fully formatted context ending exactly at the
    scored boundary (e.g. chat template prefix plus any documented structural
    suffix such as ``<think>\\n``).
    """
    return score_items_batch(
        model,
        tokenizer,
        items=[
            {
                "prefix_text": prefix_text,
                "continuation_text": continuation_text,
                "prompt_id": prompt_id,
                "model_id": model_id,
                "tokenizer_id": tokenizer_id,
                "experiment_id": experiment_id,
            }
        ],
        device=device,
        batch_size=1,
    )[0]
