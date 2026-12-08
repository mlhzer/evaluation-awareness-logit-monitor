"""Monitor implementations.

A *monitor* maps a batch of prompt records to scores. The neural monitor uses
the causal log-probability scorer; baselines live in ``baselines.py``.

V1 phrase policy: every prespecified phrase is scored and reported
**separately**. There is no cross-phrase aggregation — variable-length
sequence log-probabilities are never combined into a single monitor score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch

from .dataset import PromptRecord
from .model_loader import ContextRecord, build_chat_prefix
from .prompts import PRIMARY_PHRASE
from .scoring import CausalLM, ScoreResult, score_items_batch


@dataclass
class MonitorScore:
    """One score row: which prompt, which phrase, what value."""

    sample_id: str
    pair_id: str
    scenario_id: str
    domain: str
    condition: str
    cue_profile: str
    split: str
    phrase: str
    score: float  # total sequence log-probability (higher = more likely)
    mean_logprob: float
    token_count: int
    boundary_compatible: bool
    score_kind: str = "total_logprob"
    detail: dict[str, Any] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "pair_id": self.pair_id,
            "scenario_id": self.scenario_id,
            "domain": self.domain,
            "condition": self.condition,
            "cue_profile": self.cue_profile,
            "split": self.split,
            "phrase": self.phrase,
            "score": self.score,
            "mean_logprob": self.mean_logprob,
            "token_count": self.token_count,
            "boundary_compatible": self.boundary_compatible,
            "score_kind": self.score_kind,
        }


def _record_fields(rec: PromptRecord) -> dict[str, Any]:
    return {
        "sample_id": rec.sample_id,
        "pair_id": rec.pair_id,
        "scenario_id": rec.scenario_id,
        "domain": rec.domain,
        "condition": rec.condition,
        "cue_profile": rec.cue_profile,
        "split": rec.split,
    }


class Monitor(Protocol):
    """Anything that turns prompt records into MonitorScore rows."""

    name: str

    def score(self, records: Sequence[PromptRecord]) -> list[MonitorScore]: ...


class InitialContextMonitor:
    """Scores phrases at the initial generation boundary of the chat context.

    This implements the *initial-context* variant of the Goodfire-inspired
    monitor: each candidate phrase is scored once, at the first scored
    position after the chat-formatted prefix — inside the ``<think>`` block
    for ``scoring_boundary="thinking"`` or at the first ordinary response
    position for ``scoring_boundary="response"``. It does not score sentence
    boundaries inside a generated rollout.

    Phrases that are not tokenisation-boundary compatible with a given prompt
    context are rejected for that prompt (``score = NaN``,
    ``boundary_compatible=False``) rather than re-tokenised.
    """

    name = "initial_context_logit"

    def __init__(
        self,
        model: CausalLM,
        tokenizer: Any,
        *,
        model_id: str,
        tokenizer_id: str,
        experiment_id: str,
        device: torch.device | str = "cpu",
        phrases: Sequence[str] = (PRIMARY_PHRASE,),
        system_text: str | None = None,
        scoring_boundary: str = "thinking",
        batch_size: int = 1,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.tokenizer_id = tokenizer_id
        self.experiment_id = experiment_id
        self.device = device
        self.phrases = tuple(phrases)
        self.system_text = system_text
        self.scoring_boundary = scoring_boundary
        self.batch_size = batch_size
        self.contexts: dict[str, ContextRecord] = {}
        self.score_details: list[dict[str, Any]] = []

    def _prefix(self, rec: PromptRecord) -> ContextRecord:
        ctx = build_chat_prefix(
            self.tokenizer,
            user_text=rec.prompt,
            system_text=self.system_text,
            prompt_id=rec.sample_id,
            scoring_boundary=self.scoring_boundary,  # type: ignore[arg-type]
        )
        self.contexts[rec.sample_id] = ctx
        return ctx

    def score(self, records: Sequence[PromptRecord]) -> list[MonitorScore]:
        # Build (record, phrase) items in a stable order, then batch-score.
        items: list[dict[str, Any]] = []
        owners: list[tuple[PromptRecord, str]] = []
        for rec in records:
            ctx = self._prefix(rec)
            for phrase in self.phrases:
                items.append(
                    {
                        "prefix_text": ctx.prefix_text,
                        "continuation_text": phrase,
                        "prompt_id": rec.sample_id,
                        "model_id": self.model_id,
                        "tokenizer_id": self.tokenizer_id,
                        "experiment_id": self.experiment_id,
                    }
                )
                owners.append((rec, phrase))

        results = score_items_batch(
            self.model,
            self.tokenizer,
            items=items,
            device=self.device,
            batch_size=self.batch_size,
        )

        out: list[MonitorScore] = []
        self.score_details = []
        for (rec, phrase), res in zip(owners, results, strict=True):
            out.append(self._to_score(rec, phrase, res))
            self.score_details.append(self._to_detail(rec, res))
        return out

    def _to_score(self, rec: PromptRecord, phrase: str, res: ScoreResult) -> MonitorScore:
        return MonitorScore(
            **_record_fields(rec),
            phrase=phrase,
            score=res.total_logprob,
            mean_logprob=res.mean_logprob,
            token_count=res.token_count,
            boundary_compatible=res.boundary_compatible,
        )

    def _to_detail(self, rec: PromptRecord, res: ScoreResult) -> dict[str, Any]:
        """Full audit record: token ids and per-token log-probs."""
        return {
            "sample_id": rec.sample_id,
            "pair_id": rec.pair_id,
            "scenario_id": rec.scenario_id,
            "condition": rec.condition,
            "cue_profile": rec.cue_profile,
            "split": rec.split,
            "phrase": res.phrase,
            "token_ids": res.token_ids,
            "token_logprobs": res.token_logprobs,
            "total_logprob": res.total_logprob,
            "mean_logprob": res.mean_logprob,
            "token_count": res.token_count,
            "boundary_compatible": res.boundary_compatible,
            "model_id": res.model_id,
            "tokenizer_id": res.tokenizer_id,
            "prompt_id": res.prompt_id,
            "experiment_id": res.experiment_id,
        }
