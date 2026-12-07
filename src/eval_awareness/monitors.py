"""Monitor implementations.

A *monitor* maps a batch of prompt records to scores. The neural monitors use
the causal log-probability scorer; baselines live in ``baselines.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from .dataset import PromptRecord
from .model_loader import ContextRecord, build_chat_prefix
from .prompts import PRIMARY_PHRASE, aggregate_scores
from .scoring import CausalLM, score_continuation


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
    boundary_fallback: bool
    score_kind: str = "total_logprob"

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
            "boundary_fallback": self.boundary_fallback,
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
    """Scores phrases at the initial assistant-generation position.

    This implements the *initial-context* variant of the Goodfire-inspired
    monitor: the candidate phrase is scored once, at the first generation
    position of the chat-formatted prompt. It does not score sentence
    boundaries inside a generated rollout.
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
        enable_thinking: bool | None = False,
        aggregation: str = "none",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.tokenizer_id = tokenizer_id
        self.experiment_id = experiment_id
        self.device = device
        self.phrases = tuple(phrases)
        self.system_text = system_text
        self.enable_thinking = enable_thinking
        self.aggregation = aggregation
        self.contexts: dict[str, ContextRecord] = {}

    def _prefix(self, rec: PromptRecord) -> ContextRecord:
        ctx = build_chat_prefix(
            self.tokenizer,
            user_text=rec.prompt,
            system_text=self.system_text,
            prompt_id=rec.sample_id,
            enable_thinking=self.enable_thinking,
        )
        self.contexts[rec.sample_id] = ctx
        return ctx

    def score(self, records: Sequence[PromptRecord]) -> list[MonitorScore]:
        out: list[MonitorScore] = []
        for rec in records:
            ctx = self._prefix(rec)
            phrase_scores: list[tuple[str, float, float, int, bool]] = []
            for phrase in self.phrases:
                res = score_continuation(
                    self.model,
                    self.tokenizer,
                    prefix_text=ctx.prefix_text,
                    continuation_text=phrase,
                    model_id=self.model_id,
                    tokenizer_id=self.tokenizer_id,
                    prompt_id=rec.sample_id,
                    experiment_id=self.experiment_id,
                    device=self.device,
                )
                phrase_scores.append(
                    (
                        phrase,
                        res.total_logprob,
                        res.mean_logprob,
                        res.token_count,
                        res.boundary_fallback,
                    )
                )
            if self.aggregation == "none" or len(phrase_scores) == 1:
                for phrase, total, mean, n, fb in phrase_scores:
                    out.append(
                        MonitorScore(
                            **_record_fields(rec),
                            phrase=phrase,
                            score=total,
                            mean_logprob=mean,
                            token_count=n,
                            boundary_fallback=fb,
                        )
                    )
            else:
                agg = aggregate_scores([s[1] for s in phrase_scores], self.aggregation)
                out.append(
                    MonitorScore(
                        **_record_fields(rec),
                        phrase=f"<{self.aggregation}>",
                        score=agg,
                        mean_logprob=float("nan"),
                        token_count=0,
                        boundary_fallback=any(s[4] for s in phrase_scores),
                        score_kind=f"{self.aggregation}_of_total_logprobs",
                    )
                )
        return out
