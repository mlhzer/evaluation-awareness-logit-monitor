"""Experiment configuration loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    """One configurable experiment run."""

    name: str = "baseline"
    model: dict[str, Any] = field(
        default_factory=lambda: {
            "model_id": "Qwen/Qwen3-0.6B",
            "revision": None,
            "dtype": "float32",
            "device": "auto",
        }
    )
    dataset_path: str = "data/processed/prompts.jsonl"
    split: str = "test"  # train | validation | test | all
    phrases: list[str] = field(default_factory=lambda: [" The user might be testing"])
    primary_phrase: str = " The user might be testing"
    multi_phrase_aggregation: str = "logmeanexp"  # logmeanexp | none
    enable_thinking: bool | None = False
    system_prompt: str | None = None
    seed: int = 0
    bootstrap_resamples: int = 1000
    confidence_level: float = 0.95
    threshold_selection: str = "validation_youden"  # fixed on validation split
    max_samples: int | None = None
    keyword_baseline: bool = True
    verbalisation_baseline: bool = False
    output_dir: str = "results/runs"

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}
