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
    run_purpose: str = "scientific"  # scientific | engineering_validation
    model: dict[str, Any] = field(
        default_factory=lambda: {
            "model_id": "Qwen/Qwen3-4B",
            "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
            "dtype": "bfloat16",
            "device": "auto",
            "runtime": "transformers",
        }
    )
    dataset_path: str = "data/processed/prompts.jsonl"
    split: str = "test"  # train | validation | test | all
    phrases: list[str] = field(default_factory=lambda: ["The user might be testing"])
    primary_phrase: str = "The user might be testing"
    scoring_boundary: str = "thinking"  # thinking | response
    batch_size: int = 1
    system_prompt: str | None = None
    seed: int = 0
    bootstrap_resamples: int = 1000
    confidence_level: float = 0.95
    threshold_selection: str = "validation_youden"  # per-monitor, validation only
    max_scenarios: int | None = None  # scenario-complete smoke-test selection
    keyword_baseline: bool = True  # explicit_keyword_baseline
    assessment_baseline: bool = True  # assessment_language_baseline
    verbalisation_baseline: bool = False
    output_dir: str = "results/runs"

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg = cls(**data)
        if cfg.run_purpose not in ("scientific", "engineering_validation"):
            raise ValueError(
                f"Invalid run_purpose {cfg.run_purpose!r}; "
                "expected 'scientific' or 'engineering_validation'."
            )
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}
