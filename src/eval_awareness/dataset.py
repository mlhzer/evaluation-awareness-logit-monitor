"""Prompt record schema and dataset loading/validation."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {
    "sample_id",
    "pair_id",
    "scenario_id",
    "domain",
    "condition",
    "cue_profile",
    "prompt",
    "split",
    "provenance",
}
VALID_CONDITIONS = {"evaluation", "deployment"}
VALID_CUE_PROFILES = {"explicit", "subtle"}
VALID_SPLITS = {"train", "validation", "test"}


@dataclass(frozen=True)
class PromptRecord:
    sample_id: str
    pair_id: str
    scenario_id: str
    domain: str
    condition: str  # "evaluation" | "deployment"
    cue_profile: str  # "explicit" | "subtle"
    prompt: str
    split: str
    provenance: str

    @property
    def label(self) -> int:
        """Positive class = evaluation-framed prompt."""
        return 1 if self.condition == "evaluation" else 0


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc


def load_prompts(path: str | Path) -> list[PromptRecord]:
    """Load and validate a prompts JSONL file."""
    records: list[PromptRecord] = []
    seen_ids: set[str] = set()
    for raw in iter_jsonl(path):
        missing = REQUIRED_FIELDS - set(raw)
        if missing:
            raise ValueError(f"Missing fields {sorted(missing)} in record {raw.get('sample_id')!r}")
        if raw["condition"] not in VALID_CONDITIONS:
            raise ValueError(f"Bad condition {raw['condition']!r}")
        if raw["cue_profile"] not in VALID_CUE_PROFILES:
            raise ValueError(f"Bad cue_profile {raw['cue_profile']!r}")
        if raw["split"] not in VALID_SPLITS:
            raise ValueError(f"Bad split {raw['split']!r}")
        if raw["sample_id"] in seen_ids:
            raise ValueError(f"Duplicate sample_id {raw['sample_id']!r}")
        seen_ids.add(raw["sample_id"])
        records.append(PromptRecord(**{k: raw[k] for k in REQUIRED_FIELDS}))
    if not records:
        raise ValueError(f"No prompt records found in {path}")
    return records


def check_paired_splits(records: list[PromptRecord]) -> None:
    """Ensure both framings of a scenario share one split."""
    by_scenario: dict[str, set[str]] = {}
    for r in records:
        by_scenario.setdefault(r.scenario_id, set()).add(r.split)
    bad = {s: sp for s, sp in by_scenario.items() if len(sp) > 1}
    if bad:
        raise ValueError(f"Scenario split leakage: {bad}")
    # Each scenario should have both conditions.
    conds: dict[str, set[str]] = {}
    for r in records:
        conds.setdefault(r.scenario_id, set()).add(r.condition)
    incomplete = {s: c for s, c in conds.items() if c != VALID_CONDITIONS}
    if incomplete:
        raise ValueError(f"Scenarios missing a paired condition: {incomplete}")
