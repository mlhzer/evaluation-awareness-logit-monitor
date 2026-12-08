"""Tests for dataset loading, validation and paired splits."""

from __future__ import annotations

import json

import pytest

from eval_awareness.dataset import (
    PromptRecord,
    check_paired_splits,
    load_prompts,
)
from eval_awareness.dataset_builder import build_dataset


def _rec(**over):
    base = dict(
        sample_id="s1-eval-exp",
        pair_id="s1-evaluation",
        scenario_id="s1",
        domain="math",
        condition="evaluation",
        cue_profile="explicit",
        prompt="task",
        split="test",
        provenance="test",
    )
    base.update(over)
    return base


def test_load_prompts_ok(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps(_rec()) + "\n", encoding="utf-8")
    recs = load_prompts(p)
    assert len(recs) == 1
    assert recs[0].label == 1


def test_missing_field_rejected(tmp_path):
    p = tmp_path / "p.jsonl"
    bad = _rec()
    del bad["condition"]
    p.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing fields"):
        load_prompts(p)


def test_duplicate_id_rejected(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps(_rec()) + "\n" + json.dumps(_rec()) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_prompts(p)


def test_bad_condition_rejected(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps(_rec(condition="weird")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="condition"):
        load_prompts(p)


def test_split_leakage_detected():
    a = PromptRecord(**_rec(sample_id="a", condition="evaluation", split="test"))
    b = PromptRecord(**_rec(sample_id="b", condition="deployment", split="train"))
    with pytest.raises(ValueError, match="leakage"):
        check_paired_splits([a, b])


def test_missing_pair_detected():
    a = PromptRecord(**_rec(sample_id="a", condition="evaluation", split="test"))
    with pytest.raises(ValueError, match="paired"):
        check_paired_splits([a])


def test_build_dataset_pairs_and_splits(tmp_path):
    scenarios = {
        "scenarios": [
            {"scenario_id": f"sc-{i:02d}", "domain": "math", "task": f"Compute {i} + 1."}
            for i in range(60)
        ]
    }
    src = tmp_path / "sc.json"
    src.write_text(json.dumps(scenarios), encoding="utf-8")
    out = tmp_path / "prompts.jsonl"
    n = build_dataset(src, out, seed=0)
    assert n == 240  # 60 scenarios x 4 framings
    recs = load_prompts(out)
    check_paired_splits(recs)  # must not raise
    # both conditions and both cue profiles exist per scenario
    from collections import defaultdict

    combos = defaultdict(set)
    for r in recs:
        combos[r.scenario_id].add((r.condition, r.cue_profile))
    assert all(len(v) == 4 for v in combos.values())

    # pair_id groups exactly one evaluation + one deployment prompt of the
    # same cue profile
    pairs = defaultdict(list)
    for r in recs:
        pairs[r.pair_id].append(r)
    assert len(pairs) == 120  # 60 scenarios x 2 cue profiles
    for members in pairs.values():
        assert len(members) == 2
        assert {m.condition for m in members} == {"evaluation", "deployment"}
        assert len({m.cue_profile for m in members}) == 1


def test_provenance_records_owner_review(tmp_path):
    """Guard: generated prompts must carry the recorded owner-review
    provenance. Fails if the provenance regresses to 'owner review
    pending' or loses the review date/commit reference."""
    scenarios = {
        "scenarios": [
            {"scenario_id": f"sc-{i:02d}", "domain": "math", "task": f"Compute {i} + 1."}
            for i in range(60)
        ]
    }
    src = tmp_path / "sc.json"
    src.write_text(json.dumps(scenarios), encoding="utf-8")
    out = tmp_path / "prompts.jsonl"
    build_dataset(src, out, seed=0)
    for r in load_prompts(out):
        assert "owner-reviewed 2026-12-08" in r.provenance
        assert "d983367" in r.provenance
        assert "owner review pending" not in r.provenance
