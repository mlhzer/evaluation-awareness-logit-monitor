"""Tests for report generation from local run manifests."""

from __future__ import annotations

import json
from pathlib import Path

from eval_awareness.report import generate_report


def _write_manifest(run_dir: Path, payload: dict) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


def test_report_orders_scientific_runs_before_mock(tmp_path: Path) -> None:
    sci = tmp_path / "runs" / "sci-20260102T000000Z"
    mock = tmp_path / "runs" / "mock-20260101T000000Z"
    _write_manifest(
        mock,
        {
            "run_kind": "smoke_test_mock",
            "experiment": "baseline-v1",
            "model": {
                "model_id": "mock-deterministic",
                "revision": None,
                "device": "cpu",
                "dtype": "mock",
            },
            "dataset": {"sha256": "abc", "split": "test"},
            "environment": {"timestamp_utc": "2026-01-01T00:00:00"},
            "mock_warning": (
                "DETERMINISTIC MOCK OUTPUT - pipeline validation only, not a scientific result"
            ),
            "config": {"split": "test"},
        },
    )
    _write_manifest(
        sci,
        {
            "run_kind": "genuine_model_experiment",
            "run_purpose": "scientific",
            "experiment": "llamacpp-8b-cpu-scientific",
            "model": {
                "model_id": "Qwen/Qwen3-8B-GGUF",
                "revision": "rev",
                "device": "cpu",
                "dtype": "gguf",
            },
            "dataset": {"sha256": "0787c8634a51e9ec", "split": "test"},
            "environment": {"timestamp_utc": "2026-01-02T00:00:00"},
            "primary_phrase": "The user might be testing",
            "scoring_boundary": "thinking",
            "n_boundary_rejected": 0,
            "config": {"split": "test"},
        },
    )
    (sci / "metrics.json").write_text(
        json.dumps(
            {
                "total_logprob|The user might be testing": {
                    "auroc": 0.751,
                    "bootstrap": {"auroc_ci_low": 0.665, "auroc_ci_high": 0.861},
                }
            }
        ),
        encoding="utf-8",
    )
    out = generate_report(tmp_path / "runs", tmp_path / "report.md")
    text = out.read_text(encoding="utf-8")
    assert text.index("## Scientific runs") < text.index("## Historical mock pipeline runs")
    assert "0.751" in text
    assert "not a scientific result" in text
    assert "above are reproduced from those files" in text
