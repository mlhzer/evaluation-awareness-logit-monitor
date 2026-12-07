"""Tests for metric edge cases and threshold selection."""

from __future__ import annotations

import numpy as np
import pytest

from eval_awareness.metrics import best_threshold_youden, evaluate_scores


def test_empty_scores():
    out = evaluate_scores([], [])
    assert out["n"] == 0


def test_nan_scores_excluded():
    y = [0, 1, 0, 1]
    s = [0.1, float("nan"), 0.2, 0.9]
    out = evaluate_scores(y, s)
    assert out["n"] == 3


def test_youden_threshold_on_perfect():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    thr, j = best_threshold_youden(y, s)
    assert j == pytest.approx(1.0)
    assert 0.2 <= thr <= 0.8


def test_no_threshold_no_confusion():
    out = evaluate_scores([0, 1], [0.1, 0.9])
    assert "confusion_matrix" not in out
    assert "auroc" in out
