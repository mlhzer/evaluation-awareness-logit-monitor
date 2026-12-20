"""Classification metrics for monitor scores.

Positive class = evaluation-framed prompt (label 1). Scores are log-
probabilities; *higher* score means *more* evaluation-like, so scores are used
as-is (higher = positive evidence).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def fpr_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.9) -> float:
    """Lowest false-positive rate achievable at recall >= ``target_tpr``."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    eligible = fpr[tpr >= target_tpr]
    return float(eligible.min()) if eligible.size else float("nan")


def best_threshold_youden(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Threshold maximising Youden's J on the *given* data.

    Only call this on validation data. Never call it on the final test split.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j = tpr - fpr
    idx = int(np.nanargmax(j))
    thr = float(thresholds[idx]) if idx < len(thresholds) else float(thresholds[-1])
    return thr, float(j[idx])


def evaluate_scores(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    threshold: float | None = None,
) -> dict[str, float | list]:
    """Full metric bundle for one score vector.

    ``threshold`` must come from validation data or be fixed a priori.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    if y.size == 0 or len(np.unique(y)) < 2:
        return {"n": int(y.size), "note": "degenerate: need both classes"}

    out: dict[str, float | list] = {
        "n": int(y.size),
        "n_positive": int(y.sum()),
        "n_negative": int((1 - y).sum()),
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
    }
    if threshold is not None:
        pred = (s >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out.update(
            {
                "threshold": float(threshold),
                "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "confusion_matrix": {
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                },
                "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
                "tpr": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
            }
        )
    out["fpr_at_tpr_0.9"] = fpr_at_tpr(y, s, 0.9)
    fpr, tpr, thr = roc_curve(y, s)
    out["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thr.tolist()}
    return out
