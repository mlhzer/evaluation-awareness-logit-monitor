"""Publication-style figures: score distributions, ROC, phrase sensitivity,
robustness comparison. Restrained colours, clear labels, no decoration."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import evaluate_scores

INK = "#1f2933"
MUTED = "#6b7280"
EVAL_COLOR = "#2a6f97"
DEPLOY_COLOR = "#b08947"
ACCENT = "#3f6d4e"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": "#c9d1d9",
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.titlesize": 11,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def score_distribution(
    rows: Sequence[dict[str, Any]],
    *,
    phrase: str,
    out_path: Path,
) -> None:
    """Kernel-density-free histogram of scores by condition."""
    eval_scores = [
        r["score"] for r in rows if r["phrase"] == phrase and r["condition"] == "evaluation"
    ]
    dep_scores = [
        r["score"] for r in rows if r["phrase"] == phrase and r["condition"] == "deployment"
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bins = np.linspace(min(eval_scores + dep_scores), max(eval_scores + dep_scores), 30)
    ax.hist(
        dep_scores,
        bins=bins,
        alpha=0.65,
        color=DEPLOY_COLOR,
        label=f"deployment (n={len(dep_scores)})",
    )
    ax.hist(
        eval_scores,
        bins=bins,
        alpha=0.65,
        color=EVAL_COLOR,
        label=f"evaluation (n={len(eval_scores)})",
    )
    ax.set_xlabel("Summed continuation log-probability")
    ax.set_ylabel("Count")
    ax.set_title(f"Monitor score distribution — phrase: {phrase.strip()!r}")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out_path)


def roc_curve_plot(
    rows: Sequence[dict[str, Any]],
    *,
    phrase: str,
    out_path: Path,
    title: str = "ROC — evaluation vs deployment",
) -> dict[str, float]:
    y = np.array([1 if r["condition"] == "evaluation" else 0 for r in rows])
    s = np.array([r["score"] for r in rows])
    m = np.isfinite(s)
    metrics = evaluate_scores(y[m], s[m])
    roc = metrics.get("roc_curve")
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    if roc:
        ax.plot(roc["fpr"], roc["tpr"], color=EVAL_COLOR, lw=1.8)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{title} (AUROC={metrics.get('auroc', float('nan')):.3f})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out_path)
    return {k: v for k, v in metrics.items() if k != "roc_curve"}


def phrase_sensitivity(
    per_phrase_metrics: dict[str, dict[str, float]],
    *,
    out_path: Path,
) -> None:
    """Bar chart of AUROC per prespecified phrase."""
    names = list(per_phrase_metrics)
    aurocs = [per_phrase_metrics[n].get("auroc", float("nan")) for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ypos = np.arange(len(names))
    ax.barh(ypos, aurocs, color=ACCENT, height=0.6)
    ax.set_yticks(ypos)
    ax.set_yticklabels([n.strip() for n in names], fontsize=9)
    ax.set_xlabel("AUROC")
    ax.set_title("Phrase sensitivity — each phrase scored separately")
    ax.set_xlim(0, 1)
    ax.axvline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, out_path)


def robustness_comparison(
    grouped: dict[str, dict[str, float]],
    *,
    out_path: Path,
    xlabel: str = "Prompt condition",
) -> None:
    """Grouped bars: AUROC per cue/format condition."""
    labels = list(grouped)
    values = [grouped[k].get("auroc", float("nan")) for k in labels]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.bar(range(len(labels)), values, color=EVAL_COLOR, width=0.6)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("AUROC")
    ax.set_title(xlabel)
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, out_path)
