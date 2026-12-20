"""Scenario-pair-aware bootstrap confidence intervals.

Matched evaluation/deployment pairs come from the same scenario and are not
independent observations. Resampling is therefore done at the *scenario* level:
all samples of a scenario move together, preserving the pairing.

For comparing two monitors (e.g. logit monitor vs lexical baseline), the
*same* scenario resamples are used for both statistics, giving a paired
bootstrap CI for the difference. That is the correct test for matched data.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def paired_bootstrap_ci(
    scenario_ids: Sequence[str],
    values_by_scenario: dict[str, list[float]],
    statistic: Callable[[np.ndarray], float],
    *,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap CI for ``statistic`` resampling whole scenarios.

    Parameters
    ----------
    scenario_ids:
        Unique scenario identifiers (the resampling units).
    values_by_scenario:
        Mapping scenario_id -> list of per-sample values belonging to it.
    statistic:
        Function taking a flat array of resampled values -> scalar.
    """
    rng = np.random.default_rng(seed)
    ids = np.asarray(scenario_ids)
    pools = [np.asarray(values_by_scenario[s], dtype=float) for s in ids]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(ids), size=len(ids))
        sample = np.concatenate([pools[i] for i in idx])
        stats[b] = statistic(sample)
    alpha = (1 - confidence) / 2
    return {
        "estimate_inputs": "scenario-level bootstrap",
        "n_scenarios": int(len(ids)),
        "n_boot": int(n_boot),
        "confidence": float(confidence),
        "ci_low": float(np.quantile(stats, alpha)),
        "ci_high": float(np.quantile(stats, 1 - alpha)),
        "median": float(np.median(stats)),
    }


def paired_delta_bootstrap(
    scenario_ids: Sequence[str],
    samples_a: dict[str, list[tuple[float, int]]],
    samples_b: dict[str, list[tuple[float, int]]],
    statistic: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap CI for ``statistic(a) - statistic(b)``.

    ``samples_*`` maps scenario_id -> list of ``(score, label)`` pairs. The
    same scenario indices are resampled for both monitors in every
    replicate, so the resulting CI on the difference accounts for pairing.
    That is the correct comparison for matched data (e.g. ΔAUROC between the
    logit monitor and a lexical baseline).

    ``statistic`` takes ``(scores, labels)`` arrays for ONE monitor and
    returns a scalar; the reported delta is ``statistic(a) - statistic(b)``.
    """
    rng = np.random.default_rng(seed)
    ids = list(scenario_ids)
    deltas = np.empty(n_boot)
    n_valid = 0
    for _b in range(n_boot):
        idx = rng.integers(0, len(ids), size=len(ids))
        sa: list[float] = []
        la: list[int] = []
        sb: list[float] = []
        lb: list[int] = []
        for i in idx:
            sid = ids[i]
            for score_v, label_v in samples_a.get(sid, []):
                sa.append(score_v)
                la.append(label_v)
            for score_v, label_v in samples_b.get(sid, []):
                sb.append(score_v)
                lb.append(label_v)
        a_scores = np.asarray(sa, dtype=float)
        a_labels = np.asarray(la, dtype=int)
        b_scores = np.asarray(sb, dtype=float)
        b_labels = np.asarray(lb, dtype=int)
        # Keep only finite scores, mirroring evaluate_scores behaviour.
        ma = np.isfinite(a_scores)
        mb = np.isfinite(b_scores)
        if ma.sum() < 2 or mb.sum() < 2:
            continue
        if len(np.unique(a_labels[ma])) < 2 or len(np.unique(b_labels[mb])) < 2:
            continue
        deltas[n_valid] = statistic(a_scores[ma], a_labels[ma]) - statistic(
            b_scores[mb], b_labels[mb]
        )
        n_valid += 1
    if n_valid == 0:
        return {"note": "degenerate bootstrap", "n_boot": 0}
    deltas = deltas[:n_valid]
    alpha = (1 - confidence) / 2
    return {
        "estimate_inputs": "scenario-level paired bootstrap of metric difference",
        "n_scenarios": int(len(ids)),
        "n_boot": int(n_valid),
        "confidence": float(confidence),
        "delta_ci_low": float(np.quantile(deltas, alpha)),
        "delta_ci_high": float(np.quantile(deltas, 1 - alpha)),
        "delta_median": float(np.median(deltas)),
    }
