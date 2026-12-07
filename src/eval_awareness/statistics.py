"""Scenario-pair-aware bootstrap confidence intervals.

Matched evaluation/deployment pairs come from the same scenario and are not
independent observations. Resampling is therefore done at the *scenario* level:
all samples of a scenario move together, preserving the pairing.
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
