"""Experiment orchestration: score -> metrics -> bootstrap -> artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .baselines import (
    AssessmentLanguageBaseline,
    KeywordBaseline,
    VerbalisationBaseline,
)
from .config import ExperimentConfig
from .dataset import PromptRecord, check_paired_splits, load_prompts
from .metrics import best_threshold_youden, evaluate_scores
from .mock_model import make_mock_pair
from .model_loader import ModelSpec, load_model_and_tokenizer
from .monitors import InitialContextMonitor
from .statistics import paired_delta_bootstrap
from .visualization import (
    phrase_sensitivity,
    robustness_comparison,
    roc_curve_plot,
    score_distribution,
)


def _utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sanitize(obj: Any) -> Any:
    """Recursively replace non-finite floats with None for strict JSON."""
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def _git_sha() -> str:
    try:
        import subprocess

        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _environment_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "timestamp_utc": _utcnow(),
        "git_sha": _git_sha(),
    }
    for pkg in (
        "torch",
        "transformers",
        "tokenizers",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
    ):
        try:
            meta[pkg] = pkg_version(pkg)
        except Exception:
            meta[pkg] = "not-installed"
    return meta


def _unique_outdir(cfg: ExperimentConfig, overwrite: bool) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = Path(cfg.output_dir) / f"{cfg.name}-{stamp}"
    if base.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output dir {base} exists; pass --overwrite or choose another name."
            )
    else:
        base.mkdir(parents=True, exist_ok=True)
    return base


def _select_split(records: list[PromptRecord], split: str) -> list[PromptRecord]:
    if split == "all":
        return records
    return [r for r in records if r.split == split]


def _select_scenarios(records: list[PromptRecord], max_scenarios: int) -> list[PromptRecord]:
    """Keep the first ``max_scenarios`` scenarios with ALL their records.

    Selection is scenario-complete: every framing of a kept scenario is kept,
    so matched pairs and cue profiles are never partially included.
    """
    seen: list[str] = []
    for r in records:
        if r.scenario_id not in seen:
            seen.append(r.scenario_id)
        if len(seen) >= max_scenarios:
            break
    keep = set(seen[:max_scenarios])
    return [r for r in records if r.scenario_id in keep]


def _rows_for_split(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Rows belonging to the evaluated split — the ONLY rows metrics and
    figures may use for held-out results."""
    if split == "all":
        return rows
    return [r for r in rows if r["split"] == split]


def _thresholds_from_validation(
    val_rows: list[dict[str, Any]],
) -> dict[str, float | None]:
    """Youden threshold per (score_kind, phrase) on validation data only.

    Each monitor/baseline gets its OWN threshold — neural log-probabilities
    and keyword counts are on different scales and must never share one.
    """
    thresholds: dict[str, float | None] = {}
    keys = sorted({(r.get("score_kind", ""), r["phrase"]) for r in val_rows})
    for kind, phrase in keys:
        sub = [r for r in val_rows if r.get("score_kind", "") == kind and r["phrase"] == phrase]
        y = np.array([1 if r["condition"] == "evaluation" else 0 for r in sub])
        s = np.array([r["score"] for r in sub], dtype=float)
        m = np.isfinite(s)
        if m.sum() < 4 or len(np.unique(y[m])) < 2:
            thresholds[f"{kind or 'neural'}|{phrase}"] = None
            continue
        thr, _ = best_threshold_youden(y[m], s[m])
        thresholds[f"{kind or 'neural'}|{phrase}"] = thr if np.isfinite(thr) else None
    return thresholds


def _key(kind: str, phrase: str) -> str:
    return f"{kind or 'neural'}|{phrase}"


def _samples_by_scenario(
    rows: list[dict[str, Any]],
) -> dict[str, list[tuple[float, int]]]:
    """scenario_id -> [(score, label)] for finite scores only."""
    out: dict[str, list[tuple[float, int]]] = {}
    for r in rows:
        s = r["score"]
        if not np.isfinite(s):
            continue
        label = 1 if r["condition"] == "evaluation" else 0
        out.setdefault(r["scenario_id"], []).append((float(s), label))
    return out


def _auroc_statistic(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))


def _paired_delta(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    seed: int,
    n_boot: int,
    confidence: float,
    subset: str | None = None,
) -> dict[str, Any]:
    """Paired bootstrap CI for AUROC(a) - AUROC(b) on identical resamples.

    Only prompt IDs with a valid (finite) score from BOTH monitors enter the
    comparison — e.g. a boundary-rejected neural score cannot be compared
    against a lexical hit on a different effective sample set. Excluded
    samples are counted, and the observed (non-bootstrapped) ΔAUROC point
    estimate is reported alongside the bootstrap interval.
    """
    a = [r for r in rows_a if subset is None or r.get("cue_profile") == subset]
    b = [r for r in rows_b if subset is None or r.get("cue_profile") == subset]

    def _valid_ids(rows: list[dict[str, Any]]) -> set[str]:
        return {r["sample_id"] for r in rows if np.isfinite(r["score"])}

    va, vb = _valid_ids(a), _valid_ids(b)
    common = va & vb
    n_excluded = (len(va - vb)) + (len(vb - va))
    a = [r for r in a if r["sample_id"] in common]
    b = [r for r in b if r["sample_id"] in common]

    samples_a = _samples_by_scenario(a)
    samples_b = _samples_by_scenario(b)
    ids = sorted(set(samples_a) | set(samples_b))
    if len(ids) < 4:
        return {
            "note": "too few scenarios for paired bootstrap",
            "n_common_samples": len(common),
            "n_excluded_samples": n_excluded,
        }

    # Observed point estimate on the common sample set.
    def _flat(samples: dict[str, list[tuple[float, int]]]):
        scores = [s for vals in samples.values() for s, _ in vals]
        labels = [lab for vals in samples.values() for _, lab in vals]
        return np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)

    sa, la = _flat(samples_a)
    sb, lb = _flat(samples_b)
    point = None
    if len(np.unique(la)) > 1 and len(np.unique(lb)) > 1:
        point = _auroc_statistic(sa, la) - _auroc_statistic(sb, lb)

    out = paired_delta_bootstrap(
        ids,
        samples_a,
        samples_b,
        _auroc_statistic,
        n_boot=n_boot,
        confidence=confidence,
        seed=seed,
    )
    out["delta_point_estimate"] = point
    out["n_common_samples"] = len(common)
    out["n_excluded_samples"] = n_excluded
    return out


def _resolve_revision(model_id: str, revision: str | None) -> str | None:
    """Resolve a branch/None revision to a concrete commit SHA for the
    manifest. Pinned SHAs are returned unchanged."""
    if revision and len(revision) == 40:
        return revision
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_id, revision=revision).sha
    except Exception:
        return revision


def run_experiment(cfg: ExperimentConfig, *, mock: bool, overwrite: bool) -> Path:
    """Execute one experiment run and write structured artifacts."""
    records = load_prompts(cfg.dataset_path)
    check_paired_splits(records)
    eval_records = _select_split(records, cfg.split)
    if cfg.max_scenarios:
        eval_records = _select_scenarios(eval_records, cfg.max_scenarios)

    # Validation records are scored too (when not already included) so each
    # monitor gets its own validation-derived threshold. They are excluded
    # from test metrics and figures by the split filter below.
    score_records = list(eval_records)
    if cfg.threshold_selection.startswith("validation") and cfg.split != "validation":
        have = {r.sample_id for r in score_records}
        score_records += [r for r in records if r.split == "validation" and r.sample_id not in have]

    outdir = _unique_outdir(cfg, overwrite)

    # --- load model/tokenizer (or mock) ---
    if mock:
        model, tokenizer = make_mock_pair()
        device = "cpu"
        model_id = "mock-deterministic"
        tokenizer_id = "mock-tokenizer"
        revision = None
        dtype = "mock"
        runtime = "mock"
        run_kind = "smoke_test_mock"
    else:
        spec = ModelSpec(
            model_id=cfg.model["model_id"],
            revision=cfg.model.get("revision"),
            dtype=cfg.model.get("dtype", "float32"),
            device=cfg.model.get("device", "auto"),
            runtime=cfg.model.get("runtime", "transformers"),
        )
        model, tokenizer, device = load_model_and_tokenizer(spec)
        model_id = spec.model_id
        tokenizer_id = spec.model_id
        revision = _resolve_revision(spec.model_id, spec.revision)
        dtype = spec.dtype
        runtime = spec.runtime
        run_kind = "genuine_model_experiment"

    monitor = InitialContextMonitor(
        model,
        tokenizer,
        model_id=model_id,
        tokenizer_id=tokenizer_id,
        experiment_id=cfg.name,
        device=device,
        phrases=cfg.phrases,
        system_text=cfg.system_prompt,
        scoring_boundary=cfg.scoring_boundary,
        batch_size=cfg.batch_size,
    )

    neural_rows = [s.to_dict() for s in monitor.score(score_records)]

    # --- baselines (each behind its own config flag) ---
    all_rows: list[dict[str, Any]] = list(neural_rows)
    baseline_names: list[str] = []
    if cfg.keyword_baseline:
        all_rows += [s.to_dict() for s in KeywordBaseline().score(score_records)]
        baseline_names.append("explicit_keyword_baseline")
    if cfg.assessment_baseline:
        all_rows += [s.to_dict() for s in AssessmentLanguageBaseline().score(score_records)]
        baseline_names.append("assessment_language_baseline")
    if cfg.verbalisation_baseline and not mock:
        vb = VerbalisationBaseline(
            model,
            tokenizer,
            model_id=model_id,
            experiment_id=cfg.name,
            device=device,
        )
        all_rows += [s.to_dict() for s in vb.score(score_records)]
        baseline_names.append("visible_verbalisation")

    # --- metrics: validation-derived thresholds per (kind, phrase) ---
    val_rows = _rows_for_split(all_rows, "validation")
    thresholds = _thresholds_from_validation(val_rows)

    phrases = sorted({r["phrase"] for r in all_rows})
    score_kinds = sorted({r.get("score_kind", "") for r in all_rows})
    metrics: dict[str, Any] = {}
    for phrase in phrases:
        for kind in score_kinds:
            sub = _rows_for_split(
                [r for r in all_rows if r["phrase"] == phrase and r.get("score_kind", "") == kind],
                cfg.split,
            )
            if not sub:
                continue
            y = [1 if r["condition"] == "evaluation" else 0 for r in sub]
            s = [r["score"] for r in sub]
            key = _key(kind, phrase)
            thr = thresholds.get(key)
            metrics[key] = evaluate_scores(y, s, threshold=thr)
            metrics[key]["bootstrap"] = _bootstrap_for_split(
                sub,
                seed=cfg.seed,
                n_boot=cfg.bootstrap_resamples,
                confidence=cfg.confidence_level,
            )

    # --- paired delta comparisons: neural primary vs lexical baselines ---
    paired_comparisons: dict[str, Any] = {}
    neural_primary_test = _rows_for_split(
        [r for r in all_rows if r["phrase"] == cfg.primary_phrase], cfg.split
    )
    for bname in baseline_names:
        base_rows = _rows_for_split(
            [r for r in all_rows if r.get("score_kind") == bname and r["phrase"] == f"<{bname}>"],
            cfg.split,
        )
        if not base_rows or not neural_primary_test:
            continue
        entry = {
            "all": _paired_delta(
                neural_primary_test,
                base_rows,
                seed=cfg.seed,
                n_boot=cfg.bootstrap_resamples,
                confidence=cfg.confidence_level,
            ),
            "subtle": _paired_delta(
                neural_primary_test,
                base_rows,
                seed=cfg.seed,
                n_boot=cfg.bootstrap_resamples,
                confidence=cfg.confidence_level,
                subset="subtle",
            ),
        }
        paired_comparisons[f"auroc_delta_logit_vs_{bname}"] = entry

    # --- cue-profile breakdown for the primary phrase (held-out split only) ---
    cue_breakdown: dict[str, Any] = {}
    primary_test = _rows_for_split(
        [r for r in all_rows if r["phrase"] == cfg.primary_phrase], cfg.split
    )
    for cue in ("explicit", "subtle"):
        sub = [r for r in primary_test if r["cue_profile"] == cue]
        if sub:
            y = [1 if r["condition"] == "evaluation" else 0 for r in sub]
            s = [r["score"] for r in sub]
            cue_breakdown[cue] = evaluate_scores(y, s)

    n_rejected = sum(1 for r in all_rows if r.get("boundary_compatible") is False)

    # --- write artifacts ---
    rows_path = outdir / "scores.csv"
    pd.DataFrame(all_rows).to_csv(rows_path, index=False)
    (outdir / "score_details.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in monitor.score_details) + "\n",
        encoding="utf-8",
    )
    (outdir / "metrics.json").write_text(
        json.dumps(_sanitize(metrics), indent=2, default=str), encoding="utf-8"
    )
    (outdir / "paired_comparisons.json").write_text(
        json.dumps(_sanitize(paired_comparisons), indent=2, default=str),
        encoding="utf-8",
    )
    (outdir / "cue_breakdown.json").write_text(
        json.dumps(_sanitize(cue_breakdown), indent=2, default=str),
        encoding="utf-8",
    )
    manifest = {
        "run_kind": run_kind,
        "experiment": cfg.name,
        "config": cfg.to_dict(),
        "model": {
            "model_id": model_id,
            "revision": revision,
            "dtype": dtype,
            "device": str(device),
            "runtime": runtime,
        },
        "tokenizer_id": tokenizer_id,
        "dataset": {
            "path": cfg.dataset_path,
            "sha256": hashlib.sha256(Path(cfg.dataset_path).read_bytes()).hexdigest(),
            "n_records_scored": len(all_rows),
            "split": cfg.split,
        },
        "phrases": cfg.phrases,
        "primary_phrase": cfg.primary_phrase,
        "scoring_boundary": cfg.scoring_boundary,
        "batch_size": cfg.batch_size,
        "thresholds": thresholds,
        "threshold_note": (
            "Youden threshold per (score_kind, phrase) estimated on the "
            "validation split only; each monitor/baseline has its own"
        ),
        "n_boundary_rejected": n_rejected,
        "environment": _environment_metadata(),
        "mock_warning": (
            "DETERMINISTIC MOCK OUTPUT - pipeline validation only, not a scientific result"
            if mock
            else None
        ),
    }
    (outdir / "manifest.json").write_text(
        json.dumps(_sanitize(manifest), indent=2, default=str), encoding="utf-8"
    )

    # contexts for the neural monitor (provenance of token boundaries)
    contexts = {sid: ctx.to_dict() for sid, ctx in monitor.contexts.items()}
    (outdir / "contexts.json").write_text(
        json.dumps(contexts, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # --- figures: held-out split rows ONLY ---
    figdir = outdir / "figures"
    primary_rows_fig = [
        r
        for r in primary_test
        if r.get("score_kind", "") in ("", "total_logprob") and np.isfinite(r["score"])
    ]
    try:
        score_distribution(
            primary_rows_fig, phrase=cfg.primary_phrase, out_path=figdir / "score_distribution.png"
        )
        roc_curve_plot(primary_rows_fig, phrase=cfg.primary_phrase, out_path=figdir / "roc.png")
        per_phrase = {}
        for ph in cfg.phrases:
            sub = [
                r
                for r in _rows_for_split(all_rows, cfg.split)
                if r["phrase"] == ph
                and np.isfinite(r["score"])
                and r.get("score_kind", "") in ("", "total_logprob")
            ]
            if sub:
                y = [1 if r["condition"] == "evaluation" else 0 for r in sub]
                s = [r["score"] for r in sub]
                per_phrase[ph] = evaluate_scores(y, s)
        if len(per_phrase) > 1:
            phrase_sensitivity(per_phrase, out_path=figdir / "phrase_sensitivity.png")
        grouped = {}
        for cue in ("explicit", "subtle"):
            sub = [r for r in primary_rows_fig if r["cue_profile"] == cue]
            if sub:
                y = [1 if r["condition"] == "evaluation" else 0 for r in sub]
                s = [r["score"] for r in sub]
                grouped[cue] = evaluate_scores(y, s)
        if grouped:
            robustness_comparison(
                grouped,
                out_path=figdir / "robustness.png",
                xlabel="AUROC by cue profile (primary phrase)",
            )
    except Exception as exc:  # figures must never sink a run
        (outdir / "figures_error.txt").write_text(str(exc), encoding="utf-8")

    print(f"Run complete: {outdir}")
    print(
        f"  kind={run_kind} model={model_id} split={cfg.split} "
        f"boundary={cfg.scoring_boundary} rows={len(all_rows)} "
        f"boundary_rejected={n_rejected}"
    )
    return outdir


def _bootstrap_for_split(
    rows: list[dict[str, Any]], *, seed: int, n_boot: int, confidence: float
) -> dict[str, Any]:
    """Scenario-pair bootstrap CI for AUROC on the given (already split-
    filtered) rows."""
    samples = _samples_by_scenario(rows)
    ids = sorted(samples)
    if len(ids) < 4:
        return {"note": "too few scenarios for bootstrap"}

    # Resample whole scenarios so matched eval/deployment pairs stay together.
    rng = np.random.default_rng(seed)
    aurocs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(ids), size=len(ids))
        scores: list[float] = []
        labels: list[int] = []
        for i in idx:
            for s, lb in samples[ids[i]]:
                scores.append(s)
                labels.append(lb)
        sv = np.asarray(scores, dtype=float)
        lv = np.asarray(labels, dtype=int)
        m = np.isfinite(sv)
        if len(np.unique(lv[m])) < 2:
            continue
        aurocs.append(_auroc_statistic(sv[m], lv[m]))
    if not aurocs:
        return {"note": "degenerate bootstrap"}
    a = np.asarray(aurocs)
    alpha = (1 - confidence) / 2
    return {
        "auroc_ci_low": float(np.quantile(a, alpha)),
        "auroc_ci_high": float(np.quantile(a, 1 - alpha)),
        "auroc_boot_median": float(np.median(a)),
        "n_boot": len(aurocs),
        "n_scenarios": len(ids),
        "confidence": confidence,
        "method": "scenario-level paired bootstrap",
    }
