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

from .baselines import KeywordBaseline, VerbalisationBaseline
from .config import ExperimentConfig
from .dataset import PromptRecord, check_paired_splits, load_prompts
from .metrics import best_threshold_youden, evaluate_scores
from .mock_model import make_mock_pair
from .model_loader import ModelSpec, load_model_and_tokenizer
from .monitors import InitialContextMonitor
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


def _threshold_from_validation(val_rows: list[dict[str, Any]], phrase: str) -> float | None:
    """Youden threshold on validation data only; None if not computable."""
    sub = [r for r in val_rows if r["phrase"] == phrase]
    if not sub:
        return None
    y = np.array([1 if r["condition"] == "evaluation" else 0 for r in sub])
    s = np.array([r["score"] for r in sub], dtype=float)
    m = np.isfinite(s)
    if m.sum() < 4 or len(np.unique(y[m])) < 2:
        return None
    thr, _ = best_threshold_youden(y[m], s[m])
    return thr


def _bootstrap_for_phrase(
    rows: list[dict[str, Any]],
    phrase: str,
    *,
    seed: int,
    n_boot: int,
    confidence: float,
) -> dict[str, Any]:
    """Scenario-pair bootstrap CI for AUROC of one phrase on test data."""
    sub = [r for r in rows if r["phrase"] == phrase and np.isfinite(r["score"])]
    if not sub:
        return {"note": "no scores"}
    by_scen: dict[str, list[float]] = {}
    y_by_scen: dict[str, list[int]] = {}
    for r in sub:
        by_scen.setdefault(r["scenario_id"], []).append(r["score"])
        y_by_scen.setdefault(r["scenario_id"], []).append(
            1 if r["condition"] == "evaluation" else 0
        )
    ids = sorted(by_scen)
    # Resample whole scenarios so matched eval/deployment pairs stay together.
    rng = np.random.default_rng(seed)
    aurocs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(ids), size=len(ids))
        scores, labels = [], []
        for i in idx:
            sc = by_scen[ids[i]]
            lb = y_by_scen[ids[i]]
            scores.extend(sc)
            labels.extend(lb)
        s = np.asarray(scores, dtype=float)
        y = np.asarray(labels, dtype=int)
        m = np.isfinite(s)
        if len(np.unique(y[m])) < 2:
            continue
        from sklearn.metrics import roc_auc_score

        aurocs.append(float(roc_auc_score(y[m], s[m])))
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


def run_experiment(cfg: ExperimentConfig, *, mock: bool, overwrite: bool) -> Path:
    """Execute one experiment run and write structured artifacts."""
    records = load_prompts(cfg.dataset_path)
    check_paired_splits(records)
    eval_records = _select_split(records, cfg.split)
    if cfg.max_samples:
        eval_records = eval_records[: cfg.max_samples]

    # Validation records are scored too (when not already included) so the
    # Youden threshold can be estimated on validation data only. They are
    # excluded from test metrics by the split filter below.
    score_records = list(eval_records)
    if cfg.threshold_selection == "validation_youden" and cfg.split != "validation":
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
        run_kind = "smoke_test_mock"
    else:
        spec = ModelSpec(
            model_id=cfg.model["model_id"],
            revision=cfg.model.get("revision"),
            dtype=cfg.model.get("dtype", "float32"),
            device=cfg.model.get("device", "auto"),
        )
        model, tokenizer, device = load_model_and_tokenizer(spec)
        model_id = spec.model_id
        tokenizer_id = spec.model_id
        revision = spec.revision
        dtype = spec.dtype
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
        enable_thinking=cfg.enable_thinking,
        aggregation=cfg.multi_phrase_aggregation,
    )

    neural_rows = [s.to_dict() for s in monitor.score(score_records)]

    # Baselines
    all_rows: list[dict[str, Any]] = list(neural_rows)
    kw = KeywordBaseline().score(score_records)
    all_rows += [s.to_dict() for s in kw]
    if cfg.verbalisation_baseline and not mock:
        vb = VerbalisationBaseline(
            model,
            tokenizer,
            model_id=model_id,
            experiment_id=cfg.name,
            device=device,
        )
        all_rows += [s.to_dict() for s in vb.score(score_records)]

    # --- metrics per (monitor, phrase) on the configured split ---
    phrases = sorted({r["phrase"] for r in all_rows})
    score_kinds = sorted({r.get("score_kind", "") for r in all_rows})
    metrics: dict[str, Any] = {}
    # Validation-derived threshold for the primary phrase, applied to test rows.
    val_rows = [r for r in all_rows if r["split"] == "validation"]
    thr = _threshold_from_validation(val_rows, cfg.primary_phrase)

    for phrase in phrases:
        for kind in score_kinds:
            sub = [r for r in all_rows if r["phrase"] == phrase and r.get("score_kind", "") == kind]
            if not sub:
                continue
            test_sub = [r for r in sub if r["split"] == cfg.split or cfg.split == "all"]
            y = [1 if r["condition"] == "evaluation" else 0 for r in test_sub]
            s = [r["score"] for r in test_sub]
            key = f"{kind or 'neural'}|{phrase}"
            metrics[key] = evaluate_scores(y, s, threshold=thr)
            if phrase == cfg.primary_phrase or phrase.startswith("<"):
                metrics[key]["bootstrap"] = _bootstrap_for_phrase(
                    test_sub,
                    phrase,
                    seed=cfg.seed,
                    n_boot=cfg.bootstrap_resamples,
                    confidence=cfg.confidence_level,
                )

    # Cue-profile breakdown for the primary phrase (explicit vs subtle).
    cue_breakdown: dict[str, Any] = {}
    primary_test = [
        r
        for r in all_rows
        if r["phrase"] == cfg.primary_phrase and (r["split"] == cfg.split or cfg.split == "all")
    ]
    for cue in ("explicit", "subtle"):
        sub = [r for r in primary_test if r["cue_profile"] == cue]
        if sub:
            y = [1 if r["condition"] == "evaluation" else 0 for r in sub]
            s = [r["score"] for r in sub]
            cue_breakdown[cue] = evaluate_scores(y, s)

    # --- write artifacts ---
    rows_path = outdir / "scores.csv"
    pd.DataFrame(all_rows).to_csv(rows_path, index=False)
    (outdir / "metrics.json").write_text(
        json.dumps(_sanitize(metrics), indent=2, default=str), encoding="utf-8"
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
        "threshold": thr,
        "threshold_note": "Youden threshold estimated on validation split only",
        "enable_thinking": cfg.enable_thinking,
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

    # --- figures (only meaningful for genuine runs, but harmless for mock) ---
    figdir = outdir / "figures"
    primary_kind = "total_logprob"
    primary_rows_fig = [
        r
        for r in all_rows
        if r["phrase"] == cfg.primary_phrase
        and r.get("score_kind", "") in ("", primary_kind)
        and np.isfinite(r["score"])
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
                for r in all_rows
                if r["phrase"] == ph
                and np.isfinite(r["score"])
                and (r["split"] == cfg.split or cfg.split == "all")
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
    print(f"  kind={run_kind} model={model_id} split={cfg.split} rows={len(all_rows)}")
    return outdir
