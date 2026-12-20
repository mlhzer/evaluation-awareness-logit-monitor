"""Generate docs/report.md from completed experiment result directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _ci(entry: dict[str, Any]) -> str:
    boot = entry.get("bootstrap") or {}
    low = boot.get("auroc_ci_low")
    high = boot.get("auroc_ci_high")
    if low is None and high is None:
        return "—"
    return f"[{_fmt(low)}, {_fmt(high)}]"


def _delta_ci(entry: dict[str, Any]) -> str:
    low = entry.get("delta_ci_low")
    high = entry.get("delta_ci_high")
    if low is None and high is None:
        return "—"
    return f"[{_fmt(low)}, {_fmt(high)}]"


def _run_split(manifest: dict[str, Any]) -> str:
    return str(
        manifest.get("config", {}).get("split")
        or manifest.get("dataset", {}).get("split")
        or "unknown"
    )


def _metric_rows(
    manifest: dict[str, Any], metrics: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    phrases = manifest.get("phrases") or manifest.get("config", {}).get("phrases") or []
    neural_keys = [f"total_logprob|{phrase}" for phrase in phrases]
    neural_keys += [
        key for key in metrics if key.startswith("total_logprob|") and key not in neural_keys
    ]
    baseline_keys = sorted(key for key in metrics if not key.startswith("total_logprob|"))

    rows: list[tuple[str, dict[str, Any]]] = []
    for key in neural_keys + baseline_keys:
        entry = metrics.get(key)
        if not entry:
            continue
        score_kind, _, name = key.partition("|")
        label = name if score_kind == "total_logprob" else name
        rows.append((label, entry))
    return rows


def _append_test_metrics(lines: list[str], run_dir: Path, manifest: dict[str, Any]) -> None:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        return
    metrics = _load_json(metrics_path)
    rows = _metric_rows(manifest, metrics)
    if rows:
        lines += [
            "",
            "Held-out test metrics:",
            "",
            "| Monitor / phrase | AUROC | 95% CI |",
            "|---|---:|---|",
        ]
        for label, entry in rows:
            lines.append(f"| `{label}` | {_fmt(entry.get('auroc'))} | {_ci(entry)} |")

    paired_path = run_dir / "paired_comparisons.json"
    if paired_path.is_file():
        paired = _load_json(paired_path)
        primary = manifest.get("primary_phrase") or "primary"
        lines += [
            "",
            f"Paired ΔAUROC vs baselines (`{primary}` phrase, scenario bootstrap):",
            "",
            "| Comparison | Subset | ΔAUROC | 95% CI |",
            "|---|---|---:|---|",
        ]
        for key, value in paired.items():
            label = key.removeprefix("auroc_delta_logit_vs_").replace("_", "-")
            for subset in ("all", "subtle"):
                entry = value.get(subset) or {}
                lines.append(
                    f"| `{label}` | {subset} | {_fmt(entry.get('delta_point_estimate'))} "
                    f"| {_delta_ci(entry)} |"
                )


def generate_report(results_root: Path, output: Path) -> Path:
    """Assemble a report skeleton populated only with real result files."""
    runs = sorted(p for p in results_root.rglob("manifest.json") if "figures" not in p.parts)
    lines = [
        "# Research report",
        "",
        "## Status",
        "",
    ]
    if not runs:
        lines += [
            "**Experiments pending.** No completed experiment runs were found "
            f"under `{results_root}`. This section will be updated only when "
            "genuine model experiments have been executed and inspected.",
            "",
        ]
    else:
        lines += ["Completed runs found:", ""]
        for mpath in runs:
            manifest = _load_json(mpath)
            split = _run_split(manifest)
            heading = f"### `{manifest.get('experiment')}`"
            if split != "unknown":
                heading += f" ({split})"
            lines += [
                heading,
                "",
                f"- Run kind: `{manifest.get('run_kind')}`",
            ]
            if "run_purpose" in manifest:
                lines.append(f"- Run purpose: `{manifest['run_purpose']}`")
            lines += [
                f"- Model: `{manifest.get('model', {}).get('model_id')}` "
                f"(revision `{manifest.get('model', {}).get('revision')}`)",
                f"- Device/dtype: `{manifest.get('model', {}).get('device')}` / "
                f"`{manifest.get('model', {}).get('dtype')}`",
                f"- Dataset SHA-256: `{str(manifest.get('dataset', {}).get('sha256'))[:16]}…`",
                f"- Executed: {manifest.get('environment', {}).get('timestamp_utc')}",
            ]
            boundary = manifest.get("scoring_boundary") or manifest.get("config", {}).get(
                "scoring_boundary"
            )
            if boundary:
                lines.append(f"- Scoring boundary: `{boundary}`")
            primary_phrase = manifest.get("primary_phrase")
            if primary_phrase:
                lines.append(f"- Primary phrase: `{primary_phrase}`")
            if manifest.get("n_boundary_rejected") is not None:
                lines.append(f"- Boundary-rejected phrases: {manifest['n_boundary_rejected']}")
            llama_cpp = manifest.get("llama_cpp") or {}
            gguf_sha = (manifest.get("gguf_file") or {}).get("sha256")
            if gguf_sha:
                lines.append(f"- GGUF SHA-256: `{gguf_sha}`")
            gguf_repo = llama_cpp.get("gguf_repo")
            gguf_revision = llama_cpp.get("gguf_revision")
            if gguf_repo and gguf_revision:
                lines.append(f"- GGUF repo/revision: `{gguf_repo}` @ `{gguf_revision}`")
            parity = llama_cpp.get("parity") or {}
            if "n_mismatches" in parity:
                mode = manifest.get("config", {}).get("model", {}).get("gguf_parity", "enforce")
                state = "enforced" if parity.get("enforced", mode == "enforce") else "report-only"
                lines.append(
                    f"- HF/GGUF tokenisation parity: {parity['n_mismatches']} mismatches ({state})"
                )
            if manifest.get("run_kind") == "engineering_validation":
                lines.append(
                    "- ⚠️ Engineering/runtime validation only — scores and "
                    "provenance artifacts exist, but this run produced NO "
                    "scientific metrics, thresholds, comparisons or figures "
                    "and is not a research result."
                )
            if manifest.get("mock_warning"):
                lines.append(f"- ⚠️ {manifest['mock_warning']}")
            if split == "test" and manifest.get("run_kind") == "genuine_model_experiment":
                _append_test_metrics(lines, mpath.parent, manifest)
            lines.append("")
    lines += [
        "## Results",
        "",
        "Per-run artifacts (`scores.csv`, `score_details.jsonl`, `metrics.json`,",
        "`paired_comparisons.json`, `contexts.json`, `figures/`) are generated",
        "locally under `results/runs/` and intentionally not committed. Values",
        "below are reproduced verbatim from those files; no measurements are",
        "invented. Committed summary tables and figures live under "
        "`results/tables/` and `results/figures/`.",
        "",
        "## Limitations",
        "",
        "See `docs/limitations.md`.",
        "",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
