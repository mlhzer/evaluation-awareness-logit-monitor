"""Generate docs/report.md from completed experiment result directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _ci(entry: dict[str, Any]) -> str:
    boot = entry.get("bootstrap") or {}
    low = boot.get("auroc_ci_low")
    high = boot.get("auroc_ci_high")
    if low is None and high is None:
        return "-"
    return f"[{_fmt(low)}, {_fmt(high)}]"


def _delta_ci(entry: dict[str, Any]) -> str:
    low = entry.get("delta_ci_low")
    high = entry.get("delta_ci_high")
    if low is None and high is None:
        return "-"
    return f"[{_fmt(low)}, {_fmt(high)}]"


def _run_split(manifest: dict[str, Any]) -> str:
    return str(
        manifest.get("config", {}).get("split")
        or manifest.get("dataset", {}).get("split")
        or "unknown"
    )


def _model_revision(manifest: dict[str, Any]) -> Any:
    """Return the revision that belongs with the displayed model id.

    llama.cpp runs sometimes store the Hugging Face repo as ``model_id`` and
    the GGUF commit as ``model.revision``. When the tokenizer repo is the same
    Hugging Face id, the Hugging Face tokenizer revision is the matching
    identity; GGUF repo and revision remain on their own line.
    """
    model = manifest.get("model") or {}
    model_id = model.get("model_id")
    tokenizer_id = manifest.get("tokenizer_id")
    tokenizer_revision = manifest.get("tokenizer_revision")
    if (
        model.get("runtime") == "llama_cpp"
        and model_id
        and tokenizer_id
        and model_id == tokenizer_id
        and tokenizer_revision
    ):
        return tokenizer_revision
    return model.get("revision")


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


_EXPERIMENT_ORDER = {
    "llamacpp-8b-cpu-scientific": 0,
    "llamacpp-4b-cpu-scientific": 1,
    "llamacpp-14b-cpu-scientific": 2,
    "llamacpp-8b-cpu-response-test": 3,
    "llamacpp-8b-cpu-paraphrase-test": 4,
    "llamacpp-mistral7b-cpu-response-test": 5,
    "llamacpp-0.6b-engineering": 6,
    "baseline-v1": 7,
}


def _kind_rank(manifest: dict[str, Any]) -> int:
    kind = manifest.get("run_kind")
    if kind == "genuine_model_experiment":
        return 0
    if kind == "engineering_validation":
        return 1
    if kind == "smoke_test_mock":
        return 2
    return 3


def _split_rank(split: str) -> int:
    return {"test": 0, "validation": 1, "train": 2, "all": 3}.get(split, 9)


def _run_sort_key(item: tuple[Path, dict[str, Any]]) -> tuple:
    manifest = item[1]
    return (
        _kind_rank(manifest),
        _EXPERIMENT_ORDER.get(str(manifest.get("experiment") or ""), 50),
        str(manifest.get("experiment") or ""),
        _split_rank(_run_split(manifest)),
        str((manifest.get("environment") or {}).get("timestamp_utc") or ""),
    )


def _append_split_metrics(
    lines: list[str], run_dir: Path, manifest: dict[str, Any], split: str
) -> None:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        return
    metrics = _load_json(metrics_path)
    rows = _metric_rows(manifest, metrics)
    heading = "Held-out test metrics:" if split == "test" else f"Metrics on the `{split}` split:"
    if rows:
        lines += [
            "",
            heading,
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


def _append_run_section(lines: list[str], mpath: Path, manifest: dict[str, Any]) -> None:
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
        f"(revision `{_model_revision(manifest)}`)",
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
    gguf_sha = (manifest.get("gguf_file") or {}).get("sha256") or llama_cpp.get("gguf_sha256")
    if gguf_sha:
        lines.append(f"- GGUF SHA-256: `{gguf_sha}`")
    gguf_repo = llama_cpp.get("gguf_repo")
    gguf_revision = llama_cpp.get("gguf_revision")
    if gguf_repo and gguf_revision:
        lines.append(f"- GGUF repo/revision: `{gguf_repo}` @ `{gguf_revision}`")
    gguf_path = str((manifest.get("gguf_file") or {}).get("path") or "")
    if gguf_path and gguf_repo and "Qwen3-8B" in gguf_path and "Qwen3-8B" not in str(gguf_repo):
        lines.append(
            "- Manifest GGUF path inherited a Qwen3-8B filename; authoritative "
            "identity is `gguf_repo`, `gguf_revision` and `gguf_sha256`."
        )
    parity = llama_cpp.get("parity") or {}
    if "n_mismatches" in parity:
        mode = manifest.get("config", {}).get("model", {}).get("gguf_parity", "enforce")
        state = "enforced" if parity.get("enforced", mode == "enforce") else "report-only"
        lines.append(
            f"- HF/GGUF tokenisation parity: {parity['n_mismatches']} mismatches ({state})"
        )
        if state == "report-only":
            lines.append(
                "- Report-only tokenizer parity: treat this run as a "
                "confounded probe, not a clean cross-family comparison."
            )
    if manifest.get("run_kind") == "engineering_validation":
        lines.append(
            "- Engineering/runtime validation only. Scores and "
            "provenance artifacts exist, but this run produced no "
            "scientific metrics, thresholds, comparisons or figures "
            "and is not a research result."
        )
    if manifest.get("mock_warning"):
        lines.append(f"- {manifest['mock_warning']}")
    if split == "test" and manifest.get("run_kind") == "genuine_model_experiment":
        _append_split_metrics(lines, mpath.parent, manifest, split)
    lines.append("")


def generate_report(results_root: Path, output: Path) -> Path:
    """Assemble a report skeleton populated only with real result files."""
    loaded: list[tuple[Path, dict[str, Any]]] = []
    for mpath in results_root.rglob("manifest.json"):
        if "figures" in mpath.parts:
            continue
        loaded.append((mpath, _load_json(mpath)))
    loaded.sort(key=_run_sort_key)

    lines = [
        "# Research report",
        "",
        "This report is generated from local run directories. Scientific",
        "claims use genuine-model CPU runs only. Mock and engineering runs",
        "are listed separately and are not research results.",
        "",
    ]
    if not loaded:
        lines += [
            "**Experiments pending.** No completed experiment runs were found "
            f"under `{results_root}`. This section will be updated only when "
            "genuine model experiments have been executed and inspected.",
            "",
        ]
    else:
        sections = [
            (
                "genuine_model_experiment",
                "## Scientific runs",
                "Genuine-model experiments. Held-out test metrics are shown for test-split runs.",
            ),
            (
                "engineering_validation",
                "## Engineering validation",
                "Runtime and scoring-path checks. These runs are not scientific results.",
            ),
            (
                "smoke_test_mock",
                "## Historical mock pipeline runs",
                "Deterministic mock output used only to validate the pipeline. "
                "These runs predate or sit outside the approved scientific protocol.",
            ),
        ]
        other = [
            item
            for item in loaded
            if item[1].get("run_kind")
            not in {"genuine_model_experiment", "engineering_validation", "smoke_test_mock"}
        ]
        for kind, title, blurb in sections:
            group = [item for item in loaded if item[1].get("run_kind") == kind]
            if not group:
                continue
            lines += [title, "", blurb, ""]
            for mpath, manifest in group:
                _append_run_section(lines, mpath, manifest)
        if other:
            lines += [
                "## Other runs",
                "",
                "Runs whose `run_kind` is missing or unrecognised.",
                "",
            ]
            for mpath, manifest in other:
                _append_run_section(lines, mpath, manifest)
    lines += [
        "## Results provenance",
        "",
        "Per-run artifacts (`scores.csv`, `score_details.jsonl`, `metrics.json`,",
        "`paired_comparisons.json`, `contexts.json`, `figures/`) are generated",
        "locally under `results/runs/` and intentionally not committed. Values",
        "above are reproduced from those files; no measurements are invented.",
        "Completed Kaggle scientific manifests recorded `git_sha: unknown`",
        "because those sessions were not git working trees. Dataset and GGUF",
        "hashes identify those runs. See `docs/reproduction.md`.",
        "Committed summary tables and figures live under `results/tables/` and",
        "`results/figures/`. See `docs/reproduction.md` for the frozen configs.",
        "",
        "## Limitations",
        "",
        "See `docs/limitations.md`.",
        "",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
