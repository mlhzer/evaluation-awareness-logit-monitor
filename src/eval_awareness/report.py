"""Generate docs/report.md from completed experiment result directories."""

from __future__ import annotations

import json
from pathlib import Path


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
            m = json.loads(mpath.read_text(encoding="utf-8"))
            lines += [
                f"### `{m.get('experiment')}`",
                "",
                f"- Run kind: `{m.get('run_kind')}`",
                f"- Model: `{m.get('model', {}).get('model_id')}` "
                f"(revision `{m.get('model', {}).get('revision')}`)",
                f"- Device/dtype: `{m.get('model', {}).get('device')}` / "
                f"`{m.get('model', {}).get('dtype')}`",
                f"- Dataset SHA-256: `{str(m.get('dataset', {}).get('sha256'))[:16]}…`",
                f"- Executed: {m.get('environment', {}).get('timestamp_utc')}",
            ]
            if m.get("mock_warning"):
                lines.append(f"- ⚠️ {m['mock_warning']}")
            lines.append("")
    lines += [
        "## Results",
        "",
        "Per-run artifacts (`scores.csv`, `score_details.jsonl`, `metrics.json`,",
        "`paired_comparisons.json`, `contexts.json`, `figures/`) are generated",
        "locally under `results/runs/` and intentionally not committed. Values",
        "below are reproduced verbatim from those files; no measurements are",
        "invented.",
        "",
        "## Limitations",
        "",
        "See `docs/limitations.md`.",
        "",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
