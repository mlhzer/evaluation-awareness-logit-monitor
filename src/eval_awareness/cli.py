"""Command-line interface: dataset build, experiment run, report generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--config", default="configs/baseline.yaml", help="YAML experiment configuration"
    )


def build_dataset_main(argv: list[str] | None = None) -> int:
    """Build the controlled prompt dataset from scenario definitions."""
    from eval_awareness.dataset_builder import build_dataset

    p = argparse.ArgumentParser(
        prog="eval-awareness-build-dataset",
        description="Generate the researcher-authored paired prompt dataset.",
    )
    p.add_argument(
        "--scenarios", default="data/raw/scenarios.json", help="Scenario definitions JSON"
    )
    p.add_argument("--output", default="data/processed/prompts.jsonl", help="Output JSONL path")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    n = build_dataset(args.scenarios, args.output, seed=args.seed)
    print(f"Wrote {n} prompt records to {args.output}")
    return 0


def run_experiments_main(argv: list[str] | None = None) -> int:
    """Run a configured experiment and write structured results."""
    from eval_awareness.config import ExperimentConfig
    from eval_awareness.runner import run_experiment

    p = argparse.ArgumentParser(
        prog="eval-awareness-run",
        description="Score prompts with the logit monitor and baselines.",
    )
    _add_common(p)
    p.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default=None, help="Override config device"
    )
    p.add_argument(
        "--max-scenarios",
        type=int,
        default=None,
        help="Limit to the first N scenarios (all framings kept together; for smoke tests)",
    )
    p.add_argument(
        "--mock",
        action="store_true",
        help="Use a deterministic mock model (no download; "
        "output is a pipeline check, NOT an experiment)",
    )
    p.add_argument(
        "--overwrite", action="store_true", help="Allow writing into an existing output directory"
    )
    args = p.parse_args(argv)

    cfg = ExperimentConfig.from_yaml(args.config)
    if args.device:
        cfg.model["device"] = args.device
    if args.max_scenarios:
        cfg.max_scenarios = args.max_scenarios

    run_experiment(cfg, mock=args.mock, overwrite=args.overwrite)
    return 0


def report_main(argv: list[str] | None = None) -> int:
    """Generate the research report skeleton/summary from result files."""
    from eval_awareness.report import generate_report

    p = argparse.ArgumentParser(
        prog="eval-awareness-report",
        description="Assemble docs/report.md from completed experiment results.",
    )
    p.add_argument("--results", default="results", help="Results root directory")
    p.add_argument("--output", default="docs/report.md")
    args = p.parse_args(argv)
    out = generate_report(Path(args.results), Path(args.output))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(build_dataset_main())
