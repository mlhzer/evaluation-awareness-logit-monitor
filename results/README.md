# Results

This directory contains documentation about experiment outputs. Per-run
artifacts are written by `scripts/run_experiments.py` (via
`eval_awareness.runner.run_experiment`) to:

```
results/runs/<experiment-name>-<UTC timestamp>/
```

Each run directory contains:

- `manifest.json`: run kind (`smoke_test_mock`, `engineering_validation`
  or `genuine_model_experiment`), run purpose, config, model/tokenizer
  IDs and revisions, dataset SHA-256, thresholds, environment metadata,
  and (for mock runs) an explicit `mock_warning`.
- `scores.csv`: per-prompt monitor/baseline score rows.
- `score_details.jsonl`: per-token log-probability audit trail for the
  neural monitor.
- `metrics.json`: per-(score_kind, phrase) evaluation metrics with
  bootstrap intervals.
- `paired_comparisons.json`: paired bootstrap ΔAUROC comparisons of the
  neural primary phrase vs each enabled baseline.
- `cue_breakdown.json`: primary-phrase metrics split by cue profile.
- `contexts.json`: chat-template prefixes, structural suffixes and token
  IDs used for every scored prompt.
- `figures/`: `score_distribution.png`, `roc.png`, `phrase_sensitivity.png`,
  `robustness.png` (held-out split rows only). `figures_error.txt` appears
  instead if figure generation failed.

Runs are never silently overwritten; re-running creates a new timestamped
directory. `results/runs/` is gitignored. Run directories exist only
locally and are not committed.

`run_kind: "engineering_validation"` runs (e.g. the llama.cpp backend on
Qwen3-0.6B) contain `scores.csv`, `score_details.jsonl`, `contexts.json`
and `manifest.json` only: no `metrics.json`, `paired_comparisons.json`,
`cue_breakdown.json` or `figures/`. They validate the runtime and do not
answer the research question. Exhaustive runtime checks
(`validation_checks.json`) are local engineering artifacts and are not
committed.

## Historical local runs (mock pipeline tests only)

Four mock runs exist locally under `results/runs/`. All are
`run_kind: "smoke_test_mock"`: deterministic pipeline validation, **not**
scientific results. All used dataset versions that predate the approved
256-prompt dataset (current `prompts.jsonl` SHA-256
`0787c8634a51e9ec2d989e1fc7e9155ea8f295d3d548832a0acb4d3bdf1a8a2c`):

| Directory | Dataset SHA-256 (prefix) | Records scored | Notes |
|-----------|--------------------------|----------------|-------|
| `baseline-v1-20261207T215358Z` | `457874922beca994` | 456 | Legacy manifest schema (leading-space phrases, singular `threshold`, `enable_thinking`); contains non-strict `Infinity` literals in `manifest.json`, `metrics.json`, `cue_breakdown.json`; `git_sha: "unknown"` |
| `baseline-v1-20261208T135942Z` | `e9b38c37746bd8c9` | 532 | Pre-approval dataset |
| `baseline-v1-20261208T155418Z` | `6d2d7a51528672d2` | 560 | Pre-approval dataset |
| `baseline-v1-20261208T161628Z` | `89f36339208dde7c` | 672 | Pre-approval dataset |

These directories are preserved unchanged as provenance. Do not treat their
metrics as results on the approved dataset; any future run will use the
approved `data/processed/prompts.jsonl` and record its SHA-256 in
`manifest.json`.

Committed summaries derived from local run artifacts live in
`results/tables/` (`auroc_by_split_phrase_cpu_8b.csv`,
`results_table_crossmodel.csv`) and `results/figures/`
(`auroc_by_phrase_splits.png`, `auroc_crossmodel_test.png`, plus
per-run `llamacpp-8b-cpu-scientific/` figures). They are reading
convenience snapshots; `results/runs/` remains the authoritative local
artifact store and is gitignored. See `docs/research_log.md` for the
authoritative experiment status and `docs/reproduction.md` for frozen
configs and GGUF hashes.
