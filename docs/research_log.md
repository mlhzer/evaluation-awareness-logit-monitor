# Research log

Chronological, factual record of what was done and what was actually run.
No results are recorded here that were not produced by a real execution.

## 2026-XX — Project scaffold and design

- Environment audited: CPU-only dev machine (no CUDA), Python 3.13,
  16 GB RAM. Model target set to Qwen3-0.6B (configurable).
- Architecture and milestone plan approved by project owner.
- Package `eval_awareness` implemented: scoring, monitors, baselines,
  metrics, statistics, dataset builder, runner, report.
- Dataset: 64 scenarios × 4 framings = 256 prompts, scenario-paired
  train/val/test splits.
- Offline test suite written against deterministic mock models.

## Experiments

| Run | Date | Model | Type | Status |
|-----|------|-------|------|--------|
| (pending) | — | Qwen3-0.6B | real inference | not yet run |

*Update this table only with actual executed runs. Mock-model tests are
unit tests, not experiments.*
