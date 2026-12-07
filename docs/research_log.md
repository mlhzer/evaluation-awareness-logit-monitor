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
| (pending) | — | Qwen/Qwen3-0.6B | real inference | not yet run |

### 2026-12-07 — Real-model attempt (blocked by network)

- Offline validation complete: 30/30 tests pass, Ruff clean, dataset built
  (256 prompts / 64 scenarios / 8 domains, splits 128/64/64), mock-model
  pipeline run end-to-end with full artifact provenance.
- Attempted to download `Qwen/Qwen3-0.6B` (~1.4 GB) from the Hugging Face
  Hub for genuine CPU inference. Sustained throughput was ~16–35 KB/s
  (both `huggingface.co` and `hf-mirror.com`), making the download
  impractical on this connection. The attempt was abandoned; no partial
  weights were used and no scientific claims are made.
- To run later on a faster connection:
  `python scripts/run_experiments.py --config configs/baseline.yaml --device cpu`
  (optionally `--max-samples N` for a first smoke run). Qwen3-4B was not
  attempted for the same reason; CPU feasibility is doubtful regardless.

*Update this table only with actual executed runs. Mock-model tests are
unit tests, not experiments.*
