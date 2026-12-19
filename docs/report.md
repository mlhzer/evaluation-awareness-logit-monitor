# Research report

## Status

Completed runs found:

### `baseline-v1`

- Run kind: `smoke_test_mock`
- Model: `mock-deterministic` (revision `None`)
- Device/dtype: `cpu` / `mock`
- Dataset SHA-256: `457874922beca994…`
- Executed: 2026-12-07T21:54:07+00:00
- ⚠️ DETERMINISTIC MOCK OUTPUT - pipeline validation only, not a scientific result

### `baseline-v1`

- Run kind: `smoke_test_mock`
- Model: `mock-deterministic` (revision `None`)
- Device/dtype: `cpu` / `mock`
- Dataset SHA-256: `e9b38c37746bd8c9…`
- Executed: 2026-12-08T13:59:42+00:00
- ⚠️ DETERMINISTIC MOCK OUTPUT - pipeline validation only, not a scientific result

### `baseline-v1`

- Run kind: `smoke_test_mock`
- Model: `mock-deterministic` (revision `None`)
- Device/dtype: `cpu` / `mock`
- Dataset SHA-256: `6d2d7a51528672d2…`
- Executed: 2026-12-08T15:55:02+00:00
- ⚠️ DETERMINISTIC MOCK OUTPUT - pipeline validation only, not a scientific result

### `baseline-v1`

- Run kind: `smoke_test_mock`
- Model: `mock-deterministic` (revision `None`)
- Device/dtype: `cpu` / `mock`
- Dataset SHA-256: `89f36339208dde7c…`
- Executed: 2026-12-08T16:17:07+00:00
- ⚠️ DETERMINISTIC MOCK OUTPUT - pipeline validation only, not a scientific result

### `llamacpp-0.6b-engineering`

- Run kind: `engineering_validation`
- Run purpose: `engineering_validation`
- Model: `Qwen/Qwen3-0.6B-GGUF` (revision `23749fefcc72300e3a2ad315e1317431b06b590a`)
- Device/dtype: `cpu` / `gguf-q8_0`
- Dataset SHA-256: `0787c8634a51e9ec…`
- Executed: 2026-12-09T18:46:53+00:00
- ⚠️ Engineering/runtime validation only — scores and provenance artifacts exist, but this run produced NO scientific metrics, thresholds, comparisons or figures and is not a research result.

### `llamacpp-8b-cpu-scientific`

- Run kind: `genuine_model_experiment`
- Run purpose: `scientific`
- Model: `Qwen/Qwen3-8B-GGUF` (revision `7c41481f57cb95916b40956ab2f0b139b296d974`)
- Device/dtype: `cpu` / `gguf`
- Dataset SHA-256: `0787c8634a51e9ec…`
- Executed: 2026-12-19T15:39:15+00:00

### `llamacpp-8b-cpu-scientific`

- Run kind: `genuine_model_experiment`
- Run purpose: `scientific`
- Model: `Qwen/Qwen3-8B-GGUF` (revision `7c41481f57cb95916b40956ab2f0b139b296d974`)
- Device/dtype: `cpu` / `gguf`
- Dataset SHA-256: `0787c8634a51e9ec…`
- Executed: 2026-12-19T16:54:31+00:00

### `llamacpp-8b-cpu-scientific`

- Run kind: `genuine_model_experiment`
- Run purpose: `scientific`
- Model: `Qwen/Qwen3-8B-GGUF` (revision `7c41481f57cb95916b40956ab2f0b139b296d974`)
- Device/dtype: `cpu` / `gguf`
- Dataset SHA-256: `0787c8634a51e9ec…`
- Executed: 2026-12-19T16:22:09+00:00

## Results

Per-run artifacts (`scores.csv`, `score_details.jsonl`, `metrics.json`,
`paired_comparisons.json`, `contexts.json`, `figures/`) are generated
locally under `results/runs/` and intentionally not committed. Values
below are reproduced verbatim from those files; no measurements are
invented.

## Limitations

See `docs/limitations.md`.
