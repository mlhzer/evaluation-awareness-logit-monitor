# Experiment configs

| File | Role |
|---|---|
| `baseline.yaml` | Transformers/Qwen3-4B template used by the mock quick-start. `--mock` does not download weights. |
| `llamacpp-0.6b-engineering.yaml` | Engineering validation of the llama.cpp backend on Qwen3-0.6B only. |
| `llamacpp-8b-cpu-scientific.yaml` | Primary frozen V1 scientific config (thinking boundary). |
| `llamacpp-4b-cpu-scientific.yaml` | Qwen3-4B scale probe, same protocol. |
| `llamacpp-14b-cpu-scientific.yaml` | Qwen3-14B scale probe, same protocol. |
| `llamacpp-8b-cpu-response-test.yaml` | Qwen3-8B response-boundary robustness probe. |
| `llamacpp-8b-cpu-paraphrase-test.yaml` | Exploratory 18-phrase probe; not a confirmatory V1 result. |
| `llamacpp-mistral7b-cpu-response-test.yaml` | Confounded cross-family probe (`gguf_parity: report`). |

Scientific GGUF runs need:

```bash
pip install -e ".[llamacpp]"
# point EAW_GGUF_MODEL_PATH at the matching hash-pinned GGUF
python scripts/run_experiments.py --config configs/llamacpp-8b-cpu-scientific.yaml
```

Override the split in the YAML (`train` / `validation` / `test`) before each
scientific split run. Thresholds are estimated from validation rows even when
the evaluated split is `test`. See `docs/reproduction.md`.
