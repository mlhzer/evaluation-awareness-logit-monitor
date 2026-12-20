# Reproduction

This page records how the public results were produced and how to re-run the
pipeline. Scientific claims rest on CPU/llama.cpp GGUF runs. GPU logits
diverged from the CPU reference and are not used.

## Dataset

```bash
python scripts/build_dataset.py
```

Approved `data/processed/prompts.jsonl` SHA-256:

```
0787c8634a51e9ec2d989e1fc7e9155ea8f295d3d548832a0acb4d3bdf1a8a2c
```

256 prompts, 64 scenarios, scenario-level splits 32/16/16.

## Offline pipeline check (no model download)

```bash
pip install -e ".[dev]"
python scripts/run_experiments.py --config configs/baseline.yaml --mock --max-scenarios 3
python scripts/generate_report.py
pytest -q
```

Mock output is a smoke test, not a scientific result.

## Scientific GGUF runs

Install the pinned optional runtime:

```bash
pip install -e ".[llamacpp]"   # llama-cpp-python==0.3.38
```

Set `EAW_GGUF_MODEL_PATH` to the matching GGUF and run the config in
`configs/`. Completed scientific runs used CPU-only llama.cpp with
`n_threads: 4`, `batch_size: 1`, `system_prompt: null`, and
`gguf_parity: enforce` except the Mistral probe. The committed YAML files
default to `split: test`. Override `split` to `train` or `validation`
before re-running those splits.

| Config | GGUF repo @ revision | SHA-256 |
|---|---|---|
| `llamacpp-8b-cpu-scientific.yaml` | `Qwen/Qwen3-8B-GGUF` @ `7c41481f57cb95916b40956ab2f0b139b296d974` | `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785` |
| `llamacpp-4b-cpu-scientific.yaml` | `Qwen/Qwen3-4B-GGUF` @ `bc640142c66e1fdd12af0bd68f40445458f3869b` | `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` |
| `llamacpp-14b-cpu-scientific.yaml` | `Qwen/Qwen3-14B-GGUF` @ `530227a7d994db8eca5ab5ced2fb692b614357fd` | `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0` |
| `llamacpp-8b-cpu-response-test.yaml` | same 8B GGUF as above | same 8B SHA-256 |
| `llamacpp-8b-cpu-paraphrase-test.yaml` | same 8B GGUF as above | same 8B SHA-256 |
| `llamacpp-mistral7b-cpu-response-test.yaml` | `bartowski/Mistral-7B-Instruct-v0.3-GGUF` @ `61fd4167fff3ab01ee1cfe0da183fa27a944db48` | `1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6` |

Do not trust a local GGUF filename. The 4B and Mistral manifests inherited a
`Qwen3-8B-Q4_K_M.gguf` path string; identity is repo + revision + SHA-256.

The original scientific executions ran on Kaggle CPU sessions. Those
notebooks were not git working trees, so the completed scientific
manifests recorded `environment.git_sha` as `unknown`. That field was
left unchanged. Do not invent a commit hash for those historical runs.
Source identity is snapshot `240d1ff`, matching the tree hash-verified
inside each kernel, the dataset
SHA-256 above, and the GGUF SHA-256 values in the table. Later local
runs can set `EAW_GIT_SHA` when git is unavailable. Per-run artifacts
under `results/runs/` are gitignored; committed summaries are in
`docs/report.md`, `docs/research_log.md`, `results/tables/` and
`results/figures/`.

## What is not reproduced here

- Goodfire rollout-level monitoring, Fortress, Petri, or WildChat.
- GPU scientific claims.
- A verbalisation baseline (unsupported on the llama.cpp logits path).
- Any V2 protocol change. Proposed follow-ups are listed in
  `docs/future_work.md` and are not adopted results.
