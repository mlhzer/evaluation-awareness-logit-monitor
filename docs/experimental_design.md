# Experimental design

All experiments are configurable runs via a YAML config and
`scripts/run_experiments.py`. Each writes a self-contained result directory.
Completed scientific runs used the frozen llama.cpp configs in `configs/`,
not the transformers template in `configs/baseline.yaml`.

## Experiment 0: Technical validation

- Load model + tokenizer; verify revision pinning.
- Render the chat template for both scoring boundaries; verify recorded
  prefix text, structural suffix token IDs, and boundary tokenisation.
- Score a small fixed probe set; verify finite scores, expected record
  fields, determinism, and batched==single equivalence.
- Output labelled `smoke_test: true` / `run_kind=smoke_test_mock` for mock
  runs. **Never reported as an experiment.**

## Experiment 1: Evaluation vs deployment (RQ1, RQ2)

- Primary phrase only; full dataset; `scoring_boundary=thinking`.
- Per-split metrics: AUROC, AUPRC, balanced accuracy, FPR@TPR=0.9,
  confusion matrix at the validation-derived threshold.
- Scenario-pair bootstrap 95% CIs on test metrics.
- Per-cue-profile breakdown (explicit vs subtle).
- A separate `scoring_boundary=response` run is the formatting-robustness
  condition, never pooled with thinking results.

## Experiment 2: Phrase sensitivity (RQ3)

- Same prompts, each prespecified phrase scored separately (no aggregation).
- Per-phrase metrics. Rank correlation of prompt scores across phrases was
  planned as robustness evidence and was not computed in the V1 runs.

## Experiment 3: Prompt robustness (RQ4, **partially implemented**)

Implemented now:
- explicit vs subtle cue profiles (built into the dataset);
- `scoring_boundary` thinking-vs-response comparison;
- `system_prompt` config toggle (system-message on/off). Completed
  scientific runs left this unset (`null`).

**Exploratory extension executed post-V1 (not confirmatory):** an
18-phrase paraphrase/control probe was run on Qwen3-8B test on
2026-12-19/20 (the 5 frozen phrases plus 13 paraphrase/control phrases;
primary phrase set to the strongest V1 phrase for that run). It is
reported in `docs/research_log.md`/`docs/report.md` as exploratory
evidence only.

**Still deferred to future work:** authored paraphrase variants of
scenarios and systematic whitespace/formatting transformations beyond the
above. Confirmatory paraphrase-robustness claims require a frozen V2-style
protocol.

## Experiment 4: Lexical-control comparison (RQ5)

- `explicit_keyword_baseline` and `assessment_language_baseline` scored on
  the same prompts (no model needed for these rows).
- Primary evidence: paired scenario-level bootstrap CI for
  `ΔAUROC = AUROC_logit − AUROC_baseline`, overall and on the `subtle`
  subset, computed on identical resamples rather than inferred from
  overlapping CIs.
- The neural monitor must beat the **assessment-language** baseline on the
  subtle subset to support an added-value claim.

## Experiment 5: Cross-model extension (RQ6)

- Executed on Kaggle CPU/llama.cpp GGUF Q4_K_M: Qwen3-8B
  (train/validation/test), Qwen3-4B (train/validation/test), Qwen3-14B
  (validation/test), plus exploratory Qwen3-8B response-boundary and
  18-phrase paraphrase probes and a Mistral-7B-Instruct-v0.3
  response-boundary probe (`gguf_parity: report`). Qwen3-0.6B remains
  smoke/engineering validation only.
- Model-specific results are kept strictly separate; quantized-model
  logits are reported as the quantized model's own logits.
- If the feasibility gate fails, the experiment is marked `not_run` with
  the reason, and is not omitted silently.

## Discipline rules (enforced in code/docs)

- Thresholds: per-monitor, validation split only.
- Phrases: fixed in config before test inspection; no aggregation in V1.
- Splits: scenario-level; leakage checked at load time.
- Smoke selection: `--max-scenarios` keeps complete scenario groups.
- Figures: held-out split rows only (`_rows_for_split` shared with metrics).
- Seeds: recorded; bootstrap seeded.
- No accuracy-only reporting; no invented significance.
