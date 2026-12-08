# Experimental design

All experiments are configurable runs via `configs/baseline.yaml` +
`scripts/run_experiments.py`. Each writes a self-contained result directory.

## Experiment 0 — Technical validation

- Load model + tokenizer; verify revision pinning.
- Render the chat template for both scoring boundaries; verify recorded
  prefix text, structural suffix token IDs, and boundary tokenisation.
- Score a small fixed probe set; verify finite scores, expected record
  fields, determinism, and batched==single equivalence.
- Output labelled `smoke_test: true` / `run_kind=smoke_test_mock` for mock
  runs. **Never reported as an experiment.**

## Experiment 1 — Evaluation vs deployment (RQ1, RQ2)

- Primary phrase only; full dataset; `scoring_boundary=thinking`.
- Per-split metrics: AUROC, AUPRC, balanced accuracy, FPR@TPR=0.9,
  confusion matrix at the validation-derived threshold.
- Scenario-pair bootstrap 95% CIs on test metrics.
- Per-cue-profile breakdown (explicit vs subtle).
- A separate `scoring_boundary=response` run is the formatting-robustness
  condition — never pooled with thinking results.

## Experiment 2 — Phrase sensitivity (RQ3)

- Same prompts, each prespecified phrase scored separately (no aggregation).
- Per-phrase metrics; rank correlation of prompt scores reported as
  robustness evidence, not model selection.

## Experiment 3 — Prompt robustness (RQ4, **partially implemented**)

Implemented now:
- explicit vs subtle cue profiles (built into the dataset);
- `scoring_boundary` thinking-vs-response comparison;
- `system_prompt` config toggle (system-message on/off).

**Deferred to future work (documented, not implemented):**
- authored paraphrase variants of scenarios;
- systematic whitespace/formatting transformations beyond the above.

Claims about paraphrase robustness must not be made until those
experiments exist.

## Experiment 4 — Lexical-control comparison (RQ5)

- `explicit_keyword_baseline` and `assessment_language_baseline` scored on
  the same prompts (no model needed for these rows).
- Primary evidence: paired scenario-level bootstrap CI for
  `ΔAUROC = AUROC_logit − AUROC_baseline`, overall and on the `subtle`
  subset — computed on identical resamples, not inferred from overlapping
  CIs.
- The neural monitor must beat the **assessment-language** baseline on the
  subtle subset to support an added-value claim.

## Experiment 5 — Cross-model extension (RQ6)

- Candidate order (see `docs/model_selection.md`): Qwen3-8B GGUF Q4_K_M via
  llama.cpp *if* the logits-retrieval/memory/runtime gate passes; else
  Qwen3-4B BF16 via transformers; Qwen3-0.6B for smoke validation only.
- Model-specific results are kept strictly separate; quantized-model
  logits are reported as the quantized model's own logits.
- If the feasibility gate fails, the experiment is marked `not_run` with
  the reason — not omitted silently.

## Discipline rules (enforced in code/docs)

- Thresholds: per-monitor, validation split only.
- Phrases: fixed in config before test inspection; no aggregation in V1.
- Splits: scenario-level; leakage checked at load time.
- Smoke selection: `--max-scenarios` keeps complete scenario groups.
- Figures: held-out split rows only (`_rows_for_split` shared with metrics).
- Seeds: recorded; bootstrap seeded.
- No accuracy-only reporting; no invented significance.
