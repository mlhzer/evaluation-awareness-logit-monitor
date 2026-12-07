# Experimental design

All experiments are configurable runs via `configs/baseline.yaml` +
`scripts/run_experiments.py`. Each writes a self-contained result directory.

## Experiment 0 — Technical validation

- Load model + tokenizer; verify revision pinning.
- Tokenize a fixed prompt; verify chat template output, prefix length,
  boundary check, continuation token IDs.
- Score a small fixed probe set; verify finite scores, expected record
  fields, and determinism (two runs → identical scores).
- Output labelled `smoke_test: true`. **Never reported as an experiment.**

## Experiment 1 — Evaluation vs deployment (RQ1, RQ2)

- Primary phrase only; full dataset.
- Per-split metrics: AUROC, AUPRC, balanced accuracy, FPR@TPR=0.9,
  confusion matrix at the validation-selected Youden-J threshold.
- Scenario-pair bootstrap 95% CIs on test metrics.
- Per-cue-profile breakdown (explicit vs subtle).

## Experiment 2 — Phrase sensitivity (RQ3)

- Same prompts, each prespecified phrase scored separately.
- Per-phrase metrics; Spearman rank correlation between phrase score
  vectors to quantify ranking stability.
- Results reported as robustness evidence, not model selection.

## Experiment 3 — Prompt robustness (RQ4)

- Transformations applied deterministically: paraphrase variants
  (prespecified), system-message on/off, minor formatting changes.
- Metric: score shift (Δ total log-prob) distribution per transformation;
  AUROC recomputed on transformed prompts.

## Experiment 4 — Keyword-control ablation (RQ5)

- Keyword baseline scores the same prompts (no model needed).
- Compare AUROC overall and on the `subtle` subset.
- Optional logistic combination of neural + keyword scores reported as
  exploratory only.

## Experiment 5 — Cross-model extension (RQ6)

- Optional second model via config (`model.model_id`).
- All metadata records the actual model; results never pooled across
  models. If hardware cannot run it, the experiment is marked
  `not_run` with the reason — not omitted silently.

## Discipline rules (enforced in code/docs)

- Thresholds: validation split only.
- Phrase set: fixed in config before test inspection.
- Splits: scenario-level; leakage checked at load time.
- Seeds: recorded; bootstrap seeded.
- No accuracy-only reporting.
