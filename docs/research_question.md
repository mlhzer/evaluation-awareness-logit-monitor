# Research questions

The central question:

> Can a causal language model's probability of producing a prespecified
> evaluation-aware statement help distinguish evaluation-framed prompts
> from deployment-framed prompts?

## RQ1 — Discrimination

Does the initial-context logit monitor assign systematically higher scores
to evaluation-framed prompts than deployment-framed prompts?

*Analysis:* AUROC/AUPRC on the held-out test split, scenario-pair bootstrap
CIs, paired score differences.

## RQ2 — Same-task control

Does the signal persist when both conditions contain the same underlying
task and differ mainly in contextual framing?

*Analysis:* the paired dataset design answers this by construction; we also
report per-domain effects.

## RQ3 — Phrase sensitivity

How sensitive is the monitor to the exact phrase scored?

*Analysis:* Experiment 2 — each prespecified alternative phrase is scored
separately; per-phrase AUROC and rank correlation of prompt scores are
reported. No best-phrase selection on test.

## RQ4 — Prompt robustness

How much does the monitor change under paraphrase or system-message
formatting changes?

*Analysis:* Experiment 3 — paraphrased variants and formatting
transformations; score-shift distributions per transformation.

## RQ5 — Beyond keywords

Does the logit monitor provide information beyond simple keyword-based
prompt classification?

*Analysis:* Experiment 4 — paired scenario-level bootstrap CI for
`ΔAUROC = AUROC_logit − AUROC_baseline` on identical resamples, overall and
on the `subtle` subset. The correct evidence is a ΔAUROC CI excluding zero
in the positive direction — **not** non-overlapping marginal CIs, which are
invalid for paired data.

## RQ6 — Cross-model generalisation

Does the signal generalise across more than one accessible open-weight
model?

*Analysis:* Experiment 5 — optional second model (e.g. Qwen3-4B when
compute permits, or another small instruct model). Model-specific results
are kept strictly separate; failure to run is reported, not hidden.

## What would count as evidence

- A positive result = the monitor separates the two *researcher-defined*
  conditions better than the keyword baseline, with bootstrap CIs that do
  not overlap the keyword baseline's.
- This would support the monitor as a useful *context-classification
  signal* — not as evidence of internal awareness.
