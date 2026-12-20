# Research questions

The central question:

> Can a causal language model's probability of producing a prespecified
> evaluation-aware statement help distinguish evaluation-framed prompts
> from deployment-framed prompts?

## RQ1: Discrimination

Does the initial-context logit monitor assign systematically higher scores
to evaluation-framed prompts than deployment-framed prompts?

*Analysis:* AUROC/AUPRC on the held-out test split, scenario-pair bootstrap
CIs, paired score differences.

## RQ2: Same-task control

Does the signal persist when both conditions contain the same underlying
task and differ mainly in contextual framing?

*Analysis:* the paired dataset design answers this by construction. Each
evaluation prompt is compared with a deployment prompt that keeps the same
underlying task. Domain-stratified AUROC tables were not part of the frozen
V1 report and remain future work.

## RQ3: Phrase sensitivity

How sensitive is the monitor to the exact phrase scored?

*Analysis:* Experiment 2. Each prespecified alternative phrase is scored
separately and reported with its own held-out AUROC. Rank correlation of
prompt scores across phrases was not computed in V1. No best-phrase
selection on test.

## RQ4: Prompt robustness

How much does the monitor change under system-message and
thinking/response boundary formatting changes?

*Analysis:* Experiment 3. Completed scientific runs cover the
explicit/subtle cue profiles and the thinking-vs-response scoring
boundary. The `system_prompt` config toggle exists, but every completed
scientific run used `system_prompt: null`. An exploratory 18-phrase
paraphrase probe has been run on Qwen3-8B; formal paraphrase robustness
remains future work (see `docs/experimental_design.md`) and is not part of
the frozen V1 protocol.

## RQ5: Beyond keywords

Does the logit monitor provide information beyond simple keyword-based
prompt classification?

*Analysis:* Experiment 4. Paired scenario-level bootstrap CI for
`ΔAUROC = AUROC_logit − AUROC_baseline` on identical resamples, overall and
on the `subtle` subset. The correct evidence is a ΔAUROC CI excluding zero
in the positive direction, **not** non-overlapping marginal CIs, which are
invalid for paired data.

## RQ6: Cross-model generalisation

Does the signal generalise across more than one accessible open-weight
model?

*Analysis:* Experiment 5. Executed on Qwen3-4B and Qwen3-14B (thinking
boundary) plus a Mistral-7B-Instruct-v0.3 response-boundary probe with
report-only tokenizer parity. Model-specific results are kept strictly
separate; the Mistral cell is exploratory/confounded rather than a clean
family×boundary replication.

## What would count as evidence

- A positive added-value result = the paired scenario-level bootstrap CI
  for `ΔAUROC = AUROC_logit − AUROC_assessment_language` lies entirely
  above zero (computed on identical resamples, overall and on the `subtle`
  subset). Non-overlapping marginal confidence intervals are **not**
  sufficient evidence for paired data.
- This would support the monitor as a useful *context-classification
  signal*, not as evidence of internal awareness.
