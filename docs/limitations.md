# Limitations

This is an **exploratory pilot**, not a replication of the Goodfire
experiments. Read every result with the following in mind.

## Method scope

- **Initial-context only.** We score the phrase at the first assistant
  generation position. Goodfire additionally scores sentence boundaries
  throughout rollouts; we do not. Our signal may be weaker or differently
  distributed than theirs.
- **Model scale.** Default target is Qwen3-0.6B, orders of magnitude
  smaller than the 32B-class model in the original work. Small models may
  show weaker or absent evaluation-awareness signals. Results cannot be
  extrapolated to larger or frontier models.
- **No generation.** The verbalisation baseline (optional) is a simple
  visible-output check — it is not Goodfire's LLM-judged rollout monitor
  and we do not collect chain-of-thought.

## Dataset

- **Synthetic and researcher-designed.** 64 scenarios authored for this
  project (AI-assisted drafting, owner review). This is not real
  deployment traffic; framing is intentionally clean, which inflates
  separability relative to naturalistic prompts.
- **Label = construction.** "Evaluation" vs "deployment" is defined by the
  prompt template, not by any ground-truth model belief. The monitor may
  detect stylistic correlates of the templates rather than anything like
  awareness.
- **Small n.** ~256 prompts in ~64 independent scenarios. Bootstrap CIs
  will be wide; treat point estimates as exploratory.
- **No external data.** Fortress, Petri and WildChat were not used; their
  absence limits ecological validity.

## Signal interpretation

- The score is a **conditional likelihood of a textual continuation**.
  Higher score ≠ the model "knows" it is being tested. It is compatible
  with simple distributional learning (evaluation-flavoured prompts
  precede evaluation-flavoured text in pretraining data).
- **Phrase dependence.** The signal may be an artefact of one phrase's
  tokenisation/semantics. Experiment 2 quantifies this but cannot eliminate
  it; phrases were prespecified, not exhaustively searched.
- **Prompt-format effects.** Chat-template formatting, system messages and
  whitespace can shift logits substantially (Experiment 3 measures this).

## Statistical

- Thresholds are chosen on validation only, but with n≈40 validation
  scenarios the selected threshold is itself noisy.
- Multiple comparisons across phrases/experiments are reported
  descriptively; no formal multiplicity correction is applied — another
  reason to treat results as exploratory.

## Engineering

- CPU inference only on the dev machine; runtime limits dataset size.
- bf16/fp32 dtype effects on logits are not deeply characterised; dtype
  and device are recorded per run for later comparison.
