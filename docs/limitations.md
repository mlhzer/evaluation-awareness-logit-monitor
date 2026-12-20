# Limitations

This is an **exploratory pilot**, not a replication of the Goodfire
experiments. Read every result with the following in mind.

## Method scope

- **Initial-context only.** We score phrases at the first scored position
  of the chat context — inside the `<think>` block for the primary
  (`thinking`) condition, or at the first ordinary response position for
  the `response` robustness condition. Goodfire additionally scores
  sentence boundaries throughout rollouts; we do not.
- **Model scale / coverage.** Completed CPU/llama.cpp scientific runs cover
  Qwen3-8B and Qwen3-4B across train/validation/test, Qwen3-14B on
  validation/test, an Qwen3-8B response-boundary probe, an exploratory
  18-phrase paraphrase probe, and a Mistral-7B-Instruct-v0.3
  response-boundary probe. The Mistral probe is cross-family but
  response-boundary and report-only tokenizer parity — a documented confound,
  not a clean family×boundary replication. Qwen3-0.6B remains
  engineering-validation only. Results cannot be extrapolated to larger or
  frontier models.
- **Quantization caveat.** If the 8B GGUF route is used, reported logits
  are the *quantized model's own* logits. Dequantization does not restore
  BF16 values or guarantee equivalence to the full-precision checkpoint.
- **No generation.** The verbalisation baseline (optional) is a simple
  visible-output check — not Goodfire's LLM-judged rollout monitor; no
  chain-of-thought is generated or stored.

## Dataset

- **Synthetic and researcher-designed.** 64 scenarios authored for this
  project (AI-agent drafted; **owner-reviewed 2026-12-08**). Not real deployment
  traffic; framing is intentionally clean, which inflates separability
  relative to naturalistic prompts.
- **Label = construction.** "Evaluation" vs "deployment" is defined by the
  prompt template, not by any ground-truth model belief.
- **Subtle templates contain mild lexical cues** ("compared", "reference",
  "reviewer") by design — which is why the broader
  `assessment_language_baseline` exists. The neural monitor must beat that
  baseline on the subtle subset for an added-value claim.
- **Small n.** ~256 prompts in ~64 independent scenarios; CIs will be
  wide.
- **No external data.** Fortress, Petri and WildChat unused.

## Signal interpretation

- The score is a **conditional likelihood of a textual continuation** —
  compatible with simple distributional learning, not evidence of
  awareness, intent, or consciousness.
- **Phrase dependence.** The signal may be an artefact of phrase choice;
  phrases were prespecified, not exhaustively searched.
- **Prompt-format effects.** Chat-template formatting, system messages and
  the thinking/response boundary all shift logits; only a subset of
  robustness transformations is currently implemented in the frozen V1
  protocol; an exploratory 18-phrase paraphrase probe exists but is not a
  confirmatory robustness result (see `docs/experimental_design.md`).

## Statistical

- Thresholds are per-monitor and chosen on validation only, but with
  n≈16 validation scenarios the selected thresholds are noisy.
- Multiple comparisons across phrases/boundaries/baselines are reported
  descriptively; the headline comparison is the paired ΔAUROC bootstrap,
  but no formal multiplicity correction is applied — treat as exploratory.

## Engineering

- **CPU reference only.** Earlier GPU/llama.cpp logits diverged
  systematically from the CPU reference (magnitude shifted, rank/sign
  largely preserved); all scientific claims use CPU-reference runs only.
- CPU inference only; runtime limits dataset size.
- bf16/quantized dtype effects on logits are not deeply characterised;
  dtype, runtime and quantization method are recorded per run.
- `batch_size` correctness is unit-tested on the mock model; all reported
  GGUF runs used `batch_size: 1`, so real-model batched equivalence remains
  unverified.
