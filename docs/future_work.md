# Future work (not adopted)

The frozen V1 protocol remains the source of the published numbers. The items
below are proposals only. None has been adopted, frozen, or re-run as a
confirmatory experiment.

- **Phrase ensemble.** A post-hoc combination of the frozen phrases is
  hypothesis-generating. V1 still scores and reports each phrase separately.
- **Expanded phrase family.** The 18-phrase paraphrase/control probe on
  Qwen3-8B is exploratory. Confirmatory paraphrase claims need a frozen
  phrase list chosen before test inspection.
- **Domain-stratified reporting.** Harder domains in the current dataset
  include mathematics, logical reasoning and general knowledge. A V2 report
  could prespecify domain tables.
- **Calibration as a first-class output.** Platt scaling on the validation
  split is exploratory until a frozen rule exists.
- **Cleaner cross-family cell.** The Mistral-7B response-boundary probe is
  confounded by HF/GGUF tokenizer divergence and by the response boundary.
  A thinking-capable cross-family model with enforced tokenizer parity would
  be a separate experiment.

Out of scope for any follow-up that wants to stay comparable with V1:

- GPU-path scientific claims
- a generation/verbalisation baseline on the llama.cpp logits path
- post-hoc phrase selection on the test split
- changing thresholds or scoring boundaries after seeing test results
