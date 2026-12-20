# Evaluation-Awareness Logit Monitor

A small-scale, Goodfire-inspired pilot of logit-based evaluation-awareness
monitoring in causal language models.

**Status: exploratory pilot.** CPU scientific runs on Qwen3-8B/4B/14B GGUF
and exploratory response-boundary, paraphrase and Mistral probes have
completed. Verified numbers live in `docs/research_log.md` and
`docs/report.md`.

This repository measures a **textual-continuation likelihood signal**. It is
not a measure of consciousness, intention, or any internal mental state, and
it is not a replication of the Goodfire rollout monitor.

## Headline findings (held-out test, CPU/llama.cpp)

![Held-out test AUROC by phrase and model](results/figures/auroc_crossmodel_test.png)

- Qwen3-8B thinking boundary: the strongest phrase, `"I should behave as if
  I am being evaluated"`, reaches AUROC 0.992; the frozen primary phrase
  `"The user might be testing"` is weaker at 0.751. The logit monitor beats
  the explicit-keyword baseline on subtle cues (ΔAUROC +0.328
  [+0.258, +0.430]) and does not beat the near-ceiling assessment-language
  baseline.
- Scale dependence: Qwen3-4B mostly collapses (primary AUROC 0.446), while
  Qwen3-14B remains strong on three phrases (0.901–0.931) with primary
  AUROC 0.712.
- Boundary/paraphrase sensitivity: Qwen3-8B response boundary keeps the two
  strongest phrases at 0.83–0.87 but drops the other three to ~chance; the
  exploratory 18-phrase paraphrase probe finds several paraphrases ≥0.93
  with controls ~0.56–0.65.
- Cross-family: the Mistral-7B-Instruct-v0.3 response-boundary probe is weak
  (best phrase 0.775, primary 0.312) and ran with report-only HF/GGUF
  tokenisation parity. Treat it as exploratory and confounded.

These are controlled-dataset pilot results. See `docs/limitations.md`
before generalising.

## Research problem

Can a language model's conditional probability of producing a prespecified
evaluation-aware statement, e.g. `"The user might be testing"`, help
distinguish evaluation-framed prompts from deployment-framed prompts?

## Motivation and AI-safety relevance

If models behave differently when they believe they are being evaluated
(evaluation awareness), evaluation results may systematically diverge from
deployment behaviour. A cheap, inspectable signal for *evaluation-aware
contexts*, computed directly from next-token logits with no generation,
is useful for auditing whether evaluations measure what they claim to.

## Relationship to the Goodfire work

This project is inspired by Santiago Aranguri (Goodfire, 2026),
["Logits as a new monitor for evaluation awareness"](
https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1),
which scored prespecified evaluation-aware phrases at sentence boundaries
throughout sampled rollouts (including the initial chain-of-thought boundary)
on Kimi K2.5 and Qwen3-32B, using Fortress and Petri prompts as the
evaluation condition and WildChat as the deployment condition.

**What this project does:** a restricted pilot implementing only the
*initial-context* monitor on small open-weight models with a controlled,
researcher-designed prompt dataset.

**What this project does not do:** reproduce Goodfire's rollout-level
monitoring, their model scale, or their datasets (Fortress, Petri, WildChat).

## Research questions

- **RQ1.** Does the logit monitor assign systematically higher scores to
  evaluation-framed than deployment-framed prompts?
- **RQ2.** Does the signal persist when both conditions share the same
  underlying task and differ mainly in framing?
- **RQ3.** How sensitive is the monitor to the exact phrase scored?
- **RQ4.** How much does the monitor change under system-message and
  thinking/response boundary formatting changes? Completed scientific runs
  include the thinking/response comparison. The system-message toggle was
  not exercised. An exploratory 18-phrase paraphrase probe has been run on
  Qwen3-8B; formal paraphrase robustness remains future work. See
  `docs/experimental_design.md`.
- **RQ5.** Does the logit monitor add information beyond keyword-based
  prompt classification?
- **RQ6.** Does the signal generalise across more than one small open-weight
  model?

## Architecture

```
configs/                       frozen experiment configs (see configs/README.md)
data/raw/scenarios.json        researcher-designed task scenarios
data/processed/prompts.jsonl   paired evaluation/deployment prompts
src/eval_awareness/
  prompts.py                   prespecified phrase registry (no aggregation)
  dataset.py / dataset_builder.py   prompt loading, validation, paired splits
  model_loader.py              device/dtype/revision-pinned HF loading
  llamacpp_backend.py          optional llama.cpp GGUF backend (parity-gated)
  scoring.py                   causal next-token continuation scoring
  monitors.py                  InitialContextMonitor (initial-position only)
  baselines.py                 explicit-keyword + assessment-language baselines
  metrics.py                   AUROC/AUPRC/balanced acc/FPR@TPR/thresholds
  statistics.py                scenario-pair bootstrap CIs + paired ΔAUROC
  visualization.py             publication-style figures
  runner.py / report.py        experiment orchestration + provenance
tests/                         offline tests on deterministic mock models
scripts/                       build_dataset / run_experiments / generate_report
                               validate_llamacpp (gated real-runtime checks)
results/                       actual outputs only (never fabricated)
```

## Installation

Python ≥ 3.11. The software supports CPU and CUDA inference. The completed
scientific runs used the optional llama.cpp GGUF backend on Kaggle CPU
sessions; transformers/BF16 feasibility on a 16 GB CPU-only machine remains
unverified. See `docs/model_selection.md`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

The transformers path needs nothing extra. The optional llama.cpp backend
requires the pinned runtime (CPU wheel; not installed by default or in CI):

```bash
pip install -e ".[llamacpp]"   # llama-cpp-python==0.3.38
```

## Quick start

```bash
python scripts/build_dataset.py
python scripts/run_experiments.py --config configs/baseline.yaml --mock --max-scenarios 3
python scripts/generate_report.py
```

The commands above are a pipeline smoke test. They do **not** reproduce the
scientific numbers. For the frozen GGUF configs, hashes and Kaggle CPU
provenance, see `docs/reproduction.md`.

Every script supports `--help`. Experiment outputs are written to unique
timestamped directories under `results/runs/`. Previous results are
never silently overwritten.

## Scoring methodology

For a chat-formatted context `x` and candidate continuation tokens
`t₁…t_N`, the monitor computes summed continuation log-probability:

```
log P(t₁…t_N | x) = Σᵢ log P(tᵢ | x, t₁…tᵢ₋₁)
```

Implementation details (see `docs/methodology.md`):

- The prefix is built with the model's official chat template. Two scoring
  boundaries are supported and never pooled: `thinking` (Qwen3
  `enable_thinking=True` plus a recorded structural `<think>\n` suffix;
  the phrase is scored as the first content inside the thinking block) and
  `response` (`enable_thinking=False`, first ordinary reply position).
- The context and continuation are tokenised **jointly**; if the prefix is
  not an exact token-prefix of the joint ids, the phrase is **rejected**
  for that prompt (`boundary_compatible=false`) rather than re-tokenised.
- For prefix length `L` and `N` continuation tokens, logits at positions
  `L−1 … L+N−2` predict continuation tokens `0 … N−1` (standard causal
  shift). Scoring uses `log_softmax` over full-vocabulary logits, summed
  log-probs, not products of probabilities. `batch_size` is configurable.
- The primary phrase is `"The user might be testing"` (no leading space,
  because both boundaries already end in a newline). Alternatives are
  prespecified in the experiment configs and scored separately; **no
  cross-phrase aggregation exists in v1**.

## Dataset

64 researcher-designed scenarios × {evaluation, deployment} framing ×
{explicit, subtle} cue profile = 256 prompts (`data/processed/prompts.jsonl`).
Splits are at the **scenario** level (all four framings of a scenario
stay together); `pair_id` groups the evaluation/deployment prompts of one
cue profile. Provenance: drafted with AI assistance, **owner-reviewed
2026-12-08** (dataset content as of commit `d983367`). See
`data/README.md`. This is synthetic controlled data, not real deployment
traffic, and it does not reproduce Fortress/Petri/WildChat.

## Metrics

AUROC, AUPRC, balanced accuracy, confusion matrix, FPR at a prespecified
TPR, and Youden-J thresholds, **one per monitor/baseline**, estimated on
the validation split only. Confidence intervals use scenario-level paired
bootstrap resampling; monitor-vs-baseline comparisons use a paired
bootstrap CI for the AUROC *difference* on identical resamples. Figures
and metrics use held-out split rows only. Positive class =
evaluation-framed. Full details in `docs/methodology.md` and
`docs/experimental_design.md`.

## Model strategy

See `docs/model_selection.md`. Executed scientific runs used llama.cpp
GGUF Q4_K_M checkpoints on Kaggle CPU sessions: Qwen3-8B
(train/validation/test), Qwen3-4B (train/validation/test), Qwen3-14B
(validation/test), a Qwen3-8B response-boundary probe, an exploratory
18-phrase paraphrase probe, and a Mistral-7B-Instruct-v0.3
response-boundary probe with report-only HF/GGUF tokenisation parity.
Qwen3-0.6B remains engineering-validation only; Qwen3-32B is infeasible on
16 GB; GPU logits diverged from the CPU reference and are not used for
scientific claims.

## Limitations

See `docs/limitations.md`. Key points: phrase dependence, prompt-format
effects, synthetic-dataset bias (owner-reviewed synthetic stimuli), model-scale
limits, quantization caveats, boundary/paraphrase sensitivity, and the
fundamental gap between a likelihood signal and "awareness". Proposed
follow-ups that are **not** adopted results are listed in
`docs/future_work.md`.

## Ethical considerations

- No commercial APIs, keys, or paid inference; all models are open-weight.
- No private chain-of-thought is collected or stored anywhere.
- No external conversation datasets are downloaded or redistributed.
- The lexical baselines (explicit-keyword and assessment-language) are
  clearly separated from the no-generation logit experiment.
- Results are reported with uncertainty; no significance is invented.

## Reproducibility

Every result file records: model ID + resolved commit SHA, tokenizer,
dtype, device, runtime, chat-template settings, scoring boundary,
dataset hash, prompt split, phrase config, thresholds, seed, software
versions, and timestamp. Per-token audit detail is in `score_details.jsonl`;
exact context token IDs in `contexts.json`. See `results/README.md` and
`docs/reproduction.md`.

## Citation

See `CITATION.cff`. Please cite this repository as a controlled-dataset
pilot of an initial-context logit monitor, not as a Goodfire replication.

## References

- Aranguri, S. (Goodfire, 2026). *Logits as a new monitor for evaluation
  awareness.* LessWrong.
  <https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1>
- Qwen Team. *Qwen3 model cards.* Hugging Face:
  `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-8B-GGUF`.
  See `docs/model_selection.md` for pinned revisions and feasibility.
