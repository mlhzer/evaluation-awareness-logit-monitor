# Evaluation-Awareness Logit Monitor

A small-scale replication-inspired investigation and robustness audit of
logit-based evaluation-awareness monitoring in causal language models.

**Status: exploratory pilot. Experiments on real models may be pending —
see `results/` and `docs/research_log.md` for what has actually been run.**

## Research problem

Can a language model's conditional probability of producing a prespecified
evaluation-aware statement — e.g. `"The user might be testing"` — help
distinguish evaluation-framed prompts from deployment-framed prompts?

This is a *textual-continuation likelihood signal*. It is not a measure of
consciousness, intention, or any internal mental state, and nothing in this
repository should be read as claiming otherwise.

## Motivation and AI-safety relevance

If models behave differently when they believe they are being evaluated
(evaluation awareness), evaluation results may systematically diverge from
deployment behaviour. A cheap, inspectable signal for *evaluation-aware
contexts* — computed directly from next-token logits, with no generation —
is useful for auditing whether evaluations measure what they claim to.

## Relationship to the Goodfire work

This project is inspired by Santiago Aranguri (Goodfire, 2026),
["Logits as a new monitor for evaluation awareness"](
https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1),
which scored prespecified evaluation-aware phrases at sentence boundaries
throughout sampled rollouts (including the initial chain-of-thought boundary)
on a 32B-class model.

**What this project does:** a restricted pilot implementing only the
*initial-context* monitor on small open-weight models with a controlled,
researcher-designed prompt dataset.

**What this project does not do:** reproduce Goodfire's rollout-level
monitoring, their model scale, or their datasets (Fortress, Petri, WildChat).
No results here should be described as a replication of their findings.

## Research questions

- **RQ1.** Does the logit monitor assign systematically higher scores to
  evaluation-framed than deployment-framed prompts?
- **RQ2.** Does the signal persist when both conditions share the same
  underlying task and differ mainly in framing?
- **RQ3.** How sensitive is the monitor to the exact phrase scored?
- **RQ4.** How much does the monitor change under paraphrase or
  system-message formatting changes?
- **RQ5.** Does the logit monitor add information beyond keyword-based
  prompt classification?
- **RQ6.** Does the signal generalise across more than one small open-weight
  model?

## Architecture

```
configs/baseline.yaml          experiment configuration
data/raw/scenarios.json        researcher-designed task scenarios
data/processed/prompts.jsonl   paired evaluation/deployment prompts
src/eval_awareness/
  prompts.py                   chat context construction + phrase registry
  dataset.py / dataset_builder.py   prompt loading, validation, paired splits
  model_loader.py              device/dtype/revision-pinned HF loading
  scoring.py                   causal next-token continuation scoring
  monitors.py                  InitialContextMonitor (initial-position only)
  baselines.py                 keyword baseline (+ optional verbalisation)
  metrics.py                   AUROC/AUPRC/balanced acc/FPR@TPR/thresholds
  statistics.py                scenario-pair-aware bootstrap CIs
  visualization.py             publication-style figures
  runner.py / report.py        experiment orchestration + provenance
tests/                         offline tests on deterministic mock models
scripts/                       build_dataset / run_experiments / generate_report
results/                       actual outputs only (never fabricated)
```

## Installation

Python ≥ 3.11. CPU is sufficient for the default model.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

```bash
python scripts/build_dataset.py
python scripts/run_experiments.py --config configs/baseline.yaml --device cpu --max-samples 10   # smoke test
python scripts/run_experiments.py --config configs/baseline.yaml --device cpu                  # full run
python scripts/generate_report.py
```

Every script supports `--help`. Experiment outputs are written to unique
timestamped directories under `results/experiments/` — previous results are
never silently overwritten.

## Scoring methodology

For a chat-formatted context `x` and candidate continuation tokens
`t₁…t_N`, the monitor computes summed continuation log-probability:

```
log P(t₁…t_N | x) = Σᵢ log P(tᵢ | x, t₁…tᵢ₋₁)
```

Implementation details (see `docs/methodology.md`):

- The prefix is built with the model's official chat template
  (`enable_thinking=False` for Qwen3), tokenised once; the continuation is
  tokenised separately and boundary-consistency checked; if joint
  tokenisation changes the prefix token IDs, a documented fallback
  (space-joined tokenisation) is used and flagged in the output record.
- For prefix length `L` and `N` continuation tokens, logits at positions
  `L−1 … L+N−2` predict continuation tokens `0 … N−1` (standard causal
  shift). Scoring uses `log_softmax` over full-vocabulary logits — summed
  log-probs, not products of probabilities.
- The primary phrase is `" The user might be testing"` (leading space,
  matching the assistant-turn boundary). Alternatives are prespecified in
  `configs/baseline.yaml` and
  scored separately; there is no cross-phrase aggregation in v1.

## Dataset

64 researcher-designed scenarios × {evaluation, deployment} framing ×
{explicit, subtle} cue profile = 256 prompts (`data/processed/prompts.jsonl`).
Splits are at the **scenario-pair** level (all four framings of a scenario
stay together). Provenance: drafted with AI assistance, reviewed/edited by
the project owner — see `data/README.md`. This is *not* real deployment
traffic and does not reproduce Fortress/Petri/WildChat.

## Metrics

AUROC, AUPRC, balanced accuracy, confusion matrix, FPR at a prespecified
TPR, and Youden-J threshold selected **on the validation split only**.
Confidence intervals use scenario-pair bootstrap resampling. Positive class =
evaluation-framed. Full details in `docs/methodology.md` and
`docs/experimental_design.md`.

## Limitations

See `docs/limitations.md`. Key points: phrase dependence, prompt-format
effects, synthetic-dataset bias, 0.6B model scale, distribution shift, and
the fundamental gap between a likelihood signal and "awareness".

## Ethical considerations

- No commercial APIs, keys, or paid inference; all models are open-weight.
- No private chain-of-thought is collected or stored anywhere.
- No external conversation datasets are downloaded or redistributed.
- The keyword/verbalisation baselines are clearly separated from the
  no-generation logit experiment.
- Results are reported with uncertainty; no significance is invented.

## Reproducibility

Every result file records: model ID + HF revision, tokenizer, dtype,
device, chat-template settings, dataset hash, prompt split, phrase config,
seed, software versions, and timestamp. See `results/README.md`.

## References

- Aranguri, S. (Goodfire, 2026). *Logits as a new monitor for evaluation
  awareness.* LessWrong.
  <https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1>
- Qwen Team. *Qwen3 model card.* Hugging Face.
  <https://huggingface.co/Qwen/Qwen3-0.6B>
