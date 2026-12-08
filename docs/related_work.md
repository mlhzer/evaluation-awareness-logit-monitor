# Related work

This project is **inspired by** — and explicitly not affiliated with — the
following work. No collaboration with the original authors or any AI-safety
organisation is claimed or implied.

## Primary inspiration

- **Aranguri, S. (Goodfire, 2026).** *"Logits as a new monitor for
  evaluation awareness."* LessWrong.
  <https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1>

  Scores prespecified evaluation-aware phrases at sentence boundaries
  throughout rollouts, plus once at the initial chain-of-thought boundary,
  on a 32B-class model. **This project implements only the initial-context
  variant** on small open-weight models with a controlled synthetic dataset.
  It is a replication-inspired robustness audit, not a reproduction.

## Models

- **Qwen Team. Qwen3 model cards** — `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`,
  `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-8B-GGUF` on Hugging Face. Chat templates
  inspected at pinned revisions; see `docs/model_selection.md`.

## Adjacent literature (for context, not implemented here)

- **Tensor/product-of-experts style activation probes** and **logit-lens**
  analyses interpret internal representations via output logits; our use is
  narrower — a single conditional-sequence score at a fixed boundary.
- **Evaluation-awareness / sandbagging** work studies whether models behave
  differently under perceived evaluation; our prompt-condition contrast is a
  controlled analogue, not a claim about internal states.
- **LLM-as-judge verbalisation monitors** (e.g. scoring visible rollouts for
  awareness statements) differ from our optional visible-output baseline,
  which does not use an LLM judge and stores no chain-of-thought.

## External datasets (considered, not used)

Fortress, Petri and WildChat were reviewed as possible future extensions.
None are downloaded, included, or required. Any future use must first
inspect dataset cards, licences, privacy implications and redistribution
terms.
