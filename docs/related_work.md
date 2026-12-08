# Related work

This project is **inspired by** — and explicitly not affiliated with — the
following work. No collaboration with the original authors or any AI-safety
organisation is claimed or implied.

## Primary inspiration

- **Aranguri, S. (Goodfire, 2026).** *"Logits as a new monitor for
  evaluation awareness."* LessWrong.
  <https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1>

  Scores prespecified evaluation-aware phrases (including
  "The user might be testing") at sentence boundaries throughout rollouts,
  plus once at the initial chain-of-thought boundary. The original study ran
  on **Kimi K2.5 and Qwen3-32B**, using Fortress and Petri prompts as the
  evaluation condition and WildChat as the deployment condition.
  **This project implements only the initial-context variant** on small
  open-weight models with a controlled synthetic dataset. It is a
  replication-inspired robustness audit, not a reproduction.

## Models

- **Qwen Team. Qwen3 model cards** — `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`,
  `Qwen/Qwen3-8B-GGUF` on Hugging Face. Chat templates inspected at pinned
  revisions; see `docs/model_selection.md`.

## Adjacent literature

- **Logit-lens / tuned-lens probing.** nostalgebraist, *"Interpreting GPT:
  the logit lens"* (2020); Belrose et al., *"Eliciting Latent Predictions
  from Transformers with the Tuned Lens"*, arXiv:2303.08112 (2023). These
  interpret internal states via output-vocabulary projections; our use is
  narrower — a single conditional-sequence score at a fixed boundary, not a
  probe of internal representations.
- **AI control and safety literature (adjacent, not direct evidence).**
  Greenblatt et al., *"AI Control: Improving Safety Despite Intentional
  Subversion"*, PMLR 235 (2024) is broader AI-safety/control literature. It
  motivates studying model behaviour under perceived evaluation, but it
  does not itself establish that models behave differently when they
  believe they are being evaluated. The evaluation-awareness literature is
  nascent and largely reported in non-archival venues (e.g. the Goodfire
  post above), which is why this project treats its results as
  exploratory.
- **LLM-as-judge verbalisation monitors** score generated rollouts for
  awareness statements using a judge model. Our optional visible-output
  baseline is deliberately weaker and different: no judge model, no
  chain-of-thought, prespecified phrase matching only.

## External datasets (considered, not used)

Fortress, Petri and WildChat were **considered as possible future
extensions but have not been formally audited** — no dataset cards,
licences, privacy reviews or redistribution checks have been performed.
None are downloaded, included, or required. Any future use must first
complete that audit.
