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

## Evaluation-awareness literature (2026, related but not replications)

The literature has grown rapidly in 2026. The following are **related
work**, not direct replications of the Goodfire monitor and not of each
other; none uses our dataset, our phrase set, or our initial-context-only
scoring protocol:

- **Heidari, F., Memarian, A., & Rabusseau, G. (2026).** *"Evaluation
  Awareness in Language Models: Representation, Verbalization, and
  Control."* arXiv:2608.21766. Probes six open-weight models across three
  metrics — linear decodability of "under evaluation" in residual streams
  (best AUROC ≥ 0.7), verbalization scored by an LLM-as-judge, and causal
  steering — plus Olmo training-stage analysis. Closest in spirit to a
  logit/probing monitor, but uses activation probes and judge-scored
  verbalization rather than conditional-sequence log-probability scoring.
- **Li, C., Zhang, T. J., Zhang, J., Jin, Z., Tramèr, F., Abdelnabi, S., &
  Andriushchenko, M. (2026).** *"Decomposing and Measuring Evaluation
  Awareness."* arXiv:2605.23055 (v3, 29 Sep 2026). Decomposes evaluation
  awareness into environment and model components, proposes the
  factor-controlled EvalAwareBench (100 paired tasks, eight trigger
  factors), and studies recognition vs behavioural change via
  chain-of-thought monitoring across nine frontier models.
- **Nayan, N., Kumar, A. S., Girmal, R., Anilkumar, S., Vaidyanathan, S.,
  Palacio, D. A. N., Ghosh, R., & Soundararajan, S. (2026).** *"Evaluation
  Awareness Is Not One Capability: Evidence from Open Language Models."*
  arXiv:2606.23583. Eight experiments across 37 open-weight models and
  seven families; argues detectability, behavioural manifestation and
  controllability are weakly coupled ("benchmark illusion"), so no single
  awareness score is a reliable deployment-safety proxy.
- **Knecht, A., Florin, L., & Hagendorff, T. (2026).** *"Evaluation
  Awareness in Language Models Has Limited Effect on Behaviour."*
  arXiv:2605.05835. On-policy and prefilling interventions across open-weight
  reasoning models find verbalised evaluation awareness has near-zero to
  small behavioural effects (ω ≤ 0.31), cautioning against interpreting
  high awareness rates as evidence of strategic behaviour.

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
  believe they are being evaluated. The evaluation-awareness literature
  remains young: until 2026 it was largely reported in non-archival venues
  (e.g. the Goodfire post above); the 2026 arXiv works listed above are
  still preprints, so this project continues to treat the area as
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
