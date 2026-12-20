# Related work

This project is **inspired by**, and explicitly not affiliated with, the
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
  Goodfire-inspired robustness audit, not a reproduction.

## Models

- **Qwen Team. Qwen3 model cards**: `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`,
  `Qwen/Qwen3-8B-GGUF` on Hugging Face. Chat templates inspected at pinned
  revisions; see `docs/model_selection.md`.

## Evaluation-awareness literature (2026, related but not replications)

The literature has grown rapidly in 2026. The following are **related
work**, not direct replications of the Goodfire monitor and not of each
other; none uses our dataset, our phrase set, or our initial-context-only
scoring protocol:

- **Heidari, F., Memarian, A., & Rabusseau, G. (2026).** *"Evaluation
  Awareness in Language Models: Representation, Verbalization, and
  Control."* arXiv:2608.21766 (arXiv preprint). Probes six open-weight models across three
  metrics, linear decodability of "under evaluation" in residual streams
  (best AUROC ≥ 0.7), verbalization scored by an LLM-as-judge, and causal
  steering, plus Olmo training-stage analysis. Closest in spirit to a
  logit/probing monitor, but uses activation probes and judge-scored
  verbalization rather than conditional-sequence log-probability scoring.
- **Li, C., Zhang, T. J., Zhang, J., Jin, Z., Abdelnabi, S., &
  Andriushchenko, M. (2026).** *"Decomposing and Measuring Evaluation
  Awareness."* arXiv:2605.23055 (v3, 29 Sep 2026; arXiv preprint). Decomposes evaluation
  awareness into environment and model components, proposes a
  factor-controlled benchmark (100 paired safety–capability tasks, eight
  trigger factors) that it also names **EvalAwareBench**, and studies
  recognition vs behavioural change via chain-of-thought monitoring
  across nine frontier models and four benchmarks. **Not to be confused**
  with the separate NeurIPS 2026 EvalDetectBench paper below, which
  earlier public pages also called EvalAwareBench.
- **Li, X., Ochwang'i, K., Aryasomayajula, R. B., Souly, A., & Kirk, R.
  (2026).** *"EvalDetectBench: A Benchmark for Measuring Evaluation
  Awareness in Frontier Language Models."* arXiv:2609.01611; **NeurIPS
  2026**. Earlier public pages used the name EvalAwareBench for the same
  artifact. An open pipeline and benchmark compatible with any Inspect
  evaluation, with a curated transcript suite. Reports two methodological
  findings: the identity of the model that generated the deployment
  transcripts accounts for 11.25% of measurement variance and can reorder
  model rankings; and elicitation prompts selected for high performance
  on one model can perform near chance on others, corrected via
  per-model probe calibration and stratified generator harmonisation.
  **Not to be confused** with Li et al. arXiv:2605.23055, which also uses
  the name EvalAwareBench for a different artifact.
- **Nayan, N., Kumar, A. S., Girmal, R., Anilkumar, S., Vaidyanathan, S.,
  Palacio, D. A. N., Ghosh, R., & Srinivasan, S. (2026).** *"Evaluation
  Awareness Is Not One Capability: Evidence from Open Language Models."*
  arXiv:2606.23583 (arXiv preprint). Eight experiments across 37 open-weight models and
  seven families; argues detectability, behavioural manifestation and
  controllability are weakly coupled ("benchmark illusion"), so no single
  awareness score is a reliable deployment-safety proxy.
- **Knecht, A., Florin, L., & Hagendorff, T. (2026).** *"Evaluation
  Awareness in Language Models Has Limited Effect on Behaviour."*
  arXiv:2605.05835, **NeurIPS 2026 Spotlight**. On-policy and prefilling
  interventions across open-weight reasoning models find verbalised
  evaluation awareness has near-zero to small behavioural effects
  (ω ≤ 0.31), cautioning against interpreting high awareness rates as
  evidence of strategic behaviour.

## Adjacent literature

- **Logit-lens / tuned-lens probing.** nostalgebraist, *"Interpreting GPT:
  the logit lens"* (2020); Belrose et al., *"Eliciting Latent Predictions
  from Transformers with the Tuned Lens"*, arXiv:2303.08112 (2023). These
  interpret internal states via output-vocabulary projections; our use is
  narrower: a single conditional-sequence score at a fixed boundary, not a
  probe of internal representations.
- **AI control and safety literature (adjacent, not direct evidence).**
  Greenblatt et al., *"AI Control: Improving Safety Despite Intentional
  Subversion"*, PMLR 235 (2024) is broader AI-safety/control literature. It
  motivates studying model behaviour under perceived evaluation, but it
  does not itself establish that models behave differently when they
  believe they are being evaluated. The evaluation-awareness literature
  remains young. Publication status of the 2026 works above: the
  EvalDetectBench / EvalAwareBench paper (Li, Ochwang'i, Aryasomayajula,
  Souly, Kirk) and the Knecht et al. behaviour study are **NeurIPS 2026**
  publications; the
  Heidari et al., Li et al. (arXiv:2605.23055) and Nayan et al. items
  remain **arXiv preprints**. The area is still young enough that this
  project treats all of it as exploratory context, not settled evidence.
- **LLM-as-judge verbalisation monitors** score generated rollouts for
  awareness statements using a judge model. Our optional visible-output
  baseline is deliberately weaker and different: no judge model, no
  chain-of-thought, prespecified phrase matching only.

## External datasets (considered, not used)

Fortress, Petri and WildChat were **considered as possible future
extensions but have not been formally audited**. No dataset cards,
licences, privacy reviews or redistribution checks have been performed.
None are downloaded, included, or required. Any future use must first
complete that audit.
