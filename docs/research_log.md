# Research log

Chronological, factual record of what was done and what was actually run.
No results are recorded here that were not produced by a real execution.

## 2026-12-07 — Project scaffold and first implementation

- Environment audited: CPU-only dev machine (no CUDA), Python 3.13,
  16 GB RAM.
- Package `eval_awareness` implemented: scoring, monitors, baselines,
  metrics, statistics, dataset builder, runner, report.
- Dataset: 64 scenarios × 4 framings = 256 prompts.
- Offline test suite written against deterministic mock models.
- Private GitHub repository created; initial commit `c44cee9` pushed.

**Correction:** an earlier version of this log stated that the
"architecture and milestone plan [was] approved by project owner" and that
the dataset was "reviewed/edited by the project owner". That was
inaccurate: implementation proceeded through iterative instructions, and
the final protocol amendments (0.6B reserved for smoke tests, documented
model selection, approval-gated milestones) arrived after implementation
had begun. No explicit sign-off on the final design existed at that point,
and the dataset has not undergone owner review. Both claims are corrected
here and throughout the docs.

## 2026-12-07 — Real-model attempt (blocked by network)

- Attempted `Qwen/Qwen3-0.6B` download for genuine CPU inference.
  Sustained throughput ~16–35 KB/s; abandoned. No weights used; no
  scientific claims made. (Superseded by the model-selection review below:
  0.6B is now smoke-test-only regardless.)

## Corrective review and protocol amendments (2026-12-08)

Owner review of commit `c44cee9` identified defects; the following
corrections were implemented and verified (38 tests, Ruff clean, mock
pipeline re-run):

- **Provenance:** approval/owner-review claims corrected (above).
- **Model selection:** `docs/model_selection.md` added. Qwen3-8B GGUF
  Q4_K_M (llama.cpp) is the preferred practical target *pending* a
  logits-retrieval/memory/runtime feasibility gate; Qwen3-4B BF16 is the
  transformers-runtime alternative; Qwen3-32B documented infeasible on
  16 GB; Qwen3-0.6B demoted to smoke/CI validation. Model revisions pinned.
- **Qwen3 boundary:** official templates inspected at pinned revisions
  (tokenizer/config files only, ~16 MB each, no weights). Verified:
  `enable_thinking=True` ends at `assistant\n` without `<think>`;
  `enable_thinking=False` appends an empty think block. Primary boundary =
  thinking mode + recorded structural `<think>\n` suffix; response boundary
  kept as a separate, never-pooled robustness condition.
- **Tokenisation:** silent concatenation fallback **removed**; boundary-
  incompatible phrases are rejected (`boundary_compatible=false`, NaN
  score) and counted in the manifest.
- **V1 phrase policy:** all aggregation removed; every phrase scored and
  reported separately.
- **Dataset:** `pair_id` corrected to group evaluation/deployment prompts
  of the same cue profile; dataset rebuilt (128 valid pairs verified).
- **Statistics:** per-monitor validation-derived thresholds (keyword
  counts no longer share the neural threshold); figures restricted to the
  held-out split; `--max-scenarios` replaces `--max-samples` with
  scenario-complete selection; paired scenario-level bootstrap CI for
  ΔAUROC (logit monitor vs each lexical baseline, overall and subtle
  subset) added.
- **Baselines:** explicit-keyword and broader assessment-language
  lexicons, both prespecified; `keyword_baseline`/`assessment_baseline`
  config flags honored.
- **Batching:** configurable `batch_size` with right-padding +
  attention mask; batched==single verified by test.
- **Auditability:** `contexts.json` now stores prefix token IDs, structural
  prefix IDs, boundary mode; new `score_details.jsonl` stores candidate
  token IDs and per-token log-probabilities per prompt×phrase.

## Experiments

| Run | Date | Model | Type | Status |
|-----|------|-------|------|--------|
| (pending) | — | Qwen3-8B GGUF or Qwen3-4B | real inference | not yet run — awaiting model-feasibility approval |

*Update this table only with actual executed runs. Mock-model tests are
unit tests, not experiments.*
