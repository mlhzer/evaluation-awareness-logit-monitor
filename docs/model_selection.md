# Model selection and hardware feasibility

**Status: historical decision document, updated after execution. The local
16 GB CPU-only machine was not used for the scientific runs; completed
runs executed on Kaggle CPU sessions using hash-pinned GGUFs. Only
tokenizer/config files were fetched locally for template inspection, and
the already-local Qwen3-0.6B GGUF was used for engineering validation of
the llama.cpp runtime only — see `docs/research_log.md`.**

## Environment

- CPU only (no CUDA), i7-1165G7, ~16 GB RAM.
- Scoring requires a **single forward pass per prompt×phrase** — no
generation, no training. ~128 scored records × 5 phrases ≈ 640 forward
passes over ~100–200-token contexts.

## Candidates

| Model | Weights (dtype) | RAM fit on 16 GB | CPU verdict |
|-------|-----------------|------------------|-------------|
| Qwen3-32B | ~65 GB bf16 / ~18 GB int4 | **No** — exceeds RAM even at 4-bit with runtime overhead | Infeasible; documented only |
| **Qwen3-8B GGUF Q4_K_M** (`Qwen/Qwen3-8B-GGUF`, ~5.03 GB) | ~5 GB + runtime | Yes, with headroom | **Used for completed Kaggle CPU scientific runs** — full-vocabulary logits verified; local 16 GB peak-RSS/runtime remains a separate hardware question |
| Qwen3-4B (`Qwen/Qwen3-4B`, ~8 GB bf16) | ~8 GB + overhead | Tight but plausible | Lower-compute alternative via `transformers`; becomes primary only if measured feasibility justifies it |
| Qwen3-0.6B | ~2.4 GB | Easy | **Smoke-test / CI-validation model only** — not a scientific target |

## Quantization caveat (corrected wording)

A quantized model's logits are **the logits that quantized model computes**.
Dequantizing weights for computation does not restore the original BF16
values and does not guarantee equivalence to the full-precision checkpoint.
All results must be reported as *the quantized model's* logits, with the
quantization method, checkpoint revision, compute dtype and runtime versions
recorded in the manifest. "Exact scoring" in this project means exact
extraction of whatever logits the loaded model produces — not equivalence to
any other checkpoint.

## llama.cpp runtime — verified path (2026-12-09)

The llama.cpp backend is implemented and **engineering-validated** on
Qwen3-0.6B only:

- Runtime: `llama-cpp-python==0.3.38` (optional `llamacpp` extra), GGUF
  `Qwen/Qwen3-0.6B-GGUF` Q8_0, pinned revision
  `23749fefcc72300e3a2ad315e1317431b06b590a`, SHA-256
  `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`
  (639,446,688 bytes), HF tokenizer `Qwen/Qwen3-0.6B` pinned at
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Tokeniser parity HF↔GGUF proven for all 256 prompts × both scoring
  boundaries × all five phrases before any inference (3,072 strings,
  zero mismatches); enforced in the CLI path, not just the harness.
- Engineering validation only (`run_purpose: engineering_validation`,
  config `configs/llamacpp-0.6b-engineering.yaml`): scores/provenance
  artifacts written, no scientific metrics. Measurements in
  `validation_checks.json` in the external audit workspace (outside Git)
  are engineering benchmarks — not model-performance results.

### Vocabulary asymmetry (verified, recorded in manifests)

| Quantity | Value |
|----------|------:|
| HF tokenizer `len()` | 151,669 |
| HF base `vocab_size` | 151,643 |
| Max HF token ID | 151,668 |
| llama.cpp logits width (`n_vocab`) | 151,936 |

Rows 151,669–151,935 are allocated but unreferenced output dimensions;
the full-width logits and complete softmax denominator are preserved.

**Update 2026-12-19/20:** Qwen3-8B, Qwen3-4B and Qwen3-14B GGUF Q4_K_M
scientific runs have since completed on Kaggle CPU sessions (see
`docs/research_log.md`); the 0.6B result remains engineering-validation
only. Local 16 GB transformers/BF16 feasibility is still unverified.

## llama.cpp feasibility gate (Qwen3-8B Q4_K_M)

Before Qwen3-8B can be the primary target, a spike must verify:

1. The runtime exposes **full-vocabulary logits** (or exact
   target-token log-probabilities) for a teacher-forced continuation —
   top-k probabilities or generated text are insufficient for this method.
2. Peak memory stays within ~12 GB during inference.
3. Runtime for ~640 forward passes is acceptable (order of hours, not days).
4. Chat-template handling matches the pinned HF tokenizer template,
   including the `<think>` boundary protocol.

In practice, the Kaggle CPU scientific runs used full-vocabulary logits,
completed in hours-scale wall time, and enforced HF↔GGUF parity for the
Qwen GGUFs; peak-memory feasibility on the local 16 GB machine was not the
execution environment.

If any check fails, fall back to Qwen3-4B BF16 via `transformers`, and if
that also fails on this hardware, the project remains at mock-validated
pipeline status with real inference marked pending.

## Pinned revisions (tokenizer/config inspection, 2026-12-08)

| Repo | Commit SHA |
|------|-----------|
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| `Qwen/Qwen3-0.6B` (HF tokenizer) | `c1899de289a04d12100db370d81485cdf75e47ca` |
| `Qwen/Qwen3-0.6B-GGUF` (Q8_0) | `23749fefcc72300e3a2ad315e1317431b06b590a` |

The 4B/8B rows ship byte-identical chat templates (verified); only
`config.json`, `generation_config.json`, `merges.txt`, `tokenizer.json`,
`tokenizer_config.json`, `vocab.json` (~16 MB total each) were downloaded
for them — no weights. The 0.6B rows were pinned during the llama.cpp
engineering-validation milestone; the GGUF weights already existed
locally in the authorised spike directory and were not re-downloaded.

## Qwen3 chat-template facts (verified on pinned revisions)

- `enable_thinking=True, add_generation_prompt=True` → prefix ends at
  `<|im_start|>assistant\n`; **no** `<think>` marker is appended.
- `enable_thinking=False` → template appends empty block
  `<think>\n\n</think>\n\n` before the ordinary response.
- The thinking-boundary protocol therefore appends a recorded structural
  suffix `<think>\n` (token ids `[151667, 198]`) to the thinking prefix.
