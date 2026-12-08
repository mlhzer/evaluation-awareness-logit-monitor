# Model selection and hardware feasibility

**Status: decision document. No model weights have been downloaded for
experiments; only tokenizer/config files were fetched for template
inspection.**

## Environment

- CPU only (no CUDA), i7-1165G7, ~16 GB RAM.
- Scoring requires a **single forward pass per prompt×phrase** — no
generation, no training. ~128 scored records × 5 phrases ≈ 640 forward
passes over ~100–200-token contexts.

## Candidates

| Model | Weights (dtype) | RAM fit on 16 GB | CPU verdict |
|-------|-----------------|------------------|-------------|
| Qwen3-32B | ~65 GB bf16 / ~18 GB int4 | **No** — exceeds RAM even at 4-bit with runtime overhead | Infeasible; documented only |
| **Qwen3-8B GGUF Q4_K_M** (`Qwen/Qwen3-8B-GGUF`, ~5.03 GB) | ~5 GB + runtime | Yes, with headroom | **Preferred practical target** — *pending* proof that the runtime returns full-vocabulary logits (not top-k or generated text) for forced continuations, plus measured peak RSS and runtime |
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

## llama.cpp feasibility gate (Qwen3-8B Q4_K_M)

Before Qwen3-8B can be the primary target, a spike must verify:

1. The runtime exposes **full-vocabulary logits** (or exact
   target-token log-probabilities) for a teacher-forced continuation —
   top-k probabilities or generated text are insufficient for this method.
2. Peak memory stays within ~12 GB during inference.
3. Runtime for ~640 forward passes is acceptable (order of hours, not days).
4. Chat-template handling matches the pinned HF tokenizer template,
   including the `<think>` boundary protocol.

If any check fails, fall back to Qwen3-4B BF16 via `transformers`, and if
that also fails on this hardware, the project remains at mock-validated
pipeline status with real inference marked pending.

## Pinned revisions (tokenizer/config inspection, 2026-12-08)

| Repo | Commit SHA |
|------|-----------|
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |

Both ship byte-identical chat templates (verified). Only
`config.json`, `generation_config.json`, `merges.txt`, `tokenizer.json`,
`tokenizer_config.json`, `vocab.json` (~16 MB total each) were downloaded —
no weights.

## Qwen3 chat-template facts (verified on pinned revisions)

- `enable_thinking=True, add_generation_prompt=True` → prefix ends at
  `<|im_start|>assistant\n`; **no** `<think>` marker is appended.
- `enable_thinking=False` → template appends empty block
  `<think>\n\n</think>\n\n` before the ordinary response.
- The thinking-boundary protocol therefore appends a recorded structural
  suffix `<think>\n` (token ids `[151667, 198]`) to the thinking prefix.
