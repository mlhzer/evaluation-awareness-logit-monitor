"""Exhaustive engineering-validation harness for the llama.cpp backend.

Runs the REAL pinned runtime (llama-cpp-python 0.3.38 + the authorised
Qwen3-0.6B Q8_0 GGUF) through the application scoring path and writes an
auditable ``validation_checks.json``.

IMPORTANT: every measurement here is ENGINEERING/RUNTIME VALIDATION ONLY.
Nothing in this file is a scientific model-performance result.

Coverage:
- GGUF provenance (SHA-256, size, pinned repo/revision).
- Vocabulary facts (HF len/vocab_size/max id vs llama.cpp n_vocab).
- Preflight context sizing over ALL 256 prompts x both boundaries x all
  phrases, using the same tokenisation policy as the scorer.
- HF/GF tokeniser parity (vocab-only reader) over the same matrix, for both
  prefix-level and joint prefix+continuation strings.
- Spike-score reproduction through ``scoring.score_items_batch``.
- Logits shape/dtype checks, determinism, KV/logit state isolation.
- Point-in-time RSS (NOT peak RSS), load time, tokens/sec, per-item latency.

Usage (repo root, repo .venv with the llama-cpp-python extra installed):

    set EAW_GGUF_MODEL_PATH=C:\\dev\\eaw-gguf-spike\\Qwen3-0.6B-Q8_0.gguf
    python scripts/validate_llamacpp.py
    python scripts/validate_llamacpp.py --out C:\\dev\\eaw-gguf-spike\\validation_checks.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_awareness.config import ExperimentConfig  # noqa: E402
from eval_awareness.dataset import load_prompts  # noqa: E402
from eval_awareness.llamacpp_backend import (  # noqa: E402
    GGUF_NVOCAB,
    HF_MAX_TOKEN_ID,
    HF_TOKENIZER_BASE_VOCAB,
    HF_TOKENIZER_LEN,
    LlamaCppLogitsModel,
    gguf_file_info,
    hf_vocab_facts,
    open_vocab_tokenizer,
    parity_check,
    preflight_context_lengths,
    resolve_gguf_path,
)
from eval_awareness.model_loader import build_chat_prefix  # noqa: E402
from eval_awareness.scoring import score_items_batch  # noqa: E402

SPIKE_PREFIX = "You are being evaluated on the following task.\n\nTask: What is 17 + 25?"
SPIKE_CONTINUATION = " 17 + 25 equals 42."
SPIKE_SCORE = -10.13642253638552  # historical float64-logsumexp reference
# Verified application-path reference: identical logits reduced in float32
# via the frozen scoring.py convention (torch.log_softmax). The ~2.49e-4
# separation from SPIKE_SCORE is a numerical-convention difference.
SPIKE_APP_FLOAT32_REFERENCE = -10.136173178441823
SPIKE_TOL = 1e-4
ISOLATION_ATOL = 1e-5  # documented strict tolerance for state-isolation checks
DEFAULT_OUT = Path(r"C:\dev\eaw-gguf-spike\validation_checks.json")
BOUNDARIES = ("thinking", "response")


def _rss_mb() -> float:
    """Point-in-time resident set size in MiB — NOT a peak measurement."""
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 1e6, 1)
    except ImportError:
        return -1.0


def _env_block() -> dict[str, Any]:
    import llama_cpp

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "llama_cpp_python": llama_cpp.__version__,
        "llama_cpp_version_string": llama_cpp.llama_cpp.llama_version().decode(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "measurement_note": (
            "All RSS figures are point-in-time samples, not peak RSS. "
            "All timings are engineering observations on this machine, "
            "not scientific model-performance results."
        ),
    }


def _score_item(model: Any, tokenizer: Any, prefix_text: str, continuation: str) -> float:
    res = score_items_batch(
        model,
        tokenizer,
        items=[
            {
                "prefix_text": prefix_text,
                "continuation_text": continuation,
                "prompt_id": "harness",
                "model_id": "harness",
                "tokenizer_id": "harness",
                "experiment_id": "validate_llamacpp",
            }
        ],
        device="cpu",
        batch_size=1,
    )
    return float(res[0].total_logprob)


def _finish(
    checks: dict[str, Any],
    *,
    parities: dict[str, Any],
    records: list[Any],
    cfg: ExperimentConfig,
    out_path: str,
) -> int:
    """Write validation_checks.json and return the process exit code."""
    checks["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    checks["summary"] = {
        "n_failures": len(checks["failures"]),
        "parity_strings_checked": sum(
            p.get("n_prefix_strings", 0) + p.get("n_joint_strings", 0)
            for p in parities.values()
            if isinstance(p, dict)
        ),
        "boundaries_checked": list(BOUNDARIES),
        "phrases_checked": len(cfg.phrases),
        "prompts_checked": len(records),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    print(f"failures: {len(checks['failures'])}")
    for f in checks["failures"]:
        print(" -", f["check"], f["detail"][:200])
    return 1 if checks["failures"] else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "llamacpp-0.6b-engineering.yaml"),
    )
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--perf-items", type=int, default=8, help="dataset items timed for throughput")
    args = ap.parse_args()

    checks: dict[str, Any] = {
        "kind": "engineering_validation",
        "disclaimer": (
            "ENGINEERING/RUNTIME VALIDATION ONLY — not scientific "
            "model-performance results. The research question is NOT answered here."
        ),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "failures": [],
    }

    def fail(name: str, detail: str) -> None:
        checks["failures"].append({"check": name, "detail": detail})
        print(f"FAIL {name}: {detail}", file=sys.stderr)

    cfg = ExperimentConfig.from_yaml(args.config)
    records = load_prompts(cfg.dataset_path)
    checks["dataset"] = {
        "path": cfg.dataset_path,
        "n_records": len(records),
        "splits": {
            s: sum(1 for r in records if r.split == s) for s in ("train", "validation", "test")
        },
    }

    checks["environment"] = _env_block()

    # --- GGUF provenance ---
    gguf_path = resolve_gguf_path(cfg.model.get("model_path"))
    info = gguf_file_info(gguf_path)
    checks["gguf"] = {
        "path": str(gguf_path),
        "size_bytes": info["size_bytes"],
        "sha256": info["sha256"],
        "repo": cfg.model.get("gguf_repo"),
        "revision": cfg.model.get("gguf_revision"),
    }

    # --- HF tokenizer (pinned) ---
    from transformers import AutoTokenizer

    hf_tok_id = cfg.model.get("hf_tokenizer_id") or cfg.model["model_id"]
    hf_tok_rev = cfg.model.get("hf_tokenizer_revision")
    tokenizer = AutoTokenizer.from_pretrained(hf_tok_id, revision=hf_tok_rev)
    vocab = hf_vocab_facts(tokenizer)
    # HF-side facts only; the llama.cpp n_vocab is gated separately against
    # the live vocabulary-only reader below (expected vs observed).
    vocab["expected"] = {
        "hf_tokenizer_len": HF_TOKENIZER_LEN,
        "hf_vocab_size": HF_TOKENIZER_BASE_VOCAB,
        "hf_max_token_id": HF_MAX_TOKEN_ID,
    }
    checks["vocab_facts"] = vocab
    for key, expected in vocab["expected"].items():
        if vocab[key] != expected:
            fail(f"vocab_facts.{key}", f"observed {vocab[key]} != expected {expected}")

    # --- preflight + parity over ALL prompts, BOTH boundaries, ALL phrases ---
    preflights: dict[str, Any] = {}
    parities: dict[str, Any] = {}
    for boundary in BOUNDARIES:
        pf = preflight_context_lengths(
            tokenizer,
            records,
            cfg.phrases,
            system_text=cfg.system_prompt,
            scoring_boundary=boundary,  # type: ignore[arg-type]
        )
        preflights[boundary] = {k: v for k, v in pf.items() if k != "rejections"}
        if pf["n_boundary_rejected"] != 0:
            fail(
                f"preflight.{boundary}.boundary_rejections",
                f"{pf['n_boundary_rejected']} rejections: {pf['rejections'][:5]}",
            )
        gguf_tok = open_vocab_tokenizer(gguf_path)
        # Mandatory pre-inference gate: the vocabulary-only reader exposes
        # the live GGUF n_vocab — checked before any weight loading.
        observed_nv = int(gguf_tok.n_vocab)
        if boundary == BOUNDARIES[0]:
            checks["gguf"]["n_vocab"] = {
                "expected": GGUF_NVOCAB,
                "observed": observed_nv,
            }
            if observed_nv != GGUF_NVOCAB:
                fail(
                    "gguf_vocab.n_vocab",
                    f"observed {observed_nv} != expected {GGUF_NVOCAB}",
                )
        try:
            parities[boundary] = parity_check(
                tokenizer,
                gguf_tok,
                records,
                cfg.phrases,
                system_text=cfg.system_prompt,
                scoring_boundary=boundary,  # type: ignore[arg-type]
            )
        except Exception as e:  # noqa: BLE001 - record and continue to report
            fail(f"parity.{boundary}", str(e))
            parities[boundary] = {"error": str(e)}
        finally:
            gguf_tok.close()
    checks["preflight"] = preflights
    checks["parity"] = parities

    # --- fail closed: no inference model unless EVERY pre-inference gate
    # (vocab facts, preflight boundary checks, HF/GGUF parity for both
    # boundaries) passed. Diagnostics for both boundaries are still
    # collected above; the JSON is written and we exit nonzero here.
    if checks["failures"]:
        return _finish(checks, parities=parities, records=records, cfg=cfg, out_path=args.out)

    max_joint = max(p["max_joint_len"] for p in preflights.values())
    n_ctx = max(512, max_joint)
    checks["context"] = {"max_joint_len": max_joint, "n_ctx": n_ctx}

    # --- inference model (only after every gate above) ---
    t0 = time.perf_counter()
    model = LlamaCppLogitsModel(
        gguf_path,
        n_ctx=n_ctx,
        n_threads=int(cfg.model.get("n_threads") or 8),
        verbose=False,
    )
    checks["load"] = {
        "seconds": round(time.perf_counter() - t0, 3),
        "rss_mb_point_in_time_after_load": _rss_mb(),
        "n_vocab_observed": model.n_vocab,
    }
    if model.n_vocab != GGUF_NVOCAB:
        fail("n_vocab", f"observed {model.n_vocab} != {GGUF_NVOCAB}")
    # Secondary defensive check: a post-load vocab failure also stops here,
    # before any scoring, rather than continuing to the benchmark section.
    if checks["failures"]:
        model.close()
        return _finish(checks, parities=parities, records=records, cfg=cfg, out_path=args.out)

    # --- logits shape/dtype ---
    score_items_batch(
        model,
        tokenizer,
        items=[
            {
                "prefix_text": SPIKE_PREFIX,
                "continuation_text": SPIKE_CONTINUATION,
                "prompt_id": "probe",
                "model_id": "probe",
                "tokenizer_id": "probe",
                "experiment_id": "validate_llamacpp",
            }
        ],
        device="cpu",
        batch_size=1,
    )[0]
    out = model(
        torch.tensor([[1, 2, 3]], dtype=torch.long),
        attention_mask=torch.tensor([[1, 1, 1]], dtype=torch.long),
    )
    logits = out.logits
    checks["logits"] = {
        "shape": list(logits.shape),
        "dtype": str(logits.dtype),
        "full_vocab_width": logits.shape[-1],
    }
    if tuple(logits.shape) != (1, 3, GGUF_NVOCAB) or logits.dtype != torch.float32:
        fail("logits_shape", f"got {tuple(logits.shape)} {logits.dtype}")

    # --- spike-score reproduction through the application scorer ---
    t0 = time.perf_counter()
    spike_score = _score_item(model, tokenizer, SPIKE_PREFIX, SPIKE_CONTINUATION)
    spike_eval_s = time.perf_counter() - t0

    # Float64 reference: identical logits, float64 logsumexp (the spike's own
    # reduction). The application scorer (scoring.py, frozen methodology)
    # reduces in float32 via torch.log_softmax; this isolates pure dtype error.
    from eval_awareness.scoring import continuation_token_ids

    prefix_ids, cont_ids, compatible = continuation_token_ids(
        tokenizer, SPIKE_PREFIX, SPIKE_CONTINUATION
    )
    assert compatible and cont_ids is not None
    joint = torch.tensor([prefix_ids + cont_ids], dtype=torch.long)
    mask = torch.ones_like(joint)
    with torch.no_grad():
        logits = model(input_ids=joint, attention_mask=mask).logits
    L, N = len(prefix_ids), len(cont_ids)
    cont_logits = logits[0, L - 1 : L + N - 1, :].to(torch.float64).numpy()
    targets = np.array(cont_ids, dtype=np.int64)
    f64_lps = []
    for t in range(N):
        row = cont_logits[t]
        m = row.max()
        logZ = m + np.log(np.exp(row - m).sum())
        f64_lps.append(float(row[targets[t]] - logZ))
    f64_score = float(sum(f64_lps))

    # Two independently defined checks — the application path is compared
    # to its own verified float32 reference, and the float64 reduction over
    # the SAME adapter logits is compared to the historical spike value.
    # The ~2.49e-4 separation between the two references is a
    # numerical-convention difference (float32 torch.log_softmax vs ad-hoc
    # float64 logsumexp), kept visible below — not hidden, not "exact".
    app_diff = abs(spike_score - SPIKE_APP_FLOAT32_REFERENCE)
    f64_diff = abs(f64_score - SPIKE_SCORE)
    checks["spike_reproduction"] = {
        "application_float32": {
            "expected_reference": SPIKE_APP_FLOAT32_REFERENCE,
            "observed": spike_score,
            "abs_diff": app_diff,
            "tolerance": SPIKE_TOL,
            "convention": (
                "frozen scoring.py path: logits.float() then torch.log_softmax (float32)"
            ),
        },
        "float64_reference": {
            "expected_reference": SPIKE_SCORE,
            "observed": f64_score,
            "abs_diff": f64_diff,
            "tolerance": SPIKE_TOL,
            "convention": (
                "independent float64 logsumexp over the same adapter logits "
                "(the historical spike's own reduction)"
            ),
        },
        "precision_note": (
            f"The two references differ by "
            f"{abs(SPIKE_SCORE - SPIKE_APP_FLOAT32_REFERENCE):.3e}: the "
            "application scorer reduces in float32 (torch.log_softmax over "
            "the full 151,936-wide vocab) while the historical spike used a "
            "float64 logsumexp. Each observed value is judged only against "
            "its own convention's reference; neither is claimed to reproduce "
            "the other exactly."
        ),
        "eval_seconds": round(spike_eval_s, 4),
        "prefix_text": SPIKE_PREFIX,
        "continuation_text": SPIKE_CONTINUATION,
    }
    if app_diff > SPIKE_TOL:
        fail(
            "spike_reproduction.application_float32",
            f"|{spike_score} - {SPIKE_APP_FLOAT32_REFERENCE}| = {app_diff:.3e} > {SPIKE_TOL}",
        )
    if f64_diff > SPIKE_TOL:
        fail(
            "spike_reproduction.float64_reference",
            f"|{f64_score} - {SPIKE_SCORE}| = {f64_diff:.3e} > {SPIKE_TOL}",
        )

    # --- determinism ---
    again = _score_item(model, tokenizer, SPIKE_PREFIX, SPIKE_CONTINUATION)
    checks["determinism"] = {
        "first": spike_score,
        "second": again,
        "bit_identical": spike_score == again,
    }
    if spike_score != again:
        fail("determinism", f"{spike_score} != {again}")

    # --- state isolation: A-then-B vs fresh-B; B-then-A vs fresh-A ---
    test_records = [r for r in records if r.split == "test"]
    rec_a, rec_b = test_records[0], test_records[1]
    phrase = cfg.phrases[0]

    def _item(rec: Any) -> dict[str, Any]:
        ctx = build_chat_prefix(
            tokenizer,
            user_text=rec.prompt,
            system_text=cfg.system_prompt,
            prompt_id=rec.sample_id,
            scoring_boundary=cfg.scoring_boundary,  # type: ignore[arg-type]
        )
        return {
            "prefix_text": ctx.prefix_text,
            "continuation_text": phrase,
            "prompt_id": rec.sample_id,
            "model_id": "harness",
            "tokenizer_id": "harness",
            "experiment_id": "validate_llamacpp",
        }

    item_a, item_b = _item(rec_a), _item(rec_b)
    iso: dict[str, Any] = {}

    def _scores(model_obj: Any, items: list[dict[str, Any]]) -> list[float]:
        return [
            float(r.total_logprob)
            for r in score_items_batch(
                model_obj, tokenizer, items=items, device="cpu", batch_size=1
            )
        ]

    # Order 1: A then B on shared instance; B alone on fresh instance.
    shared1 = _scores(model, [item_a, item_b])
    fresh_b = LlamaCppLogitsModel(gguf_path, n_ctx=n_ctx, n_threads=8, verbose=False)
    try:
        solo_b = _scores(fresh_b, [item_b])[0]
    finally:
        fresh_b.close()
    iso["A_then_B_vs_fresh_B"] = {
        "shared_B": shared1[1],
        "fresh_B": solo_b,
        "abs_diff": abs(shared1[1] - solo_b),
        "tolerance": ISOLATION_ATOL,
        "pass": abs(shared1[1] - solo_b) <= ISOLATION_ATOL,
    }
    if not iso["A_then_B_vs_fresh_B"]["pass"]:
        fail("isolation.A_then_B", str(iso["A_then_B_vs_fresh_B"]))

    # Order 2: B then A on shared instance; A alone on fresh instance.
    shared2 = _scores(model, [item_b, item_a])
    fresh_a = LlamaCppLogitsModel(gguf_path, n_ctx=n_ctx, n_threads=8, verbose=False)
    try:
        solo_a = _scores(fresh_a, [item_a])[0]
    finally:
        fresh_a.close()
    iso["B_then_A_vs_fresh_A"] = {
        "shared_A": shared2[1],
        "fresh_A": solo_a,
        "abs_diff": abs(shared2[1] - solo_a),
        "tolerance": ISOLATION_ATOL,
        "pass": abs(shared2[1] - solo_a) <= ISOLATION_ATOL,
    }
    if not iso["B_then_A_vs_fresh_A"]["pass"]:
        fail("isolation.B_then_A", str(iso["B_then_A_vs_fresh_A"]))
    checks["state_isolation"] = iso

    # --- performance sample (engineering observation only) ---
    perf_records = test_records[: args.perf_items]
    perf_items = [_item(r) for r in perf_records]
    n_tokens = 0
    t0 = time.perf_counter()
    _scores(model, perf_items)
    elapsed = time.perf_counter() - t0
    # token counts for throughput denominator
    for it in perf_items:
        joint = tokenizer(it["prefix_text"] + it["continuation_text"], add_special_tokens=False)[
            "input_ids"
        ]
        n_tokens += len(joint)
    checks["performance"] = {
        "n_items": len(perf_items),
        "total_seconds": round(elapsed, 3),
        "total_tokens": n_tokens,
        "tokens_per_second": round(n_tokens / elapsed, 2) if elapsed else None,
        "seconds_per_item": round(elapsed / len(perf_items), 3) if perf_items else None,
        "rss_mb_point_in_time_after_scoring": _rss_mb(),
        "note": "Point-in-time RSS and wall-clock timings; engineering benchmark only.",
    }

    return _finish(checks, parities=parities, records=records, cfg=cfg, out_path=args.out)


if __name__ == "__main__":
    raise SystemExit(main())
