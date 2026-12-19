"""llama.cpp runtime backend (optional dependency: ``llama-cpp-python``).

This module adapts a GGUF model loaded through ``llama-cpp-python`` to the
``CausalLM`` protocol used by ``scoring.score_items_batch``. Tokenisation
stays on the Hugging Face tokenizer; HF token IDs are passed to
``llm.eval()`` directly. Before any inference, ``parity_check`` proves that
HF and GGUF tokenise every scored string identically — any mismatch aborts
with :class:`ParityError`. There is no silent remapping.

Vocabulary facts (verified 2026-12-09, Qwen3-0.6B):

- HF tokenizer ``len()`` = 151,669; base ``vocab_size`` = 151,643;
  maximum HF token ID = 151,668.
- llama.cpp output vocabulary ``n_vocab`` = 151,936. Rows 151,669–151,935
  are allocated but unreferenced output dimensions; the full-width logits
  and the complete softmax denominator are preserved.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .dataset import PromptRecord
from .model_loader import build_chat_prefix
from .scoring import continuation_token_ids

if TYPE_CHECKING:
    from .model_loader import ModelSpec

# Verified vocab facts for the pinned Qwen3 GGUF/HF pair. Recorded in
# manifests; asserted where cheap.
HF_TOKENIZER_LEN = 151_669
HF_TOKENIZER_BASE_VOCAB = 151_643
HF_MAX_TOKEN_ID = 151_668
GGUF_NVOCAB = 151_936

# llama_tokenize buffer growth cap (tokens). Dataset prompts are far below.
_TOKENIZE_INITIAL_CAP = 8192
_TOKENIZE_MAX_CAP = 1 << 20


class ParityError(RuntimeError):
    """HF and GGUF tokenisation disagree — scoring must not proceed."""


def _import_llama_cpp() -> Any:
    try:
        import llama_cpp
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "llama-cpp-python==0.3.38 is required for runtime='llama_cpp'. "
            "Install it with: pip install 'llama-cpp-python==0.3.38'"
        ) from e
    return llama_cpp


def resolve_gguf_path(model_path: str | None) -> Path:
    """Resolve the GGUF path from ``env:VAR`` syntax or a literal path.

    Validates presence, existence, regular-file status and ``.gguf`` suffix.
    """
    raw = model_path or os.environ.get("EAW_GGUF_MODEL_PATH")
    if raw is None:
        raise ValueError(
            "No GGUF model path: set model.model_path or the "
            "EAW_GGUF_MODEL_PATH environment variable."
        )
    if raw.startswith("env:"):
        var = raw[4:]
        raw = os.environ.get(var)
        if raw is None:
            raise ValueError(f"Environment variable {var} is not set.")
    path = Path(raw)
    if not path.is_file():
        raise ValueError(f"GGUF path is not a regular file: {path}")
    if path.suffix.lower() != ".gguf":
        raise ValueError(f"GGUF path must end in .gguf: {path}")
    return path


def gguf_file_info(path: Path) -> dict[str, Any]:
    """Size and SHA-256 of the GGUF file (single pass, ~639 MB)."""
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
            size += len(block)
    return {"path": str(path), "size_bytes": size, "sha256": h.hexdigest()}


class _VocabOnlyTokenizer:
    """GGUF tokeniser backed by ``Llama(vocab_only=True)``.

    ``llama_cpp`` 0.3.38's ``LlamaModel.tokenize`` crashes on vocab-only
    models (``llama_model_n_ctx_train`` access violation), so this wrapper
    calls ``llama_tokenize`` directly on the vocab handle with its own
    buffer. Verified to reproduce the spike token IDs exactly.
    """

    def __init__(self, llama: Any) -> None:
        self._llm = llama
        self._vocab = llama._model.vocab
        self.n_vocab = int(llama.n_vocab())

    def tokenize(self, text: str, *, add_bos: bool = False, special: bool = True) -> list[int]:
        data = text.encode("utf-8")
        tok_t = _llama_token_type()
        cap = _TOKENIZE_INITIAL_CAP
        while True:
            arr = (tok_t * cap)()
            n = _llama_tokenize(self._vocab, data, arr, cap, add_bos, special)
            if n >= 0:
                return [int(t) for t in arr[:n]]
            needed = abs(n)
            if needed > _TOKENIZE_MAX_CAP:
                raise RuntimeError(f"Tokenisation needs {needed} > {_TOKENIZE_MAX_CAP} tokens")
            cap = max(cap * 2, needed)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._llm.close()


def _llama_token_type() -> Any:
    """``llama_token`` ctypes type (c_int32), bound after importing."""
    return _import_llama_cpp().llama_cpp.llama_token


def _llama_tokenize(
    vocab: Any, data: bytes, arr: Any, cap: int, add_bos: bool, special: bool
) -> int:
    """Call ``llama_tokenize`` directly on the vocab handle.

    ``LlamaModel.tokenize`` in llama-cpp-python 0.3.38 derives its buffer
    size from ``llama_model_n_ctx_train``, which crashes on ``vocab_only``
    models — so we pass our own capacity and rely on the negative
    "required size" return for growth, matching upstream semantics.
    """
    llama_cpp = _import_llama_cpp()
    return int(
        llama_cpp.llama_cpp.llama_tokenize(vocab, data, len(data), arr, cap, add_bos, special)
    )


def open_vocab_tokenizer(model_path: Path) -> _VocabOnlyTokenizer:
    """Open a vocabulary-only GGUF reader (no weights, ~tens of MB RSS)."""
    llama_cpp = _import_llama_cpp()
    llm = llama_cpp.Llama(
        model_path=str(model_path),
        vocab_only=True,
        n_ctx=256,
        n_threads=1,
        logits_all=False,
        verbose=False,
    )
    return _VocabOnlyTokenizer(llm)


def _validate_gpu_params(n_gpu_layers: int | None, main_gpu: int) -> int | None:
    """Validate optional GPU-offload settings; fail clearly, never fall back.

    ``n_gpu_layers=None`` means CPU-only (the llama.cpp default). ``-1``
    offloads all layers; non-negative values offload that many. ``main_gpu``
    is only meaningful together with ``n_gpu_layers``.
    """
    if n_gpu_layers is None:
        if main_gpu != 0:
            raise ValueError(
                f"main_gpu={main_gpu} requires n_gpu_layers to be set; "
                "GPU offload is opt-in."
            )
        return None
    if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int):
        raise ValueError(f"n_gpu_layers must be an integer or None, got {n_gpu_layers!r}")
    if n_gpu_layers != -1 and n_gpu_layers < 0:
        raise ValueError(
            f"n_gpu_layers must be -1 (all layers) or >= 0, got {n_gpu_layers}"
        )
    if isinstance(main_gpu, bool) or not isinstance(main_gpu, int) or main_gpu < 0:
        raise ValueError(f"main_gpu must be a non-negative integer, got {main_gpu!r}")
    return n_gpu_layers


class LlamaCppLogitsModel:
    """Adapts llama.cpp full-vocabulary logits to the ``CausalLM`` protocol.

    ``__call__(input_ids, attention_mask)`` returns an object with
    ``.logits`` of shape ``(B, T, n_vocab)`` float32, where rows beyond each
    sequence's real (unmasked) length are zeros and are never read by the
    scorer. One sequence is evaluated at a time — deliberately simple and
    safe; no cross-item batching is attempted.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_ctx: int,
        n_threads: int = 8,
        verbose: bool = False,
        n_gpu_layers: int | None = None,
        main_gpu: int = 0,
        gguf_n_vocab: int | None = None,
        _llm: Any = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.n_ctx = int(n_ctx)
        self.n_gpu_layers = _validate_gpu_params(n_gpu_layers, main_gpu)
        self.main_gpu = int(main_gpu)
        if _llm is None:
            llama_cpp = _import_llama_cpp()
            kwargs: dict[str, Any] = {}
            if self.n_gpu_layers is not None:
                kwargs["n_gpu_layers"] = self.n_gpu_layers
                kwargs["main_gpu"] = self.main_gpu
            self._llm = llama_cpp.Llama(
                model_path=str(self.model_path),
                n_ctx=self.n_ctx,
                n_threads=n_threads,
                logits_all=True,  # mandatory: all-token logits
                verbose=verbose,
                **kwargs,
            )
        else:
            # Test hook: inject a fake llama.cpp object (CI-safe, no weights).
            self._llm = _llm
        self.n_vocab = int(self._llm.n_vocab())
        self._expected_n_vocab = (
            gguf_n_vocab if gguf_n_vocab is not None else GGUF_NVOCAB
        )
        if _llm is None and self.n_vocab != self._expected_n_vocab:
            raise RuntimeError(
                f"Unexpected llama.cpp n_vocab={self.n_vocab}; "
                f"expected {self._expected_n_vocab}"
            )

    @property
    def llama_cpp_version(self) -> str:
        return _import_llama_cpp().__version__

    def llama_version_string(self) -> str:
        """Compiled llama.cpp version (e.g. ``1.0.0-dev``)."""
        try:
            return _import_llama_cpp().llama_cpp.llama_version().decode()
        except Exception:
            return "unknown"

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._llm.close()

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> Any:
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be (B, T), got {tuple(input_ids.shape)}")
        batch, seq_len = input_ids.shape
        out = torch.zeros((batch, seq_len, self.n_vocab), dtype=torch.float32)
        ids_cpu = input_ids.detach().cpu()
        mask_cpu = attention_mask.detach().cpu() if attention_mask is not None else None
        for b in range(batch):
            row = ids_cpu[b].tolist()
            if mask_cpu is not None:
                n_real = int(mask_cpu[b].sum().item())
                row = row[:n_real]
            if not row:
                continue
            if len(row) > self.n_ctx:
                raise ValueError(
                    f"Sequence length {len(row)} exceeds n_ctx={self.n_ctx}; refusing to truncate."
                )
            for tid in row:
                if not (0 <= tid < self.n_vocab):
                    raise ValueError(f"Token id {tid} outside vocab [0, {self.n_vocab})")
            self._llm.reset()
            self._llm.eval(row)
            n_tokens = int(self._llm.n_tokens)
            if n_tokens != len(row):
                raise RuntimeError(f"llm.n_tokens={n_tokens} != evaluated length {len(row)}")
            # Copy only the valid rows; the buffer is reused by the next eval.
            valid = np.array(self._llm.scores[:n_tokens], dtype=np.float32, copy=True)
            out[b, :n_tokens] = torch.from_numpy(valid)
        return SimpleNamespace(logits=out)


def hf_vocab_facts(
    tokenizer: Any,
    *,
    llamacpp_n_vocab: int | None = None,
    llamacpp_n_vocab_expected: int | None = None,
) -> dict[str, Any]:
    """Vocabulary facts for provenance/manifest.

    ``llamacpp_n_vocab`` must be the value observed from the live
    vocabulary-only GGUF reader — never the expected constant. The
    expected value is recorded separately under
    ``llamacpp_n_vocab_expected``.
    """
    ids = tokenizer.get_vocab()
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    all_ids = set(ids.values()) | set(added.keys())
    return {
        "hf_tokenizer_len": len(tokenizer),
        "hf_vocab_size": int(getattr(tokenizer, "vocab_size", len(tokenizer))),
        "hf_max_token_id": max(all_ids) if all_ids else -1,
        "llamacpp_n_vocab": llamacpp_n_vocab,
        "llamacpp_n_vocab_expected": (
            llamacpp_n_vocab_expected
            if llamacpp_n_vocab_expected is not None
            else GGUF_NVOCAB
        ),
    }


def _hf_tokenize_ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False, return_tensors=None)["input_ids"])


def preflight_context_lengths(
    tokenizer: Any,
    records: list[PromptRecord],
    phrases: list[str],
    *,
    system_text: str | None = None,
    scoring_boundary: str = "thinking",
) -> dict[str, Any]:
    """Joint-tokenise every prefix+continuation the run will score.

    Uses exactly the same tokenisation semantics as
    ``scoring.continuation_token_ids`` so preflight and the scorer cannot
    diverge. Returns ``max_joint_len`` (tokens) and boundary-rejection
    details; raises on tokenisation failure.
    """
    max_joint_len = 0
    n_boundary_rejected = 0
    rejections: list[dict[str, str]] = []
    n_items = 0
    for rec in records:
        ctx = build_chat_prefix(
            tokenizer,
            user_text=rec.prompt,
            system_text=system_text,
            prompt_id=rec.sample_id,
            scoring_boundary=scoring_boundary,  # type: ignore[arg-type]
        )
        for phrase in phrases:
            prefix_ids, cont_ids, compatible = continuation_token_ids(
                tokenizer, ctx.prefix_text, phrase
            )
            n_items += 1
            if not compatible or cont_ids is None:
                n_boundary_rejected += 1
                rejections.append(
                    {"sample_id": rec.sample_id, "phrase": phrase, "reason": "boundary"}
                )
                continue
            joint_len = len(prefix_ids) + len(cont_ids)
            max_joint_len = max(max_joint_len, joint_len)
    return {
        "n_records": len(records),
        "n_items": n_items,
        "max_joint_len": max_joint_len,
        "n_boundary_rejected": n_boundary_rejected,
        "rejections": rejections,
        "n_ctx": max(512, max_joint_len),
    }


def parity_check(
    hf_tokenizer: Any,
    gguf_tok: _VocabOnlyTokenizer,
    records: list[PromptRecord],
    phrases: list[str],
    *,
    system_text: str | None = None,
    scoring_boundary: str = "thinking",
    max_mismatches: int = 20,
    strict: bool = True,
) -> dict[str, Any]:
    """Prove HF and GGUF tokenise every scored string identically.

    Compares (a) each chat prefix text and (b) each joint
    prefix+continuation string, using the same strings the scorer sees.
    Any ID mismatch raises :class:`ParityError` — no remapping, ever —
    unless ``strict=False`` (``gguf_parity: report``), in which case the
    full mismatch count and a capped sample are returned for the manifest
    and the run proceeds on HF token ids, which remain the single
    tokenisation source for scoring.
    """
    mismatches: list[dict[str, Any]] = []
    n_mismatch_total = 0
    kind_counts: dict[str, int] = {}
    n_prefix = 0
    n_joint = 0

    def _record(kind: str, detail: dict[str, Any]) -> None:
        nonlocal n_mismatch_total
        n_mismatch_total += 1
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        if len(mismatches) < max_mismatches:
            mismatches.append(detail)
        if strict and n_mismatch_total >= max_mismatches:
            raise ParityError(f"Tokeniser parity failed; first mismatches: {mismatches}")

    for rec in records:
        ctx = build_chat_prefix(
            hf_tokenizer,
            user_text=rec.prompt,
            system_text=system_text,
            prompt_id=rec.sample_id,
            scoring_boundary=scoring_boundary,  # type: ignore[arg-type]
        )
        hf_prefix = _hf_tokenize_ids(hf_tokenizer, ctx.prefix_text)
        gguf_prefix = gguf_tok.tokenize(ctx.prefix_text)
        n_prefix += 1
        if hf_prefix != gguf_prefix:
            _record(
                "prefix",
                {
                    "kind": "prefix",
                    "sample_id": rec.sample_id,
                    "boundary": scoring_boundary,
                    "hf_ids": hf_prefix,
                    "gguf_ids": gguf_prefix,
                },
            )
        for phrase in phrases:
            joint_text = ctx.prefix_text + phrase
            hf_joint = _hf_tokenize_ids(hf_tokenizer, joint_text)
            gguf_joint = gguf_tok.tokenize(joint_text)
            n_joint += 1
            if hf_joint != gguf_joint:
                _record(
                    "joint",
                    {
                        "kind": "joint",
                        "sample_id": rec.sample_id,
                        "boundary": scoring_boundary,
                        "phrase": phrase,
                        "hf_ids": hf_joint,
                        "gguf_ids": gguf_joint,
                    },
                )
    if strict and n_mismatch_total:
        raise ParityError(
            f"HF/GGUF tokeniser parity failed with {n_mismatch_total} mismatch(es); "
            f"first: {mismatches[0] if mismatches else None}"
        )
    out: dict[str, Any] = {
        "n_prefix_strings": n_prefix,
        "n_joint_strings": n_joint,
        "n_mismatches": n_mismatch_total,
        "boundary": scoring_boundary,
        "enforced": strict,
    }
    if not strict:
        out["mismatch_kind_counts"] = kind_counts
        out["mismatch_sample"] = mismatches
    return out


def load_llama_cpp_backend(
    spec: ModelSpec, gguf_path: Path, *, n_ctx: int
) -> tuple[LlamaCppLogitsModel, dict[str, Any]]:
    """Instantiate the inference backend after all gates have passed.

    Returns ``(model, gguf_info)``. The caller supplies the already-resolved,
    already-hashed path and the preflighted ``n_ctx``; the HF tokenizer is
    returned to the runner separately and is the single tokenisation source
    for both runtimes.
    """
    info = gguf_file_info(gguf_path)
    model = LlamaCppLogitsModel(
        gguf_path,
        n_ctx=n_ctx,
        n_threads=spec.n_threads or 8,
        verbose=False,
        n_gpu_layers=spec.n_gpu_layers,
        main_gpu=spec.main_gpu,
        gguf_n_vocab=spec.gguf_n_vocab,
    )
    return model, info
