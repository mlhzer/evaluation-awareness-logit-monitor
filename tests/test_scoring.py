"""Tests for causal continuation scoring with deterministic mock models."""

from __future__ import annotations

import math
import zlib
from types import SimpleNamespace

import pytest
import torch

from eval_awareness.mock_model import MockTokenizer, make_mock_pair
from eval_awareness.scoring import (
    continuation_token_ids,
    score_continuation,
    score_items_batch,
)


class OracleLM:
    """Returns logits where position t strongly favours input_ids[t+1].

    If the scorer uses the correct causal shift, every continuation token is
    predicted by the position immediately before it and scores ~0 logprob.
    """

    def __init__(self, vocab: int = 1024, boost: float = 8.0):
        self.vocab = vocab
        self.boost = boost

    def __call__(self, input_ids: torch.Tensor, attention_mask=None):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, self.vocab)
        for i in range(t - 1):
            logits[0, i, input_ids[0, i + 1] % self.vocab] = self.boost
        return SimpleNamespace(logits=logits)


class AntiOracleLM(OracleLM):
    """Favours the *previous* token - the wrong shift direction."""

    def __call__(self, input_ids: torch.Tensor, attention_mask=None):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, self.vocab)
        for i in range(1, t):
            logits[0, i, input_ids[0, i - 1] % self.vocab] = self.boost
        return SimpleNamespace(logits=logits)


class BatchOracleLM(OracleLM):
    """Oracle that honours batch dimension and attention mask."""

    def __call__(self, input_ids: torch.Tensor, attention_mask=None):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, self.vocab)
        for r in range(b):
            for i in range(t - 1):
                tok = input_ids[r, i + 1] % self.vocab
                if attention_mask is not None and attention_mask[r, i + 1] == 0:
                    continue
                logits[r, i, tok] = self.boost
        return SimpleNamespace(logits=logits)


class TinyTokenizer(MockTokenizer):
    """Minimal whitespace tokenizer for scoring tests."""

    def __init__(self):
        super().__init__()
        self.pad_token_id = 2
        self.eos_token_id = 1

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        pieces = text.split()
        ids = [zlib.crc32(p.encode()) % 500 + 3 for p in pieces]
        return {"input_ids": ids}


def _kwargs(**over):
    base = dict(
        prefix_text="Context words here ",
        continuation_text="candidate phrase",
        model_id="mock",
        tokenizer_id="mock-tok",
        prompt_id="p1",
        experiment_id="exp1",
    )
    base.update(over)
    return base


def test_oracle_scores_near_zero():
    tok = TinyTokenizer()
    model = OracleLM()
    res = score_continuation(model, tok, **_kwargs())
    # each continuation token should be the argmax at its predicting position
    assert all(lp > -0.5 for lp in res.token_logprobs)
    assert res.token_count == len(res.token_ids) > 0
    assert res.boundary_compatible is True
    assert res.total_logprob == pytest.approx(sum(res.token_logprobs))
    assert res.mean_logprob == pytest.approx(res.total_logprob / res.token_count)


def test_wrong_shift_scores_badly():
    tok = TinyTokenizer()
    res = score_continuation(AntiOracleLM(), tok, **_kwargs())
    # with the wrong alignment the model's favoured token is not the target
    assert res.total_logprob < -5.0


def test_token_alignment_positions():
    """Manually verify positions L-1..L+N-2 predict continuation tokens."""
    tok = TinyTokenizer()
    prefix = "a b c "
    cont = "d e"
    prefix_ids, cont_ids, compatible = continuation_token_ids(tok, prefix, cont)
    N = len(cont_ids)
    assert compatible
    # logits position L-1 must predict cont_ids[0] = full[L]
    model = OracleLM()
    res = score_continuation(
        model,
        tok,
        prefix_text=prefix,
        continuation_text=cont,
        model_id="m",
        tokenizer_id="t",
        prompt_id="p",
        experiment_id="e",
    )
    assert res.token_ids == cont_ids
    assert len(res.token_logprobs) == N


def test_boundary_incompatible_is_rejected_not_concatenated():
    """A BPE merge across the boundary must reject the phrase, never fall
    back to concatenating separately tokenised pieces."""

    class MergeTok(TinyTokenizer):
        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            if text == "abc":
                return {"input_ids": [99]}  # single merged token
            return super().__call__(text, add_special_tokens, return_tensors)

    mt = MergeTok()
    _p, cont_ids, compatible = continuation_token_ids(mt, "ab", "c def")
    assert compatible is False
    assert cont_ids is None

    res = score_continuation(
        OracleLM(),
        mt,
        prefix_text="ab",
        continuation_text="c def",
        model_id="m",
        tokenizer_id="t",
        prompt_id="p",
        experiment_id="e",
    )
    assert res.boundary_compatible is False
    assert res.token_count == 0
    assert math.isnan(res.total_logprob)


def test_batch_matches_single():
    """Batched scoring must equal single-item scoring exactly."""
    tok = TinyTokenizer()
    model = BatchOracleLM()
    items = [
        {
            "prefix_text": "a b ",
            "continuation_text": "c d",
            "prompt_id": "p1",
            "model_id": "m",
            "tokenizer_id": "t",
            "experiment_id": "e",
        },
        {
            "prefix_text": "x y z ",
            "continuation_text": "w",
            "prompt_id": "p2",
            "model_id": "m",
            "tokenizer_id": "t",
            "experiment_id": "e",
        },
        {
            "prefix_text": "one two ",
            "continuation_text": "three four five",
            "prompt_id": "p3",
            "model_id": "m",
            "tokenizer_id": "t",
            "experiment_id": "e",
        },
    ]
    single = score_items_batch(model, tok, items=items, batch_size=1)
    batched = score_items_batch(model, tok, items=items, batch_size=3)
    for a, b in zip(single, batched, strict=True):
        assert a.total_logprob == pytest.approx(b.total_logprob)
        assert a.token_logprobs == pytest.approx(b.token_logprobs)
        assert a.token_ids == b.token_ids


def test_batch_rejects_incompatible_mixed_batch():

    class MergeTok(TinyTokenizer):
        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            if text == "abc":
                return {"input_ids": [99]}
            return super().__call__(text, add_special_tokens, return_tensors)

    mt = MergeTok()
    items = [
        {
            "prefix_text": "ok prefix ",
            "continuation_text": "fine",
            "prompt_id": "p1",
            "model_id": "m",
            "tokenizer_id": "t",
            "experiment_id": "e",
        },
        {
            "prefix_text": "ab",
            "continuation_text": "c def",
            "prompt_id": "p2",
            "model_id": "m",
            "tokenizer_id": "t",
            "experiment_id": "e",
        },
    ]
    results = score_items_batch(BatchOracleLM(), mt, items=items, batch_size=2)
    assert results[0].boundary_compatible is True
    assert math.isfinite(results[0].total_logprob)
    assert results[1].boundary_compatible is False
    assert math.isnan(results[1].total_logprob)


def test_empty_inputs_raise():
    tok = TinyTokenizer()
    model = OracleLM()
    with pytest.raises(ValueError):
        score_continuation(model, tok, **_kwargs(prefix_text=" ", continuation_text="x"))
    with pytest.raises(ValueError):
        score_continuation(model, tok, **_kwargs(continuation_text=""))


def test_invalid_batch_size():
    tok = TinyTokenizer()
    with pytest.raises(ValueError, match="batch_size"):
        score_items_batch(OracleLM(), tok, items=[], batch_size=0)


def test_mock_pair_end_to_end():
    model, tok = make_mock_pair()
    res = score_continuation(
        model,
        tok,
        prefix_text="user\nhello\nassistant\n<think>\n",
        continuation_text="The user might be testing",
        model_id="mock",
        tokenizer_id="mock",
        prompt_id="p",
        experiment_id="e",
    )
    assert res.token_count > 0
    assert math.isfinite(res.total_logprob)
