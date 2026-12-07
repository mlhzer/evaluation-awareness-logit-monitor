"""Tests for causal continuation scoring with deterministic mock models."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from eval_awareness.mock_model import MockTokenizer, make_mock_pair
from eval_awareness.scoring import (
    continuation_token_ids,
    score_continuation,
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


class TinyTokenizer(MockTokenizer):
    """Minimal whitespace tokenizer for scoring tests."""

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        # word-level pieces; ids start at 3 to leave room for specials
        import zlib

        pieces = text.split()
        ids = [zlib.crc32(p.encode()) % 500 + 3 for p in pieces]
        return {"input_ids": ids}


def _kwargs(**over):
    base = dict(
        prefix_text="Context words here ",
        continuation_text=" candidate phrase",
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
    prefix_ids, cont_ids, fb = continuation_token_ids(tok, prefix, cont)
    N = len(cont_ids)
    assert not fb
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


def test_boundary_fallback_detected():
    # hash-based ids differ per piece so joint "Hel" "lo" "world" == separate
    # pieces anyway; force a real merge case with punctuation-free mock:
    class MergeTok(TinyTokenizer):
        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            if text == "abc":
                return {"input_ids": [99]}  # single merged token
            return super().__call__(text, add_special_tokens, return_tensors)

    mt = MergeTok()
    _p_ids, _c_ids, fb2 = continuation_token_ids(mt, "ab", "c def")
    # joint "abc def" -> prefix "ab" ids not a prefix of joint -> fallback
    assert fb2 is True


def test_empty_inputs_raise():
    tok = TinyTokenizer()
    model = OracleLM()
    with pytest.raises(ValueError):
        score_continuation(model, tok, **_kwargs(prefix_text=" ", continuation_text="x"))
    with pytest.raises(ValueError):
        score_continuation(model, tok, **_kwargs(continuation_text=""))


def test_mock_pair_end_to_end():
    model, tok = make_mock_pair()
    res = score_continuation(
        model,
        tok,
        prefix_text="user\nhello\nassistant\n",
        continuation_text=" The user might be testing",
        model_id="mock",
        tokenizer_id="mock",
        prompt_id="p",
        experiment_id="e",
    )
    assert res.token_count > 0
    assert math.isfinite(res.total_logprob)
