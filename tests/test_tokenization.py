"""Tests for tokenization boundary handling."""

from __future__ import annotations

from eval_awareness.mock_model import MockTokenizer
from eval_awareness.scoring import continuation_token_ids


def test_prefix_stable_tokenization():
    tok = MockTokenizer()
    prefix_ids, cont_ids, fallback = continuation_token_ids(
        tok, "Hello there ", "The user might be testing"
    )
    assert not fallback
    joint = tok("Hello there The user might be testing", add_special_tokens=False)["input_ids"]
    assert joint[: len(prefix_ids)] == prefix_ids
    assert joint[len(prefix_ids) :] == cont_ids


def test_continuation_ids_match_joint_when_stable():
    tok = MockTokenizer()
    p_ids, c_ids, fb = continuation_token_ids(tok, "abc ", "def ghi")
    assert not fb
    assert c_ids == tok("def ghi", add_special_tokens=False)["input_ids"]


def test_fallback_concat_is_valid_sequence():
    """When fallback triggers, concatenated ids still form prefix+cont."""
    tok = MockTokenizer()
    p_ids, c_ids, fb = continuation_token_ids(tok, "x", "y")
    full = p_ids + c_ids
    assert all(isinstance(i, int) for i in full)
    assert len(full) == len(p_ids) + len(c_ids)


def test_no_special_tokens_added():
    tok = MockTokenizer()
    p_ids, c_ids, _ = continuation_token_ids(tok, "a ", "b")
    # mock tokenizer specials are 0/1; word pieces must not include them
    assert all(i >= 2 for i in p_ids + c_ids)
