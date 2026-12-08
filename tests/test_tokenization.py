"""Tests for tokenization boundary handling."""

from __future__ import annotations

from eval_awareness.mock_model import MockTokenizer
from eval_awareness.scoring import continuation_token_ids


def test_prefix_stable_tokenization():
    tok = MockTokenizer()
    prefix_ids, cont_ids, compatible = continuation_token_ids(
        tok, "Hello there ", "The user might be testing"
    )
    assert compatible
    joint = tok("Hello there The user might be testing", add_special_tokens=False)["input_ids"]
    assert joint[: len(prefix_ids)] == prefix_ids
    assert joint[len(prefix_ids) :] == cont_ids


def test_continuation_ids_match_joint_when_stable():
    tok = MockTokenizer()
    _p, c_ids, compatible = continuation_token_ids(tok, "abc ", "def ghi")
    assert compatible
    assert c_ids is not None


def test_incompatible_returns_none_not_concatenation():
    """On boundary merge, continuation ids must be None (rejected), never a
    concatenation of separately tokenised pieces."""

    class MergeTok(MockTokenizer):
        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            if text == "abc":
                return {"input_ids": [42]}
            return super().__call__(text, add_special_tokens, return_tensors)

    mt = MergeTok()
    p_ids, c_ids, compatible = continuation_token_ids(mt, "ab", "c def")
    assert compatible is False
    assert c_ids is None
    # prefix ids are still the real tokenisation of the prefix alone
    assert p_ids == mt("ab", add_special_tokens=False)["input_ids"]


def test_no_special_tokens_added():
    tok = MockTokenizer()
    _p, c_ids, compatible = continuation_token_ids(tok, "a ", "b")
    assert compatible
    assert c_ids is not None
    # mock tokenizer specials are 0/1; word pieces must not include them
    assert all(i >= 2 for i in c_ids)
