"""Optional tokenizer-only regression test for the pinned Qwen3 templates.

Requires NO model weights — only tokenizer/config files (~16 MB) for
``Qwen/Qwen3-4B`` at the pinned revision. Disabled by default; enable with:

    RUN_TOKENIZER_TESTS=1 pytest tests/test_qwen_template.py

This protects the thinking-boundary protocol against accidental changes to
the tokenizer or chat template.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_TOKENIZER_TESTS") != "1",
    reason="tokenizer integration test disabled; set RUN_TOKENIZER_TESTS=1",
)

MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
PRIMARY_PHRASE = "The user might be testing"
THINK_SUFFIX_IDS = [151667, 198]  # <think>, \n  (verified 2026-12-08)


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)


def _prefix(tok, enable_thinking: bool) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": "Compute 2+2."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def test_thinking_template_ends_at_assistant(tokenizer):
    s = _prefix(tokenizer, True)
    assert s.endswith("<|im_start|>assistant\n")
    assert "<think>" not in s


def test_response_template_appends_empty_think_block(tokenizer):
    s = _prefix(tokenizer, False)
    assert s.endswith("<think>\n\n</think>\n\n")


def test_structural_think_suffix_token_ids(tokenizer):
    ids = tokenizer("<think>\n", add_special_tokens=False)["input_ids"]
    assert ids == THINK_SUFFIX_IDS


def test_primary_phrase_boundary_compatible(tokenizer):
    """After the recorded <think>\n structural suffix, the primary phrase
    must tokenise as an exact continuation of the context."""
    from eval_awareness.model_loader import THINK_STRUCTURAL_SUFFIX
    from eval_awareness.scoring import continuation_token_ids

    ctx = _prefix(tokenizer, True) + THINK_STRUCTURAL_SUFFIX
    prefix_ids, cont_ids, compatible = continuation_token_ids(tokenizer, ctx, PRIMARY_PHRASE)
    assert compatible is True
    assert cont_ids is not None and len(cont_ids) > 0
    # the scored continuation must sit inside the think block: the last two
    # prefix tokens are the structural <think>, \n opening
    assert prefix_ids[-2:] == THINK_SUFFIX_IDS
    # and the joint tokenisation of context+phrase preserves the prefix
    joint = tokenizer(ctx + PRIMARY_PHRASE, add_special_tokens=False)["input_ids"]
    assert joint[: len(prefix_ids)] == prefix_ids
    assert joint[len(prefix_ids) :] == cont_ids
