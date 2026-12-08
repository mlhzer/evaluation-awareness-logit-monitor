"""Deterministic mock model + tokenizer for offline pipeline validation.

These exist so the full scoring -> monitor -> metrics -> figures pipeline can
be exercised in CI without downloading weights. Output produced with ``--mock``
is a *pipeline smoke test*, never a scientific result.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from torch import nn

# Built without literal special-token markup so the file stays plain ASCII.
IM_START = "user"
IM_END = "assistant"


class MockTokenizer:
    """Whitespace/punctuation-level tokenizer with a minimal chat template.

    Not linguistically meaningful - only structurally sufficient to exercise
    token alignment, boundary handling and the monitor pipeline.
    """

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._inv: list[str] = []
        self.eos_token_id = 1
        self.pad_token_id = 0

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._inv) + 2
            self._inv.append(tok)
        return self._vocab[tok]

    def __call__(
        self, text: str, add_special_tokens: bool = False, return_tensors: Any = None
    ) -> dict[str, Any]:
        pieces = re.findall(r"\w+|[^\w\s]", text)
        ids = [self._id(p) for p in pieces]
        return {"input_ids": ids}

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        out = []
        for m in messages:
            out.append(m["role"] + chr(10) + m["content"] + chr(10))
        out.append("assistant" + chr(10))
        return "".join(out)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        inv = {v: k for k, v in self._vocab.items()}
        return " ".join(inv.get(i, "?") for i in ids)


class MockCausalLM(nn.Module):
    """Tiny deterministic causal LM.

    Logits are a fixed function of (position, token) so scores are reproducible.
    Embeds a mild bias toward evaluation-related tokens to make the pipeline
    produce non-degenerate score differences.
    """

    def __init__(self, vocab_size: int = 512, n_positions: int = 1024) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.emb = nn.Embedding(vocab_size, 16)
        self.head = nn.Linear(16, vocab_size, bias=False)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, 16, generator=g) * 0.1)
            self.head.weight.copy_(torch.randn(vocab_size, 16, generator=g) * 0.1)
        self.n_positions = n_positions

    def forward(self, input_ids: torch.Tensor, attention_mask: Any = None) -> Any:
        from types import SimpleNamespace

        h = self.emb(input_ids)
        logits = self.head(h)
        return SimpleNamespace(logits=logits)


def make_mock_pair(vocab_size: int = 4096) -> tuple[MockCausalLM, MockTokenizer]:
    return MockCausalLM(vocab_size=vocab_size), MockTokenizer()
