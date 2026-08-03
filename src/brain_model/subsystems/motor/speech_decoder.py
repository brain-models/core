"""Speech decoder for the motor system's speech subspace.

This module is intentionally lightweight: the decoder maps a fixed-size
speech latent into a small token sequence. It is meant as a proof-of-concept
for evaluating the speech part of `MotorCommand` against text labels.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class SpeechDecoder(nn.Module):
    """Decode a speech latent vector into text token logits and strings."""

    def __init__(
        self,
        speech_dim: int,
        vocab: Sequence[str] | None = None,
        hidden_dim: int = 128,
        max_tokens: int = 8,
    ):
        super().__init__()
        self.speech_dim = speech_dim
        self.max_tokens = max_tokens
        self.vocab = list(vocab) if vocab is not None else self._default_vocab()
        self.vocab_size = len(self.vocab)
        self.project = nn.Sequential(
            nn.Linear(speech_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, self.max_tokens * self.vocab_size),
        )

    @staticmethod
    def _default_vocab() -> list[str]:
        return [
            "<pad>",
            "<eos>",
            "a",
            "the",
            "is",
            "on",
            "in",
            "an",
            "image",
            "cat",
            "dog",
            "red",
            "blue",
            "ball",
            "apple",
            "color",
            "object",
            "what",
            "this",
        ]

    def forward(self, speech: torch.Tensor) -> torch.Tensor:
        """Return logits over tokens for each output position."""
        logits = self.project(speech)
        return logits.view(speech.shape[0], self.max_tokens, self.vocab_size)

    def decode(self, speech: torch.Tensor) -> list[str]:
        logits = self(speech)
        indices = torch.argmax(logits, dim=-1)
        return [self._indices_to_text(row.tolist()) for row in indices]

    def _indices_to_text(self, indices: list[int]) -> str:
        tokens: list[str] = []
        for idx in indices:
            token = self.vocab[idx]
            if token == "<eos>":
                break
            if token != "<pad>":
                tokens.append(token)
        return " ".join(tokens)
