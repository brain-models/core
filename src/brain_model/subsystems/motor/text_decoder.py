"""
TextAnswerHead: direct text-classification head for a motor latent.

Deliberately a new, separate module rather than a repurposed
`SpeechDecoder`. `SpeechDecoder` is documented and defaulted around
decoding a *speech* subspace of `MotorCommand` -- a phrase-length
`max_tokens=8` autoregressive-shaped output and its own speech-flavoured
default vocabulary. Stage 3 has no acoustic intermediate anywhere in the
pipeline: CLEVR-style answers are single closed-vocabulary words (a colour,
a shape, a count, yes/no), so this is single-token classification over
`vocab`, trained directly with cross-entropy on the motor latent -- no
sequence decoding, no speech-shaped defaults to work around.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class TextAnswerHead(nn.Module):
    """Map a motor latent (B, latent_dim) to logits over a closed answer vocab."""

    def __init__(self, latent_dim: int, vocab: Sequence[str], hidden_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.vocab = list(vocab)
        self.project = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, len(self.vocab)),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """-> (B, vocab_size) logits."""
        return self.project(latent)

    def decode(self, latent: torch.Tensor) -> list[str]:
        idx = self(latent).argmax(dim=-1)
        return [self.vocab[i] for i in idx.tolist()]
