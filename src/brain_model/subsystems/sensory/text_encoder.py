"""
GRUTextEncoder: from-scratch instruction/question encoder.

Stage 1's "question" was spoken audio (`MelSpecAudioEncoder`); stage 3's
task is image + *text* question -> text answer, so the second modality
needs a text encoder instead. Unlike vision (see `dinov2_encoder.py`),
there is no case for freezing a pretrained language model here: the
question vocabulary is small and closed (bounded by the dataset's question
templates), so a from-scratch embedding + GRU is enough to test whether the
brain uses the instruction at all -- the same reasoning that kept stage 1's
audio *encoder* trainable-then-frozen rather than starting from a large
pretrained speech model.

Registered under `modality = "instruction"`, not `"auditory"` -- the
reference brain's sensory dict keys are just labels each subsystem is built
against (see `preparations/_helpers.py`'s `_reference_subsystems`); nothing
downstream cares that this is text rather than audio.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import SensorySubsystem
from brain_model.core.signals import SensoryEmbedding


class GRUTextEncoder(SensorySubsystem):
    """Embed -> GRU -> final hidden state -> linear readout to `out_dim`."""

    modality = "instruction"

    def __init__(
        self,
        vocab_size: int,
        out_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.readout = nn.Linear(hidden_dim, out_dim)

    def forward(self, token_ids: torch.Tensor) -> SensoryEmbedding:
        """`token_ids`: (B, T) long, 0-padded. No length mask is passed to
        the GRU -- padding is placed at the end and `padding_idx=0` zeroes
        the embedding, so padded steps contribute a fixed, learned-away bias
        rather than corrupting the final hidden state with noise."""
        emb = self.embedding(token_ids)
        _, hidden = self.gru(emb)
        pooled = hidden[-1]  # (B, hidden_dim), final layer's final step
        out = self.readout(pooled)
        return SensoryEmbedding(modality=self.modality, embedding=out)
