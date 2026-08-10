"""
MelSpecAudioEncoder: a log-mel-spectrogram auditory encoder.

Why this exists alongside `MLPAudioEncoder`. The reference audio encoder is
built for a ~512-sample waveform (about 1/30 s at 16 kHz) and its body is
`Conv1d -> AdaptiveAvgPool1d(1) -> Linear`. That global pool over a single
convolution collapses an utterance to 32 channel means, which is fine for
"was there a sound" and useless for "which of these two questions was
asked" -- all temporal structure is gone before the linear layer sees it.

This implementation keeps a small amount of time resolution on purpose:
the final pool is `AdaptiveAvgPool2d((1, 4))`, so four coarse time bins
survive into the embedding rather than one. That is the whole difference,
and it is what lets a downstream subsystem tell two spoken questions apart.

Inputs are precomputed log-mel features of shape `(B, n_mels, n_frames)`.
Feature extraction lives outside the model (see
`benchmarks/vla_speech/audio.py`) because it is deterministic, has no
parameters, and is far cheaper to do once at dataset-build time than on
every forward pass.

References (full entries in docs/ARCHITECTURE.md#references):
  Baevski et al. (2020), NeurIPS -- wav2vec 2.0, the learned-from-waveform
    alternative this is a deliberately cheap stand-in for.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import SensorySubsystem
from brain_model.core.signals import SensoryEmbedding


class MelSpecAudioEncoder(SensorySubsystem):
    """Encode a log-mel spectrogram into a `SensoryEmbedding`."""

    modality = "auditory"

    def __init__(
        self,
        n_mels: int = 24,
        n_frames: int = 96,
        embed_dim: int = 128,
        channels: tuple[int, int] = (16, 32),
        time_bins: int = 4,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.n_frames = n_frames
        self.embed_dim = embed_dim
        self.time_bins = time_bins
        c1, c2 = channels
        self.net = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Keep `time_bins` coarse time steps instead of collapsing to one.
            nn.AdaptiveAvgPool2d((1, time_bins)),
            nn.Flatten(),
            nn.Linear(c2 * time_bins, embed_dim),
        )

    def forward(self, raw_input: torch.Tensor) -> SensoryEmbedding:
        """`raw_input` is (B, n_mels, n_frames), or (B, E) if precomputed."""
        if raw_input.ndim == 2 and raw_input.shape[1] == self.embed_dim:
            emb = raw_input  # already an embedding; pass through
        else:
            x = raw_input
            if x.ndim == 3:
                x = x.unsqueeze(1)  # (B, 1, n_mels, n_frames)
            emb = self.net(x)
        return SensoryEmbedding(modality=self.modality, embedding=emb)
